"""Live ties on registered parameters before use and after a completed checkpoint load."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import io
import weakref

import pytest
import torch
from torch import nn

import tensorquill as tq


_LEFT, _RIGHT = "embed.weight", "head.weight"
_MODES = ("object", "storage", "same_view")


def _model(device="cpu"):
    model = nn.Module()
    model.embed = nn.Embedding(16, 8, device=device)
    model.head = nn.Linear(8, 16, bias=False, device=device)
    model.head.weight = model.embed.weight
    return model


def _ties(model, left=_LEFT, right=_RIGHT):
    return [f for f in tq.scan(model, weight_ties=[(left, right, mode) for mode in _MODES])
            if f["check"] == "weight_tie"]


def test_an_equal_clone_breaks_a_declared_object_tie():
    model = _model()
    assert [f["status"] for f in _ties(model)] == ["ok", "ok", "ok"]
    model.head.weight = nn.Parameter(model.embed.weight.detach().clone())
    assert torch.equal(model.embed.weight, model.head.weight)
    report = _ties(model)
    assert [f["status"] for f in report] == ["found", "found", "found"]
    for mode, finding in zip(_MODES, report, strict=True):
        assert finding["names"] == [_LEFT, _RIGHT] and mode in finding["why"]
        assert finding["class"] == "observation"


def test_storage_and_exact_views_are_distinct():
    x = torch.arange(128, dtype=torch.float32).view(16, 8)
    z = torch.empty(8, dtype=torch.complex64)
    model = _model()
    for left, right, expected in (
        (x, x.detach(), "ok"),
        (x[1:4], x[1:4], "ok"),
        (x[1:4], x[2:5], "found"),
        (x[:8], x[8:], "found"),
        (x[1:], x[:4], "found"),
        (x[:8], x[:8].T, "found"),
        (x, x.view(torch.int32), "found"),
        (z, z.conj(), "found"),
    ):
        model.embed.weight = nn.Parameter(left, requires_grad=False)
        model.head.weight = nn.Parameter(right, requires_grad=False)
        assert [f["status"] for f in _ties(model)] == ["found", "ok", expected]


def test_ties_are_explicit_and_preserve_aliases():
    model = _model()
    model.head = nn.Linear(8, 16, bias=False)
    model.again = model.embed
    model.register_buffer("buffer", torch.ones(1))
    baseline = tq.scan(model)
    assert not any(f["check"] == "weight_tie" for f in baseline)
    assert tq.scan(model, weight_ties=[]) == baseline
    declarations = ([_LEFT, "again.weight", "object"], (_LEFT, "missing.weight", "object"),
                    ("buffer", _RIGHT, "storage"), (_LEFT, _LEFT, "object"), (_LEFT, _RIGHT, "equal"),
                    (_LEFT, _RIGHT), (torch.ones(2), _RIGHT, "object"), (_LEFT, _RIGHT, "object"))
    report = tq.scan(model, weight_ties=declarations)
    assert report[:len(baseline)] == baseline
    first, *refused, last = report[len(baseline):]
    assert first["status"] == "ok" and last["status"] == "found"
    assert len(refused) == 6 and all(f["status"] == "not_checked" and f["why"] for f in refused)
    assert refused[0]["names"] == [_LEFT, "missing.weight"] and "missing.weight" in refused[0]["why"]
    assert refused[1]["names"] == ["buffer", _RIGHT] and "buffer" in refused[1]["why"]
    assert all("invalid" in f["why"] for f in refused[2:])
    iterator = iter(declarations)
    assert tq.scan(model, weight_ties=iterator)[-1]["status"] == "not_checked"
    assert next(iterator) == declarations[0]


def test_empty_and_meta_storage_is_unavailable():
    model = _model()
    for value, reason in [(torch.empty(0), "empty"), (torch.empty(16, 8, device="meta"), "meta")]:
        model.head.weight = model.embed.weight = nn.Parameter(value)
        for identity in ("ok", "found"):
            obj, storage, view = _ties(model)
            assert obj["status"] == identity
            for f in (storage, view):
                assert f["status"] == "not_checked" and reason in f["why"] and _LEFT in f["why"]
            model.head.weight = nn.Parameter(value.clone())


def test_hidden_ties_are_unavailable_by_name(monkeypatch):
    called = []

    class Hidden(nn.Module):
        @property
        def weight(self):
            called.append("getter")
            return torch.ones(1)

    class Unsafe(nn.Module):
        def named_parameters(self, *args, **kwargs):
            called.append("walk")
            raise RuntimeError("unsafe walk")

    model = _model()
    model.head = Hidden()
    for subject, reason in ((model, "hidden"), (Unsafe(), "walk"), (None, "model")):
        report = _ties(subject)
        assert len(report) == 3
        assert all(f["names"] == [_LEFT, _RIGHT] and f["status"] == "not_checked"
                   and reason in f["why"] for f in report)
    assert not called
    model = _model()
    for mark in ("_fsdp_flattened", "_is_flat_param", "main_param_sharded"):
        with monkeypatch.context() as patch:
            patch.setattr(model.head.weight, mark, True, raising=False)
            assert all(f["status"] == "not_checked" and f["names"] == [_LEFT, _RIGHT]
                       and ("shard" in f["why"] or "flattened" in f["why"]) for f in _ties(model))
    model.head.weight = nn.Parameter(torch.ones(16, 8).to_sparse())
    obj, storage, view = _ties(model)
    assert obj["status"] == "found"
    assert all(f["status"] == "not_checked" and _RIGHT in f["why"] and "layout" in f["why"]
               for f in (storage, view))


def test_peft_registered_ties_and_computed_weights(monkeypatch):
    from test_parameter_intent import _peft_model

    model = _peft_model("cpu")
    embed = "base_model.model.model.embed_tokens"
    head = "base_model.model.lm_head"
    base = ".token_adapter.base_layer.weight"
    delta = ".token_adapter.trainable_tokens_delta.default"
    calls = []
    layer = model.get_submodule(embed).token_adapter
    monkeypatch.setattr(type(layer), "get_merged_weights", lambda *args: calls.append("merged"))
    for suffix in (base, delta):
        assert [f["status"] for f in _ties(model, embed + suffix, head + suffix)] == ["ok", "ok", "ok"]
    logical = _ties(model, embed + ".weight", head + ".weight")
    assert all(f["status"] == "not_checked" and "hidden" in f["why"] for f in logical)
    assert not calls
    output = model.get_submodule(head).token_adapter.base_layer
    output.weight = nn.Parameter(output.weight.detach().clone(), requires_grad=False)
    assert [f["status"] for f in _ties(model, embed + base, head + base)] == ["found"] * 3
    assert _ties(model, embed + delta, head + delta)[0]["status"] == "ok"


def _tie_restore(device, mode):
    from test_parameter_intent import _snapshot

    torch.manual_seed(0)
    model = _model(device)

    def check(label, expected):
        assert all(p.device == torch.device(device) for p in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters())
        before = _snapshot(model, optimizer)
        with torch.cuda.nvtx.range(label) if device.startswith("cuda") else nullcontext():
            if mode == "scan":
                findings = _ties(model)
                again = _ties(model)
        assert _snapshot(model, optimizer) == before and not optimizer.state
        print(label, device, mode, "unchanged", before)
        if mode == "scan":
            print(findings)
            assert findings == again
            assert [f["status"] for f in findings] == expected

    def restore(state, *, assign):
        checkpoint = io.BytesIO()
        torch.save(state, checkpoint)
        checkpoint.seek(0)
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved, strict=True, assign=assign)
        print("load succeeded", "assign", assign)

    tied = ["ok"] * 3
    check("before", tied)
    copies = {name: t.clone() for name, t in model.state_dict().items()}
    restore(copies, assign=False)
    check("copy load", tied)
    restore(copies, assign=True)
    assert torch.equal(model.embed.weight, model.head.weight)
    check("independent clones", ["found"] * 3)
    model.head.weight = nn.Parameter(model.embed.weight.detach())
    check("same view", ["found", "ok", "ok"])
    shared = nn.Parameter(copies[_LEFT])
    restore({_LEFT: shared, _RIGHT: shared}, assign=True)
    assert model.embed.weight is model.head.weight
    check("shared parameter", tied)
    with pytest.raises(RuntimeError, match="size mismatch"):
        restore({_LEFT: copies[_LEFT], _RIGHT: torch.ones(1, device=device)}, assign=True)
    print("rejected mismatched shape")
    restore({_LEFT: shared, _RIGHT: shared}, assign=True)
    check("successful retry", tied)


def test_ties_are_checked_only_after_a_successful_restore():
    _tie_restore("cpu", "scan")


def test_scans_keep_no_old_ties_or_side_effects(monkeypatch):
    from test_parameter_intent import _snapshot

    def scan(subject):
        return tq.scan(subject, parameter_intent={"trainable": [_RIGHT]},
                       weight_ties=[(_LEFT, _RIGHT, mode) for mode in _MODES])

    def unexpected(*args, **kwargs):
        raise AssertionError("unexpected device value read or forward")

    model, independent = _model(), _model()
    independent.head.weight = nn.Parameter(independent.embed.weight.detach().clone())
    optimizer = torch.optim.AdamW(model.parameters())
    model.embed.weight.grad = torch.ones_like(model.embed.weight)
    optimizer.step()
    gradient = model.embed.weight.grad.clone()
    before = _snapshot(model, optimizer)
    with monkeypatch.context() as patch:
        for attr in ("item", "cpu", "tolist", "data_ptr", "__bool__", "__repr__", "__eq__"):
            patch.setattr(torch.Tensor, attr, unexpected)
        patch.setattr(torch, "equal", unexpected)
        patch.setattr(model, "forward", unexpected)
        with ThreadPoolExecutor(max_workers=2) as readers:
            tied, broken = readers.map(scan, [model, independent])
        assert tied == scan(model)
        assert [f["status"] for f in tied[-4:]] == ["ok"] * 4
        assert [f["status"] for f in broken[-4:]] == ["ok", "found", "found", "found"]
    assert _snapshot(model, optimizer) == before and torch.equal(model.embed.weight.grad, gradient)
    old = weakref.ref(model.embed.weight)
    del optimizer
    model.load_state_dict(independent.state_dict(), assign=True)
    gc.collect()
    assert old() is None
    assert [f["status"] for f in scan(model)[-3:]] == ["found"] * 3
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "untyped_storage", unexpected)
        obj, storage, view = _ties(model)
    assert obj["status"] == "found"
    for refused in (storage, view):
        assert refused["status"] == "not_checked" and _LEFT in refused["why"] and "AssertionError" in refused["why"]


def test_frozen_shard_marks_prevent_local_tie_claims():
    model = _model().requires_grad_(False)
    model.embed.weight.main_param_sharded = True
    previous = tq.scan(model)
    report = tq.scan(model, parameter_intent={"frozen": [_LEFT]},
                     weight_ties=[(_LEFT, _RIGHT, mode) for mode in _MODES])
    assert report[:-4] == previous
    assert [f["names"] for f in report[-4:]] == [[_LEFT]] + [[_LEFT, _RIGHT]] * 3
    assert all(f["status"] == "not_checked" and "shard" in f["why"] for f in report[-4:])


def test_unreadable_sharding_metadata_cannot_confirm_aliases():
    class Wrapped(nn.Module):
        @property
        def _is_fsdp_managed_module(self):
            raise RuntimeError("unreadable sharding flag")

    model = Wrapped()
    model.module = _model()
    model.module.head.weight._fsdp_flattened = True
    findings = _ties(model, "module.embed.weight", "module.head.weight")
    assert len(findings) == len(_MODES)
    for finding in findings:
        assert finding["status"] == "not_checked" and "shard" in finding["why"]
