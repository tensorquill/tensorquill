"""CPU references for the public probe API and kernel observation boundaries."""

import threading

import pytest
import torch
from torch import nn
import torch.nn.functional as F

import tensorquill as tq
from test_attention_reader import Toy
from test_flash_attention_reader import _dense, _package, _probe


def _check(stats, scores):
    """Explicit masked [heads, queries, keys] logits, without chunking or document splits."""
    visible = scores.isfinite()
    bad = (scores.isnan() | scores.isposinf()).any(-1)
    count = visible.sum(-1)
    ok = (count > 0) & ~bad
    assert stats["masked_rows"] == int((~ok & ~bad).sum())
    assert stats["invalid_rows"] == int(bad.sum())
    assert (stats["rows"], stats["query_len"], stats["key_len"]) == (ok.numel(), *scores.shape[1:])
    probs = scores.softmax(-1).nan_to_num()
    entropy = -torch.special.xlogy(probs, probs).sum(-1)
    share = entropy / count.float().log()
    rich = ok & (count >= 2)
    for key, expected in (
        ("max_logit", scores.masked_fill(~visible, -torch.inf).flatten(1).amax(-1)),
        ("entropy", entropy.masked_fill(~rich, torch.nan).nanmean(-1)),
        ("entropy_share", share.masked_fill(~rich, torch.nan).nanmean(-1)),
        ("map", probs.sum(0) / ok.sum(0).clamp_min(1)[:, None]),
    ):
        actual = torch.tensor(stats[key])
        torch.testing.assert_close(actual, expected, equal_nan=True, rtol=1e-5, atol=1e-5)


def _record(fn, model=None, readers=()):
    sink = tq.MemorySink()
    with tq.init(model or Toy(), probe=lambda m: fn(session, m), probe_every=1, auto_step=False,
                 attention_readers=readers, sink=sink, heartbeat_seconds=None) as session:
        session.step()
    result = sink.records[0]["probe"]
    assert "error" not in result, result
    return result


def test_direct_probe_owns_its_calls_and_rejects_unsafe_modifiers():
    q = torch.ones(1, 2, 3, 1, requires_grad=True)
    k = torch.arange(3.).view(1, 1, 3, 1)
    observed, side_effect = [], []

    def unsafe(score, b, h, i, j):
        side_effect.append(True)
        return score.sum()

    def forward(session, _):
        record = session.record_probe_attention
        t = threading.Thread(target=lambda: observed.append(record("other", None, None)))
        t.start()
        t.join()
        _record(lambda nested, m: observed.append(record("foreign", q, k)))
        observed.append(record("bad", q, k, score_mod=unsafe))
        observed.append(record("ambiguous", q, k[:, :, :2], is_causal=True))
        observed.append(record("custom", q, k, score_mod=lambda s, b, h, i, j: s + h,
                               mask_mod=lambda b, h, i, j: i >= j))
        observed.append(record("custom", q, k, score_mod=lambda s, b, h, i, j: s.sum()))

    result = _record(forward)
    assert observed == [False, False, False, False, True, False] and not side_effect
    assert set(result["attention_not_read"]) == {"bad", "ambiguous", "custom.1"}
    assert list(result["attention"]) == ["custom"]
    expected = torch.arange(3.).expand(2, 3, 3) + torch.arange(2.)[:, None, None]
    _check(result["attention"]["custom"], expected.masked_fill(torch.ones(3, 3).triu(1).bool(), -torch.inf))


def test_packed_probe_snapshots_inputs_and_reads_offsets_only_on_writer(monkeypatch):
    q = torch.tensor([1., 2., 3., 4., 1.]).view(-1, 1, 1)
    k = torch.tensor([32., 2., 1., 2., 3.]).view(-1, 1, 1)
    cq, ck = torch.tensor([0, 1, 2, 2, 5]), torch.tensor([0, 1, 1, 2, 5])
    owner = threading.get_ident()
    reads, accepted = [], []

    def watched(method):
        def read(tensor, *args, **kwargs):
            if tensor.shape == cq.shape and tensor.dtype == cq.dtype:
                reads.append(threading.get_ident())
            return method(tensor, *args, **kwargs)
        return read

    def observe(session, _):
        for name, lengths in (("packed", cq), ("invalid", torch.tensor([0, 1, 0, 2, 5]))):
            accepted.append(session.record_probe_attention(name, q, k, cu_seqlens_q=lengths, cu_seqlens_k=ck))
        q.zero_()
        k.zero_()
        cq.zero_()
        ck.zero_()

    for method in ("tolist", "item", "__int__", "cpu", "__bool__"):
        monkeypatch.setattr(torch.Tensor, method, watched(getattr(torch.Tensor, method)))
    result = _record(observe)
    assert accepted == [True, True] and reads and owner not in reads
    assert list(result["attention_not_read"]) == ["invalid.packed"]
    assert result["attention"]["packed.packed"].get("map_scope") == "packed"
    expected = torch.full((1, 5, 5), -torch.inf)
    expected[0, 0, 0] = 32.
    expected[0, 2:, 2:] = torch.tensor([[3., 6., 9.], [4., 8., 12.], [1., 2., 3.]])
    _check(result["attention"]["packed.packed"], expected)


def test_flash_windows_softcap_and_rectangular_alignment(monkeypatch):
    from tensorquill.readers.flash_attn import FlashAttentionReader

    flash = _package(monkeypatch)
    flash.flash_attn_func = _dense
    q = torch.ones(1, 5, 1, 1)
    k = torch.tensor([2., 4.]).view(1, 2, 1, 1)

    def forward():
        flash.flash_attn_func(q, k, k)
        flash.flash_attn_func(q, k, k, window_size=(1, -1), softcap=2.)
        flash.flash_attn_func(k, q, q, causal=True)

    result = _probe(forward, [FlashAttentionReader()])
    assert "attention_not_read" not in result
    raw = k.flatten().expand(1, 5, 2)
    _check(result["attention"]["attention"], raw)
    window = torch.tensor([[False, False], [True, False], [True, True], [True, True], [True, True]])
    _check(result["attention"]["attention#1"], (2 * (raw / 2).tanh()).masked_fill(~window, -torch.inf))
    expected = k.flatten()[:, None].expand(1, 2, 5).clone()
    expected[0, 0, 4] = -torch.inf
    _check(result["attention"]["attention#2"], expected)


def test_flex_sparse_noop_full_and_partial_blocks(monkeypatch):
    import torch.nn.attention.flex_attention as flex
    from tensorquill.readers.flex_attention import FlexAttentionReader

    def kernel(query, key, value, **kwargs):
        return query, value

    monkeypatch.setattr(flex, "flex_attention", kernel)
    q = torch.ones(1, 2, 3, 1)
    k = torch.tensor([1., 2., 90., 91.]).view(1, 1, 4, 1)
    count = torch.ones(1, 1, 2, dtype=torch.int32)
    indices = torch.tensor([[[[0, 1], [0, 1]]]], dtype=torch.int32)
    sparse = flex.BlockMask.from_kv_blocks(count, indices, BLOCK_SIZE=(2, 2))
    mixed = flex.BlockMask.from_kv_blocks(count, indices, count, 1 - indices, BLOCK_SIZE=(2, 2),
                                          mask_mod=lambda b, h, i, j: i >= j)
    outputs = []

    def forward():
        for mask in (sparse, mixed):
            outputs.append(flex.flex_attention(q, k, k, block_mask=mask, enable_gqa=True))

    result = _probe(forward, [FlexAttentionReader()])
    assert len(outputs) == 2 and all(a is q and b is k for a, b in outputs)
    assert list(result["attention"]) == ["attention.flex_attention", "attention.flex_attention.1"]
    expected = k.flatten().expand(2, 3, 4).clone()
    expected[:, 0, 1] = -torch.inf
    _check(result["attention"]["attention.flex_attention.1"], expected)
    expected[:, 0, 1] = 2.
    expected[:, :, 2:] = -torch.inf
    _check(result["attention"]["attention.flex_attention"], expected)
    monkeypatch.setattr(kernel, "__module__", flex.__name__)
    unfused = _probe(forward, [FlexAttentionReader()])
    assert not unfused["attention"] and set(unfused["attention_not_read"]) == {"attention.flex_attention", "attention.flex_attention.1"}


def test_mixed_readers_own_the_outer_kernel_and_restore_descriptors(monkeypatch):
    from tensorquill.readers.flash_attn import FlashAttentionReader
    from tensorquill.readers.flex_attention import FlexAttentionReader
    from tensorquill.readers.transformer_engine_attention import TransformerEngineAttentionReader

    flash = _package(monkeypatch)
    flash.flash_attn_func = _dense
    te = _package(monkeypatch, "transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention")
    titan = _package(monkeypatch, "torchtitan.models.common.attention.attention")

    class DotProductAttention(nn.Module):
        qkv_format, attn_mask_type, softmax_type, cp_group = "sbhd", "causal", "vanilla", None
        attention_dropout, softmax_scale = 0., 1.

        def forward(self, query_layer, key_layer, value_layer, attention_mask=None, attn_mask_type=None,
                    core_attention_bias=None, qkv_format=None, cu_seqlens_q=None, cu_seqlens_kv=None,
                    cu_seqlens_q_padded=None, **kwargs):
            return flash.flash_attn_func(query_layer, key_layer, value_layer)

    class FlexInnerAttention(nn.Module):
        _compiled_flex_attn = staticmethod(F.scaled_dot_product_attention)

        def forward(self, q, k, v):
            return FlexInnerAttention.compiled_flex_attn(q, k, v)

        @staticmethod
        def compiled_flex_attn(q, k, v):
            return FlexInnerAttention._compiled_flex_attn(q, k, v)

    te.DotProductAttention = DotProductAttention
    titan.FlexInnerAttention = FlexInnerAttention
    descriptor = vars(FlexInnerAttention)["compiled_flex_attn"]
    model = Toy()
    model.te, model.other, model.titan = DotProductAttention(), DotProductAttention(), FlexInnerAttention()
    q = torch.ones(2, 1, 1, 1)
    k = torch.arange(5.).reshape(5, 1, 1, 1)
    qmask = torch.tensor([[[[False, True]]]])
    kmask = torch.tensor([[[[False, False, False, False, True]]]])

    def forward(session, m):
        m.te(q, k, k)
        m.te(q, k, k, attn_mask_type="causal_bottom_right")
        m.te(q, k, k, attention_mask=(qmask, kmask), attn_mask_type="padding")
        m.te(q, k, k, core_attention_bias=k)
        flash.flash_attn_func(q, q, q)
        m.titan(q, q, q)
        m.te(q.transpose(0, 1), k.transpose(0, 1), k.transpose(0, 1), qkv_format="bshd", attn_mask_type="no_mask")
        offsets = torch.tensor([0, 1, 2], dtype=torch.int32)
        packed = dict(qkv_format="thd", attn_mask_type="padding", cu_seqlens_q=offsets, cu_seqlens_kv=offsets)
        m.te(*([q[:, 0]] * 3), **packed)
        m.te(*([q[:, 0]] * 3), **packed, cu_seqlens_q_padded=offsets.clone())
        m.te(q, k, k, score_mod=lambda s: s)
        m.te.softmax_type = "learnable"
        m.te(q, k, k)
        m.te.softmax_type = "vanilla"
        m.te.cp_group = object()
        m.te(q, k, k)
        m.te.cp_group = None

    readers = [FlashAttentionReader(), TransformerEngineAttentionReader(), FlexAttentionReader()]
    for order in (readers, readers[::-1]):
        def other(s, m):
            m.other(q, k, k)
            m.titan.compiled_flex_attn(q, q, q)

        calls = iter((lambda s, m: (m.te(q, k, k), other(s, m)), other, forward))
        sink = tq.MemorySink()
        with tq.init(model, probe=lambda m: next(calls)(session, m), probe_every=1, auto_step=False,
                     attention_readers=order, sink=sink, heartbeat_seconds=None) as session:
            for _ in range(3):
                session.step()
        both, second, result = [row["probe"] for row in sink.records]
        peer = "other.transformer_engine_attention"
        assert peer in both["attention"] and second["attention"][peer] == both["attention"][peer]
        assert set(second["attention"]) == {peer, "attention.flex_attention"}
        assert set(second["attention_not_read"]) == {"te.transformer_engine_attention", "titan.flex_attention", "flash_attn"}
        assert vars(FlexInnerAttention)["compiled_flex_attn"] is descriptor and flash.flash_attn_func is _dense
        target = "te.transformer_engine_attention"
        assert set(result["attention_not_read"]) == {
            target + ".3", "other.transformer_engine_attention", target + ".packed.1",
            target + ".5", target + ".6", target + ".7",
        }
        got = result["attention"]
        assert list(got) == [target, target + ".1", target + ".2", "attention.flash_attn",
                             "titan.flex_attention", target + ".4", target + ".packed"]
        scores = k.flatten().expand(1, 2, 5)
        _check(got[target + ".4"], scores)
        torch.testing.assert_close(torch.tensor(got[target + ".packed"]["map"]), torch.eye(2))
        _check(got[target], scores.masked_fill(torch.ones(2, 5).triu(1).bool(), -torch.inf))
        _check(got[target + ".1"], scores.masked_fill(torch.ones(2, 5).triu(4).bool(), -torch.inf))
        _check(got[target + ".2"], scores.masked_fill(kmask[0] | qmask[0].transpose(1, 2), -torch.inf))


def test_flash_packed_shared_and_separate_offsets(monkeypatch):
    from tensorquill.readers.flash_attn import FlashAttentionReader

    flash = _package(monkeypatch)

    def qkvpacked(qkv, cu_seqlens, max_seqlen, dropout_p=0., softmax_scale=None, causal=False, window_size=(-1, -1),
                  softcap=0., alibi_slopes=None, deterministic=False, return_attn_probs=False):
        return qkv

    def varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, seqused_q=None, seqused_k=None,
               softmax_scale=None, causal=False, qv=None, q_descale=None, k_descale=None, v_descale=None,
               window_size=(-1, -1), attention_chunk=0, softcap=0., num_splits=1, pack_gqa=None, deterministic=False,
               sm_margin=0, return_attn_probs=False):
        return q

    def kvpacked(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0., softmax_scale=None,
                 causal=False, window_size=(-1, -1), softcap=0., alibi_slopes=None, deterministic=False,
                 return_attn_probs=False):
        return q

    flash.flash_attn_varlen_qkvpacked_func, flash.flash_attn_varlen_func = qkvpacked, varlen
    flash.flash_attn_varlen_kvpacked_func = kvpacked
    q = torch.tensor([1., 2., 4.]).reshape(3, 1, 1)
    lengths = torch.tensor([0, 2, 3], dtype=torch.int32)

    def forward():
        flash.flash_attn_varlen_qkvpacked_func(torch.stack((q, q, q), 1), lengths, 2)
        flash.flash_attn_varlen_func(q, q, q, lengths, torch.tensor([0, 1, 3], dtype=torch.int32), 2, 2, causal=True)
        flash.flash_attn_varlen_func(q, q, q, lengths, lengths, 2, 2, seqused_k=lengths)
        flash.flash_attn_varlen_kvpacked_func(q, torch.stack((q, q), 1), lengths, lengths, 2, 2)

    result = _probe(forward, [FlashAttentionReader()])
    assert list(result["attention_not_read"]) == ["attention.packed.2"]
    assert result["attention"]["attention.packed.3"] == result["attention"]["attention.packed"]
    scores = q.flatten().outer(q.flatten())
    for label, visible in (("attention.packed", [[1, 1, 0], [1, 1, 0], [0, 0, 1]]),
                           ("attention.packed.1", [[0, 0, 0], [1, 0, 0], [0, 1, 1]])):
        _check(result["attention"][label], scores.masked_fill(~torch.tensor(visible).bool(), -torch.inf)[None])


def test_probe_releases_snapshots_on_failure_overflow_and_close(monkeypatch):
    from tensorquill import probe

    q = torch.ones(1, 1, 3, 1)
    accepted = []

    def submit(session, _):
        accepted.append(session.record_probe_attention("first", q, q))
        accepted.append(session.record_probe_attention("full", q, q))

    def fail(session, m):
        submit(session, m)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(probe, "_MAX_PENDING_CALLS", 1)
    sink = tq.MemorySink()
    with tq.init(Toy(), probe=lambda m: fail(session, m), probe_every=1, auto_step=False,
                 sink=sink, heartbeat_seconds=None) as session:
        with pytest.warns(RuntimeWarning, match="probe failed"):
            session.step()
    assert sink.records[0]["probe"]["error"] == "RuntimeError"
    for _ in range(2):
        result = _record(submit)
        assert list(result["attention"]) == ["first"] and list(result["attention_not_read"]) == ["full"]
    assert accepted == [True, False] * 3
    monkeypatch.setattr(probe, "_MAX_PENDING_BYTES", 23)
    result = _record(submit)
    assert not result["attention"] and accepted[-2:] == [False, False]


def test_conflicting_reader_claims_are_refused_in_either_order(monkeypatch):
    from tensorquill.readers.flash_attn import FlashAttentionReader

    class Other(FlashAttentionReader):
        name = "other"

    mod = _package(monkeypatch)
    mod.flash_attn_func = _dense
    q = torch.ones(1, 3, 1, 1)
    choices = [Other(), FlashAttentionReader()]
    for readers in (choices, choices[::-1]):
        result = _probe(lambda: mod.flash_attn_func(q, q, q), readers)
        assert not result["attention"] and set(result["attention_not_read"]) == {"other", "flash_attn"}
        assert mod.flash_attn_func is _dense


_flex_alias = None


def test_implicit_flex_reads_a_direct_import_and_preserves_the_alias(monkeypatch):
    import torch.nn.attention.flex_attention as flex

    q = torch.ones(1, 1, 2, 1)
    marker = object()

    def kernel(query, key, value):
        return marker

    monkeypatch.setattr(flex, "flex_attention", kernel)
    monkeypatch.setitem(globals(), "_flex_alias", kernel)

    class Model(Toy):
        def forward(self, x):
            return _flex_alias(x, x, x)

    out = []
    result = _record(lambda s, m: out.append(m(q)), Model(), None)
    assert out == [marker] and _flex_alias is kernel
    assert list(result["attention"]) == ["model.flex_attention"]
    assert "attention_not_read" not in result


def test_native_refusal_and_recovery_are_local_to_the_attention_call():
    from test_tensor_readers import Codes, Reader

    class Unknown(torch.Tensor):
        pass

    sink = tq.MemorySink()
    q = torch.tensor([[[[6.], [8.]]]])
    inputs = iter([Codes, Unknown, Codes])

    def forward(m):
        x = q.as_subclass(next(inputs))
        F.scaled_dot_product_attention(x, x, x)
        F.scaled_dot_product_attention(q, q, q)

    with tq.init(Toy(), sink=sink, probe=forward, probe_every=1, auto_step=False,
                 tensor_readers=[Reader()], heartbeat_seconds=None) as session:
        for _ in range(3):
            session.step()
    first, gap, last = [item["probe"] for item in sink.records]
    assert first["attention"]["attention"]["max_logit"] == [16.]
    assert list(gap.get("attention_not_read", {})) == ["attention"]
    assert list(gap["attention"]) == ["attention#1"]
    assert gap["attention"]["attention#1"]["max_logit"] == [64.]
    assert last["attention"] == first["attention"] and "attention_not_read" not in last


def test_probe_histogram_replica_and_head_read_the_represented_tensor():
    from tensorquill import probe
    from test_tensor_readers import Codes, Reader

    model = nn.Sequential(nn.Identity(), nn.Linear(2, 3, bias=False))
    with torch.no_grad():
        model[1].weight.copy_(torch.tensor([[1., 0.], [0., 1.], [1., -1.]]))
    state = probe.ProbeState()
    state.compare = True
    state.head_name = "1"
    state.tensor_readers = (Reader(),)
    handles = probe.install_probe_hooks([("hidden", model[0])], state)
    handles.extend(probe.install_head_hook(model[1], state))

    def read(x):
        return probe.run_probe(model, lambda m: m(x), state, [torch.device("cpu")])

    try:
        raw = torch.tensor([[6., 8.]])
        expected = read(raw / 2)
        assert expected["histograms"]["hidden"]["hi"] == 4.
        assert expected["head"]["mean"] == 2.
        observed = read(raw.as_subclass(Codes))
        for key in ("histograms", "replica_probe", "head"):
            assert observed[key] == expected[key]
        integer = probe.run_probe(model, lambda m: m[0]((raw.int().as_subclass(Codes), raw)),
                                  state, [torch.device("cpu")])
        assert integer["histograms"] == expected["histograms"]
        assert integer["replica_probe"]["blocks"] == expected["replica_probe"]["blocks"]
        state.tensor_readers = ()
        unread = read(raw.as_subclass(Codes))
        assert not unread["histograms"] and "hidden" in unread["replica_probe"]["unread"]
        assert not unread["replica_probe"]["blocks"] and "not_read" in unread["head"]
    finally:
        for handle in handles:
            handle.remove()


def test_shared_flex_entry_keeps_each_modules_identity_when_order_changes(monkeypatch):
    import torch.nn.attention.flex_attention as flex

    def kernel(query, key, value):
        return query

    monkeypatch.setattr(flex, "flex_attention", kernel)
    monkeypatch.setitem(globals(), "_flex_alias", kernel)

    class Site(nn.Module):
        def forward(self, x):
            return _flex_alias(x, x, x)

    model = Toy()
    class Nested(nn.Module):
        def forward(self, x):
            return flex.flex_attention(x, x, x)

    model.first, model.second, model.third = Site(), Site(), Nested()
    sink = tq.MemorySink()
    q = torch.ones(1, 1, 2, 1)
    calls = iter([("first", "second", "third"), ("second",), ("third", "second", "first")])

    def forward(m):
        for name in next(calls):
            getattr(m, name)(q * (2. if name == "first" else 3.))

    with tq.init(model, sink=sink, auto_step=False, probe=forward, probe_every=1, heartbeat_seconds=None) as s:
        for _ in range(3):
            s.step()
    assert len(sink.records) == 3
    for index, row in enumerate(sink.records):
        result = row["probe"]
        assert "second.flex_attention" in result["attention"]
        assert result["attention"]["second.flex_attention"]["max_logit"] == [9.]
        if index == 1:
            assert set(result["attention_not_read"]) == {"first.flex_attention", "third.flex_attention"}
        else:
            assert result["attention"]["first.flex_attention"]["max_logit"] == [4.]
            assert result["attention"]["third.flex_attention"]["max_logit"] == [9.]
            assert "attention_not_read" not in result


def test_standalone_flex_calls_never_fill_a_modules_missing_target(monkeypatch):
    import torch.nn.attention.flex_attention as flex
    from tensorquill.readers.flex_attention import FlexAttentionReader

    def kernel(query, key, value):
        return query

    monkeypatch.setattr(flex, "flex_attention", kernel)
    monkeypatch.setitem(globals(), "_flex_alias", kernel)

    class Site(nn.Module):
        def forward(self, x):
            return flex.flex_attention(x, x, x)

    class Alias(nn.Module):
        def forward(self, x):
            return _flex_alias(x, x, x)

    model = Toy()
    model.first = Site()
    q = torch.ones(1, 1, 2, 1)
    readers = [FlexAttentionReader()]
    def direct(s, m):
        return flex.flex_attention(q, q, q)

    first = _record(direct, model, readers)
    assert list(first["attention"]) == ["attention.flex_attention"]
    assert list(first["attention_not_read"]) == ["first.flex_attention"]

    model.second = Site()

    def interleaved(s, m):
        direct(s, m)
        m.second(q * 2)
        flex.flex_attention(q * 3, q, q)

    both = _record(interleaved, model, readers)
    assert {key: value["max_logit"] for key, value in both["attention"].items()} == {
        "attention.flex_attention": [1.], "second.flex_attention": [4.], "attention.flex_attention.1": [3.]}
    assert list(both["attention_not_read"]) == ["first.flex_attention"]

    aliases = Toy()
    aliases.first, aliases.second = Alias(), Alias()
    mixed = _record(interleaved, aliases, readers)
    assert mixed["attention"] == both["attention"] and mixed["attention_not_read"] == both["attention_not_read"]
    collision = Toy()
    collision.attention = Site()
    missed = _record(direct, collision, readers)
    assert list(missed["attention"]) == ["attention.flex_attention.standalone"]
    assert list(missed["attention_not_read"]) == ["attention.flex_attention"]
    assert flex.flex_attention is kernel and _flex_alias is kernel


def test_probe_root_and_literal_model_child_have_independent_flex_targets(monkeypatch):
    import torch.nn.attention.flex_attention as flex

    def kernel(query, key, value):
        return query

    monkeypatch.setattr(flex, "flex_attention", kernel)

    class Site(Toy):
        def forward(self, x):
            return flex.flex_attention(x, x, x)

    model = Site()
    model.model = Site()
    q = torch.ones(1, 1, 2, 1)
    root = "model.flex_attention"
    child = root + ".module"
    calls = iter(((model,), (model.model,), (model.model, model), ()))

    def forward(m):
        targets = next(calls)
        for target in targets:
            target(q if target is m else q * 2)
        if not targets:
            assert session.record_probe_attention(root, q * 3, q)
            assert session.record_probe_attention(child, q * 4, q)

    sink = tq.MemorySink()
    with tq.init(model, probe=forward, probe_every=1, auto_step=False, sink=sink, heartbeat_seconds=None) as session:
        for _ in range(4):
            session.step()
    probes = [row["probe"] for row in sink.records]
    assert [set(p.get("attention_not_read", {})) for p in probes] == [{child}, {root}, set(), {root, child}]
    assert [{k: v["max_logit"] for k, v in p["attention"].items()} for p in probes] == [
        {root: [1.]}, {child: [4.]}, {child: [4.], root: [1.]},
        {root + ".standalone": [3.], child + ".standalone": [4.]},
    ]
