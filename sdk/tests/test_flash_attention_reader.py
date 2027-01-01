"""Attention through public probes. All FlashAttention calls here are CPU stand-ins."""

import copy
import pickle
import sys
import threading
import warnings
from types import ModuleType, SimpleNamespace

import pytest
import torch

import tensorquill as tq
from test_attention_reader import PROBE, Toy, _probes, _train


def test_attention_selection_and_manifest(tmp_path, monkeypatch):
    import json
    from tensorquill.readers.huggingface import HuggingFaceAttentionReader
    from tensorquill.readers.olmo_core import OlmoCoreAttentionReader

    hf, olmo = HuggingFaceAttentionReader(), OlmoCoreAttentionReader()
    for readers, names, switch in [(None, ["huggingface", "flex_attention", "transformer_engine_attention"], True), ([], [], False),
                                    ((olmo,), ["olmo_core"], False), ([hf, olmo], ["huggingface", "olmo_core"], True)]:
        m = Toy()
        m.config = SimpleNamespace(_attn_implementation="flash_attention_2")
        seen = []
        sink = tq.MemorySink()
        with tq.init(m, sink=sink, auto_step=False, probe=lambda m: seen.append(m.config._attn_implementation),
                     probe_every=1, attention_readers=readers) as session:
            assert session.manifest["readers"]["attention"] == names
            if readers is None:
                assert session.manifest["capture"]["reader_matches"]["attention"] == ["huggingface"]
            session.step()
        assert seen == ["sdpa" if switch else "flash_attention_2"]
        assert m.config._attn_implementation == "flash_attention_2"
        assert sink.records[0]["probe"]["attention_note"] == (
            "FlashAttention switched to SDPA for the probe" if switch else "no scaled_dot_product_attention call seen")
    monkeypatch.chdir(tmp_path)
    for reader in (hf, olmo):
        with tq.init(Toy(), run_id="probes", probe=PROBE, attention_readers=[reader], quiet=True) as session:
            document = json.loads((tmp_path / "tensorquill-out" / "probes.run.json").read_text())
            assert session.manifest["readers"] == document["readers"]
            assert document["readers"]["attention"] == [reader.name]
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with tq.init(Toy(), run_id="probes", probe=PROBE, attention_readers=[hf], sink=tq.MemorySink()) as secondary:
        assert secondary.manifest is None
    for bad in ([HuggingFaceAttentionReader], [hf, hf], [type("Bad", (HuggingFaceAttentionReader,), {"name": " "})()]):
        with pytest.raises(ValueError, match="attention_readers"):
            tq.init(Toy(), probe=PROBE, attention_readers=bad, sink=tq.MemorySink())


def _package(monkeypatch, name="flash_attn"):
    mod = ModuleType(name)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _probe(fn, readers):
    sink = tq.MemorySink()
    with tq.init(Toy(), sink=sink, auto_step=False, probe=lambda model: fn(), probe_every=1,
                 attention_readers=readers, heartbeat_seconds=None) as session:
        session.step()
    result = sink.records[0]["probe"]
    assert "error" not in result, result
    return result


def _dense(q, k, v, dropout_p=0., softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.,
           alibi_slopes=None, deterministic=False, return_attn_probs=False):
    return q


def test_flash_call_matches_sdpa(monkeypatch):
    from tensorquill.readers.flash_attn import FlashAttentionReader

    mod = _package(monkeypatch)
    hopper = _package(monkeypatch, "flash_attn_interface")
    calls, outputs = [], []

    def dense(q, k, v, dropout_p=0., softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.,
              alibi_slopes=None, deterministic=False, return_attn_probs=False):
        calls.append((q, softmax_scale, causal, return_attn_probs))
        return diagnostic

    def kv(q, kv, dropout_p=0., softmax_scale=None, causal=False, window_size=(-1, -1),
           alibi_slopes=None, deterministic=False, return_attn_probs=False):
        return q

    def packed(qkv, dropout_p=0., softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.,
               alibi_slopes=None, deterministic=False, return_attn_probs=False):
        return mod.flash_attn_func(*qkv.unbind(2))

    def fa3(q, k, v, softmax_scale=None, causal=False, qv=None, q_descale=None, k_descale=None, v_descale=None,
            window_size=(-1, -1), attention_chunk=0, softcap=0., num_splits=1, pack_gqa=None, deterministic=False,
            sm_margin=0):
        return torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))

    mod.flash_attn_func, mod.flash_attn_kvpacked_func, mod.flash_attn_qkvpacked_func = dense, kv, packed
    hopper.flash_attn_func = fa3
    q, k, v = torch.randn(3, 2, 7, 4, 8, dtype=torch.bfloat16).unbind()
    diagnostic = (q, k, v)

    def flash():
        outputs.append(mod.flash_attn_func(q, k, v, 0., .17, True, return_attn_probs=True))
        mod.flash_attn_kvpacked_func(q=q[:, :5], kv=torch.stack([k, v], 2)[:, :, :, :2], softmax_scale=0.)
        mod.flash_attn_qkvpacked_func(torch.stack([q, k, v], 2))
        hopper.flash_attn_func(q, k, v, .23, True)

    def reference():
        a, b, c = [x.transpose(1, 2) for x in (q, k, v)]
        sdpa = torch.nn.functional.scaled_dot_product_attention
        sdpa(a, b, c, is_causal=True, scale=.17)
        sdpa(a[:, :, :5], b[:, :2].repeat_interleave(2, 1), c[:, :2].repeat_interleave(2, 1), scale=0.)
        sdpa(a, b, c)
        sdpa(a, b, c, is_causal=True, scale=.23)

    repeats = iter((flash, lambda: hopper.flash_attn_func(q, k, v, .23, True)))
    sink = tq.MemorySink()
    with tq.init(Toy(), sink=sink, auto_step=False, probe=lambda m: next(repeats)(), probe_every=1,
                 attention_readers=[FlashAttentionReader()], heartbeat_seconds=None) as session:
        session.step()
        session.step()
    got, later = [row["probe"]["attention"] for row in sink.records]
    assert later == {"attention#3": got["attention#3"]}
    assert mod.flash_attn_func is dense and len(calls) == 2 and calls[0] == (q, .17, True, True)
    assert len(outputs) == 1 and outputs[0] is diagnostic
    want = _probe(reference, [])["attention"]
    assert got.keys() == want.keys() and len(got) == 4
    for name, stats in want.items():
        for key, value in stats.items():
            if isinstance(value, int):
                assert got[name][key] == value
            else:
                torch.testing.assert_close(torch.tensor(got[name][key]), torch.tensor(value),
                                           rtol=1e-5, atol=1e-6, equal_nan=True)


def test_flash_refusals_and_early_binding(monkeypatch, tmp_path):
    from tensorquill.readers.flash_attn import FlashAttentionReader

    mod = _package(monkeypatch)
    mod.flash_attn_func = _dense
    mod.flash_attn_varlen_func = mod.flash_attn_with_kvcache = lambda *a: a[0]
    q = torch.randn(2, 4, 3, 8)
    readers = [FlashAttentionReader()]
    early = mod.flash_attn_func
    missed = _probe(lambda: early(q, q, q), readers)
    assert not missed["attention"] and "no call" in missed["attention_note"]
    assert "flash_attn" in missed["attention_not_read"]

    from tensorquill.evidence import RankJudge

    def mixed(model):
        early(q, q, q)
        torch.nn.functional.scaled_dot_product_attention(q, q, q)

    path = tmp_path / "mixed.rank0.jsonl"
    with tq.init(Toy(), sink=tq.JsonlSink(path), run_id="mixed", quiet=True, auto_step=False,
                 probe=mixed, probe_every=1, attention_readers=[_Local(), *readers]) as session:
        session.step()
    rows = tq.load_records(path)
    judge = RankJudge()
    judge.feed(rows)
    for evidence in (judge.evidence(), tq.build_evidence(path)):
        check = evidence["kind_checks"]["attention_uniform"]
        assert check["modules_not_judged"] == ["flash_attn"]
        assert any(e["check"] == "attention_not_read" and e["coverage"] == "partial"
                   for e in evidence["not_checked"])

    def unsupported():
        mod.flash_attn_func(q, q, q)
        mod.flash_attn_varlen_func(q.flatten(0, 1))
        mod.flash_attn_with_kvcache(q)
        mod.flash_attn_func(q, q, q, dropout_p=.2)
        mod.flash_attn_func(q, q, q, window_size=(-2, 0))
        mod.flash_attn_func(q, q, q, alibi_slopes=q)
        mod.flash_attn_func(q, q, q, softcap=-4)
        mod.flash_attn_func(q[:, :2], q, q, causal=1)
        mod.flash_attn_func(q[:, :, :2], q, q)
        mod.flash_attn_func(q, q, q, softmax_scale=torch.tensor(3.))

    result = _probe(unsupported, readers)
    assert list(result["attention"]) == ["attention"]
    reasons = result["attention_not_read"]
    assert len(reasons) == 9 and all("flash_attn" in reason for reason in reasons.values())
    assert "varlen" in reasons["attention.packed"]
    for i, word in enumerate(("kvcache", "dropout", "window", "alibi", "softcap", "causal", "heads", "scale"), 1):
        assert word in reasons[f"attention#{i}"]
    mod.flash_attn_func = lambda *args: q
    refused = _probe(lambda: mod.flash_attn_func(q, q, q), readers)
    assert "signature" in refused["attention_not_read"]["attention"]
    error = RuntimeError("private payload")

    def broken(*args):
        raise error

    def recovered():
        with pytest.raises(RuntimeError) as caught:
            mod.flash_attn_func(q, q, q)
        assert caught.value is error
        torch.nn.functional.scaled_dot_product_attention(q, q, q)

    mod.flash_attn_func = broken
    result = _probe(recovered, readers)
    assert list(result["attention"]) == ["attention#1"]
    assert result["attention_not_read"] == {"attention": "flash_attn flash_attn_func: RuntimeError"}
    monkeypatch.delitem(sys.modules, "flash_attn")
    assert "flash_attn" in _probe(lambda: None, readers)["attention_not_read"]


def test_attention_reader_failures_are_local():
    class Broken:
        name = "fault"

        @property
        def modules(self):
            raise RuntimeError(torch.tensor(1))

        def switch(self, module, unread):
            raise AssertionError

    class BadSwitch:
        name = "swap"

        def modules(self, model):
            return [("root", model)]

        def switch(self, module, unread):
            raise RuntimeError("busy")

    for mode in ("always", "error"):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter(mode)
            probes = _probes(_train(Toy(), attention_readers=[Broken(), BadSwitch()]))
        if mode == "always":
            assert sum("attention reader fault" in str(w.message) for w in seen) == 1
            assert sum("attention reader swap" in str(w.message) for w in seen) == 1
        assert len(probes) == 2
        for probe in probes:
            assert probe["attention_reader_failed"]["fault"] == "its modules() raised RuntimeError"
            assert probe["attention_not_read"]["root"] == "attention reader swap: switching it raised RuntimeError"


    class BadReason:
        def __str__(self):
            raise RuntimeError(torch.tensor(123.))

    class Unsafe(BadSwitch):
        name = "unsafe"
        note = torch.tensor(456.)

        def switch(self, module, unread):
            unread(BadReason())
            return lambda: None

    class Legacy:
        def modules(self, model):
            return [("root", model)]

        def switch(self, module, unread):
            raise KeyError("missing")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        unsafe = _probe(lambda: None, [Unsafe()])
        legacy = _probe(lambda: None, [Legacy()])
    assert "tensor(" not in str(unsafe)
    assert "unsafe" in unsafe["attention_note_failed"]
    assert legacy["attention_not_read"]["root"] == "switching it raised KeyError"

    class BadRestore(BadSwitch):
        name = "restore"

        def switch(self, module, unread):
            def undo():
                raise RuntimeError("lost owner")

            return undo

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        probe = _probe(lambda: None, [BadRestore()])
    assert probe["attention_restore_failed"]["root"] == "attention reader restore: RuntimeError"

    class Interrupted(BadSwitch):
        name = "interrupt"

        def modules(self, model):
            return [("first", model), ("second", model.blocks[0])]

        def switch(self, module, unread):
            def restore():
                restored.append(module)
                if len(restored) == 1:
                    raise KeyboardInterrupt

            return restore

    restored = []
    model = Toy()
    with tq.init(model, sink=tq.MemorySink(), auto_step=False, probe=PROBE, probe_every=1,
                 attention_readers=[Interrupted()]) as session:
        with pytest.raises(KeyboardInterrupt):
            session.step()
        assert restored == [model.blocks[0], model]
        session.step()
        assert restored == [model.blocks[0], model] * 2


class _Local:
    name = "local"

    def __init__(self):
        self.used = False

    def modules(self, model):
        if self.used:
            raise RuntimeError("shared")
        self.used = True
        return [("model", model)]

    def switch(self, module, unread):
        return lambda: None


def _spawn(selection, output):
    result = _probe(lambda: None, selection)
    output.put((tq.__file__, result["attention_note"]))


def test_attention_selection_survives_spawn():
    import multiprocessing as mp
    from tensorquill.readers.flash_attn import FlashAttentionReader
    from tensorquill.readers.huggingface import HuggingFaceAttentionReader

    model = Toy()
    model.lookup = torch.arange(3)

    class WithLookup(_Local):
        def __init__(self):
            super().__init__()
            self.targets = [model, {"lookup": model.lookup}]

        def modules(self, target):
            assert self.targets[0] is target and self.targets[1]["lookup"] is target.lookup
            return super().modules(target)

    chosen = WithLookup()
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, auto_step=False, probe=PROBE, probe_every=1,
                 attention_readers=[chosen]) as session:
        session.step()
    assert not chosen.used
    assert "attention_reader_failed" not in sink.records[0]["probe"]

    local = _Local()
    readers = [local, HuggingFaceAttentionReader(), FlashAttentionReader()]
    for _ in range(2):
        assert "attention_reader_failed" not in _probe(lambda: None, readers)
        assert not local.used
    selection = pickle.loads(pickle.dumps(copy.deepcopy(readers)))
    ctx = mp.get_context("spawn")
    output = ctx.Queue()
    child = ctx.Process(target=_spawn, args=(selection, output))
    child.start()
    child.join(60)
    assert child.exitcode == 0
    path, note = output.get(timeout=5)
    assert path == tq.__file__ and note.startswith("attention switched")


def test_shipped_attention_switch_compatibility():
    from tensorquill.readers.huggingface import HuggingFaceAttentionReader

    class Reject:
        @property
        def _attn_implementation(self):
            return "flash_attention_3"

        @_attn_implementation.setter
        def _attn_implementation(self, value):
            raise ValueError("read only")

    reader = HuggingFaceAttentionReader()
    model = Toy()
    model.config = SimpleNamespace(_attn_implementation="flash_attention_2", sub_configs={"child": None},
                                   child=Reject())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _probes(_train(model, steps=2, attention_readers=[reader]))[0]
    assert "huggingface" in result["attention_not_read"]["model"]
    assert model.config._attn_implementation == "flash_attention_2"
    assert "switched" not in result["attention_note"]

    class Stuck:
        sub_configs = {"child": None}
        child = Reject()
        value = "flash_attention_2"

        @property
        def _attn_implementation(self):
            return self.value

        @_attn_implementation.setter
        def _attn_implementation(self, value):
            if value != "sdpa":
                raise ValueError("rollback failed")
            self.value = value

    model = Toy()
    model.config = Stuck()
    with pytest.warns(RuntimeWarning) as seen:
        rows = _train(model, attention_readers=[reader])
    assert any("could not put back" in str(w.message) for w in seen)
    assert "huggingface" in _probes(rows)[0]["attention_restore_failed"]["model"]
    assert any(item["check"] == "attention_not_read" and "model" in item["modules"]
               for item in tq.build_evidence(rows)["not_checked"])

    model = Toy()
    sink = tq.MemorySink()
    with tq.init(model, probe=PROBE, probe_every=1, auto_step=False, sink=sink) as session:
        assert session.manifest["capture"]["reader_matches"] == {}
        model.config = SimpleNamespace(_attn_implementation="flash_attention_3")
        session.step()
        assert session.manifest["capture"]["reader_matches"] == {}
    assert sink.records[0]["probe"]["attention_note"] == "FlashAttention switched to SDPA for the probe"


def test_concurrent_flash_probes_restore_bindings(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from tensorquill.readers.flash_attn import FlashAttentionReader

    mod = _package(monkeypatch)
    mod.flash_attn_func = _dense
    barrier = threading.Barrier(2, timeout=15)
    kept = []
    plan = [FlashAttentionReader()]

    def run(length):
        q = torch.randn(1, length, 2, 8)

        def forward():
            barrier.wait()
            kept.append(mod.flash_attn_func)
            mod.flash_attn_func(q, q, q)
            if length == 3:
                assert not _probe(lambda: mod.flash_attn_func(q, q, q), [])["attention"]
            barrier.wait()

        return _probe(forward, plan)

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(run, (3, 7))
    for result, length in zip((a, b), (3, 7)):
        assert list(result["attention"]) == ["attention"]
        assert result["attention"]["attention"]["query_len"] == length
    assert mod.flash_attn_func is _dense
    q = torch.randn(1, 4, 2, 8)
    assert not _probe(lambda: kept[0](q, q, q), plan)["attention"]
    foreign = lambda *args: q
    with pytest.warns(RuntimeWarning, match="could not put back"):
        replaced = _probe(lambda: setattr(mod, "flash_attn_func", foreign), plan)
    assert mod.flash_attn_func is foreign
    assert list(replaced["attention_restore_failed"]) == ["flash_attn"]

    shared = SimpleNamespace(_attn_implementation="flash_attention_2")
    first, second = Toy(), Toy()
    first.config = second.config = shared
    sink = tq.MemorySink()
    with tq.init(second, sink=sink, auto_step=False, probe=PROBE, probe_every=1) as nested:
        with tq.init(first, sink=tq.MemorySink(), auto_step=False, probe=lambda _: nested.step(),
                     probe_every=1) as outer:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                outer.step()
        nested.step()
    conflict, normal = [row["probe"] for row in sink.records]
    assert "another probe" in conflict["attention_not_read"]["model"]
    assert "attention_not_read" not in normal and "switched" in normal["attention_note"]
    assert shared._attn_implementation == "flash_attention_2"

    class Second(_Local):
        name = "second"
        note = "double switch"

    result = _probe(lambda: None, [_Local(), Second()])
    assert "double switch" not in result["attention_note"] and "attention_not_read" not in result


def test_flash_observation_does_not_read_device_values(monkeypatch):
    from tensorquill.readers.flash_attn import FlashAttentionReader

    mod = _package(monkeypatch)
    mod.flash_attn_func = _dense
    q = torch.randn(1, 4, 2, 8)
    here = threading.get_ident()
    reads = []
    original = torch.Tensor.tolist

    def listing(tensor):
        if tensor.shape != (4, 4):
            return original(tensor)
        reads.append(threading.get_ident())
        if len(reads) == 1:
            raise RuntimeError("transfer failed")
        return original(tensor)

    observing = False

    def calls():
        nonlocal observing
        observing = True
        mod.flash_attn_func(q, q, q)
        mod.flash_attn_func(q, q, q)
        observing = False

    def guard(method):
        def checked(tensor, *args, **kwargs):
            if observing and threading.get_ident() == here:
                reads.append(here)
            return method(tensor, *args, **kwargs)
        return checked

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "tolist", listing)
        for key in ("item", "__int__", "__bool__", "cpu"):
            patch.setattr(torch.Tensor, key, guard(getattr(torch.Tensor, key)))
        got = _probe(calls, [FlashAttentionReader()])
    assert reads and here not in reads
    assert got["attention_not_read"]["attention"] == "flash_attn flash_attn_func: RuntimeError"
    assert list(got["attention"]) == ["attention#1"]
    assert isinstance(got["attention"]["attention#1"]["map"], list)


def test_loaded_flash_calls_need_an_explicit_observer(monkeypatch):
    mod = _package(monkeypatch)
    mod.flash_attn_func = _dense
    q = torch.ones(1, 5, 2, 8)
    native = torch.ones(1, 2, 3, 8)

    def mixed():
        mod.flash_attn_func(q, q, q)
        torch.nn.functional.scaled_dot_product_attention(native, native, native)

    for selection in (None, [_Local()]):
        result = _probe(mixed, selection)
        assert [a["query_len"] for a in result["attention"].values()] == [3]
        assert "attention_not_read" not in result
        assert ("attention switched" in result.get("attention_note", "")) == bool(selection)
