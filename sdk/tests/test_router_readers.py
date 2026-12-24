"""Custom automatic routers through the public registry and capture APIs."""

import copy
import pickle
import warnings
from dataclasses import replace

import pytest
import torch
from torch import nn

import tensorquill as tq
from tensorquill import router_registry as registry


class Gate(nn.Linear):
    def __init__(self):
        super().__init__(3, 3, bias=False)
        self.top_k = 2

    def forward(self, x):
        ids = x.topk(2, dim=-1).indices
        return torch.zeros_like(ids), x + 10, ids, x


class Sparse(nn.Module):
    experts = 3
    k = 2

    def __init__(self):
        super().__init__()
        self.gate = Gate()

    def forward(self, x):
        return self.gate(x)


def _entry(**changes):
    layout = registry.Layout("gate", registry.qualified(Gate), registry.INDICES, "test", indices=2, logits=3)
    entry = registry.Entry("local", {registry.qualified(Sparse): ""}, "experts", "k", lambda source: [0],
                           "one gate", [layout], source=None)
    return replace(entry, **changes)


def _one_layer(source):
    return [0]


def test_router_selections_survive_serialization():
    entry = _entry(layers=_one_layer)
    for readers in (registry.ENTRIES, registry.register(entry), registry.register(entry, entries=())):
        for restored in (pickle.loads(pickle.dumps(readers)), copy.deepcopy(readers)):
            assert restored == readers
            for reader in restored:
                with pytest.raises(TypeError):
                    reader.heads["other.Model"] = ""
            assert registry.is_registered(Sparse(), router_readers=restored) == (readers is not registry.ENTRIES)


def test_lightning_can_spawn_with_registered_routers():
    pytest.importorskip("lightning.pytorch")
    from tensorquill.integrations.lightning import TensorQuillCallback

    readers = registry.register(_entry(layers=_one_layer))
    callback = TensorQuillCallback(routers="auto", router_readers=readers)
    for restored in (pickle.loads(pickle.dumps(callback)), copy.deepcopy(callback)):
        assert restored.init_kwargs == {"routers": "auto", "router_readers": readers}


def test_router_choices_are_exact_and_duplicates_are_atomic():
    class Other(Sparse):
        pass

    same = type("Sparse", (nn.Module,), {"__module__": "elsewhere"})
    key = registry.qualified(Sparse)
    entry = _entry()
    readers = registry.register(entry)
    assert registry.lookup(Sparse) is None
    assert registry.lookup(Sparse, router_readers=readers).family == "local"
    assert registry.is_registered(Sparse(), router_readers=readers)
    assert registry.lookup(Other, router_readers=readers) is None
    assert registry.lookup(same, router_readers=readers) is None
    assert readers[:-1] == registry.ENTRIES
    overlap = _entry(family="second", heads={registry.qualified(Other): "", key: ""})
    with pytest.raises(ValueError) as error:
        registry.register(overlap, entries=readers)
    assert all(part in str(error.value) for part in (key, "local", "second"))
    with pytest.raises(ValueError, match="local"):
        registry.register(_entry(heads={registry.qualified(Other): ""}), entries=readers)
    assert registry.lookup(Other, router_readers=readers) is None
    layout = entry.layouts[0]
    for change in (dict(indices=-1), dict(logits=True), dict(indices=3), dict(form="unknown"),
                   dict(form=registry.LOGITS), dict(path="bad.{x}"), dict(path="..gate")):
        with pytest.raises(ValueError):
            registry.register(_entry(layouts=[replace(layout, **change)]))
    for change in (dict(family=" "), dict(layers=None), dict(scoring="custom"), dict(layouts=[]),
                   dict(heads={}), dict(heads={key: "missing_dot"}), dict(source="")):
        with pytest.raises(ValueError):
            registry.register(_entry(**change))
    with pytest.raises(TypeError):
        registry.REGISTRY[key] = entry
    with pytest.raises(TypeError):
        readers[-1].heads[key] = "other."
    entry.heads.clear()
    entry.layouts.clear()
    assert readers[-1].heads[key] == "" and readers[-1].layouts == (layout,)


def test_router_registry_is_library_neutral(monkeypatch):
    import subprocess
    import sys
    from pathlib import Path

    package = Path(registry.__file__).parent
    for name in ("capture.py", "capture_options.py", "capture_routers.py"):
        source = (package / name).read_text()
        assert "_AutoLogits" not in source and "readers.huggingface" not in source
    text = Path(registry.__file__).read_text().lower()
    for library in ("transformers", "huggingface", "hugging face", "mixtral", "olmoe", "qwen", "deepseek", "granite"):
        assert library not in text
    for first in ("router_registry", "readers.huggingface"):
        subprocess.run([sys.executable, "-c", f"""
import sys
sys.modules["transformers"] = None
import tensorquill.{first}
from tensorquill import router_registry
from tensorquill.readers import huggingface
assert len(router_registry.ENTRIES) == 6 and len(router_registry.REGISTRY) == 12
assert "torch" not in sys.modules
"""], check=True)

    model = Sparse()
    model.gate.forward = lambda x: (x, x[:, :2], x.topk(2).indices)
    partial = registry.Resolution(model_class="unknown", routers={"gate": (3, 2, registry.INDICES)})
    monkeypatch.setattr(registry, "resolve", lambda model: partial)
    [row], _ = _capture(model, None)
    assert row["moe"]["gate"] == [2, 1, 1]
    assert "gate" in row["token_entropy_refused"] and "token_entropy" not in row


def _inputs():
    return torch.tensor([[5., 2., -1.], [1., -1., 3.]])


def _capture(model, readers, *, steps=1, **kwargs):
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, every=1, auto_step=False, routers="auto", router_readers=readers,
                 token_entropy=True, **kwargs) as session:
        for _ in range(steps):
            model(_inputs())
            session.step()
        manifest = session.manifest
    return sink.records, manifest


def test_registering_a_model_without_config_counts_its_choices():
    from tensorquill.readers.megatron import MegatronGradientReader

    readers = registry.register(_entry())
    model = Sparse()
    found = registry.resolve(model, router_readers=readers)
    assert found.routers == {"gate": (3, 2, registry.INDICES)}
    findings = tq.scan(model, routers="auto", router_readers=readers)
    [gate] = [f for f in findings if f["check"] == "router_readable"]
    assert gate["names"] == ["gate"] and gate["status"] == "not_checked"
    [row], manifest = _capture(model, readers, gradient_readers=[MegatronGradientReader])
    assert row["moe"] == {"gate": [2, 1, 1]}
    assert row["moe_top_k"] == {"gate": 2}
    entropy = row["token_entropy"]["gate"]
    x = _inputs()
    assert entropy["mean"] == pytest.approx(-(x.softmax(-1) * x.log_softmax(-1)).sum(-1).mean().item())
    assert entropy["tokens"] == 2 and entropy["max_abs_logit"] == 5
    assert manifest["readers"]["gradient"] == ["megatron"]
    assert manifest["capture"]["reader_matches"] == {"router": ["local"]}
    assert "readers" not in row


@pytest.mark.parametrize("fault", ["absent", "source", "layers", "duplicate", "repeated", "count", "boolean",
                                   "too_many", "held", "weight"])
def test_unavailable_router_sources_are_refused_by_name(fault):
    class BadText(RuntimeError):
        def __str__(self):
            raise ValueError

    class Model(Sparse):
        @property
        def options(self):
            if fault == "source":
                raise BadText()
            if fault == "absent":
                return None
            return self

        @property
        def experts(self):
            if fault == "count":
                raise RuntimeError("missing\nexperts")
            return True if fault == "boolean" else 3

    def layers(source):
        if fault == "layers":
            raise RuntimeError("layer selection")
        return {"duplicate": [0, 0], "repeated": [0, 1]}.get(fault, [0])

    model = Model()
    if fault == "too_many":
        model.k = 4
    if fault == "held":
        model.gate.top_k = False
    if fault == "weight":
        model.gate.weight = nn.Parameter(torch.empty(2, 3))
    key = registry.qualified(Model)
    entry = _entry(heads={key: ""}, source="options", layers=layers)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        readers = registry.register(entry)
        findings = tq.scan(model, routers="auto", router_readers=readers)
        [first, second], manifest = _capture(model, readers, steps=2)
    subject = key if fault in ("source", "absent", "layers", "duplicate", "repeated") else "gate"
    reason = first["moe_refused"][subject]
    assert "(local)" in reason and "\n" not in reason and "config." not in reason
    assert {"absent": "options", "source": "BadText", "layers": "layer selection",
            "count": "missing experts", "weight": "options.experts",
            "duplicate": "distinct", "repeated": "several layers"}.get(fault, "") in reason
    assert any(f["names"] == [subject] and "(local)" in f["why"] for f in findings)
    assert "moe" not in first and "moe" not in second and "moe_refused" not in second
    assert manifest["capture"]["reader_matches"]["router"] == ["local"]


@pytest.mark.parametrize("fault", ["ids", "absent", "range", "shape", "logits", "width", "tokens", "unspecified"])
def test_bad_router_outputs_keep_only_available_evidence(fault):
    class Two(nn.Module):
        experts = 3
        k = 2

        def __init__(self):
            super().__init__()
            self.gates = nn.ModuleList([Gate(), Gate()])

        def forward(self, x):
            return [gate(x) for gate in self.gates]

    model = Two()
    normal = model.gates[0].forward

    def bad(x):
        decoy, other, ids, logits = normal(x)
        if fault == "absent":
            return decoy, other
        ids = {"ids": ids.float(), "range": ids + 3, "shape": ids[:1]}.get(fault, ids)
        logits = {"logits": ids, "width": x[:, :2], "tokens": x[:1]}.get(fault, logits)
        return decoy, other, ids, logits

    model.gates[0].forward = bad
    layout = replace(_entry().layouts[0], path="gates.{i}", logits=None if fault == "unspecified" else 3)
    entry = _entry(layouts=[layout], heads={registry.qualified(Two): ""}, layers=lambda source: [0, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        [row], _ = _capture(model, [entry])
    assert row["moe"]["gates.1"] == [2, 1, 1]
    if fault in ("ids", "absent", "range", "shape"):
        assert "gates.0" not in row["moe"]
        reason = row["moe_refused"]["gates.0"]
        assert "(local)" in reason and "first integer" not in reason
    else:
        assert row["moe"]["gates.0"] == [2, 1, 1]
        assert "gates.0" not in row.get("token_entropy", {})
        assert "router reader local:" in row["token_entropy_refused"]["gates.0"]


def test_direct_logits_gate_never_guesses_from_an_integer_or_tuple():
    model = Sparse()
    model.gate = nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        model.gate.weight.copy_(torch.eye(3))
    entry = _entry(layouts=[registry.Layout("gate", registry.LINEAR, registry.LOGITS, "test")])
    [row], _ = _capture(model, [entry])
    assert row["moe"]["gate"] == [2, 1, 1] and row["token_entropy"]["gate"]["max_abs_logit"] == 5
    for bad in (lambda x: x.topk(2).indices, lambda x: (x,), lambda x: x[:1]):
        model.gate.forward = bad
        [row], _ = _capture(model, [entry])
        assert "moe" not in row and "(local)" in row["moe_refused"]["gate"]


def _callback_cases(callback, start):
    from test_onboarding_ergonomics import _make_registered_mixtral

    for options in ({"enabled": False}, {}):
        with pytest.MonkeyPatch.context() as patch:
            if not options:
                patch.setenv("TENSORQUILL_DISABLED", "1")
            cb = callback(router_readers=[object()], run_id="disabled", **options)
            start(cb, Sparse())
            cb.session.close()

    for model, readers in [(Sparse(), [_entry()]), (_make_registered_mixtral(), [])]:
        sink = tq.MemorySink()
        cb = callback(sink=sink, router_readers=readers, every=1, auto_step=False, run_id="cb")
        start(cb, model)
        with cb.session as session:
            if readers:
                model(_inputs())
                assert session.manifest["capture"]["reader_matches"]["router"] == ["local"]
            else:
                assert session.grad_every == 1 and session.manifest["readers"]["router"] == []
            session.step()
        if readers:
            assert sink.records[0]["moe"] == {"gate": [2, 1, 1]}


def test_trainer_uses_the_selected_router_entries():
    from types import SimpleNamespace

    pytest.importorskip("transformers")
    from tensorquill.integrations.huggingface import TensorQuillCallback

    def start(cb, model):
        cb.on_train_begin(SimpleNamespace(eval_on_start=False), SimpleNamespace(global_step=0),
                          SimpleNamespace(), model=model)

    _callback_cases(TensorQuillCallback, start)


def test_lightning_uses_the_selected_router_entries():
    from types import SimpleNamespace

    lightning = pytest.importorskip("lightning.pytorch")
    from tensorquill.integrations.lightning import TensorQuillCallback

    def start(cb, model):
        wrapper = lightning.LightningModule()
        wrapper.model = model
        cb.on_train_start(SimpleNamespace(precision_plugin=None, global_step=0), wrapper)

    _callback_cases(TensorQuillCallback, start)


def test_router_selections_do_not_leak_between_sessions():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from test_onboarding_ergonomics import _make_registered_mixtral

    ready = Barrier(2)

    def run(slot):
        entry = _entry(family=f"reader{slot}", layouts=[replace(_entry().layouts[0], indices=slot)])
        ready.wait(timeout=10)
        selection = list(registry.register(entry, entries=registry.ENTRIES))
        sink = tq.MemorySink()
        model = Sparse()
        with tq.init(model, sink=sink, every=1, routers="auto", router_readers=selection, auto_step=False) as session:
            selection.clear()
            entry.heads.clear()
            ready.wait(timeout=10)
            model(_inputs())
            session.step()
        return session.manifest["capture"]["reader_matches"]["router"], sink.records[0]["moe"]["gate"]

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(run, [0, 2])) == [(["reader0"], [4, 0, 0]), (["reader2"], [2, 1, 1])]
    assert registry.lookup(Sparse) is None
    model = _make_registered_mixtral()
    assert registry.is_registered(model)
    replacement = _entry(heads={registry.qualified(type(model)): ""})
    only = registry.register(replacement, entries=[])
    assert registry.lookup(type(model), router_readers=only).family == "local"
    assert registry.lookup(type(model)).family == "Mixtral"
    assert not registry.is_registered(model, router_readers=[])
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, routers="auto", router_readers=[], auto_step=False) as session:
        assert session.grad_every == 0 and session.manifest["readers"]["router"] == []
        session.step()
    assert registry.qualified(type(model)) in sink.records[0]["moe_refused"]


def test_registered_router_output_compiles_without_host_reads(monkeypatch):
    from threading import get_ident

    model = Sparse()
    sink = tq.MemorySink()
    reads, traces = [], []

    def backend(graph, example_inputs):
        traces.append(graph)
        return graph.forward

    thread = get_ident()

    def trap(method):
        def guarded(tensor, *args, **kwargs):
            if get_ident() == thread:
                reads.append(method.__name__)
            return method(tensor, *args, **kwargs)
        return guarded

    with tq.init(model, sink=sink, routers="auto", router_readers=[_entry()], every=1, token_entropy=True,
                 auto_step=False) as session:
        with monkeypatch.context() as patch:
            for method in ("item", "cpu", "tolist", "__float__", "__bool__"):
                patch.setattr(torch.Tensor, method, trap(getattr(torch.Tensor, method)))
            model(_inputs())
        assert not reads
        session.step()
        compiled = torch.compile(model, fullgraph=True, backend=backend)
        for _ in range(2):
            compiled(_inputs())
            session.step()
    assert len(traces) == 1 and len(sink.records) == 3
    assert all(row["moe"]["gate"] == [2, 1, 1] and row["token_entropy"]["gate"]["tokens"] == 2
               for row in sink.records)


def test_bad_options_are_checked_only_for_auto(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = Sparse()
    duplicate = [_entry(), _entry()]
    with pytest.raises(ValueError, match="Sparse"):
        tq.init(model, routers="auto", router_readers=duplicate)
    assert not model.gate._forward_hooks and not list(tmp_path.iterdir())
    findings = tq.scan(model, routers="auto", router_readers=duplicate)
    assert any(f["status"] == "not_checked" and "Sparse" in f["why"] for f in findings)
    for routers in (None, {"gate": tq.Router(3, 2, indices=lambda result: result[2])}):
        with tq.init(model, sink=tq.MemorySink(), routers=routers, router_readers=duplicate) as session:
            assert session.manifest["readers"]["router"] == []


def test_a_raising_router_attribute_spares_its_neighbour():
    class Tricky(Gate):
        @property
        def top_k(self):
            if self.bad:
                raise RuntimeError("cannot read k")
            return 2

        def __init__(self, bad):
            nn.Linear.__init__(self, 3, 3, bias=False)
            self.bad = bad

        @property
        def _fsdp_wrapped_module(self):
            raise RuntimeError("not a wrapper")

    class Pair(nn.Sequential):
        experts = 3
        k = 2

        def forward(self, x):
            return [gate(x) for gate in self]

    model = Pair(Tricky(True), Tricky(False))
    layout = replace(_entry().layouts[0], path="{i}", router=registry.qualified(Tricky))
    entry = _entry(heads={registry.qualified(Pair): ""}, layouts=[layout], layers=lambda source: [0, 1])
    [row], _ = _capture(model, [entry])
    assert row["moe"] == {"1": [2, 1, 1]}
    assert "(local)" in row["moe_refused"]["0"] and "cannot read k" in row["moe_refused"]["0"]


def test_a_registration_cannot_install_a_forward_callback_or_mutate_shipped_layouts():
    from dataclasses import FrozenInstanceError

    class Foreign(registry.Layout):
        def _logits(self, family, experts):
            return lambda output: output[0]

    foreign = Foreign("gate", registry.qualified(Gate), registry.INDICES, "custom")
    with pytest.raises(ValueError, match="layout"):
        registry.register(_entry(layouts=[foreign]))
    shipped = registry.ENTRIES[0].layouts[0]
    with pytest.raises(FrozenInstanceError):
        shipped.other = None


def test_router_errors_never_format_tensor_values(monkeypatch):
    def layers(source):
        raise ValueError(source.gate.weight.detach())

    attempts = []
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "__repr__", lambda t: attempts.append(1) or "tensor")
        found = registry.resolve(Sparse(), router_readers=[_entry(layers=layers)])
    assert not attempts
    assert "ValueError" in found.refused[registry.qualified(Sparse)]


def test_partial_router_logits_never_describe_a_whole_step():
    model = Sparse()
    sink = tq.MemorySink()
    forward = model.gate.forward
    with tq.init(model, sink=sink, routers="auto", router_readers=[_entry()], auto_step=False,
                 token_entropy=True) as session:
        model(_inputs())
        model.gate.forward = lambda x: forward(x)[:3]
        model(_inputs())
        session.step()
    [row] = sink.records
    assert row["moe"]["gate"] == [4, 2, 2]
    assert "gate" not in row.get("token_entropy", {})
    assert "local" in row["token_entropy_refused"]["gate"]


def test_registered_ids_for_an_empty_input_must_be_empty():
    for stale in (False, True):
        model = Sparse()
        sink = tq.MemorySink()
        if stale:
            forward = model.gate.forward
            model.gate.forward = lambda x: forward(_inputs())
        with tq.init(model, sink=sink, routers="auto", router_readers=[_entry()], auto_step=False) as session:
            model(_inputs()[:0])
            session.step()
        [row] = sink.records
        if stale:
            assert "moe" not in row and "(local)" in row["moe_refused"]["gate"]
        else:
            assert row["moe"]["gate"] == [0, 0, 0]


def test_explicit_slots_override_shipped_layout_and_unused_paths_do_not_interfere():
    layout = replace(registry.ENTRIES[0].layouts[0], path="gates.{i}", router=registry.qualified(Gate),
                     indices=2, logits=3)
    model = Sparse()
    model.gates = nn.ModuleList([model.gate, Gate()])
    del model.gate
    model.forward = lambda x: [gate(x) for gate in model.gates]
    entry = _entry(layouts=[layout, _entry().layouts[0]], layers=lambda source: [0, 1])
    [row], _ = _capture(model, registry.register(entry))
    assert row["moe"] == {"gates.0": [2, 1, 1], "gates.1": [2, 1, 1]}
    assert row["token_entropy"]["gates.0"]["max_abs_logit"] == 5


def test_router_weight_rows_require_host_integers(monkeypatch):
    from types import SimpleNamespace

    model = Sparse()
    del model.gate.weight
    model.gate.weight = SimpleNamespace(shape=(torch.tensor(3.5), 3))
    calls = []
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "__int__", lambda x: calls.append(1) or 3)
        found = registry.resolve(model, router_readers=[_entry()])
    assert not calls
    assert "gate" in found.refused and not found.routers


def test_router_descriptions_name_the_source_and_keep_configuration_reasons():
    from types import SimpleNamespace

    model = Sparse()
    model.options = model.experts
    for source in ("options", None):
        found = registry.resolve(model, router_readers=[_entry(source=source, layers=lambda s: [])])
        text = found.refused[registry.qualified(Sparse)]
        assert "configuration" not in text and (source or "the model") in text
    qwen = next(e for e in registry.ENTRIES if e.family == "Qwen2-MoE")
    model.config = SimpleNamespace(num_hidden_layers=1, decoder_sparse_step=1, mlp_only_layers=[False])
    entry = replace(qwen, heads={registry.qualified(Sparse): ""})
    found = registry.resolve(model, router_readers=[entry])
    assert "mlp_only_layers=[False]" in found.refused[registry.qualified(Sparse)]


def test_invalid_router_count_has_a_bounded_reason():
    model = Sparse()
    model.experts = "x" * 10000
    reason = registry.resolve(model, router_readers=[_entry()]).refused["gate"]
    assert "(local)" in reason and "experts" in reason and "not an integer" in reason and len(reason) < 400


@pytest.mark.parametrize("module, head, family", [
    pytest.param("mixtral", "Mixtral", "Mixtral", id="mixtral"),
    pytest.param("olmoe", "Olmoe", "OLMoE", id="olmoe"),
    pytest.param("qwen2_moe", "Qwen2Moe", "Qwen2-MoE", id="qwen2_moe"),
    pytest.param("qwen3_moe", "Qwen3Moe", "Qwen3-MoE", id="qwen3_moe"),
    pytest.param("deepseek_v3", "DeepseekV3", "DeepSeek-V3", id="deepseek_v3"),
    pytest.param("granitemoe", "GraniteMoe", "Granite-MoE", id="granitemoe"),
])
def test_shipped_router_selection_at_capture(module, head, family):
    def unavailable(model):
        raise RuntimeError("configuration is offline")

    cls = type(head + "ForCausalLM", (Sparse,), {
        "__module__": f"transformers.models.{module}.modeling_{module}",
        "config": property(unavailable),
    })
    key = registry.qualified(cls)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        [refused], manifest = _capture(cls(), None)
        assert manifest["capture"]["reader_matches"]["router"] == [family]
        assert family in manifest["readers"]["router"]
        reason = refused["moe_refused"][key]
        assert f"({family})" in reason and "configuration is offline" in reason
        assert "moe" not in refused

        replacement = registry.register(_entry(heads={key: ""}), entries=[])
        [counted], manifest = _capture(cls(), replacement)
        assert manifest["capture"]["reader_matches"]["router"] == ["local"]
        assert counted["moe"] == {"gate": [2, 1, 1]} and "moe_refused" not in counted

        if family != "Mixtral":  # Its empty selection is exercised with the real layout above.
            [disabled], manifest = _capture(cls(), [])
            assert manifest["readers"]["router"] == []
            assert "not in TensorQuill's router registry" in disabled["moe_refused"][key]
            assert "moe" not in disabled
