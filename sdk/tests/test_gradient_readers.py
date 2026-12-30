"""Gradient readers in plain training loops and in run manifests."""

import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch
from torch import nn

import tensorquill as tq


class Moved:
    name = "moved"

    def __init__(self, model):
        pass

    def read(self, parameter):
        return getattr(parameter, "moved_grad", None)


def _run(model, **options):
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, every=1, weights=1, auto_step=False, **options) as session:
        session.record_grads()
        session.step()
    return sink.records[0]


def test_a_plain_loop_reads_its_own_gradient():
    def train(readers):
        model = nn.Linear(2, 1, bias=False)
        from test_gradient_cleared_before_read import MovedGradSGD
        opt = MovedGradSGD(model.parameters())
        sink = tq.MemorySink()
        with tq.init(model, sink=sink, every=2, weights=1, gradient_readers=readers):
            for _ in range(3):
                model(torch.tensor([[3., 4.]])).sum().backward()
                model.weight.moved_grad = model.weight.grad
                model.weight.grad = None
                opt.step()
        return sink.records

    records = train([Moved])
    assert [r["grad_norms"] for r in records] == [{"weight": 5.0}] * 3
    assert all("grads_not_read" not in r for r in records)
    unseen = train(None)
    assert all(not r["grad_norms"] for r in unseen)
    assert "no gradient" in next(r["grads_not_read"]["weight"] for r in unseen if "grads_not_read" in r)
    assert tq.build_evidence(unseen)["kind_checks"]["grad_spike"]["value"] == "unavailable"


def test_gradient_reader_selection_is_ordered_and_explicit():
    from tensorquill.readers.megatron import MegatronGradientReader

    model = nn.Linear(2, 1)
    model.weight.main_grad = torch.tensor([[6., 8.]])
    model.bias.grad = torch.tensor([7.])
    model.bias.main_grad = torch.tensor([100.])
    model.weight.moved_grad = torch.tensor([[3., 4.]])
    assert _run(model)["grad_norms"] == {"weight": 10., "bias": 7.}
    assert _run(model, gradient_readers=())["grad_norms"] == {"bias": 7.}
    both = [Moved, MegatronGradientReader]
    assert _run(model, gradient_readers=both)["grad_norms"]["weight"] == 5.
    assert _run(model, gradient_readers=both[::-1])["grad_norms"]["weight"] == 10.
    del model.weight.moved_grad
    assert _run(model, gradient_readers=[Moved])["grad_norms"] == {"bias": 7.}
    assert _run(model, gradient_readers=both)["grad_norms"]["weight"] == 10.


def test_gradient_reader_options_are_checked_before_capture(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = nn.Linear(2, 1)
    for options in ([Moved, Moved], [Moved(model)], [object], "moved", [type("Empty", (), {"name": " "})]):
        with pytest.raises(ValueError, match="gradient_readers"):
            with tq.init(model, gradient_readers=options):
                pass
    assert not list(tmp_path.iterdir())
    tq.init(model, enabled=False, gradient_readers=[object]).close()


@pytest.mark.parametrize("fault", ["construct", "prepare", "read", "unprintable", "reason", "shape", "dtype",
                                   "layout", "device", "result", "blank"])
def test_gradient_reader_failures_are_named_and_training_continues(fault, caplog):
    class BrokenError(Exception):
        def __str__(self):
            raise ValueError

    class Broken:
        name = "broken"

        def __init__(self, model):
            if fault == "construct":
                raise RuntimeError("construct")

        def begin_read(self, parameters, *, shard_view):
            if fault == "prepare":
                raise RuntimeError("prepare")

        def read(self, parameter):
            if fault == "read":
                raise RuntimeError("read\nrefused")
            if fault == "unprintable":
                raise BrokenError
            return {"reason": "missing buffer", "shape": torch.ones(3), "dtype": torch.ones(1, 2, dtype=torch.long),
                    "layout": torch.ones(1, 2).to_sparse(), "device": torch.empty(1, 2, device="meta"),
                    "result": 0, "blank": ""}[fault]

    model = nn.Linear(2, 1)
    model.weight.moved_grad = torch.ones_like(model.weight)
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with tq.init(model, sink=sink, gradient_readers=[Broken, Moved], auto_step=False, every=1) as session:
            for _ in range(2):
                model.bias.grad = torch.tensor([6.])
                session.step()
    first, second = sink.records
    assert first["grad_norms"] == second["grad_norms"] == {"bias": 6.}
    why = first["grads_not_read"]["weight"]
    assert "broken" in why and "\n" not in why and "grads_not_read" not in second
    assert {"reason": "missing buffer", "unprintable": "BrokenError", "read": "gradient reader broken: RuntimeError",
            "prepare": "gradient reader broken: RuntimeError", "construct": "construct"}.get(fault, "") in why
    assert sum("broken" in line for line in caplog.messages) == 1


def test_gradient_readers_are_local_to_each_session():
    import gc
    import weakref
    from threading import Barrier

    ready = Barrier(2)

    refs = []

    class Local(Moved):
        def __init__(self, model):
            self.value = model.value
            refs.append(weakref.ref(self))

        def read(self, parameter):
            return torch.full_like(parameter, self.value)

    def run(value):
        model = nn.Linear(1, 1, bias=False)
        model.value = value
        choices = [Local]
        sink = tq.MemorySink()
        session = tq.init(model, sink=sink, gradient_readers=choices, auto_step=False)
        choices.clear()
        with session:
            ready.wait(timeout=5)
            session.step()
        return session, sink.records[0]["grad_norms"]

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, [2, 9]))
    assert [r for _, r in results] == [{"weight": 2.}, {"weight": 9.}]
    gc.collect()
    assert len(refs) == 2 and all(ref() is None for ref in refs)


def test_gradient_reader_names_travel_on_the_run_manifest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = nn.Linear(1, 1, bias=False)
    model.weight.main_grad = torch.ones_like(model.weight)
    with tq.init(model, run_id="read", auto_step=False, quiet=True) as session:
        session.step()
    path = tmp_path / "tensorquill-out" / "read.run.json"
    first = json.loads(path.read_text())
    assert session.manifest["readers"] == first["readers"]
    assert first["readers"]["gradient"] == ["megatron"]
    assert first["capture"]["reader_matches"] == {"gradient": ["megatron"]}
    assert "readers" not in json.loads((path.parent / "read.rank0.jsonl").read_text())
    with tq.init(model, run_id="read", gradient_readers=[Moved], quiet=True) as again:
        assert again.manifest["readers"] == dict(first["readers"], gradient=["moved"])
        assert again.manifest["created_at"] == first["created_at"]
    with tq.init(model, sink=tq.MemorySink(), gradient_readers=[]) as off:
        assert off.manifest["readers"] == dict(first["readers"], gradient=[])
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with tq.init(model, run_id="read", sink=tq.MemorySink()) as worker:
        assert worker.manifest is None


def test_gradient_discovery_tracks_live_marks():
    from types import SimpleNamespace

    model = nn.Linear(2, 1)
    model.weight.requires_grad_(False)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, auto_step=False) as session:
        assert session.manifest["capture"]["reader_matches"] == {}
        model.weight.requires_grad_(True)
        model.weight.main_grad = torch.tensor([[3., 4.]])
        session.step()
    assert sink.records[0]["grad_norms"] == {"weight": 5.}
    assert session.manifest["capture"]["reader_matches"] == {}
    model.ddp_config = SimpleNamespace(use_distributed_optimizer=False)
    model.weight.main_param_sharded = True
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, auto_step=False) as session:
        session.step()
        model.ddp_config.use_distributed_optimizer = True
        session.step()
    assert sink.records[0]["grad_norms"] == {"weight": 5.}
    assert sink.records[1]["grad_norms"] == {}
    assert "only in this rank's shard" in sink.records[0]["grads_not_read"]["weight"]


def test_the_server_keeps_gradient_reader_names(tmp_path, monkeypatch, toy_moe):
    from test_run_manifest import real_server, streamed

    store = tmp_path / "store"
    server = real_server(store)
    try:
        streamed(toy_moe, tmp_path, monkeypatch, server.endpoint, "readers", gradient_readers=[Moved])
        stored = json.loads((store / "runs" / "readers" / "run.json").read_text())
        assert stored["readers"]["gradient"] == ["moved"]
    finally:
        assert server.terminate() == 0


def test_gradient_framework_reads_stay_in_the_shipped_reader():
    import subprocess
    import sys
    from pathlib import Path

    script = """import sys
sys.modules["megatron"] = None
import tensorquill.readers
assert "torch" not in sys.modules
from tensorquill.readers.megatron import MegatronGradientReader
"""
    subprocess.run([sys.executable, "-c", script], check=True)
    package = Path(tq.__file__).parent
    for file in package.glob("*.py"):
        for mark in ("main_grad", "main_param_sharded", "ddp_config", "use_distributed_optimizer"):
            assert mark not in file.read_text(), (file, mark)


def test_gradient_reads_do_not_wait_or_extract_scalars(monkeypatch):
    from threading import get_ident

    writing, release = Event(), Event()

    class Paused(tq.MemorySink):
        def write(self, records):
            writing.set()
            assert release.wait(10)
            super().write(records)

    class Guarded(Moved):
        def begin_read(self, parameters, *, shard_view):
            assert isinstance(parameters, tuple) and len(parameters) == 2
            assert not torch.is_grad_enabled()

    model = nn.Linear(2, 1)
    model.weight.moved_grad = torch.tensor([[3., 4.]])
    sink = Paused()
    with tq.init(model, sink=sink, every=1, weights=False, gradient_readers=[Guarded], auto_step=False) as session:
        try:
            session.step()
            session.flush()
            assert writing.wait(3)
            thread = get_ident()
            calls = []

            def check(method):
                def guarded(tensor, *args, **kwargs):
                    if get_ident() == thread:
                        calls.append(method.__name__)
                    return method(tensor, *args, **kwargs)
                return guarded

            with monkeypatch.context() as patch:
                for method in ("item", "cpu", "tolist", "__float__", "__bool__"):
                    patch.setattr(torch.Tensor, method, check(getattr(torch.Tensor, method)))
                session.record_grads()
            assert not calls
            session.step()
        finally:
            release.set()
    assert [r["grad_norms"] for r in sink.records] == [{"weight": 5.}] * 2


def test_a_reader_norm_failure_keeps_the_reader_name(monkeypatch):
    model = nn.Linear(2, 1)
    model.weight.moved_grad = torch.ones_like(model.weight)
    model.bias.grad = torch.tensor([2.], dtype=model.bias.dtype)
    norm = torch.linalg.vector_norm

    def unsupported(tensor, *args, **kwargs):
        if tensor is model.weight.moved_grad:
            raise RuntimeError("unsupported norm")
        return norm(tensor, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.linalg, "vector_norm", unsupported)
        patch.setattr(torch, "_foreach_norm", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("unavailable")))
        record = _run(model, gradient_readers=[Moved])
    assert record["grad_norms"] == {"bias": 2.}
    why = record["grads_not_read"]["weight"]
    assert why == "gradient reader moved: RuntimeError"


def test_a_failed_mark_lookup_does_not_hide_other_gradients():
    class Marked(Moved):
        name = "marked"

        def read(self, parameter):
            if getattr(parameter, "marked", False):
                return parameter.moved_grad

    class Faulty(nn.Parameter):
        @property
        def marked(self):
            raise RuntimeError("mark inaccessible")

    model = nn.Linear(2, 1)
    model.weight = Faulty(model.weight.detach())
    model.bias.marked = True
    model.bias.moved_grad = torch.tensor([9.])
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        record = _run(model, gradient_readers=[Marked])
    assert record["grad_norms"] == {"bias": 9.}
    why = "gradient reader marked: RuntimeError"
    assert record["grads_not_read"] == {"weight": why}
    assert [str(w.message) for w in said] == [f"TensorQuill could not read a gradient with {why}"]


def test_a_failed_main_grad_read_is_said_by_its_type_alone():
    class Faulty(nn.Parameter):
        @property
        def main_grad(self):
            raise RuntimeError("buffer inaccessible")

    model = nn.Linear(2, 1)
    model.weight = Faulty(model.weight.detach())
    model.bias.main_grad = torch.tensor([9.])
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        record = _run(model)
    assert record["grad_norms"] == {"bias": 9.}
    why = record["grads_not_read"]["weight"]
    assert why == "reading its main_grad raised RuntimeError"
    assert len(said) == 1 and "read the gradient norms of 1 parameter from main_grad" in str(said[0].message)

    model.bias.grad = torch.tensor([1.])
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        record = _run(model)
    assert record["grad_norms"] == {"bias": 1.}
    assert record["grads_not_read"] == {"weight": why}
    assert not said


def test_main_grad_preserves_builtin_exception_details():
    class Faulty(nn.Parameter):
        @property
        def main_grad(self):
            raise failure

    model = nn.Linear(2, 1)
    model.weight = Faulty(model.weight.detach())
    for failure, detail in (
        (RuntimeError(), "RuntimeError"),
        (KeyError("buffer"), "KeyError"),
        (FileNotFoundError(2, "missing", "weights"), "FileNotFoundError"),
        (RuntimeError("x;  y\n" + "z" * 220), "RuntimeError"),
    ):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            record = _run(model)
        assert record["grads_not_read"] == {"weight": f"reading its main_grad raised {detail}"}
        assert not said


def test_a_custom_zero_is_not_a_cleared_megatron_buffer():
    model = nn.Linear(2, 1, bias=False)
    model.weight.moved_grad = torch.zeros_like(model.weight)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, every=1, weights=1, gradient_readers=[Moved], auto_step=False) as session:
        for _ in range(3):
            with torch.no_grad():
                model.weight.add_(1.)
            session.step()
    assert len(sink.records) == 3
    assert all(r["grad_norms"] == {"weight": 0.} and "grads_not_read" not in r for r in sink.records)


def test_preflight_reports_the_distributed_optimizer_only_when_enabled():
    from types import SimpleNamespace

    from tensorquill.preflight import scan

    model = nn.Linear(2, 1)
    for enabled in (True, False):
        model.ddp_config = SimpleNamespace(use_distributed_optimizer=enabled)
        [finding] = [f for f in scan(model) if f["check"] == "sharding"]
        assert finding["status"] == ("found" if enabled else "ok")
        assert ("ddp_config with use_distributed_optimizer" in finding["why"]) is enabled


def test_custom_zero_after_a_change_of_reader_has_no_stale_advice():
    from tensorquill.readers.megatron import MegatronGradientReader

    model = nn.Linear(2, 1, bias=False)
    model.weight.main_grad = torch.ones_like(model.weight)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, every=1, weights=1, auto_step=False,
                 gradient_readers=[Moved, MegatronGradientReader]) as session:
        session.step()
        model.weight.moved_grad = torch.zeros_like(model.weight)
        for _ in range(3):
            with torch.no_grad():
                model.weight.add_(1.)
            session.step()
    assert len(sink.records) == 4
    assert all("grads_not_read" not in r for r in sink.records)


def test_gradient_errors_never_format_tensor_values(monkeypatch):
    class Broken(Moved):
        def read(self, parameter):
            raise RuntimeError([parameter.detach()])

    class UnsafeError(RuntimeError):
        def __format__(self, spec):
            return repr(model.weight)

    class Faulty(nn.Parameter):
        @property
        def main_grad(self):
            raise UnsafeError("buffer inaccessible")

    model = nn.Linear(2, 1)
    model.weight = Faulty(model.weight.detach())
    attempts = []
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "__repr__", lambda t: attempts.append(1) or "tensor")
        record = _run(nn.Linear(2, 1), gradient_readers=[Broken])
        shipped = _run(model)
    assert not attempts
    assert shipped["grads_not_read"]["weight"] == "reading its main_grad raised UnsafeError"
    assert record["grads_not_read"]["weight"] == "gradient reader moved: RuntimeError"


def test_late_wrapper_flags_and_a_lone_shard_mark_protect_every_pass():
    from types import SimpleNamespace

    model = nn.Linear(2, 1, bias=False)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, every=1, auto_step=False) as session:
        model.weight.main_grad = torch.tensor([[3., 4.]])
        model.ddp_config = SimpleNamespace(use_distributed_optimizer=True)
        session.step()
        model.ddp_config.use_distributed_optimizer = False
        session.step()
    assert [row["grad_norms"] for row in sink.records] == [{}, {"weight": 5.}]
    del model.ddp_config
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, every=1, auto_step=False) as session:
        model.weight.main_param_sharded = True
        session.step()
        del model.weight.main_param_sharded
        session.step()
        model.ddp_config = SimpleNamespace(use_distributed_optimizer=False)
        session.step()
    assert [row["grad_norms"] for row in sink.records] == [{}, {}, {"weight": 5.}]


def test_a_broken_read_descriptor_is_refused_by_name():
    class Descriptor:
        def __get__(self, obj, cls):
            raise RuntimeError("cannot bind")

    class Broken(Moved):
        read = Descriptor()

    row = _run(nn.Linear(2, 1), gradient_readers=[Broken])
    assert row["grads_not_read"]["weight"] == "gradient reader moved: RuntimeError"


def test_discovery_reads_live_gradient_properties_independently():
    class Stored(nn.Parameter):
        @property
        def main_grad(self):
            if self.ndim == 2:
                raise RuntimeError("no weight buffer")
            return torch.ones_like(self)

    model = nn.Linear(2, 1)
    model.weight = Stored(model.weight.detach())
    model.bias = Stored(model.bias.detach())
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, auto_step=False) as session:
        session.step()
        assert session.manifest["capture"]["reader_matches"]["gradient"] == ["megatron"]
    assert sink.records[0]["grad_norms"] == {"bias": 1.}


def test_gradient_warnings_are_once_per_reader_in_each_session():
    class Missing(Moved):
        def read(self, parameter):
            return "not ready"

    for _ in range(2):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            _run(nn.Linear(2, 1), gradient_readers=[Missing])
        assert sum("gradient reader moved" in str(w.message) for w in said) == 1


def test_shard_markers_refuse_the_weight_without_reading_device_values(monkeypatch):
    marker = torch.tensor(True)
    reads = []

    class Meta(type):
        def __eq__(cls, other):
            return marker

    class Opaque(metaclass=Meta):
        def __bool__(self):
            return bool(marker)

    original = torch.Tensor.__bool__

    def truth(value):
        if value is marker:
            reads.append(value)
        return original(value)

    monkeypatch.setattr(torch.Tensor, "__bool__", truth)
    model = nn.Linear(2, 1)
    model.weight.main_grad = torch.tensor([[3., 4.]])
    model.bias.grad = torch.tensor([1.])
    for mark in (1, "sharded", marker, True, Opaque()):
        model.weight.main_param_sharded = mark
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            record = _run(model)
        assert not reads
        assert record["grad_norms"] == {"bias": 1.}
        assert record["grads_not_read"] == {
            "weight": "its gradient is in main_grad, which Megatron-LM's distributed optimizer reduces only in this rank's shard"
        }
        assert not said

    model.bias.grad = None
    model.bias.main_grad = torch.tensor([2.])
    false_marks = [0, False, None, 0j, bytearray(), frozenset(), range(0)]
    try:
        import numpy
    except ImportError:
        pass
    else:
        false_marks.append(numpy.bool_(False))
    for mark in [1, *false_marks]:
        model.weight.main_param_sharded = mark
        with pytest.warns(RuntimeWarning, match="from main_grad") as said:
            record = _run(model)
        assert len(said) == 1
        assert record["grad_norms"] == ({"bias": 2.} if mark else {"weight": 5., "bias": 2.})


def test_only_the_selected_shipped_reader_gets_buffer_advice():
    from tensorquill.readers.megatron import MegatronGradientReader

    class Namesake(Moved):
        name = "megatron"

    models = [nn.Linear(2, 1, bias=False) for _ in range(2)]
    sinks = [tq.MemorySink(), tq.MemorySink()]
    for model in models:
        model.weight.moved_grad = model.weight.main_grad = torch.zeros_like(model.weight)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with tq.init(models[0], sink=sinks[0], every=1, weights=1, auto_step=False,
                     gradient_readers=[MegatronGradientReader]) as shipped, tq.init(
                models[1], sink=sinks[1], every=1, weights=1, auto_step=False, gradient_readers=[Namesake]) as own:
            for _ in range(3):
                for model, session in zip(models, (shipped, own)):
                    with torch.no_grad():
                        model.weight.add_(1.)
                    session.step()
    notices = [str(w.message) for w in seen if "main_grad" in str(w.message)]
    assert notices == [
        "TensorQuill read the gradient norms of 1 parameter from main_grad, where .grad was None "
        "(Megatron-LM's data-parallel wrapper keeps gradients there). main_grad holds a step's whole gradient "
        "only after the gradient sync and before its buffer is zeroed: call session.step() after optimizer.step() "
        "and before the next zero_grad_buffer(). Said once; the record does not say which norms came from main_grad."
    ]
    for sink in sinks:
        assert len(sink.records) == 3
        assert all(record["grad_norms"] == {"weight": 0.} for record in sink.records)
    why = ("weight changed, but its main_grad was all zero at every read at steps 1 to 1, as when it is read after "
           "the buffer is zeroed (call session.step() after optimizer.step() and before the next zero_grad_buffer())")
    assert sinks[0].records[1]["grads_not_read"] == {"weight": why}
    assert all("grads_not_read" not in record for record in sinks[1].records)
    assert not _run(models[0], gradient_readers=[]).get("grad_norms")
    models[1].weight.moved_grad = "unreadable"
    with pytest.warns(RuntimeWarning, match="gradient reader megatron: unreadable") as notices:
        record = _run(models[1], gradient_readers=[Namesake])
    assert len(notices) == 1
    assert record["grads_not_read"] == {"weight": "gradient reader megatron: unreadable"}


def test_gradient_dispatch_does_not_choose_a_library_in_core():
    import ast
    from pathlib import Path

    model = nn.Linear(1, 1)
    model.weight.main_grad = torch.ones_like(model.weight)
    model.weight.main_param_sharded = True
    assert any(f["check"] == "sharding" and "main_param_sharded" in f["why"] for f in tq.scan(model))
    record = _run(model, gradient_readers=[Moved])
    assert not record.get("grad_norms") and not record.get("grads_not_read")
    for file in ("capture_gradients.py", "preflight.py"):
        text = (Path(tq.__file__).parent / file).read_text()
        assert "readers.megatron" not in text and "MegatronGradientReader" not in text
        assert not any(isinstance(node, ast.Constant) and node.value == "megatron"
                       for node in ast.walk(ast.parse(text)))


def test_native_gradients_clear_previous_buffer_advice():
    model = nn.Linear(2, 1, bias=False)
    model.weight.main_grad = torch.ones_like(model.weight)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, every=1, weights=1, auto_step=False) as session:
        with pytest.warns(RuntimeWarning, match="from main_grad"):
            session.step()
        model.weight.grad = torch.zeros_like(model.weight)
        with torch.no_grad():
            model.weight.add_(1.)
        session.step()
        model.weight.grad = None
        model.weight.main_grad.zero_()
        with torch.no_grad():
            model.weight.add_(1.)
        session.step()
    first, native, again = sink.records
    assert first["grad_norms"]["weight"] > 0
    assert native["grad_norms"] == {"weight": 0.} and "grads_not_read" not in native
    assert "main_grad was all zero" in again["grads_not_read"]["weight"]


@pytest.mark.parametrize("raises", [False, True])
def test_repeated_gradient_refusals_are_cleaned_once_per_distinct_reason_per_read(monkeypatch, raises):
    from tensorquill import capture_gradients

    class Refuses(Moved):
        def read(self, parameter):
            if raises:
                raise ValueError("not recorded")
            return parameter.why

    model = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(8)])
    for i, parameter in enumerate(model):
        parameter.why = "/Users/alice-private/data" if i % 2 else "not ready"
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, auto_step=False, gradient_readers=[Refuses]) as session:
        clean = capture_gradients.sanitize_text
        calls = []

        def counted(text):
            calls.append(text)
            return clean(text)

        monkeypatch.setattr(capture_gradients, "sanitize_text", counted)
        with pytest.warns(RuntimeWarning, match="gradient reader moved") as shown:
            for _ in range(2):
                session.record_grads()
                session.step()
        assert len(shown) == 1
    assert calls == (["ValueError"] if raises else ["not ready", "/Users/alice-private/data"]) * 2
    reasons = sink.records[0]["grads_not_read"]
    for i in range(len(model)):
        why = "ValueError" if raises else ("<redacted:private_path>" if i % 2 else "not ready")
        assert reasons[str(i)] == f"gradient reader moved: {why}"


def test_distinct_and_oversized_gradient_refusals_are_still_cleaned_before_truncation():
    model = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(70)])
    for i, parameter in enumerate(model):
        parameter.moved_grad = f"reason {i}"
    model[-1].moved_grad = "/gpfs/alice-private/" + "x" * 5000 + "/home/data"
    with pytest.warns(RuntimeWarning, match="gradient reader moved"):
        reasons = _run(model, gradient_readers=[Moved])["grads_not_read"]
    for i in range(len(model) - 1):
        assert reasons[str(i)] == f"gradient reader moved: reason {i}"
    assert reasons["69"] == "gradient reader moved: <redacted:private_path>"


@pytest.mark.parametrize("bad_length", [False, True], ids=["unhashable", "unreadable-length"])
def test_an_unhashable_error_name_refuses_only_its_gradient(bad_length):
    class Name(str):
        __hash__ = None

        def __len__(self):
            if bad_length:
                raise TypeError("no length")
            return super().__len__()

    class Meta(type):
        @property
        def __name__(cls):
            return Name("ReadError")

    class ReadError(RuntimeError, metaclass=Meta):
        pass

    class Reader(Moved):
        def read(self, parameter):
            if parameter is model.weight:
                raise ReadError
            return parameter.moved_grad

    model = nn.Linear(2, 1)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, every=1, weights=1, auto_step=False, gradient_readers=[Reader]) as session:
        with pytest.warns(RuntimeWarning, match="gradient reader moved: ReadError") as shown:
            for value in (7., 8.):
                model.bias.moved_grad = torch.tensor([value])
                session.record_grads()
                session.step()
        assert session.writer_error is None and len(shown) == 1
    assert [r["grad_norms"] for r in sink.records] == [{"bias": 7.}, {"bias": 8.}]
    assert sink.records[0]["grads_not_read"] == {"weight": "gradient reader moved: ReadError"}
