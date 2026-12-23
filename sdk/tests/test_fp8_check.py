"""CPU controls and deliberate corruptions for the separate, manual FP8 proof."""

import importlib
import json
import sqlite3
import sys
from collections import OrderedDict
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import tensorquill as tq
import torch

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _driver(monkeypatch):
    assert (EXAMPLES / "fp8_check.py").is_file()
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return importlib.import_module("fp8_check")


# The two forward and four backward products of the untied, bias-free model.
PRODUCTS = [
    ("forward", 128, 512, 1024), ("forward", 128, 1024, 256),
    ("backward", 128, 256, 1024), ("backward", 256, 128, 1024),
    ("backward", 128, 1024, 512), ("backward", 1024, 128, 512),
]


def _trace(path):
    # Minimal Nsight export. Another rank has the same CUDA correlation IDs.
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE NVTX_EVENTS (start, end, globalTid, text, textId);
            CREATE TABLE StringIds (id, value);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, end, globalTid, nameId, correlationId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, end, globalPid, demangledName, correlationId);
            INSERT INTO StringIds VALUES (1,'cudaLaunchKernel_v7000'), (2,'native_gemm'),
              (3,'cudaStreamSynchronize_v3020'), (4,'other_rank_kernel');
        """)
        pid = 7 << 24
        tid = pid + 19
        for phase, start, end in (("forward", 0, 200), ("backward", 200, 600), ("step", 600, 700)):
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,NULL)", (start, end, tid, f"rank0/0/{phase}"))
        for i, (_, m, k, n) in enumerate(PRODUCTS):
            start = i * 100
            name = f"aten::_scaled_mm, sizes = [[{m}, {k}], [{k}, {n}], [], []]"
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,NULL)", (start + 1, start + 40, tid, name))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,1,?)", (start + 5, start + 6, tid, i + 1))
            # Asynchronous execution may start after the host operation has returned.
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,2,?)", (start + 50, start + 80, pid, i + 1))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,4,?)", (start + 50, start + 80, 8 << 24, i + 1))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (620,630,?,3,100)", (tid + 1,))


def _profile():
    return [{"phase": phase, "shapes": [[m, k], [k, n]],
             "types": ["Float8_e4m3fn" if phase == "forward" else "Float8_e5m2", "Float8_e4m3fn"]}
            for phase, m, k, n in PRODUCTS]


def test_cold_compilation_events_do_not_count_as_executed_products(monkeypatch, tmp_path):
    check = _driver(monkeypatch)
    path = tmp_path / "trace.sqlite"
    _trace(path)
    trace = check.trace_steps(path, rank=0)[0]

    def scope(name, parent=None):
        return SimpleNamespace(name=name, cpu_parent=parent)

    def profile(first_calls):
        events = []
        for step in (0, 1):
            windows = {}
            for phase, offset in (("forward", 0), ("backward", 100)):
                window = scope(f"rank0/{step}/{phase}")
                start = step * 200 + offset
                window.time_range = SimpleNamespace(start=start, end=start + 100)
                windows[phase] = window
                events.append(window)
            for i, call in enumerate(_profile()):
                window = windows[call["phase"]]
                start = window.time_range.start + 12 * i

                def product(parent, at, duration=1, call=call):
                    event = scope("aten::_scaled_mm", parent)
                    event.time_range = SimpleNamespace(start=at, end=at + duration)
                    event.input_shapes, event.input_dtypes = call["shapes"], call["types"]
                    events.append(event)
                    return event

                if step == 0:
                    # Shape propagation dispatches the same operators, sometimes recursively.
                    compiler = scope("_compile.compile_inner (dynamo_timed)", scope("entire_frame_compile", window))
                    for j, stage in enumerate(("bytecode_tracing", "aot_collect_metadata", "create_aot_dispatcher_function",
                                               "additional_fake_tensor_prop")):
                        fake = product(scope(stage + " (dynamo_timed)", compiler), start + j, 0.9)
                        if j < 3:
                            nested = product(scope("PythonDispatchMode", fake), start + j + 0.1, 0.7)
                            if j == 2:
                                product(scope("PythonDispatchMode", nested), start + j + 0.2, 0.4)
                runtime = scope("## Call CompiledFxGraph ##", scope("Torch-Compiled Region: 0/0", window))
                for index in range(first_calls if step == i == 0 else 1):
                    at = start + 5 + 2 * index
                    actual = product(runtime, at)
                    if step == 0:
                        product(scope("PythonDispatchMode", actual), at + 0.1, 0.5)
        return SimpleNamespace(events=lambda: events)

    cold, warm = check._typed_products(profile(1), 0)[:2]
    assert cold == warm == _profile()
    check.check_products(trace, cold)
    for calls in (0, 2):
        broken = check._typed_products(profile(calls), 0)[0]
        assert len(broken) == 5 + calls
        with pytest.raises(AssertionError):
            check.check_products(trace, broken)


def test_native_fp8_requires_scaled_gemm(monkeypatch, tmp_path):
    check = _driver(monkeypatch)
    trace = tmp_path / "trace.sqlite"
    _trace(trace)
    step = check.trace_steps(trace, rank=0)[0]
    assert step["waits"] == []
    assert [item["kernel"] for item in step["products"]] == ["native_gemm"] * 6
    assert [item["correlation"] for item in step["products"]] == list(range(1, 7))
    check.check_products(step, _profile())
    for i in range(6):
        for key, bad in (("types", ["Float", "Float"]), ("phase", "step"), ("shapes", [[1, 2], [2, 1]])):
            witness = _profile()
            witness[i][key] = bad
            with pytest.raises(AssertionError):
                check.check_products(step, witness)
    with sqlite3.connect(trace) as db:
        db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE globalPid=? AND correlationId=3", (7 << 24,))
    with pytest.raises(AssertionError):
        check.check_products(check.trace_steps(trace, rank=0)[0], _profile())


def test_fp8_forward_products_must_follow_the_model_in_both_traces(monkeypatch, tmp_path):
    check = _driver(monkeypatch)
    path = tmp_path / "trace.sqlite"
    _trace(path)
    trace = check.trace_steps(path, rank=0)[0]
    check.check_products(trace, _profile())
    for swap_clean, swap_profile in ((True, False), (False, True), (True, True)):
        clean, typed = deepcopy(trace), _profile()
        for swap, calls in ((swap_clean, clean["products"]), (swap_profile, typed)):
            if swap:
                calls[0], calls[1] = calls[1], calls[0]
        with pytest.raises(AssertionError):
            check.check_products(clean, typed)


def test_backward_worker_wait_is_training_work_but_the_writer_wait_is_not(monkeypatch, tmp_path):
    check = _driver(monkeypatch)
    path = tmp_path / "trace.sqlite"
    _trace(path)
    tid = (7 << 24) + 19
    with sqlite3.connect(path) as db:
        db.execute("UPDATE NVTX_EVENTS SET globalTid=? WHERE start>200 AND start<600", (tid + 2,))
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET globalTid=? WHERE start>200 AND start<600", (tid + 2,))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (218,221,?,3,101)", (tid + 1,))
    clean = check.trace_steps(path, rank=0)[0]
    assert clean["waits"] == []
    check.check_products(clean, _profile())
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (218,221,?,3,102)", (tid + 2,))
    captured = check.trace_steps(path, rank=0)[0]
    assert captured["waits"] == [["backward", "cudaStreamSynchronize_v3020", "aten::_scaled_mm"]]
    for step in (clean, captured):
        step.update(breaks=0, graphs=0, recompiles=0, cudagraph_skips=0, warnings=[])
    with pytest.raises(AssertionError, match="waits"):
        check.check_overhead([clean] * 10, [clean] * 9 + [captured], "eager")


def _observation(gather):
    local = "WeightWithDynamicFloat8CastTensor" if gather else "Tensor"
    dtype, size = ("float8_e4m3fn", 393216) if gather else ("float32", 1572864)
    layers = {}
    for name, shape in (("up.weight", [512, 512]), ("down.weight", [128, 1024])):
        layers[name] = {
            "converted": local if gather else "Parameter", "replaced": gather, "placement": "Shard(0)",
            "local": [local, shape, "float32"], "same_parameter": True,
            "norm": [local, shape, "float32"], "dispatch": ["aten._foreach_norm.Scalar"] if gather else [],
            "pre": [dtype, dtype] if gather else [], "post": [dtype, dtype] if gather else [],
            "mm": [{"phase": phase, "payload": True, "scale": True}
                   for phase in ("forward", "backward")] if gather else [],
            "grad": ["Tensor", shape, "float32"], "exp_avg": ["Tensor", shape, "float32"],
            "exp_avg_sq": ["Tensor", shape, "float32"],
        }
    return {"weights": layers, "gathers": [[dtype, size, size * 2] for _ in range(2)]}


def test_backward_worker_launches_are_correlated_without_counting_writer_waits(monkeypatch, tmp_path):
    check = _driver(monkeypatch)
    dbfile = tmp_path / "trace.sqlite"
    _trace(dbfile)
    with sqlite3.connect(dbfile) as db:
        db.execute("UPDATE NVTX_EVENTS SET globalTid=globalTid+2 WHERE start>200 AND start<600")
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET globalTid=globalTid+2 WHERE start>200 AND start<600")
        db.execute("ALTER TABLE CUPTI_ACTIVITY_KIND_RUNTIME RENAME TO CUPTI_ACTIVITY_KIND_DRIVER")
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME AS SELECT * FROM CUPTI_ACTIVITY_KIND_DRIVER WHERE start<200")
        db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_DRIVER WHERE start<200")
    step = check.trace_steps(dbfile, rank=0)[0]
    assert not step["waits"]
    check.check_products(step, _profile())
    phase = SimpleNamespace(name="rank0/0/backward", time_range=SimpleNamespace(start=10, end=20))
    event = SimpleNamespace(name="aten::_scaled_mm", cpu_parent=None, time_range=SimpleNamespace(start=11, end=17),
                            input_shapes=[[128, 256], [256, 1024]], input_dtypes=["Float8_e5m2", "Float8_e4m3fn"])
    assert check._typed_products(SimpleNamespace(events=lambda: [phase, event]), 0)[0] == [_profile()[2]]


def test_ordinary_weight_conversion_never_proves_wrapper_lineage(monkeypatch):
    check = _driver(monkeypatch)
    original = {name: {"type": "Parameter", "id": i, "shape": list(shape), "stride": [shape[1], 1],
                       "dtype": "torch.float32", "local": "Parameter", "backing": "torch.float32"}
                for i, (name, shape) in enumerate(check.SHAPES.items())}
    check.check_lineage([original, original, original], "native")
    converted = {n: {**m, "id": m["id"] + 2, "type": check.WRAPPER, "local": check.WRAPPER}
                 for n, m in original.items()}
    final = {n: {**m, "id": m["id"] + 2, "type": "DTensor"} for n, m in converted.items()}
    check.check_lineage([original, converted, final], "gather")
    for case, stages in (("gather", [original, original, final]), ("gather", [original, converted, converted]),
                         ("native", [original, converted, final])):
        with pytest.raises(AssertionError):
            check.check_lineage(stages, case)


def test_fp8_gather_requires_local_wrapper_payload_and_observation(monkeypatch):
    check = _driver(monkeypatch)
    gathered = _observation(True)
    check.check_observation(gathered, "gather", True)
    for name in gathered["weights"]:
        for key in gathered["weights"][name]:
            broken = deepcopy(gathered)
            broken["weights"][name][key] = None
            with pytest.raises(AssertionError):
                check.check_observation(broken, "gather", True)
    for field in range(3):
        broken = deepcopy(gathered)
        broken["gathers"][1][field] = None
        with pytest.raises(AssertionError):
            check.check_observation(broken, "gather", True)
    plain = _observation(False)
    check.check_observation(plain, "plain-gather", True)
    with pytest.raises(AssertionError):
        check.check_observation(plain, "gather", True)
    check.check_observation(gathered, "gather", True)


def test_gathered_bytes_and_scale_must_reach_each_weight_product(monkeypatch):
    check = _driver(monkeypatch)
    gathered = _observation(True)
    check.check_observation(gathered, "gather", True)
    for name in gathered["weights"]:
        for i in (0, 1):
            for field in ("payload", "scale", "phase"):
                broken = deepcopy(gathered)
                broken["weights"][name]["mm"][i][field] = False
                with pytest.raises(AssertionError):
                    check.check_observation(broken, "gather", True)
        missing = deepcopy(gathered)
        del missing["weights"][name]["mm"]
        with pytest.raises(AssertionError):
            check.check_observation(missing, "gather", True)


def test_diagnostic_checks_the_weight_and_reciprocal_scale_at_scaled_mm(monkeypatch):
    check = _driver(monkeypatch)
    monkeypatch.setattr(check, "backing", lambda t: t)
    monkeypatch.setattr(check, "SHAPES", {"up.weight": (32, 16)})
    monkeypatch.setitem(sys.modules, "torchao.float8", SimpleNamespace(Float8TrainingTensor=SimpleNamespace))

    class Wrapper:
        def fsdp_pre_all_gather(self, mesh):
            return (self.detach().to(torch.float8_e4m3fn),), (torch.tensor(4.),)

        def fsdp_post_all_gather(self, outputs, metadata, param_dtype, *, out=None):
            return SimpleNamespace(_data=outputs[0], _scale=metadata[0]), outputs

    # Observe the operands at the native API without requiring a CPU FP8 kernel.
    def scaled_mm(a, b, *, scale_a, scale_b):
        return a.float() @ b.float()

    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    p = torch.nn.Parameter(torch.ones(16, 16))
    params = {"up.weight": p}
    opt = torch.optim.Adam([p])
    for fault in ("none", "payload", "scale"):
        with _observation_window(check, params, opt, params, params, Wrapper, None) as seen:
            for phase in ("forward", "backward"):
                payload, meta = Wrapper.fsdp_pre_all_gather(p, None)
                packed = torch.cat([payload[0].float()] * 2).to(torch.float8_e4m3fn)
                weight, _ = Wrapper.fsdp_post_all_gather(p, (packed,), meta, p.dtype)
                data = weight._data if fault != "payload" else torch.zeros_like(weight._data)
                # The input-gradient multiply repacks the row-major weight into a column-major operand.
                b = data.t() if phase == "forward" else data.t().contiguous().t()
                scale = weight._scale.reciprocal() if fault != "scale" else weight._scale
                dtype = torch.float8_e4m3fn if phase == "forward" else torch.float8_e5m2
                a = torch.ones(128, b.shape[0]).to(dtype)
                torch._scaled_mm(a, b, scale_a=torch.tensor(1.), scale_b=scale)
        assert torch._scaled_mm is scaled_mm
        assert seen["weights"]["up.weight"].get("mm") == [
            {"phase": phase, "payload": fault != "payload", "scale": fault != "scale"}
            for phase in ("forward", "backward")]


def test_fp8_capture_matches_local_oracle(monkeypatch):
    check = _driver(monkeypatch)
    torch.manual_seed(42)
    model = torch.nn.Sequential(OrderedDict(
        up=torch.nn.Linear(4, 8, bias=False), down=torch.nn.Linear(8, 2, bias=False)))
    opt = torch.optim.Adam(model.parameters(), lr=0.001, foreach=True)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, layers=["up", "down"], weights=1, grads=True, updates=True) as session:
        for step in range(2):
            opt.zero_grad()
            before = {n: p.detach().clone() for n, p in model.named_parameters()}
            up = model.up(torch.randn(8, 4))
            down = model.down(torch.nn.functional.gelu(up))
            loss = down.square().mean()
            loss.backward()
            session.record_training_loss(loss)
            opt.step()
    snapshot = {"loss": loss.detach(), "layers": {"up": up.detach(), "down": down.detach()}, "weights": {
        n: {"before": before[n], "after": p.detach(), "grad": p.grad, **opt.state[p]}
        for n, p in model.named_parameters()}}
    row = sink.records[-1]
    check.check_metrics(row, snapshot)
    for key in ("grad_norms", "weight_norms", "update_rms", "layers", "training_loss"):
        with pytest.raises(AssertionError):
            check.check_metrics({**row, key: {}}, snapshot)
    for key in ("before", "after", "grad", "exp_avg", "exp_avg_sq", "step"):
        broken = deepcopy(snapshot)
        broken["weights"]["up.weight"][key].add_(1)
        with pytest.raises(AssertionError):
            check.check_metrics(row, broken)
    for key in ("mean", "std", "abs_max", "zero_frac"):
        broken = deepcopy(row)
        broken["layers"]["up"][key] += 1
        with pytest.raises(AssertionError):
            check.check_metrics(broken, snapshot)
    fault = deepcopy(row)
    del fault["weight_norms"]["up.weight"]
    fault["weights_not_read"] = {"up.weight": "weight norm reduction raised NotImplementedError"}
    check.check_metrics(fault, snapshot, refused="up.weight")
    with pytest.raises(AssertionError):
        check.check_metrics(fault, snapshot)


def test_fp8_capture_adds_no_sync_or_compile(monkeypatch, tmp_path):
    check = _driver(monkeypatch)
    path = tmp_path / "trace.sqlite"
    _trace(path)
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (620,635,?,3,99)", ((7 << 24) + 19,))
    assert check.trace_steps(path, rank=0)[0]["waits"]
    steps = [{"waits": [], "collectives": [], "breaks": 0, "recompiles": 0, "entries": 1,
              "graphs": int(i == 0), "cudagraph_skips": 0, "warnings": []} for i in range(10)]
    check.check_overhead(steps, deepcopy(steps), "inductor")
    for i in (0, 9):
        for key, value in steps[i].items():
            broken = deepcopy(steps)
            broken[i][key] = ["added"] if isinstance(value, list) else value + 1
            with pytest.raises(AssertionError):
                check.check_overhead(steps, broken, "inductor")
    missing = [{**step, "entries": 0} for step in steps]
    with pytest.raises(AssertionError):
        check.check_overhead(missing, missing, "inductor")
    with pytest.raises(AssertionError):
        check.check_overhead(steps[:-1], steps[:-1], "inductor")


def test_fp8_check_imports_without_the_hardware_stack():
    import subprocess

    subprocess.run([sys.executable, "-S", "-c", "import fp8_check"], cwd=EXAMPLES, check=True)


def test_profiler_type_names_require_the_exact_format(monkeypatch):
    check = _driver(monkeypatch)
    profile = _profile()
    for event in profile:
        event["types"] = ["c10::" + name for name in event["types"]]
    trace = {"products": [{**event, "kernel": "native_gemm", "correlation": i}
                          for i, event in enumerate(profile)]}
    check.check_products(trace, profile)
    profile[0]["types"][0] += "uz"
    with pytest.raises(AssertionError):
        check.check_products(trace, profile)


def test_require_gather_never_counts_a_missing_trace_as_the_deliberate_break(monkeypatch, tmp_path):
    import subprocess

    _driver(monkeypatch)
    done = subprocess.run([sys.executable, str(EXAMPLES / "fp8_check.py"), "require-gather", "--root",
                           str(tmp_path / "plain-gather")], capture_output=True, check=False)
    assert done.returncode == 1 and b"result.json" in done.stderr


def test_diagnostic_identifies_actual_operands_and_restores_observers(monkeypatch):
    from tensorquill import capture, capture_updates

    check = _driver(monkeypatch)
    monkeypatch.setattr(check, "backing", lambda x: x)
    model = torch.nn.Sequential(OrderedDict(
        up=torch.nn.Linear(4, 8, bias=False), down=torch.nn.Linear(8, 2, bias=False)))
    params = dict(model.named_parameters())
    opt = torch.optim.Adam(params.values())
    sink = tq.MemorySink()
    hooks = capture._foreach_norm, capture_updates.UpdateTracker.read_step, torch.div, torch.sqrt
    with (tq.init(model, sink=sink, layers=(), weights=1, updates=True),
          _observation_window(check, params, opt, params, params, None, None) as seen):
        model(torch.ones(4, 4)).square().mean().backward()
        opt.step()
    assert hooks == (capture._foreach_norm, capture_updates.UpdateTracker.read_step, torch.div, torch.sqrt)
    for name, p in params.items():
        for key in ("norm", "grad", "exp_avg", "exp_avg_sq"):
            assert seen["weights"][name][key] == ["Tensor", list(p.shape), "float32"]
    assert sink.records[0]["update_rms"].keys() == params.keys()


def test_fp8_completion_requires_one_attempt_and_a_clean_drain(monkeypatch, tmp_path):
    check = _driver(monkeypatch)
    path = tmp_path / "capture.jsonl"
    with tq.init(torch.nn.Linear(1, 1), auto_step=False, layers=(), run_id="fp8-native-eager",
                 sink=tq.JsonlSink(path)) as session:
        for _ in range(10):
            session.step()
    rows = check.capture_rows(path, 0, "native", "eager")
    assert len(rows) == 10
    marker = path.with_suffix(".end.json")
    original = json.loads(marker.read_text())
    for key, value in (("rank", 1), ("run_id", "wrong"), ("attempt", 100), ("outcome", "raised"),
                       ("last_step", 8), ("records_bytes", 0)):
        marker.write_text(json.dumps({**original, key: value}))
        with pytest.raises(AssertionError):
            check.capture_rows(path, 0, "native", "eager")


def _rank(check, rank):
    value = 3. if rank == 0 else 4.
    params = {n: {"ranks": [0, 1], "local": m * k // 2, "whole": m * k} for n, (m, k) in check.SHAPES.items()}
    rows = [{"grad_norms": dict.fromkeys(params, value), "weight_norms": dict.fromkeys(params, value)}
            for _ in range(10)]
    rows[0]["slices"] = {"rank": rank, "launch": "same", "params": params}
    snapshots = [{"weights": {name: {"after": torch.tensor([value]), "grad": torch.tensor([value])}
                              for name in params}} for _ in range(10)]
    return rows, snapshots


def test_missing_or_refused_shards_never_supply_a_whole_weight(monkeypatch):
    check = _driver(monkeypatch)
    left, right = _rank(check, 0), _rank(check, 1)
    check.check_whole([left, right])
    with pytest.raises(AssertionError):
        check.check_whole([left])
    with pytest.raises(AssertionError):
        check.check_whole([right, right])
    right[0][3]["weights_not_read"] = {"up.weight": "not supported"}
    with pytest.raises(AssertionError):
        check.check_whole([left, right])


@pytest.mark.parametrize("failure", ["lineage", "compile", "interrupt", "completion"])
def test_failed_device_run_always_releases_its_resources(monkeypatch, tmp_path, failure):
    from torch.distributed import device_mesh, fsdp

    check = _driver(monkeypatch)
    calls = []
    args = SimpleNamespace(case="gather", mode="inductor", capture="on", run="clean", fault=None, out=tmp_path)
    for key, value in (("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "2"),
                       ("TORCHINDUCTOR_CACHE_DIR", ""), ("TRITON_CACHE_DIR", "")):
        monkeypatch.setenv(key, value)

    def fail_at(point):
        if point == failure:
            raise KeyboardInterrupt(point) if point == "interrupt" else AssertionError(point)

    def start(*args, **kwargs):
        calls.append("open")
        return SimpleNamespace(close=lambda: calls.append("close"), pinned_flush=False, writer_error=None)

    # Stop on the requested edge of the real driver. No model execution or device access.
    monkeypatch.setattr(check, "_environment", lambda: {"gpu": "NVIDIA H200"})
    monkeypatch.setattr(check, "check_lineage", lambda *a: fail_at("lineage"))
    monkeypatch.setattr(torch.cuda, "set_device", lambda *a: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range", nullcontext)
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_sync_debug_mode", lambda mode: calls.append(mode))
    monkeypatch.setattr(torch.autograd.profiler, "emit_nvtx", lambda **kw: nullcontext())
    monkeypatch.setattr(torch.distributed, "init_process_group", lambda *a, **kw: calls.append("init"))
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: calls.append("destroy"))
    monkeypatch.setattr(device_mesh, "init_device_mesh", lambda *a: None)
    monkeypatch.setattr(fsdp, "fully_shard", lambda *a, **kw: None)
    monkeypatch.setattr(torch.nn, "Linear", torch.nn.Identity)
    monkeypatch.setattr(torch.nn.Module, "compile", lambda *a, **kw: fail_at("compile"))
    monkeypatch.setitem(sys.modules, "torchao.float8", SimpleNamespace(
        Float8LinearConfig=SimpleNamespace, _inductor_patch=None, convert_to_float8_training=lambda model, **kw: model))
    monkeypatch.setitem(sys.modules, "torchao.float8.float8_linear", SimpleNamespace(Float8Linear=torch.nn.Identity))
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(torch, "Generator", lambda **kw: SimpleNamespace(manual_seed=lambda seed: None))
    monkeypatch.setattr(torch, "randn", lambda *a, **kw: None)
    monkeypatch.setattr(torch.optim, "Adam", lambda *a, **kw: SimpleNamespace(
        zero_grad=lambda **kw: fail_at("interrupt")))
    monkeypatch.setattr(tq, "JsonlSink", lambda path: None)
    monkeypatch.setattr(tq, "init", start)
    if failure == "completion":
        monkeypatch.setattr(check, "STEPS", 0)  # force the post-drain pinned-transfer assertion
    error = KeyboardInterrupt if failure == "interrupt" else AssertionError
    with pytest.raises(error, match=failure if failure != "completion" else None):
        check._run(args, None)
    expected = ["init"]
    if failure != "lineage":
        expected.append("open")
        if failure != "compile":
            expected.extend(["warn", 0])
        expected.append("close")
    assert calls == [*expected, "destroy"]
    assert not (tmp_path / "rank0/result.json").exists()


def test_only_a_complete_two_rank_control_can_return_the_gather_rejection(monkeypatch, tmp_path):
    check = _driver(monkeypatch)
    trace = tmp_path / "trace.sqlite"
    _trace(trace)
    step = check.trace_steps(trace, rank=0)[0]
    step.update(breaks=0, recompiles=0, graphs=0, cudagraph_skips=0, warnings=[])
    root = tmp_path / "eager" / "plain-gather"
    devices = {case: ["H200", "H200"] for case in ("gather", "plain-gather")}
    calls = []

    def load(directory, rank, case, capture, run):
        assert directory == root.parent / case / capture / run
        calls.append((case, rank, capture, run))
        data = {"steps": [step if run == "clean" else {"typed": _profile()} for _ in range(10)],
                "environment": {"gpu": devices[case][rank]}, "patched": True, "mode": "eager",
                "observations": [_observation(case == "gather") for _ in range(10)]}
        data["rows"], snapshots = _rank(check, rank)
        return data, snapshots

    monkeypatch.setattr(check, "_load", load)
    monkeypatch.setattr(sys, "argv", ["fp8_check.py", "require-gather", "--root", str(root)])
    assert check.main() == 3
    for case in ("plain-gather", "gather"):
        assert [call[1:] for call in calls if call[0] == case] == [
            (rank, arm, run) for rank in (0, 1) for arm in ("off", "repeat-off", "on")
            for run in ("clean", "diagnostic")]
    with monkeypatch.context() as broken:
        broken.setattr(check, "has_gather_wrapper", lambda observation: True)
        with pytest.raises(AssertionError, match="ordinary"):
            check.main()

        def unrelated(observation):
            raise AssertionError("unrelated failure")

        broken.setattr(check, "has_gather_wrapper", unrelated)
        with pytest.raises(AssertionError, match="unrelated failure"):
            check.main()
    assert check.main() == 3
    devices["gather"][1] = "L40S"
    with pytest.raises(AssertionError):  # mixed pair
        check.main()
    devices["gather"][0] = "L40S"
    with pytest.raises(AssertionError):  # paired against a different GPU model
        check.main()
    devices["plain-gather"] = ["L40S", "L40S"]
    assert check.main() == 3
    step["products"].pop()
    with pytest.raises(AssertionError):
        check.main()


@contextmanager
def _observation_window(driver, params, optimizer, original, converted, wrapper, refused, mode="eager"):
    """Inspect actual reductions in the diagnostic process only. Never extract a device value."""
    from tensorquill import capture, capture_updates

    def dtype(t):
        return str(t.dtype).removeprefix("torch.")

    def describe(t):
        return [type(t).__name__, list(t.shape), dtype(driver.backing(t))]

    def key(t):
        return driver.backing(t).data_ptr(), tuple(t.shape)

    weights, names, gathers = {}, {}, []
    with torch.no_grad():
        for name, param in params.items():
            tensor = driver.local(param)
            names[key(tensor)] = name
            placement = None
            if hasattr(param, "placements"):
                shard, = param.placements
                assert shard.is_shard()
                placement = f"Shard({shard.dim})"
            weights[name] = {
                "converted": type(converted[name]).__name__, "replaced": original[name] is not converted[name],
                "placement": placement, "local": describe(tensor), "pre": [], "post": [], "mm": [], "dispatch": [],
                "same_parameter": any(p is param for g in optimizer.param_groups for p in g["params"]),
            }
    assert len(names) == len(params)

    reduce = capture._foreach_norm

    def norm(items, dtype):
        from torch.utils._pytree import tree_leaves

        gradients = {key(driver.local(p.grad)): name for name, p in params.items() if p.grad is not None}
        selected = []
        for t in items:
            token = key(t)
            if token in names:
                selected.append(names[token])
                weights[names[token]]["norm"] = describe(t)
            elif token in gradients:
                weights[gradients[token]]["grad"] = describe(t)
        if refused in selected:
            raise NotImplementedError("diagnostic refusal")
        if not wrapper or not selected:
            return reduce(items, dtype)

        dispatch = wrapper.__torch_dispatch__

        @classmethod
        def observed(cls, func, types, args=(), kwargs=None):
            result = dispatch(func, types, args, kwargs)
            if "norm" in str(func):
                for t in tree_leaves((args, kwargs)):
                    if isinstance(t, cls):
                        weights[names[key(t)]]["dispatch"].append(str(func))
            return result

        with patch.object(wrapper, "__torch_dispatch__", observed):
            return reduce(items, dtype)

    read_step = capture_updates.UpdateTracker.read_step

    @wraps(read_step)
    def read(tracker, opt, *args, **kwargs):
        def witness(operation, field):
            moments = {key(driver.local(opt.state[p][field])): n for n, p in params.items()}

            def measured(t, *a, **kw):
                result = operation(t, *a, **kw)
                if isinstance(t, torch.Tensor) and key(t) in moments:
                    weights[moments[key(t)]][field] = describe(t)
                return result
            return measured

        with patch.object(torch, "sqrt", witness(torch.sqrt, "exp_avg_sq")), \
                patch.object(torch, "div", witness(torch.div, "exp_avg")):
            return read_step(tracker, opt, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(capture, "_foreach_norm", norm))
        stack.enter_context(patch.object(capture_updates.UpdateTracker, "read_step", read))
        if any(p["placement"] for p in weights.values()):
            import torch.distributed as dist

            gather = dist.all_gather_single

            @wraps(gather)
            def measured(output_tensor, input_tensor, *args, **kwargs):
                result = gather(output_tensor, input_tensor, *args, **kwargs)
                assert input_tensor.dtype == output_tensor.dtype
                gathers.append([dtype(input_tensor), input_tensor.nbytes, output_tensor.nbytes])
                return result

            stack.enter_context(patch.object(dist, "all_gather_single", measured))
        if wrapper:
            from torchao.float8 import Float8TrainingTensor

            pre, post = wrapper.fsdp_pre_all_gather, wrapper.fsdp_post_all_gather
            pending = {}

            @wraps(pre)
            def prepare(t, mesh):
                payload, metadata = pre(t, mesh)
                data, = payload
                weights[names[key(t)]]["pre"].append(dtype(data))
                return payload, metadata

            @wraps(post)
            def finish(t, outputs, metadata, param_dtype, *, out=None):
                result = post(t, outputs, metadata, param_dtype, out=out)
                result_tensor = out if out is not None else result[0]
                assert isinstance(result_tensor, Float8TrainingTensor)
                assert key(result_tensor._data) == key(outputs[0])
                assert key(result_tensor._scale) == key(metadata[0])
                name = names[key(t)]
                seen = weights[name]
                phase = "forward" if not seen["post"] else "backward"
                seen["post"].append(dtype(result_tensor._data))
                shape = driver.SHAPES[name]
                assert tuple(result_tensor._data.shape) == shape
                pending[shape[::-1] if phase == "forward" else shape] = (
                    seen, phase, result_tensor._data, result_tensor._scale)
                return result

            # Inductor emits an external _scaled_mm call. Observe its runtime arguments
            # outside tracing, without replacing the operator being compiled.
            if mode == "inductor":
                from torch._inductor.select_algorithm import extern_kernels as kernels
            else:
                kernels = torch
            scaled_mm = kernels._scaled_mm

            @wraps(scaled_mm)
            def product(a, b, *args, **kwargs):
                result = scaled_mm(a, b, *args, **kwargs)
                pair = pending.pop(tuple(b.shape), None)
                if pair is not None:
                    seen, phase, data, scale = pair
                    scale_b = kwargs["scale_b"] if "scale_b" in kwargs else args[1]
                    # Forward uses the transposed view. For input gradients TorchAO
                    # may repack it, so compare the actual bytes in logical order.
                    expected = data.t() if phase == "forward" else data
                    payload = (b.view(torch.uint8) == expected.view(torch.uint8)).all()
                    if phase == "forward" and key(b) != key(expected):
                        payload = False
                    seen["mm"].append({"phase": phase, "payload": payload,
                                       "scale": (scale_b == scale.reciprocal()).all()})
                return result

            stack.enter_context(patch.object(kernels, "_scaled_mm", product))
            stack.enter_context(patch.object(wrapper, "fsdp_pre_all_gather", prepare))
            stack.enter_context(patch.object(wrapper, "fsdp_post_all_gather", finish))
        yield {"weights": weights, "gathers": gathers}


def _observe(params, opt, before, converted, step, rank, fault, mode):
    import fp8_check
    from torchao.float8.fsdp_utils import WeightWithDynamicFloat8CastTensor

    refused = "up.weight" if fault and rank == 1 and step == 3 else None
    wrapper = WeightWithDynamicFloat8CastTensor if any(before[n] is not converted[n] for n in params) else None
    return _observation_window(fp8_check, params, opt, before, converted, wrapper, refused, mode)


if __name__ == "__main__":
    sys.path.insert(0, str(EXAMPLES))
    import fp8_check

    sys.exit(fp8_check.main(_observe))
