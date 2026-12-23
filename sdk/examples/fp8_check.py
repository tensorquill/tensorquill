"""Manual CUDA check for a plain PyTorch FP8 loop and a separate FSDP all-gather run.

Run one fresh torchrun per case (native, gather, plain-gather), mode (eager,
inductor), and capture setting (off, repeat-off, on). Native uses one rank,
the other cases use two. Each output directory must be new. For example,

    nsys profile --trace=cuda,nvtx,osrt --sample=none -o "$d/trace" \
      python -m torch.distributed.run --standalone --nproc-per-node=2 \
      sdk/examples/fp8_check.py run --case gather --mode eager --capture on --run clean --out "$d"
    nsys export --type sqlite -o "$d/trace.sqlite" "$d/trace.nsys-rep"

Use <mode>/<case>/<capture>/<run> for d, fresh Inductor and Triton caches,
and TORCH_LOGS=graph_breaks,recompiles,cudagraphs,output_code. Repeat with
sdk/tests/test_fp8_check.py and --run diagnostic for operand and payload
observations. Compare with 'compare --root <mode>'. The diagnostic script
also accepts --fault refuse-up-rank1-step3 for a separate eager gather run.
Keep the raw profiles for manual inspection of waits and generated code.
Missing or unrecognized evidence fails the comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import sys
import threading
import warnings
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path

SHAPES = {"up.weight": (1024, 512), "down.weight": (256, 1024)}
CASES = ("native", "gather", "plain-gather")
STEPS = 10
WRAPPER = "WeightWithDynamicFloat8CastTensor"


def trace_steps(path, rank):
    """Join launches to native kernels by process and correlation, including asynchronous launches."""
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        strings = dict(db.execute("SELECT id, value FROM StringIds"))
        ranges = [(start, end, tid, text or strings.get(label, ""))
                  for start, end, tid, text, label in db.execute(
                      "SELECT start, end, globalTid, text, textId FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start")]
        phases = [(start, end, tid, int(m[1]), m[2]) for start, end, tid, text in ranges
                  if (m := re.fullmatch(rf"rank{rank}/(\d+)/(forward|backward|step)", text))]
        threads = {p[2] for p in phases}
        assert len(threads) == 1, ("training threads", rank, threads)
        tid, = threads
        pid = (tid >> 24) << 24  # Nsight stores the thread in the low 24 bits.
        kernels = {}
        for correlation, name in db.execute(
                "SELECT correlationId, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE globalPid=?", (pid,)):
            kernels.setdefault(correlation, []).append(strings[name])
        assert kernels, ("no CUDA kernels", rank)
        # Backward can launch work from an autograd worker in the same process.
        calls = list(db.execute("SELECT start, end, globalTid, nameId, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                                "WHERE globalTid >> 24 = ?", (tid >> 24,)))
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_DRIVER'").fetchone():
            calls.extend(db.execute("SELECT start, end, globalTid, nameId, correlationId FROM CUPTI_ACTIVITY_KIND_DRIVER "
                                    "WHERE globalTid >> 24 = ?", (tid >> 24,)))
        calls.sort()
    result = {}
    joined = set()
    nested = [(a, b, thread, name) for a, b, thread, name in ranges if thread >> 24 == tid >> 24]
    for start, end, _, step, phase in phases:
        row = result.setdefault(step, {"products": [], "waits": [], "collectives": [], "entries": 0, "phases": []})
        row["phases"].append(phase)
        operators = [(a, b, thread, name) for a, b, thread, name in nested if start <= a <= b <= end]
        row["entries"] += sum(name.startswith("Torch-Compiled Region") for _, _, _, name in operators)
        training = {tid}
        if phase == "backward":
            # A background writer can wait during backward without participating in it.
            training.update(t for _, _, t, name in operators if name.startswith(
                ("aten::_scaled_mm", "autograd::engine::evaluate_function", "CompiledFunctionBackward")))
        for a, b, thread, name_id, correlation in calls:
            if not start <= a <= b <= end:
                continue
            api = strings[name_id]
            if thread in training and ("Synchronize" in api or re.match(r"cu(da)?(Memcpy|Memset)(?!.*Async)", api)):
                site = next((name.split(",")[0] for x, y, t, name in reversed(operators)
                             if t == thread and x <= a <= b <= y), phase)
                row["waits"].append([phase, api, site])
            if correlation in joined or correlation not in kernels:
                continue
            joined.add(correlation)
            for kernel in kernels.get(correlation, ()):
                if "nccl" in kernel.lower():
                    row["collectives"].append([phase, kernel])
                if not re.search("gemm|cutlass|mma", kernel, re.IGNORECASE):
                    continue
                for x, y, t, label in reversed(operators):
                    if not (t == thread and x <= a <= b <= y and label.startswith("aten::_scaled_mm")):
                        continue
                    shapes, _ = json.JSONDecoder().raw_decode(label.split("sizes = ", 1)[1])
                    row["products"].append({"phase": phase, "shapes": shapes[:2], "kernel": kernel,
                                            "correlation": correlation})
                    break
    for row in result.values():
        assert row["phases"] == ["forward", "backward", "step"]
    return result


def check_products(trace, profile):
    """The clean run supplies correlated launches. The matched diagnostic supplies actual operand types."""
    expected = []
    for out, width in SHAPES.values():
        expected.extend([("forward", 128, width, out), ("backward", 128, out, width), ("backward", out, 128, width)])

    def product(event):
        (m, k), (other, n) = event["shapes"]
        assert k == other
        return event["phase"], m, k, n

    launches = trace["products"]
    assert len({p["correlation"] for p in launches if p["kernel"]}) == len(expected)
    forward = [p for p in expected if p[0] == "forward"]
    for events in (launches, profile):
        products = list(map(product, events))
        assert products[:2] == forward
        assert Counter(products) == Counter(expected)
    for call in profile:
        a, b = (s.lower().removeprefix("c10::").removeprefix("torch.") for s in call["types"])
        assert b == "float8_e4m3fn"
        assert a == ("float8_e4m3fn" if call["phase"] == "forward" else "float8_e5m2")


def check_lineage(lineage, case):
    before, converted, final = lineage
    assert before.keys() == converted.keys() == final.keys() == SHAPES.keys()
    for name, shape in SHAPES.items():
        for group in lineage:
            meta = group[name]
            assert meta["dtype"] == meta["backing"] == "torch.float32"
            assert meta["shape"] == list(shape) and meta["stride"] == [shape[1], 1]
        assert before[name]["type"] == before[name]["local"] == "Parameter"
        gather = case == "gather"
        assert converted[name]["type"] == converted[name]["local"] == (WRAPPER if gather else "Parameter")
        assert (before[name]["id"] != converted[name]["id"]) == gather
        if case == "native":
            assert final[name] == converted[name]
        else:
            assert final[name]["id"] != converted[name]["id"]
            assert final[name]["type"] == "DTensor" and final[name]["local"] == (WRAPPER if gather else "Tensor")


def has_gather_wrapper(observation):
    """The converted subclass must survive sharding and reach the capture's reduction."""
    return all(w["converted"] == w["local"][0] == w["norm"][0] == WRAPPER and w["dispatch"]
               for w in observation["weights"].values())


def check_observation(data, case, capture, refused=None):
    sharded, gather = case != "native", case == "gather"
    dtype = "float8_e4m3fn" if gather else "float32"
    size = 393216 if gather else 1572864
    assert data["gathers"] == ([[dtype, size, 2 * size]] * 2 if sharded else [])
    assert data["weights"].keys() == SHAPES.keys()
    for name, (out, width) in SHAPES.items():
        seen = data["weights"][name]
        shape = [out // 2 if sharded else out, width]
        assert seen["same_parameter"] is True and seen["replaced"] is gather
        assert seen["converted"] == (WRAPPER if gather else "Parameter")
        assert seen["placement"] == ("Shard(0)" if sharded else None)
        assert seen["local"] == [WRAPPER if gather else ("Tensor" if sharded else "Parameter"), shape, "float32"]
        assert seen["pre"] == seen["post"] == ([dtype, dtype] if gather else [])
        if gather:
            products = seen.get("mm")
            assert products and [p["phase"] for p in products] == ["forward", "backward"]
            assert all(p["payload"] is True and p["scale"] is True for p in products)
        else:
            assert not seen["dispatch"]
        if capture:
            assert seen["norm"] == [WRAPPER if gather else "Tensor", shape, "float32"]
            for key in ("grad", "exp_avg", "exp_avg_sq"):
                meta = seen[key]
                assert meta and meta[0] in ("Tensor", WRAPPER) and meta[1:] == [shape, "float32"]
            if gather and name != refused:
                assert seen["dispatch"] and all("norm" in op for op in seen["dispatch"])
        else:
            assert not any(seen.get(k) for k in ("norm", "grad", "exp_avg", "exp_avg_sq", "dispatch"))


def check_metrics(row, snapshot, refused=None):
    import tensorquill as tq

    def close(actual, expected, atol=1e-7):
        assert math.isfinite(actual) and math.isclose(actual, float(expected), rel_tol=1e-5, abs_tol=atol), (
            row["step"], actual, float(expected))

    note = tq.training_loss(row)
    assert note.get("contributions") == 1
    close(note["value"], snapshot["loss"])
    assert row.get("layers", {}).keys() == snapshot["layers"].keys() == {"up", "down"}
    for name, output in snapshot["layers"].items():
        values = output.double()
        stats = row["layers"][name]
        close(stats["mean"], values.mean())
        close(stats["std"], values.std())
        close(stats["abs_max"], values.abs().max())
        assert stats["zero_frac"] == float((values == 0).double().mean())
    assert row.get("grad_norms", {}).keys() == row.get("update_rms", {}).keys() == SHAPES.keys()
    assert row.get("weight_norms", {}).keys() == SHAPES.keys() - {refused}
    assert not any(k in row for k in ("grads_not_read", "update_not_read", "layers_not_read"))
    if refused:
        assert row["weights_not_read"] == {refused: "weight norm reduction raised NotImplementedError"}
    else:
        assert "weights_not_read" not in row
    assert snapshot["weights"].keys() == SHAPES.keys()
    for name, tensors in snapshot["weights"].items():
        t = row["step"] + 1
        assert tensors["step"].item() == t
        after = tensors["after"].double()
        if name != refused:
            close(row["weight_norms"][name], after.norm())
        close(row["grad_norms"][name], tensors["grad"].double().norm())
        m = tensors["exp_avg"].double() / (1 - 0.9 ** t)
        v = tensors["exp_avg_sq"].double() / (1 - 0.999 ** t)
        update = 0.001 * m / (v.sqrt() + 1e-8)
        for delta in (after - tensors["before"].double(), update):
            close(row["update_rms"][name], delta.square().mean().sqrt(), atol=1e-9)


def check_overhead(control, captured, mode):
    assert len(control) == len(captured) == STEPS
    for i, (off, on) in enumerate(zip(control, captured)):
        if mode == "inductor":
            assert off["entries"] > 0 and (i or off["graphs"] > 0)
        else:
            assert off["entries"] == off["graphs"] == 0
        for key in ("waits", "collectives", "breaks", "recompiles", "entries", "graphs", "cudagraph_skips", "warnings"):
            assert on[key] == off[key], (i, key, off[key], on[key])


def local(tensor):
    from torch.distributed.tensor import DTensor

    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def backing(tensor):
    from torchao.float8.fsdp_utils import WeightWithDynamicFloat8CastTensor

    return tensor._tensor if isinstance(tensor, WeightWithDynamicFloat8CastTensor) else tensor


def _environment():
    import platform
    from importlib.metadata import version

    assert platform.system() == "Linux" and platform.machine() == "x86_64"
    assert platform.python_version() == "3.12.12"
    versions = {"torch": "2.15.0+cu130", "torchao": "0.18.0", "triton": "3.9.0",
                "numpy": "2.5.5", "pyarrow": "25.0.1"}
    for package, required in versions.items():
        assert version(package) == required, (package, version(package), required)
    import torch
    import torchao

    assert torch.version.cuda == "13.0" and torch.cuda.is_available()
    assert torch.cuda.nccl.version() == (2, 30, 7)
    gpu = torch.cuda.get_device_name()
    assert "H200" in gpu or "L40S" in gpu
    libraries = [str(p.resolve()) for p in Path(torchao.__file__).parent.glob("_C*.so")]
    assert libraries and set(libraries) <= torch.ops.loaded_libraries, "unloaded TorchAO extension"
    return {"versions": versions, "gpu": gpu, "libraries": libraries, "torch": torch.__file__, "ao": torchao.__file__}


def _typed_products(profile, rank):
    steps = [[] for _ in range(STEPS)]
    events = profile.events()
    windows = [event for event in events if event.name.startswith(f"rank{rank}/")]
    products = ("aten::_scaled_mm", "aten::_scaled_mm.out")

    def executed(event):
        # Cold tracing and fake tensor propagation record the same shapes as
        # execution. A dispatch mode can also redispatch inside a real call.
        parent = event.cpu_parent
        while parent is not None:
            if parent.name in ("entire_frame_compile", "backend_compile", "inductor_compile"):
                return False
            if (parent.name == "PythonDispatchMode" and parent.cpu_parent is not None
                    and parent.cpu_parent.name in products):
                return False
            parent = parent.cpu_parent
        return True

    for event in events:
        if event.name not in products or not executed(event):
            continue
        parent, = [w for w in windows if w.time_range.start <= event.time_range.start
                   and event.time_range.end <= w.time_range.end]
        _, step, phase = parent.name.split("/")
        steps[int(step)].append({"phase": phase, "shapes": event.input_shapes[:2],
                                 "types": event.input_dtypes[:2]})
    return steps


def _run(args, observe):
    with ExitStack() as cleanup:
        _run_rank(args, observe, cleanup)


def _run_rank(args, observe, cleanup):
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == (1 if args.case == "native" else 2)
    assert rank == int(os.environ["LOCAL_RANK"]) and 0 <= rank < world
    on, diagnostic = args.capture == "on", args.run == "diagnostic"
    assert diagnostic == (observe is not None)
    if args.fault:
        assert diagnostic and on and args.case == "gather" and args.mode == "eager"
    root = args.out / f"rank{rank}"
    root.mkdir(parents=True)
    for name in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        os.environ[name] = str((root / name).resolve())

    import torch
    import torch.distributed as dist
    from torch._dynamo.utils import counters, guard_failures

    torch.cuda.set_device(rank)
    environment = _environment()
    import tensorquill as tq
    from torchao.float8 import (
        Float8LinearConfig,
        _inductor_patch,
        convert_to_float8_training,
    )
    from torchao.float8.float8_linear import Float8Linear

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = torch.nn.Linear(512, 1024, bias=False, device="cuda")
            self.down = torch.nn.Linear(1024, 256, bias=False, device="cuda")

        def forward(self, x):
            up = self.up(x)
            return up, self.down(torch.nn.functional.gelu(up))

    @torch.no_grad()
    def describe(parameters):
        return {n: {"type": type(p).__name__, "id": id(p), "shape": list(p.shape),
                    "stride": list(p.stride()), "dtype": str(p.dtype),
                    "local": type(local(p)).__name__, "backing": str(backing(local(p)).dtype)}
                for n, p in parameters.items()}

    def counts():
        return {"graphs": counters["stats"]["unique_graphs"], "breaks": sum(counters["graph_break"].values()),
                "recompiles": sum(map(len, guard_failures.values())), "cudagraph_skips": counters["inductor"]["cudagraph_skips"]}

    with torch.cuda.nvtx.range(f"rank{rank}/setup"):
        if world > 1:
            dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
            cleanup.callback(dist.destroy_process_group)
        torch.manual_seed(42)
        model = Model()
        before = dict(model.named_parameters())
        config = Float8LinearConfig(emulate=False, enable_fsdp_float8_all_gather=args.case == "gather")
        model = convert_to_float8_training(model, config=config)
        assert all(isinstance(getattr(model, n), Float8Linear) for n in ("up", "down"))
        converted = dict(model.named_parameters())
        if world > 1:
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import fully_shard

            fully_shard(model, mesh=init_device_mesh("cuda", (2,)), reshard_after_forward=True)
        params = dict(model.named_parameters())
        lineage = [describe(group) for group in (before, converted, params)]
        check_lineage(lineage, args.case)
        opt = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8,
                               weight_decay=0, foreach=True, fused=False, capturable=False)
        generator = torch.Generator(device="cuda").manual_seed(1000 + rank)
        batches = [(torch.randn(128, 512, generator=generator, device="cuda", requires_grad=True),
                    torch.randn(128, 256, generator=generator, device="cuda")) for _ in range(STEPS)]
        path = root / "capture.jsonl"
        session = tq.init(model, enabled=on, layers=["up", "down"], grads=True, weights=1, updates=True, every=4,
                          pinned_flush=True, run_id=f"fp8-{args.case}-{args.mode}", sink=tq.JsonlSink(path) if on else None)
        cleanup.callback(session.close)
        if args.mode == "inductor":
            model.compile(backend="inductor", dynamic=False, mode="default")

    def copy(t):
        return backing(local(t.detach())).detach().clone()

    def phase(i, tag):
        return f"rank{rank}/{i}/{tag}"

    def record(label):
        return torch.profiler.record_function(label) if diagnostic else nullcontext()

    snapshots, steps, observations = [], [], []
    profile = (torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True)
               if diagnostic else torch.autograd.profiler.emit_nvtx(record_shapes=True))
    main_thread = threading.get_ident()
    sync = torch.cuda.get_sync_debug_mode()
    try:
        with warnings.catch_warnings(), profile:
            warnings.simplefilter("always")
            warn = warnings.showwarning

            def report(message, category, filename, lineno, *args, **kwargs):
                if threading.get_ident() == main_thread and steps:
                    steps[-1]["warnings"].append([category.__name__, filename, lineno, str(message)])
                warn(message, category, filename, lineno, *args, **kwargs)

            warnings.showwarning = report
            torch.cuda.set_sync_debug_mode("warn")
            for i, (x, target) in enumerate(batches):
                previous = counts()
                steps.append({"warnings": []})
                context = (observe(params, opt, before, converted, i, rank, args.fault, args.mode)
                           if diagnostic else nullcontext())
                with context as observation:
                    with torch.cuda.nvtx.range(phase(i, "forward")), record(phase(i, "forward")):
                        opt.zero_grad(set_to_none=True)
                        up, down = model(x)
                        loss = (down - target).square().mean()
                    with torch.cuda.nvtx.range(phase(i, "backward")), record(phase(i, "backward")):
                        loss.backward()
                    with torch.cuda.nvtx.range(phase(i, "step")), record(phase(i, "step")):
                        session.record_training_loss(loss)
                        weights = {n: {"before": copy(p), "grad": copy(p.grad)} for n, p in params.items()}
                        opt.step()
                        for n, p in params.items():
                            assert model.get_parameter(n) is p
                            weights[n].update(after=copy(p), **{k: copy(opt.state[p][k])
                                                               for k in ("exp_avg", "exp_avg_sq", "step")})
                        snapshots.append({"x": x.detach(), "target": target, "loss": copy(loss), "dx": copy(x.grad),
                                          "layers": {"up": copy(up), "down": copy(down)}, "weights": weights})
                observations.append(observation)
                steps[-1].update({k: v - previous[k] for k, v in counts().items()})
    finally:
        torch.cuda.set_sync_debug_mode(sync)
        with torch.cuda.nvtx.range(f"rank{rank}/drain"):
            cleanup.close()
    if on:
        assert session.pinned_flush and session.writer_error is None and path.with_suffix(".end.json").is_file()
    else:
        assert not path.exists()
    if diagnostic:
        # Read the diagnostic device comparisons only after the measured window and drain.
        for observation in observations:
            for weight in observation["weights"].values():
                for product in weight["mm"]:
                    for field in ("payload", "scale"):
                        product[field] = bool(product[field])
        profile.export_chrome_trace(str(root / "profile.json"))
        for step, typed in zip(steps, _typed_products(profile, rank)):
            step["typed"] = typed
    torch.save(snapshots, root / "snapshots.pt")
    result = {"rank": rank, "world": world, "case": args.case, "mode": args.mode, "capture": args.capture,
              "run": args.run, "fault": args.fault, "environment": environment, "lineage": lineage,
              "patched": _inductor_patch._PATCHED, "steps": steps, "observations": observations}
    (root / "result.json").write_text(json.dumps(result, indent=2))


def capture_rows(path, rank, case, mode):
    end = json.loads(path.with_suffix(".end.json").read_text())
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert end["outcome"] == "closed" and end["last_step"] == STEPS - 1
    assert end["run_id"] == f"fp8-{case}-{mode}" and end["rank"] == rank
    assert end["records_bytes"] == path.stat().st_size
    assert [r["step"] for r in rows] == list(range(STEPS))
    assert all(r[k] == end[k] for k in ("run_id", "rank", "attempt") for r in rows)
    return rows


def _load(directory, rank, case, capture, run, fault=None):
    import torch

    folder = directory / f"rank{rank}"
    result = json.loads((folder / "result.json").read_text())
    check_lineage(result["lineage"], case)
    assert result["rank"] == rank and result["world"] == (1 if case == "native" else 2)
    assert result["case"] == case and result["capture"] == capture and result["run"] == run and result["fault"] == fault
    assert len(result["steps"]) == len(result["observations"]) == STEPS
    path = folder / "capture.jsonl"
    snapshots = torch.load(folder / "snapshots.pt", map_location="cpu", weights_only=True)
    assert len(snapshots) == STEPS
    for step, snapshot in enumerate(snapshots):
        assert snapshot["x"].shape == (128, 512) and snapshot["target"].shape == (128, 256)
        assert snapshot["dx"].shape == snapshot["x"].shape
        assert all(torch.isfinite(snapshot[k]).all() for k in ("loss", "dx", "x", "target"))
        for name, (out, width) in SHAPES.items():
            tensors = snapshot["weights"][name]
            assert snapshot["layers"][name.split(".")[0]].shape == (128, out)
            for key in ("before", "after", "grad", "exp_avg", "exp_avg_sq"):
                assert tensors[key].shape == (out // result["world"], width)
                assert torch.isfinite(tensors[key]).all()
            assert tensors["step"].item() == step + 1
            assert not torch.equal(tensors["before"], tensors["after"])
    if capture == "on":
        rows = capture_rows(path, rank, case, result["mode"])
        result["rows"] = rows
        for i, (row, snapshot) in enumerate(zip(rows, snapshots)):
            refused = "up.weight" if fault and rank == 1 and i == 3 else None
            check_metrics(row, snapshot, refused)
            if fault and rank == 1 and i in (3, 4):
                assert "up.weight" not in row.get("weights_unchanged", [])
    else:
        assert not path.exists()
    if run == "clean":
        trace = trace_steps(directory / "trace.sqlite", rank)
        assert set(trace) == set(range(STEPS))
        for i, step in enumerate(result["steps"]):
            step.update(trace[i])
            names = [name.lower().replace("_", "") for _, name in step["collectives"]]
            if case == "native":
                assert not names
            else:
                assert sum("allgather" in name for name in names) == 2
                assert any("reducescatter" in name for name in names)
                assert sum("allreduce" in name for name in names) == (4 if case == "gather" else 0)
        (folder / "launches.json").write_text(json.dumps(trace, indent=2))
    else:
        for i, observation in enumerate(result["observations"]):
            refused = "up.weight" if fault and rank == 1 and i == 3 else None
            check_observation(observation, case, capture == "on", refused)
    return result, snapshots


def check_whole(shards):
    """Reconstruct norms offline only after both ranks independently passed."""
    import torch

    assert len(shards) == 2
    launches = set()
    for rank, (records, snapshots) in enumerate(shards):
        assert len(records) == len(snapshots) == STEPS
        labels = [row["slices"] for row in records if row.get("slices", {}).get("launch")]
        assert labels
        for label in labels:
            assert label["rank"] == rank
            launches.add(label["launch"])
            for name, (m, k) in SHAPES.items():
                assert label["params"][name] == {"ranks": [0, 1], "local": m * k // 2, "whole": m * k}
        assert all("weights_not_read" not in row and "grads_not_read" not in row for row in records)
    assert len(launches) == 1
    for i in range(STEPS):
        for name in SHAPES:
            for field, key in (("weight_norms", "after"), ("grad_norms", "grad")):
                reported = math.hypot(*(rows[i][field][name] for rows, _ in shards))
                whole = torch.cat([snapshots[i]["weights"][name][key] for _, snapshots in shards])
                assert math.isclose(reported, whole.double().norm().item(), rel_tol=1e-5, abs_tol=1e-7)


def _compare_case(root, gpu=None):
    import torch

    case = root.name
    assert case in CASES
    ranks = range(1 if case == "native" else 2)
    shards, observed = [], []
    for rank in ranks:
        control = None
        for capture in ("off", "repeat-off", "on"):
            clean, snapshots = _load(root / capture / "clean", rank, case, capture, "clean")
            diagnostic, paired = _load(root / capture / "diagnostic", rank, case, capture, "diagnostic")
            assert clean["mode"] == diagnostic["mode"] == root.parent.name
            if control is None:
                control, reference = clean, snapshots
                if gpu is None:
                    gpu = control["environment"]["gpu"]
                assert control["environment"]["gpu"] == gpu, "GPU model differs across ranks or paired runs"
            for result in (clean, diagnostic):
                assert result["environment"] == control["environment"]
                assert result["patched"] == control["patched"]
            for values in (snapshots, paired):
                torch.testing.assert_close(values, reference, rtol=0, atol=0, equal_nan=False)
            for step, witness in zip(clean["steps"], diagnostic["steps"]):
                check_products(step, witness["typed"])
            check_overhead(control["steps"], clean["steps"], clean["mode"])
            if capture == "on":
                observed.extend(diagnostic["observations"])
        if case != "native":
            shards.append((clean["rows"], snapshots))
    if shards:
        check_whole(shards)
    print(f"{root} passed native scaled products, matched training and capture checks on {len(ranks)} {gpu} rank(s)")
    return observed, gpu


def _compare_refusal(control, fault):
    import torch

    gpus = set()
    for rank in (0, 1):
        baseline, reference = _load(control, rank, "gather", "on", "diagnostic")
        planted, actual = _load(fault, rank, "gather", "on", "diagnostic", "refuse-up-rank1-step3")
        assert planted["mode"] == baseline["mode"] == "eager"
        assert planted["environment"] == baseline["environment"]
        gpus.add(planted["environment"]["gpu"])
        assert len(gpus) == 1, "GPU model differs across ranks"
        torch.testing.assert_close(actual, reference, rtol=0, atol=0, equal_nan=False)
        for i, (row, expected) in enumerate(zip(planted["rows"], baseline["rows"])):
            for key in ("layers", "training_loss", "grad_norms", "grad_norm", "update_rms"):
                assert row[key] == expected[key]
            norms = dict(expected["weight_norms"])
            if rank == 1 and i == 3:
                del norms["up.weight"]
            assert row["weight_norms"] == norms
    print("Only rank 1 step 3 lost the up.weight norm. All paired training values matched.")


def main(observe=None):
    if not __debug__:
        raise RuntimeError("Run the verification with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--case", choices=CASES, required=True)
    run.add_argument("--mode", choices=("eager", "inductor"), required=True)
    run.add_argument("--capture", choices=("off", "repeat-off", "on"), required=True)
    run.add_argument("--run", choices=("diagnostic",) if observe else ("clean",), required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--fault", choices=("refuse-up-rank1-step3",))
    for command in ("compare", "require-gather"):
        commands.add_parser(command).add_argument("--root", type=Path, required=True)
    refusal = commands.add_parser("compare-refusal")
    refusal.add_argument("--control", type=Path, required=True)
    refusal.add_argument("--fault", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        _run(args, observe)
    elif args.command == "compare-refusal":
        _compare_refusal(args.control, args.fault)
    elif args.command == "compare":
        _compare_case(args.root / "native")
        _, gpu = _compare_case(args.root / "gather")
        _compare_case(args.root / "plain-gather", gpu)
    else:
        assert args.root.name in ("plain-gather", "gather")
        gathered, gpu = _compare_case(args.root.with_name("gather"))
        assert all(map(has_gather_wrapper, gathered)), "FP8 wrapper missing from a weight reduction"
        if args.root.name == "plain-gather":
            plain, _ = _compare_case(args.root, gpu)
            assert not any(map(has_gather_wrapper, plain)), "ordinary all-gather accepted as the wrapper case"
            print("Rejected ordinary FP32 all-gather without the weight subclass.", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
