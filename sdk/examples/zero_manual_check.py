"""Check manual update observations on two DeepSpeed ranks. See FRAMEWORK_CHECKS.md."""

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import sys

import torch

import tensorquill as tq


PLAN = dict(microbatches=2, tail="flush", rows=4, updates=6, scope="rank")
WITHHELD = "optimizer outcome withheld from the observer"
STEPS = {"save": range(4), "resume": range(4, 6)}


def _release(engine, owns_group):
    def cleanup(destroy):
        prior = sys.exception()
        try:
            destroy()
        except Exception as error:
            if prior is None:
                raise
            prior.add_note(f"Cleanup also failed ({tq.brief_error(error)})")

    try:
        if engine is not None:
            cleanup(engine.destroy)
    finally:
        if owns_group and torch.distributed.is_initialized():
            cleanup(torch.distributed.destroy_process_group)


def initialize(stage, device):
    import deepspeed
    from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer

    cuda = device == "cuda"
    assert deepspeed.__git_hash__ == "892ed83e4" and deepspeed.__version__.startswith("0.20.1+")
    builds = ("2.15.0+cu130",) if cuda else ("2.15.0", "2.15.0+cpu")
    assert str(torch.__version__) in builds, f"Expected torch {builds} for {device}, got {torch.__version__}"
    assert int(os.environ["WORLD_SIZE"]) == 2
    torch.manual_seed(11)
    model = torch.nn.Linear(4, 1, bias=False)
    torch.nn.init.constant_(model.weight, 0.25)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0, foreach=False, fused=False)
    config = dict(
        train_micro_batch_size_per_gpu=2, managed_gradient_accumulation=True,
        gradient_accumulation_steps=2, gradient_allreduce_op="mean", gradient_clipping=1.0,
        zero_optimization=dict(stage=stage, overlap_comm=False, contiguous_gradients=True,
                               parameter_alignment=False, compute_grad_norm=True),
        fp16=dict(enabled=cuda, loss_scale=0, initial_scale_power=8, hysteresis=1,
                  loss_scale_window=1000, min_loss_scale=1),
        scheduler=dict(type="WarmupLR", params=dict(warmup_type="linear", warmup_num_steps=10,
                                                      warmup_min_lr=0.0001, warmup_max_lr=0.001)),
    )
    owns_group = not torch.distributed.is_initialized()
    engine = None
    try:
        engine, zero, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
        assert type(zero) is DeepSpeedZeroOptimizer and zero.optimizer is optimizer
        assert engine.zero_optimization_stage() == stage and zero.partition_gradients is (stage == 2)
        assert engine.managed_gradient_accumulation() and engine.gradient_accumulation_steps() == 2
        assert engine.gradient_average and zero.compute_grad_norm and not zero.cpu_offload
        assert not zero.overlap_comm and zero.contiguous_gradients and not engine.zero_parameter_alignment()
        assert zero.clip_grad == 1.0 and zero.dynamic_loss_scale == cuda
        assert engine.device.type == device and model.weight.dtype == (torch.float16 if cuda else torch.float32)
        assert torch.distributed.get_backend() == ("nccl" if cuda else "gloo")
        assert torch.distributed.get_world_size(zero.dp_process_group) == 2
        group, = optimizer.param_groups
        master, = group["params"]
        assert master is not model.weight and master.shape == (2,) and master.dtype == torch.float32
        return engine
    except BaseException:
        _release(engine, owns_group)
        raise


def _snapshot(rate):
    """The scheduler fills a tensor rate in place, so copy it on its own device. One element becomes a scalar."""
    return rate.detach().squeeze().clone() if isinstance(rate, torch.Tensor) else rate


def _state(engine):
    """Clone on the source device. Only serialize once the measured part has ended."""
    opt = engine.optimizer.optimizer
    master, = opt.param_groups[0]["params"]
    state = opt.state.get(master, {})
    return dict(global_steps=engine.global_steps, micro_steps=engine.micro_steps,
                skipped_steps=engine.skipped_steps, scale=engine.optimizer.loss_scale,
                iteration=engine.lr_scheduler.last_batch_iteration, lr=_snapshot(opt.param_groups[0]["lr"]),
                model=engine.module.weight.detach().flatten().clone(), master=master.detach().clone(),
                **{k: state[k].detach().clone() for k in ("step", "exp_avg", "exp_avg_sq") if k in state})


def _serialize(value):
    if isinstance(value, torch.Tensor):
        return _serialize(value.tolist())
    if isinstance(value, dict):
        return {k: _serialize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serialize(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _read(read):
    try:
        return read()
    except Exception as error:
        tq.warn_safely(f"Engine observation unavailable ({tq.brief_error(error)})")
        return None


def _number(value, name):
    """Judge a tensor by its size and dtype alone. Reading its value could wait for the device."""
    if isinstance(value, torch.Tensor):
        valid = value.numel() == 1 and value.is_floating_point()
    else:
        valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
    if not valid:
        raise ValueError(f"{name} is not one finite, nonnegative number")
    return value


def _norm(value):
    """The session squares a norm, which would hide a minus sign. A negative tensor becomes NaN on its own device."""
    value = _number(value, "gradient norm")
    return value.masked_fill(value < 0, math.nan) if isinstance(value, torch.Tensor) else value


class _CheckedSink(tq.JsonlSink):
    """Judge the values `_number` could not read, on the writer thread, where the session already has them as floats.

    A record leaves out an invalid rate or norm and a warning names its step. The trace keeps what the engine gave.
    """

    def write(self, records):
        for row in records:
            step, rates, norm = row["step"], row.get("lr", []), row.get("clip_grad_norm", 0)
            if _read(lambda: [_number(rate, f"learning rate at step {step}") for rate in rates]) is None:
                del row["lr"]
            if _read(lambda: _number(norm, f"gradient norm at step {step}")) is None:
                del row["clip_grad_norm"]
                row.pop("clip_grad_norm_whole", None)
        super().write(records)


def _record(session, step, count, rates, applied, overflow, norm, withhold):
    if rates is not None:
        rates = _read(lambda: [_number(rate, "learning rate") for rate in rates])
    kwargs = dict(step=step, microbatches=count, lr=rates)
    if withhold:
        session.step(**kwargs, skip_flag_not_read=WITHHELD)
    elif type(applied) is not bool or type(overflow) is not bool:
        session.step(**kwargs, skip_flag_not_read="missing or unreadable optimizer outcome")
    elif applied == overflow:
        session.step(**kwargs, skip_flag_not_read="contradictory optimizer outcome")
    else:
        if applied and norm is not None:
            norm = _read(lambda: _norm(norm))
            if norm is not None:
                session.record_grad_norm(norm, whole=True)
        session.step(**kwargs, skipped=not applied)


def train(engine, rank, case, phase, records):
    """One process per rank and phase. The local AdamW hook witnesses actual applications."""
    enabled = records is not None
    steps = STEPS[phase]
    x = torch.arange(1, 5, device=engine.device, dtype=engine.module.weight.dtype)
    calls = []
    trace = dict(stage=int(engine.zero_optimization_stage()), partition_gradients=engine.optimizer.partition_gradients,
                 rank=rank, case=case, phase=phase, device=engine.device.type, initial=_state(engine), micros=[])
    completed = 0
    with tq.init(engine.module, enabled=enabled, auto_step=False, start_step=engine.global_steps,
                 run_id="zero", sink=_CheckedSink(records) if enabled else None, every=1,
                 grads=False, weights=False, updates=False, heartbeat_seconds=None, stack_seconds=None,
                 batch_plan=PLAN) as session:
        opt = engine.optimizer.optimizer
        with opt.register_step_post_hook(lambda *_: calls.append(True)):
            cuda = engine.device.type == "cuda"
            with torch.cuda.nvtx.range(f"train-{rank}-{phase}") if cuda else nullcontext():
                for t in steps:
                    for micro in range(2):
                        inputs = (x.roll(-t) * (1 + 2 * rank + micro + t)).repeat(2, 1)
                        loss = engine(inputs).float().mean()
                        inject = case == "overflow" and (rank, t, micro) == (1, 2, 1)
                        hook = loss.register_hook(lambda g: torch.full_like(g, math.inf)) if inject else nullcontext()
                        with hook:
                            term = engine.backward(loss)
                        completed += 1
                        session.data(batch_units={"rows": inputs.shape[0]})
                        session.record_training_loss(term, log=True)
                        try:
                            boundary = engine.is_gradient_accumulation_boundary()
                            if type(boundary) is not bool:
                                raise ValueError("Unknown accumulation boundary")
                        except Exception as error:
                            boundary = None
                            session.stop(error)
                        rates = _read(lambda: [_snapshot(rate) for rate in engine.get_lr()])
                        before = [engine.global_steps, engine.micro_steps, engine.skipped_steps]
                        engine.step()
                        applied = overflow = norm = None
                        if boundary is True:
                            applied = _read(lambda: engine.was_step_applied())
                            overflow = _read(lambda: engine.optimizer.overflow)
                            norm = _read(lambda: engine.get_global_grad_norm())
                            # A stopped session counts known boundaries without emitting another record.
                            _record(session, engine.global_steps - 1, completed, rates, applied, overflow, norm,
                                    case == "unread" and t == 2)
                            completed = 0
                        trace["micros"].append(dict(
                            boundary=boundary, before=before, after=_state(engine), calls=len(calls), lr=rates,
                            applied=applied, overflow=overflow, norm=norm, inputs=inputs,
                            loss=term.detach().clone(), forward=loss.detach().clone()))
        if enabled and cuda:
            assert session.pinned_flush, "blocking transfer fallback"
    if enabled and records.exists():
        marker = records.with_suffix(".end.json")
        if marker.exists():
            trace["end"] = json.loads(marker.read_text())
    return _serialize(trace)


def _rate(applied):
    return 0.0001 + 0.0009 * max(0, applied - 1) / 10


def _close(actual, expected, name, *, rtol=1e-6, atol=1e-6):
    assert type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol), (
        f"{name} was {actual}, expected {expected}")


def _integer(actual, expected, name):
    """Python calls 2.0 and 2 equal, and False and 0, so check the type as well."""
    assert type(actual) is int and actual == expected, f"{name} was {actual}, expected {expected}"


def _check_counters(state, micros, applied, skipped):
    expected = dict(global_steps=applied + skipped, micro_steps=micros, skipped_steps=skipped, iteration=applied - 1)
    for name, wanted in expected.items():
        _integer(state[name], wanted, name)


def _check_weights(state, reference, optimizer, rank, cuda):
    local = slice(rank * 2, rank * 2 + 2)
    expected = dict(master=reference[local])
    moments = optimizer.state.get(reference)
    if moments:
        assert state["step"] == moments["step"].item()
        for key in ("exp_avg", "exp_avg_sq"):
            expected[key] = moments[key][local]
    else:
        assert not {"step", "exp_avg", "exp_avg_sq"} & state.keys()
    if cuda:
        projected = reference.half()
        for actual, wanted in zip(state["model"], projected, strict=True):
            neighbor = torch.nextafter(wanted, torch.full_like(wanted, math.copysign(math.inf, actual - wanted.item())))
            assert actual == wanted.item() or actual == neighbor.item(), "model differs by more than one FP16 value"
    else:
        expected["model"] = reference
    for key, tensor in expected.items():
        for value, wanted in zip(state[key], tensor.tolist(), strict=True):
            _close(value, wanted, key, rtol=1e-5)


def _check_trace(traces):
    """Compare to an uninterrupted, unsharded AdamW with analytic, mean-reduced gradients."""
    rank, case = traces[0]["rank"], traces[0]["case"]
    cuda = traces[0]["device"] == "cuda"
    reference = torch.full((4,), 0.25)
    opt = torch.optim.AdamW([reference], lr=0.001, weight_decay=0, foreach=False, fused=False)
    applied = skipped = 0
    previous = None
    norms = []
    for trace in traces:
        start = trace["initial"]
        if previous is not None:
            assert start == dict(previous, micro_steps=0), "restore differs from saved state"
        else:
            assert start["scale"] == (256 if cuda else 1)
            _check_weights(start, reference, opt, rank, cuda)
        _check_counters(start, 0, applied, skipped)
        calls = 0
        previous = start
        steps = STEPS[trace["phase"]]
        assert len(trace["micros"]) == 2 * len(steps)
        for i, micro in enumerate(trace["micros"]):
            t, m = steps[i // 2], i % 2
            boundary = m == 1
            assert micro["boundary"] is boundary
            for value, wanted in zip(micro["before"], (t, i, skipped), strict=True):
                _integer(value, wanted, "before")
            assert micro["lr"] == [previous["lr"]]
            _close(previous["lr"], _rate(applied), "pre-step rate", atol=1e-12)
            direction = [1 + (j + t) % 4 for j in range(4)]
            inputs = [v * (1 + 2 * rank + m + t) for v in direction]
            assert micro["inputs"] == [inputs] * 2
            # The two rows are identical. The linear output rounds before the FP32 mean.
            objective = sum(x * w for x, w in zip(inputs, previous["model"], strict=True))
            if cuda:
                objective = torch.tensor(objective, dtype=torch.float16, device="cpu").item()
            _close(micro["forward"], objective, "linear objective")
            _close(micro["loss"], objective / 2, "scaled objective")
            _close(micro["loss"], micro["forward"] / 2, "backward contribution")
            current = micro["after"]
            skip = case == "overflow" and t == 2
            if not boundary:
                assert all(micro[k] is None for k in ("applied", "overflow", "norm"))
            else:
                assert micro["applied"] is (not skip) and micro["overflow"] is skip
                if skip:
                    assert micro["norm"] == "inf", "missing positive overflow sentinel"
                    skipped += 1
                    norms.append({})  # The reduced gradient is infinite, so there is no finite reference.
                else:
                    norm = (2.5 + t) * math.sqrt(30)
                    _close(micro["norm"], norm, "global norm")
                    norms.append(dict(global_preclip=norm, local_reference=(1.5 + 2 * rank + t) * math.sqrt(30),
                                      shard_reference=(2.5 + t) * math.hypot(*direction[rank * 2:rank * 2 + 2])))
                    opt.param_groups[0]["lr"] = _rate(applied)
                    reference.grad = torch.tensor(direction) * (2.5 + t) / max(1, norm + 1e-6)
                    opt.step()
                    calls += 1
                    applied += 1
            if not boundary or skip:
                for key in ("model", "master", "exp_avg", "exp_avg_sq", "step", "lr"):
                    assert current.get(key) == previous.get(key), f"{key} changed without an update"
            _integer(micro["calls"], calls, "calls")
            _check_counters(current, i + 1, applied, skipped)
            assert current["scale"] == ((128 if skipped else 256) if cuda else 1)
            _close(current["lr"], _rate(applied), "scheduler rate", atol=1e-12)
            _check_weights(current, reference, opt, rank, cuda)
            previous = current
    return norms


def _count(rows, micros):
    attempts = sum(micro["boundary"] is True for micro in micros)
    assert len(rows) == attempts == 6, f"{len(rows)} reports for {attempts} attempts"


def _check_records(path, traces, rows, norms):
    rank, case = traces[0]["rank"], traces[0]["case"]
    micros = [micro for trace in traces for micro in trace["micros"]]
    _count(rows, micros)
    assert rows[0]["attempt"] != rows[4]["attempt"]
    for t, row in enumerate(rows):
        trace = traces[int(t >= 4)]
        end = trace["end"]
        assert end["outcome"] == "closed" and row["run_id"] == end["run_id"] == "zero" and "seq" not in row
        _integer(end["last_step"], STEPS[trace["phase"]][-1], "last_step")
        # Each attempt is checked against the other, so both must be integers.
        _integer(row["attempt"], end["attempt"], "attempt")
        _integer(end["attempt"], row["attempt"], "attempt")
        _integer(row["rank"], rank, "rank")
        _integer(end["rank"], rank, "rank")
        _integer(row["step"], t, "step")
        _integer(row["microbatches"], 2, "microbatches")
        _integer(row["data"]["train_batches"], 2, "train_batches")
        first, last = micros[2 * t:2 * t + 2]
        assert row["lr"] == last["lr"]
        loss = tq.training_loss(row)
        assert loss["contributions"] == 2 and loss["name"] == "train/loss"
        _close(loss["value"], first["loss"] + last["loss"], "training loss")
        assert row["scalars"]["train/loss"] == loss["value"]
        assert not row["grad_norms"] and row["grad_norm"] is None
        assert not {"weight_norms", "optimizer_ownership", "update_rms", "update_not_read"} & row.keys()
        unread = case == "unread" and t == 2
        assert row["step_skipped"] is (unread or not last["applied"])
        assert row.get("step_skipped_not_read") == (WITHHELD if unread else None)
        if last["applied"] and not unread:
            assert row.get("clip_grad_norm_whole") is True, "missing whole norm marker"
            _close(row.get("clip_grad_norm"), norms[t]["global_preclip"], "recorded norm")
        else:
            assert "clip_grad_norm" not in row and "clip_grad_norm_whole" not in row
            norms[t]["not_recorded"] = WITHHELD if unread else "overflow, the engine's infinity is a sentinel"
    lines = path.read_bytes().splitlines(keepends=True)
    for trace in traces:
        # A resumed process only appends, so each marker counts every record through its own phase.
        size = sum(len(line) for line in lines[:STEPS[trace["phase"]].stop])
        _integer(trace["end"]["records_bytes"], size, "records_bytes")
    marker = json.loads(path.with_suffix(".end.json").read_text())
    assert json.dumps(end, sort_keys=True) == json.dumps(marker, sort_keys=True), "end marker differs from its trace"
    evidence = tq.build_evidence(path)
    assert evidence["incidents"] == [], evidence["incidents"]
    plan = evidence["batch_plan"]
    assert plan["plan"] == PLAN and plan["world_size"] == 2
    assert all(c["state"] == "matched" for c in plan["categories"].values())
    observed, counts = plan["observed"], plan["updates"]
    assert (observed["microbatches"], observed["rows"], observed["examples"]) == (12, 24, None)
    assert (counts["before_session"], counts["recorded"], counts["attempted"]) == (4, 6, 6)
    assert (counts["applied"], counts["skipped"], counts["unknown"]) == (
        6 if case == "clean" else 5, int(case == "overflow"), int(case == "unread"))
    gaps = evidence.get("not_checked", [])
    if case == "clean":
        assert not gaps, gaps
    else:
        gap, = gaps
        if case == "overflow":
            assert (gap["check"], gap["step"]) == ("resume_lr", 4), gap
        else:
            assert (gap["check"], gap["first_step"], gap["reason"]) == ("skip_flag", 2, WITHHELD), gap
            assert evidence["run_state"]["state"] == "degraded"
    return dict(rank=rank, updates=counts, observed=observed, not_checked=gaps, norms=norms)


def compare(folder):
    ranks = []
    launches = []
    config = None
    for rank in (0, 1):
        path = folder / f"zero.rank{rank}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        traces = []
        for phase in STEPS:
            off, on = (json.loads((folder / f"{arm}-{phase}-{rank}.json").read_text()) for arm in ("off", "on"))
            held = {key: value for key, value in on.items() if key != "end"}
            assert json.dumps(held, sort_keys=True) == json.dumps(off, sort_keys=True), (
                f"rank {rank} {phase} differs from control")
            assert on["rank"] == rank and on["phase"] == phase
            stage, case, device = on["stage"], on["case"], on["device"]
            assert stage in (1, 2) and on["partition_gradients"] is (stage == 2), "wrong partition mode"
            assert case in ("clean", "overflow", "unread") and device in ("cpu", "cuda")
            if config is None:
                config = stage, case, device
            assert (stage, case, device) == config
            traces.append(on)
        norms = _check_trace(traces)
        ranks.append(_check_records(path, traces, rows, norms))
        # A peer may receive its launch ID asynchronously, after its first record.
        ids = []
        for steps in STEPS.values():
            units = [rows[t]["batch_units"] for t in steps]
            tokens = [u["launch"] for u in units if "launch" in u]
            assert tokens and all(isinstance(token, str) and token.strip() and token == tokens[0]
                                  for token in tokens), "missing or contradictory launch ID"
            ids.append(tokens[0])
        launches.append(ids)
    assert launches[0] == launches[1] and launches[0][0] != launches[0][1], "mixed rank launches"
    limits = {
        "rank_local_norm": "The engine retains a DP total. Local and shard norms are analytic references only.",
        "parameter_gradients": "Disabled. The engine clears or partitions gradients before the manual observation.",
        "optimizer_ownership": "Weight checks disabled. Flat optimizer partitions are copies of model slices.",
        "parameter_updates": "Disabled. A step on a master partition cannot identify individual model updates.",
        "skip_cause": "Only the engine overflow flag is observed. It cannot identify the originating operation.",
        "restart": "Manual position only. Sample order and automatic checkpoint detection are unverified.",
    }
    result = dict(stage=stage, case=case, device=device, ranks=ranks, unavailable=limits)
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"ZeRO-{stage} {case} {device} passed. Two ranks, six attempts each. See {folder / 'result.json'}")


def _worker(stage, device, case, capture, phase, out):
    import deepspeed

    owns_group = not torch.distributed.is_initialized()
    engine = initialize(stage, device)
    try:
        rank = torch.distributed.get_rank()
        checkpoint = str(out / f"{capture}-checkpoint")
        path = out / f"zero.rank{rank}.jsonl"
        trace_path = out / f"{capture}-{phase}-{rank}.json"
        assert not trace_path.exists() and (phase == "resume" or not path.exists())
        if phase == "resume":
            loaded, _ = engine.load_checkpoint(checkpoint, tag="four")
            assert loaded and engine.global_steps == 4 and engine.skipped_steps == int(case == "overflow")
        trace = train(engine, rank, case, phase, path if capture == "on" else None)
        if phase == "save":
            assert engine.global_steps == 4 and engine.micro_steps == 8
            saved = engine.save_checkpoint(checkpoint, tag="four")
            assert saved, "checkpoint save failed"
        if capture == "off":
            assert not path.exists()
        trace["environment"] = dict(
            python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
            device_name=torch.cuda.get_device_name() if device == "cuda" else "cpu",
            backend=torch.distributed.get_backend(), world=torch.distributed.get_world_size(),
            deepspeed=deepspeed.__version__, git_hash=deepspeed.__git_hash__, source=deepspeed.__file__,
            wrapper=type(engine.optimizer).__name__, dtype=str(engine.module.weight.dtype))
        trace_path.write_text(json.dumps(trace, allow_nan=False))
    finally:
        _release(engine, owns_group)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if not __debug__:
        parser.error("verification needs Python assertions enabled")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--stage", type=int, choices=(1, 2))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--case", choices=("clean", "overflow", "unread"))
    parser.add_argument("--capture", choices=("off", "on"))
    parser.add_argument("--phase", choices=STEPS)
    parser.add_argument("--out", type=Path)
    args = vars(parser.parse_args())
    folder = args.pop("compare")
    if folder:
        compare(folder)
    elif None in args.values():
        parser.error("supply all worker arguments or --compare DIR")
    else:
        _worker(**args)


if __name__ == "__main__":
    main()
