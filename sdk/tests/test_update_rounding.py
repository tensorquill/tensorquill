"""Per-element evidence for a controlled FP32 addition and one low-precision cast."""
import json

import pytest
import torch
from torch import nn

import tensorquill as tq


def _observe(sampler, parameter, delta, *, master=None, attempt=0, applied=True, lr=1., touched=None):
    sampler.before(delta, lr=lr, rounding="nearest_even", attempt=attempt, touched=touched)
    with torch.no_grad():
        if applied:
            if master is None:
                parameter.copy_(parameter.float() + delta)
            else:
                master.add_(delta)
                parameter.copy_(master)
    sampler.after(parameter, master=master, applied=applied, attempt=attempt)


def test_fixed_indices_and_history():
    parameter = nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))
    sampler = tq.UpdateRounding("block.weight", parameter, master=None, samples=4)
    for indices, sign, previous, start in [([1], 1, 3, 3), ([4], 1, 3, 2), ([1, 4], -1, 2, 4), ([0], 1, 4, 4)]:
        delta = torch.zeros(4, 4)
        delta.view(-1)[indices] = sign / 128
        _observe(sampler, parameter, delta)
        report = sampler.report()
        assert report["name"] == "block.weight" and report["layer"] == "block"
        assert report["sampled"] == 4 and report["numel"] == 16
        assert [row["index"] for row in report["samples"]] == [1, 4, 11, 14]
        for key, expected in [("previous", previous), ("start", start)]:
            assert report[key] == {"unchanged": expected, "denominator": 4, "percent": 25 * expected}
        assert report == sampler.report()
        json.dumps(report, allow_nan=False)


def _examples(dtype, device="cpu"):
    h = 2**(-7 if dtype == torch.bfloat16 else -10)
    old = [1, 1, 1, 1+h, 1, 1, 1, -1, 2-h, 2, 0, 1]
    changes = [h/4, h/2, 3*h/4, h/2, -h/8, -h/4, -3*h/8, -h/2, h/2, 3*h/4, h, 0]
    expected = [1, 1, 1+h, 1+2*h, 1, 1, 1-h/2, -1, 2, 2, h, 1]
    return nn.Parameter(torch.tensor(old, dtype=dtype, device=device)), torch.tensor(changes, device=device), expected


def _check_boundaries(report, dtype, master=False):
    old, delta, expected = _examples(dtype)
    h = 2**(-7 if dtype == torch.bfloat16 else -10)
    smallest = 2**(-133 if dtype == torch.bfloat16 else -24)
    gaps = {1: (1-h/2, 1+h), 1+h: (1, 1+2*h), -1: (-1-h, -1+h/2), 2-h: (2-2*h, 2),
            2: (2-h, 2+2*h), 0: (-smallest, smallest)}
    assert report["status"] == "measured", report
    assert report["dtype"] == str(dtype).split(".")[1]
    assert report["requested"] == 64 and report["sampled"] == 12
    assert report["counts"]["master_only" if master else "rounded_away"] == 6
    assert report["counts"]["changed"] == 5
    assert report["counts"]["zero_intent"] == 1
    assert report["start"]["unchanged"] == report["previous"]["unchanged"] == 7
    assert report["percentages"]["changed"] == pytest.approx(500 / 12)
    if not master:
        assert report["direct_nonzero"] == dict(denominator=11, below_spacing=10, below_half=3, ties=5,
                                                 rounded_away=6, percent=pytest.approx(600 / 11))
    for i, row in enumerate(report["samples"]):
        before = float(old.detach()[i])
        change = float(delta[i])
        assert (row["index"], row["initial"], row["old"], row["delta"]) == (i, before, before, change)
        assert row["pre_round"] == before + change
        assert row["stored"] == expected[i] and row["stored_change"] == expected[i] - before
        assert (row["lower"], row["upper"]) == gaps[before]
        assert row["spacing"] == (None if not change else abs(gaps[before][int(change > 0)] - before))
        if master:
            assert row["master_old"] == before and row["master_new"] == before + change
        expected_outcome = "master_only" if master else "rounded_away"
        if i == 11:
            expected_outcome = "zero_intent"
        elif i in (2, 3, 6, 8, 10):
            expected_outcome = "changed"
        assert row["outcome"] == expected_outcome


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_known_rounding_boundaries(dtype):
    parameter, delta, expected = _examples(dtype)
    sampler = tq.UpdateRounding("weight", parameter, master=None)
    _observe(sampler, parameter, delta)
    assert parameter.tolist() == expected
    _check_boundaries(sampler.report(), dtype)


def _adam(dtype, rate, device="cpu", sample=True):
    p = nn.Parameter(torch.ones(2, dtype=dtype, device=device))
    opt = torch.optim.Adam([p], lr=rate, eps=0., betas=(0., 0.), foreach=False, fused=False)
    p.grad = torch.tensor([-1., 1.], device=device, dtype=dtype)
    delta = torch.tensor([rate, -rate], dtype=torch.float32, device=device)
    if sample:
        sampler = tq.UpdateRounding("weight", p, master=None)
        sampler.before(delta, lr=rate, rounding="nearest_even", attempt=0)
    opt.step()
    if sample:
        sampler.after(p, master=None, applied=True, attempt=0)
    return p, sampler if sample else None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("multiple", [0, 1, 3])
def test_single_tensor_adam_first_step(dtype, multiple):
    h = torch.finfo(dtype).eps
    p, sampler = _adam(dtype, multiple*h/4)
    result = sampler.report()
    assert p.tolist() == ([1+h, 1-h] if multiple == 3 else [1, 1])
    assert result["counts"][{0: "zero_lr", 1: "rounded_away", 3: "changed"}[multiple]] == 2
    assert result["direct_nonzero"]["denominator"] == (2 if multiple else 0)
    assert [s["pre_round"] for s in result["samples"]] == [1+multiple*h/4, 1-multiple*h/4]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_applied_skipped_and_master(dtype):
    p, delta, _ = _examples(dtype)
    master = p.detach().float()
    sampler = tq.UpdateRounding("weight", p, master=master)
    _observe(sampler, p, delta, master=master)
    report = sampler.report()
    _check_boundaries(report, dtype, master=True)
    assert report["master_policy"] == "fp32_master" and report["direct_nonzero"]["percent"] is None
    assert report["counts"]["rounded_away"] == 0
    _observe(sampler, p, delta, applied=False, master=master)
    skipped = sampler.report()
    assert skipped["counts"]["skipped"] == 12 and skipped["previous"]["unchanged"] == 12
    assert skipped["direct_nonzero"]["denominator"] == 0
    h = torch.finfo(dtype).eps
    _observe(sampler, p, torch.full_like(delta, h/2), master=master)
    first = sampler.report()["samples"][0]
    assert first["master_old"] == 1+h/4 and first["pre_round"] == 1+3*h/4 and first["stored"] == 1+h


def test_sample_denominators():
    p = nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))
    sampler = tq.UpdateRounding("embedding.weight", p, master=None)
    _observe(sampler, p, torch.tensor([[1/128, 0], [0, 0]]), touched=torch.tensor([[True, True], [False, False]]))
    report = sampler.report()
    assert report["counts"] == dict(untouched=2, zero_intent=1, changed=1, skipped=0, zero_lr=0,
                                    unavailable=0, master_only=0, rounded_away=0)
    assert report["direct_nonzero"]["denominator"] == 1 and report["direct_nonzero"]["percent"] == 0
    assert report["previous"] == dict(unchanged=3, denominator=4, percent=75)


@pytest.mark.parametrize("fault", [
    "missing_delta", "invalid_delta", "unknown_rounding", "unsupported_arithmetic", "invalid_mask",
    "unknown_application", "inconsistent_intent", "nonfinite", "no_finite_spacing", "fp32_absorbed",
    "master_mismatch", "cast_mismatch",
])
def test_unavailable_evidence_has_a_reason(fault):
    dtype = torch.bfloat16
    p = nn.Parameter(torch.ones(2, dtype=dtype))
    if fault == "no_finite_spacing":
        p.detach().fill_(torch.finfo(dtype).max)
    master = torch.full((2,), 3.) if fault == "master_mismatch" else None
    sampler = tq.UpdateRounding("x", p, master=master)
    delta = torch.full((2,), 1/512)
    if fault == "nonfinite":
        delta.fill_(float("nan"))
    if fault == "fp32_absorbed":
        delta.fill_(2**-30)
    mode = {"unknown_rounding": None, "unsupported_arithmetic": "unsupported"}.get(fault, "nearest_even")
    evidence = {"missing_delta": None, "invalid_delta": torch.tensor(.25)}.get(fault, delta)
    sampler.before(evidence, lr=0 if fault == "inconsistent_intent" else 1, rounding=mode, attempt=1,
                   touched=torch.ones(2) if fault == "invalid_mask" else None)
    if master is not None:
        master.add_(delta)
    p.detach().copy_(p.float() + (1. if fault == "cast_mismatch" else delta))
    sampler.after(p, master=master, applied=None if fault == "unknown_application" else True, attempt=1)
    report = sampler.report()
    assert report["status"] == "unavailable" and report["reason"] == fault
    assert report["direct_nonzero"]["percent"] is None and report["counts"]["unavailable"] == 2
    assert all(s["reason"] == fault for s in report["samples"])
    if fault in ("missing_delta", "unknown_rounding"):
        assert report["previous"]["unchanged"] == report["previous"]["denominator"] == 2
    json.dumps(report, allow_nan=False)


def test_partial_evidence_keeps_separate_denominators():
    p = nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
    sampler = tq.UpdateRounding("x", p, master=None)
    _observe(sampler, p, torch.tensor([1/512, float("nan")]))
    report = sampler.report()
    assert report["status"] == "partial" and report["reason"] == "nonfinite"
    assert report["counts"]["unavailable"] == 1 and report["percentages"]["unavailable"] == 50
    assert report["direct_nonzero"]["denominator"] == 1 and report["direct_nonzero"]["percent"] == 100
    assert report["previous"] == dict(unchanged=1, denominator=1, percent=100)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("fault, expected", [
    ("replace", "stale_pair"), ("master", "stale_pair"), ("reload", "version_changed"),
    ("restore", "attempt_changed"), ("extra_write", "version_changed"), ("skip_write", "inconsistent_application"),
    ("unpaired", "unpaired"), ("nested", "unpaired"), ("history", "history_gap"),
])
def test_stale_pairs_are_discarded(fault, expected):
    p = nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
    master = p.detach().float() if fault == "master" else None
    sampler = tq.UpdateRounding("weight", p, master=master)
    change = torch.tensor([1., 0.])
    if fault == "reload":
        p.detach().copy_(p.detach().clone())
    if fault == "history":
        _observe(sampler, p, change)
        p.data[0] = 7  # Simulate an external change that bypasses the version counter.
    if fault != "unpaired":
        sampler.before(change, lr=1, rounding="nearest_even", attempt=0)
    if fault == "nested":
        sampler.before(change, lr=1, rounding="nearest_even", attempt=0)
    if fault == "replace":
        p = nn.Parameter(p.detach().clone())
    if fault == "master":
        assert master is not None
        master = master.clone()
    if fault == "extra_write":
        p.detach().add_(0)
    p.detach().copy_(p.float() + change)
    sampler.after(p, master=master, applied=fault != "skip_write", attempt=int(fault == "restore"))
    report = sampler.report()
    assert report["status"] == "unavailable" and report["reason"] == expected, report
    assert report["samples"] == []
    fresh = tq.UpdateRounding("weight", p, master=None)
    _observe(fresh, p, change, attempt=1)
    assert fresh.report()["start"]["unchanged"] == 1


def test_sampling_does_not_change_training():
    from concurrent.futures import ThreadPoolExecutor
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p, sampler = _adam(torch.float16, 1/4096)
        plain, _ = _adam(torch.float16, 1/4096, sample=False)
        assert torch.equal(p, plain) and torch.equal(p.grad, plain.grad)
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(sampler.report).result()["reason"] == "wrong_owner"
        assert sampler.report()["counts"]["rounded_away"] == 2
        sampler.before(None, lr=1, rounding=None, attempt=0)
        with pytest.raises(RuntimeError, match="training"):
            try:
                raise RuntimeError("training")
            finally:
                sampler.after(p, master=None, applied=None, attempt=0)
        assert sampler.report()["reason"] == "unknown_application"
        assert not p._backward_hooks


@pytest.mark.parametrize("bad, reason", [
    ("name", "invalid_options"), ("samples", "invalid_options"), ("dtype", "unsupported_parameter"),
    ("noncontiguous", "unsupported_parameter"), ("master", "unsupported_master"),
])
def test_binding_failures_do_not_raise(bad, reason):
    p = torch.ones(2, 2, dtype=torch.float32 if bad == "dtype" else torch.float16)
    p = nn.Parameter(p.T if bad == "noncontiguous" else p)
    master = torch.zeros(1) if bad == "master" else None
    sampler = tq.UpdateRounding("" if bad == "name" else "x", p, master=master,
                                samples=1025 if bad == "samples" else 4)
    sampler.before(None, lr=1, rounding=None, attempt=0)
    sampler.after(p, master=master, applied=True, attempt=0)
    assert sampler.report()["reason"] == reason


def test_report_opens_in_the_page_with_its_actual_denominators():
    from pathlib import Path
    import subprocess

    p, delta, _ = _examples(torch.bfloat16)
    sampler = tq.UpdateRounding("block.weight", p, master=None)
    _observe(sampler, p, delta)
    command = """import { roundingLines } from './server/ui/js/logic.js';
import {readFileSync} from 'node:fs';
console.log(roundingLines(JSON.parse(readFileSync(0, 'utf8'))).join('\\n'));"""
    result = subprocess.run(["node", "--input-type=module", "-e", command], cwd=Path(__file__).resolve().parents[2],
                            input=json.dumps(sampler.report(), allow_nan=False), text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert "6 of 11" in result.stdout and "54.55%" in result.stdout
    assert result.stdout.count("7 of 12") == 2
    assert "12 of 12" in result.stdout and "block.weight" in result.stdout


def test_large_parameters_and_delta_are_not_retained():
    import gc
    import weakref

    reports = []
    for n in (65536, 1048576):
        p = nn.Parameter(torch.ones(n, dtype=torch.bfloat16))
        change = torch.zeros(n)
        p_ref, delta_ref = weakref.ref(p), weakref.ref(change)
        sampler = tq.UpdateRounding("x", p, samples=4, master=None)
        _observe(sampler, p, change)
        del change, p
        gc.collect()
        assert p_ref() is None and delta_ref() is None
        report = sampler.report()
        assert len(report["samples"]) == 4
        reports.append(len(json.dumps(report)))
    assert abs(reports[1] - reports[0]) < 32


def test_initial_nan_excludes_only_that_position():
    p = nn.Parameter(torch.tensor([float("nan"), 1.], dtype=torch.float16))
    sampler = tq.UpdateRounding("x", p, master=None)
    _observe(sampler, p, torch.zeros(2))
    report = sampler.report()
    assert report["reason"] == "nonfinite" and report["status"] == "partial"
    assert report["start"]["denominator"] == 1


def test_untrusted_inputs_cannot_change_measurement_metadata():
    p = nn.Parameter(torch.ones(2, dtype=torch.float16))
    sampler = tq.UpdateRounding("x", p, master=None)
    change = torch.full((2,), 1/4096)
    sampler.before(change, lr=1, rounding="nearest_even", attempt=0)
    p.detach().copy_(p.float() + change)
    change.zero_()
    sampler.after(p, master=None, applied=True, attempt=0)
    report = sampler.report()
    assert report["counts"]["rounded_away"] == 2
    report["shape"][0] = 77
    assert sampler.report()["shape"] == [2]


def test_compiled_region_refuses_without_a_break():
    p = nn.Parameter(torch.ones(2, dtype=torch.float16))
    sampler = tq.UpdateRounding("x", p, master=None)
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    def run(x):
        sampler.before(x, lr=1, rounding="nearest_even", attempt=0)
        return x + 1

    compiled = torch.compile(run, fullgraph=True, backend=backend)
    for _ in range(3):
        assert torch.equal(compiled(torch.ones(2)), torch.full((2,), 2.))
    assert sampler.report()["reason"] == "unsupported_execution"
    assert len(graphs) == 1


def test_observations_are_local_during_session_close_and_after_failure():
    from concurrent.futures import ThreadPoolExecutor

    model = nn.Linear(2, 1, bias=False, dtype=torch.float16)
    model.weight.detach().fill_(1)
    sink = tq.MemorySink()
    active = tq.init(model, auto_step=False, sink=sink, heartbeat_seconds=None)
    disabled = tq.init(model, enabled=False)
    sampler = tq.UpdateRounding("weight", model.weight, master=None)
    delta = torch.full_like(model.weight, 1/4096, dtype=torch.float32)
    try:
        with ThreadPoolExecutor(2) as pool:
            failed = pool.submit(tq.UpdateRounding, "bad", object(), master=None)
            closing = pool.submit(active.close)
            _observe(sampler, model.weight, delta)
            closing.result()
            assert failed.result().report()["status"] == "unavailable"
        assert sampler.report()["counts"]["rounded_away"] == 2
        assert not sink.records
    finally:
        active.close()
        disabled.close()


def test_one_report_never_reuses_an_unfinished_update():
    p = nn.Parameter(torch.ones(2, dtype=torch.float16))
    sampler = tq.UpdateRounding("x", p, master=None)
    change = torch.tensor([1/4096, 1/4096])
    _observe(sampler, p, change)
    sampler.before(change, lr=1, rounding="nearest_even", attempt=0)
    assert sampler.report()["reason"] == "unpaired"
    p.detach().copy_(p.float() + change)
    sampler.after(p, master=None, applied=True, attempt=0)
    assert sampler.report()["status"] == "measured"


def _manual_cuda(dtype_name, arm):
    """Run the paired CUDA cases manually. Keep synchronization outside the measured loop."""
    import statistics
    import time
    import tracemalloc

    assert torch.cuda.is_available() and arm in ("off", "sample")
    torch.manual_seed(0)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype_name]
    sample = arm == "sample"
    h = torch.finfo(dtype).eps

    def finish(sampler):
        torch.cuda.synchronize()
        report = sampler.report()
        print(json.dumps(report, allow_nan=False))
        assert report["reason"] != "pending"
        return report

    for use_master in (False, True):
        p, delta, expected = _examples(dtype, "cuda")
        master = p.detach().float() if use_master else None
        if sample:
            sampler = tq.UpdateRounding("weight", p, master=master)
            _observe(sampler, p, delta, master=master)
            _check_boundaries(finish(sampler), dtype, master=use_master)
            _observe(sampler, p, delta, applied=False, master=master)
            assert finish(sampler)["counts"]["skipped"] == 12
        elif master is None:
            p.detach().copy_(p.float() + delta)
        else:
            master.add_(delta)
            p.detach().copy_(master)
        assert p.tolist() == expected
        print("stored", p.tolist(), "master", None if master is None else master.tolist())

    for multiple in (0, 1, 3):
        p, measured = _adam(dtype, multiple*h/4, "cuda", sample)
        assert p.tolist() == ([1+h, 1-h] if multiple == 3 else [1, 1])
        if sample:
            assert finish(measured)["counts"][{0: "zero_lr", 1: "rounded_away", 3: "changed"}[multiple]] == 2

    p = nn.Parameter(torch.ones(4, dtype=dtype, device="cuda"))
    delta = torch.tensor([h, 0, 0, 0], device="cuda")
    touched = torch.tensor([True, True, False, False], device="cuda")
    if sample:
        sampler = tq.UpdateRounding("embedding.weight", p, master=None)
        _observe(sampler, p, delta, touched=touched)
        assert finish(sampler)["counts"]["untouched"] == 2
        for reason in ("stale_pair", "attempt_changed"):
            sampler = tq.UpdateRounding("weight", p, master=None)
            sampler.before(delta, lr=1, rounding="nearest_even", attempt=0)
            other = nn.Parameter(p.detach().clone()) if reason == "stale_pair" else p
            sampler.after(other, master=None, applied=False, attempt=int(reason == "attempt_changed"))
            assert finish(sampler)["reason"] == reason
    else:
        p.detach().copy_(p.float() + delta)
    assert p.tolist() == [1+h, 1, 1, 1]

    for n in (65536, 1048576):
        for k in (64, 1024):
            p = nn.Parameter(torch.ones(n, dtype=dtype, device="cuda"))
            delta = torch.full((n,), h/4, device="cuda")
            scratch = torch.empty_like(delta)
            sampler = None
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            host_stats = getattr(torch.cuda, "host_memory_stats", None)
            pinned = host_stats()["active_bytes.current"] if host_stats else None
            torch.cuda.reset_peak_memory_stats()
            if host_stats:
                torch.cuda.reset_peak_host_memory_stats()
            tracemalloc.start()
            if sample:
                sampler = tq.UpdateRounding("weight", p, master=None, samples=k)

            def step():
                if sampler is not None:
                    sampler.before(delta, lr=1, rounding="nearest_even", attempt=0)
                torch.add(p.detach(), delta, out=scratch)
                p.detach().copy_(scratch)
                if sampler is not None:
                    sampler.after(p, master=None, applied=True, attempt=0)

            for _ in range(20):
                step()
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            durations = []
            begin.record()
            with torch.cuda.nvtx.range(f"updates-{n}-{k}"):
                for _ in range(200):
                    start = time.perf_counter_ns()
                    step()
                    durations.append(time.perf_counter_ns() - start)
            end.record()
            end.synchronize()
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            print(json.dumps(dict(arm=arm, dtype=dtype_name, n=n, k=k, host_ns=durations,
                                  median_ns=statistics.median(durations), p95_ns=sorted(durations)[189],
                                  device_ms=begin.elapsed_time(end), python_bytes=peak,
                                  device_bytes=torch.cuda.max_memory_allocated() - baseline,
                                  pinned_bytes=host_stats()["active_bytes.peak"] - pinned if host_stats else None)))
            assert torch.equal(p, torch.ones_like(p))
            if sampler is not None:
                assert finish(sampler)["counts"]["rounded_away"] == k


def test_skip_cannot_validate_a_stale_master_copy():
    p = nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
    master = torch.tensor([3., 1.])
    sampler = tq.UpdateRounding("w", p, master=master)
    _observe(sampler, p, torch.zeros(2), master=master, applied=False)
    result = sampler.report()
    assert result["status"] == "partial" and result["reason"] == "master_mismatch"
    assert result["counts"]["skipped"] == result["counts"]["unavailable"] == 1


def test_parameter_slice_with_its_own_wrapper_is_unsupported():
    p = nn.Parameter(torch.ones(6, dtype=torch.float16)[1:5])
    assert tq.UpdateRounding("w", p, master=None).report()["reason"] == "unsupported_parameter"


def test_empty_report_has_null_measurements():
    p = nn.Parameter(torch.ones(2, dtype=torch.float16))
    sampler = tq.UpdateRounding("weight", p, master=None)
    empty = sampler.report()
    assert empty["name"] == "weight" and empty["sampled"] == 2
    assert all(empty[key] is None for key in ("counts", "percentages", "previous", "direct_nonzero", "start"))
    _observe(sampler, p, torch.zeros(2))
    assert empty.keys() == sampler.report().keys()


def test_concurrent_samplers_keep_their_own_next_update():
    from concurrent.futures import ThreadPoolExecutor
    import threading

    ready = threading.Barrier(2, timeout=10)

    def loop(rate):
        p, sampler = _adam(torch.bfloat16, rate)
        other, _ = _adam(torch.bfloat16, rate, sample=False)
        ready.wait()
        saved = sampler.report()
        delta = torch.tensor([.25, -.25])
        _observe(sampler, p, delta)
        other.detach().copy_(other.float() + delta)
        assert torch.equal(p, other)
        assert sampler.report()["counts"]["changed"] == 2
        return saved["counts"]["rounded_away"]

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(loop, [1/512, 3/512])) == [2, 0]
