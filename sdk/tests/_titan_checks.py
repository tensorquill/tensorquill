"""Recompute the evidence from the control's detached tensors after both workers exit."""

import math

import torch


def check_history(initial, resumed, rollback):
    from tensorquill import evidence

    history = initial + resumed
    assert evidence.resolve_attempts(history) == [r for r in initial if r["step"] <= 2] + resumed, "resume history"
    kept = evidence.resolve_attempts(history + rollback)
    assert kept == [r for r in initial if r["step"] == 1] + rollback, "rollback history"
    assert [r["step"] for r in kept if "seq" not in r] == list(range(1, 8)), "step history"


def check_metrics(reference, run):
    expected = [(n, values) for n, values in reference["metrics"]
                if n in run["steps"] and ("validation_metrics/loss" not in values or n in run["validation"])]
    assert run["metrics"] == expected, "uninterrupted metrics"


def check_rows(base, run, blocks):
    pinned = "cuda_index" in run
    assert run["requested_pinned"] is pinned
    assert run["pinned"] == [pinned] * (len(run["steps"]) + 2)
    rows = run["rows"]
    rank, size = base["rank"], base["size"]
    train = [r for r in rows if "seq" not in r]
    assert [r["step"] for r in train] == base["steps"]
    assert len({r["attempt"] for r in rows}) == 1
    lineage = "on" if run["arm"] == "own" else run["arm"]
    assert all(r["rank"] == rank and r["run_id"] == f"llama-{size}-{lineage}" for r in rows)
    assert len(base["outputs"]) == 2 * len(train)
    early_peak = different_mean = False
    for i, (row, inputs, update) in enumerate(zip(train, base["inputs"], base["updates"], strict=True)):
        assert len(inputs) == row["microbatches"] == 2 and "step_skipped" not in row
        assert row["lr"] == update["lr"] and row["scalars"]["train/loss"] == update["loss"].item()
        norm = update["norm"]
        assert norm.dtype == torch.float32 and row["clip_grad_norm_whole"]
        assert row["clip_grad_norm"] == math.sqrt(norm.square().item())
        assert torch.tensor(row["clip_grad_norm"]).item() == norm.item()
        for source, key in (("grad", "grad_norms"), ("weights", "weight_norms")):
            assert row[key].keys() == update[source].keys()
            for name, value in update[source].items():
                assert math.isclose(row[key][name], value.double().norm().item(), rel_tol=1e-5, abs_tol=1e-7), name

        data = row["data"]
        assert data["batches"] == data["batches_counted"] == 2 and data["coverage_complete"]
        assert data["input_tokens"] == 2 * size
        assert data["pad_tokens"] == sum(mask.sum().item() for _, _, _, mask, _, _ in inputs)
        assert data["non_pad_tokens"] == 2 * size - data["pad_tokens"]
        assert data["loss_tokens"] == sum((labels != -100).sum().item() for _, labels, *_ in inputs)
        for x, labels, positions, pad, targets, real in inputs:
            assert x.shape == labels.shape == positions.shape == pad.shape == (size,)
            assert targets.item() == (labels != -100).sum().item() and real.tolist() == [(~pad).sum().item()]

        first, last = base["outputs"][2*i:2*i+2]
        assert first.keys() == last.keys() == row["layers"].keys() == {f"layers.{j}" for j in range(blocks)}
        for name, stats in row["layers"].items():
            a, b = first[name].double(), last[name].double()
            assert a.shape == b.shape == (size, 4 if blocks == 1 else 256)
            early_peak |= a.abs().max().item() > b.abs().max().item()
            different_mean |= abs(a.mean().item() - b.mean().item()) > 1e-5
            assert stats["abs_max"] == max(a.abs().max().item(), b.abs().max().item())
            for key, expected in (("mean", b.mean()), ("std", b.std()), ("zero_frac", (b == 0).double().mean())):
                assert math.isclose(stats[key], expected.item(), rel_tol=1e-5, abs_tol=1e-6), (name, key)
            assert round(stats["zero_frac"] * b.numel()) == (b == 0).sum().item()
        checkpoint = row.get("checkpoint", {})
        assert ("save" in checkpoint) == (row["step"] in base["saves"])
        assert ("load" in checkpoint) == (i == 0 and base["selector"] > 0)
        for event, note in checkpoint.items():
            assert note["contents"] == {"state": "unavailable", "why": "layout"}
            if event == "save":
                assert note["after_step"] == row["step"]
            else:
                assert event == "load" and note["saved_after_step"] == base["selector"]
    assert early_peak and different_mean, "need distinct first and last statistics"
    scalars = [r for r in rows if "seq" in r]
    expected = []
    for n in base["steps"]:
        if n == 1 or n % 2 == 0:
            expected.append((n, {"loss_metrics/global_avg_loss", "loss_metrics/global_max_loss"}))
        if n in base["validation"]:
            expected.append((n, {"validation_metrics/loss"}))
    for seq, (row, (n, keys)) in enumerate(zip(scalars, expected, strict=True)):
        assert row["seq"] == seq and row["step"] == n and row["whole"] and row["scalars"].keys() == keys
        assert all(math.isfinite(v) for v in row["scalars"].values())
    assert [(r["step"], r["scalars"]) for r in scalars] == base["metrics"]
    if run["arm"] not in ("plain_probe", "probe"):
        assert not run["probes"]
