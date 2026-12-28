import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from torch import nn

pytest.importorskip("accelerate")

import tensorquill  # noqa: E402
from tensorquill import evidence as ev  # noqa: E402
from accelerate import Accelerator  # noqa: E402
from tensorquill.integrations.accelerator import watch_accelerator  # noqa: E402


def _patched():
    return Accelerator.clip_grad_norm_, Accelerator.backward


def _loop(accelerator, model, optimizer, batches, max_norm=0.05):
    """An Accelerate loop as its documentation writes it. Returns each microbatch's loss
    and each update's gradient norm before clipping."""
    losses, norms = [], []
    for batch in batches:
        with accelerator.accumulate(model):
            loss = model(batch).pow(2).mean()
            losses.append(loss.item())
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                grads = [p.grad for p in model.parameters()]
                norms.append(torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])).item())
                accelerator.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            optimizer.zero_grad()
    return losses, norms


def _setup(accumulate=1):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=accumulate)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    # A scheduler replaces `step` on the optimizer instance, as in most real loops.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    return accelerator, model, optimizer


def test_loop_records_loss_and_the_norm_before_clipping_once():
    originals = _patched()
    accelerator, model, optimizer = _setup(accumulate=2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full")
    watch_accelerator(session)
    assert _patched() != originals
    losses, norms = _loop(accelerator, model, optimizer, torch.randn(8, 8, 4))
    session.close()
    records = sink.records
    assert [r["step"] for r in records] == [0, 1, 2, 3]
    # Once, not twice: older Accelerate also goes through torch's clip_grad_norm_.
    assert [r["clip_grad_norm"] for r in records] == pytest.approx(norms, rel=1e-5)
    assert all(r["grad_norm"] == pytest.approx(0.05, rel=1e-3) for r in records)
    expected = [(a + b) / 2 for a, b in zip(losses[::2], losses[1::2])]
    assert [r["scalars"]["train/loss"] for r in records] == pytest.approx(expected, rel=1e-5)


def test_closing_the_session_or_the_watch_restores_accelerate():
    originals = _patched()
    accelerator, model, optimizer = _setup()
    session = tensorquill.init(model, sink=tensorquill.MemorySink())
    watch = watch_accelerator(session, loss_name=None)
    watch.close()
    assert _patched() == originals

    sink = tensorquill.MemorySink()
    session2 = tensorquill.init(model, sink=sink)
    watch_accelerator(session2, loss_name=None)
    _loop(accelerator, model, optimizer, torch.randn(2, 8, 4))
    session.close()
    session2.close()
    assert "scalars" not in sink.records[0] or "train/loss" not in sink.records[0]["scalars"]
    assert _patched() == originals


def test_cached_methods_still_work_after_the_watch_closes():
    accelerator, model, optimizer = _setup()
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, clip_norm=False) as session:
        watch = watch_accelerator(session)
        backward = accelerator.backward
        clip = accelerator.clip_grad_norm_
        watch.close()
        backward(model(torch.ones(2, 4)).square().mean())
        assert clip(model.parameters(), 0.05).item() > 0
        optimizer.step()
    [record] = sink.records
    assert "train/loss" not in record.get("scalars", {})
    assert record.get("clip_grad_norm") is None


def test_another_models_accelerator_calls_are_not_recorded():
    accelerator, model, optimizer = _setup()
    other = nn.Linear(4, 1)
    other_optimizer = accelerator.prepare(torch.optim.SGD(other.parameters(), lr=0.01))
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full")
    watch_accelerator(session)
    _loop(accelerator, other, other_optimizer, torch.randn(3, 8, 4))
    _loop(accelerator, model, optimizer, torch.randn(1, 8, 4))
    session.close()
    assert len(sink.records) == 1
    assert sink.records[0]["clip_grad_norm"] > 0


def test_a_single_tensor_is_clipped_as_accelerate_does_but_not_recorded():
    # The adapter skips a bare tensor. Accelerate 1.1 delegates to torch, whereas 1.16
    # iterates rows and returns zero, which cannot stand in for the parameter's norm.
    import accelerate

    accelerator, model, optimizer = _setup()
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", clip_details=True)
    watch_accelerator(session, loss_name=None)
    param = next(model.parameters())
    loss = model(torch.randn(4, 4)).pow(2).mean()
    accelerator.backward(loss)
    expected = torch.linalg.vector_norm(param.grad).item()
    watched = accelerator.clip_grad_norm_(param, 1e9)
    optimizer.step()
    session.close()  # restores Accelerate's own method
    assert watched == accelerator.clip_grad_norm_(param, 1e9)  # what Accelerate itself returns
    optimizer.zero_grad()
    assert len(sink.records) == 1
    observed = sink.records[0].get("clip_grad_norm")
    call, = sink.records[0]["clipping"]["calls"]
    if accelerate.__version__ == "1.1.0":
        assert call["source"] == "torch" and call["norm"] == pytest.approx(expected)
        assert watched.item() == pytest.approx(expected)
        assert observed == pytest.approx(expected)
    elif accelerate.__version__ == "1.16.0":
        assert watched.item() == 0 and observed is None
        assert call["outcome"] == "attempted" and "norm" not in call
    elif watched.item() == 0:
        assert observed is None
    else:
        assert observed == pytest.approx(expected)


def test_a_disabled_session_is_watched_without_touching_accelerate():
    """With capture off (`init(enabled=False)`), `watch_accelerator` wraps nothing, and the loop and the
    watch's and session's closes run as with a real session."""
    originals = _patched()
    accelerator, model, optimizer = _setup(accumulate=2)
    session = tensorquill.init(model, enabled=False)
    watch = watch_accelerator(session)
    assert _patched() == originals
    _loop(accelerator, model, optimizer, torch.randn(4, 8, 4))
    watch.close()
    session.close()
    assert _patched() == originals


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a second device: MPS (CUDA was not tried)")
def test_losses_on_two_devices_in_one_step_are_summed_without_raising():
    """AUDIT B-10: `Watch._add_loss` added a step's microbatch losses as given, so a one-element (not 0-dim) loss on
    the CPU and one on another device raised out of `Accelerator.backward`. The losses are made 0-dim first, which
    PyTorch adds across the CPU and a device, with no sync."""
    accelerator, model, optimizer = _setup(accumulate=2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink)
    watch_accelerator(session)
    losses = []
    for device in ("cpu", "mps", "mps", "cpu"):
        with accelerator.accumulate(model):
            loss = model(torch.ones(2, 4)).sum()
            losses.append(loss.item())
            accelerator.backward(loss.to(device).reshape(1))
            optimizer.step()
            optimizer.zero_grad()
    session.close()
    assert [r["step"] for r in sink.records] == [0, 1]
    expected = [(a + b) / 2 for a, b in zip(losses[::2], losses[1::2])]
    assert [r["scalars"]["train/loss"] for r in sink.records] == pytest.approx(expected, rel=1e-5)


def test_load_state_with_no_folder_records_the_folder_accelerate_picks(tmp_path):
    """With automatic checkpoint naming, `load_state()` with no folder loads the newest `checkpoint_<n>` under the
    project folder, and the watch records that folder as Accelerate's own load-state pre-hook hands it over
    (`register_load_state_pre_hook`, read in Accelerate 1.0.0 and 1.16.0): before Dec 10, 2026 nothing was recorded,
    so the resume checks and the tensor comparison never ran for such a load. The first attempt saves twice; the
    older checkpoint then loses its optimizer file, so a manifest of that folder would read the optimizer as not
    restored; the second attempt resumes with `load_state()` before its first step."""
    from accelerate.utils import ProjectConfiguration

    def attempt(start, steps, *, resume):
        torch.manual_seed(start)
        accelerator = Accelerator(cpu=True, project_config=ProjectConfiguration(
            project_dir=str(tmp_path), automatic_checkpoint_naming=True))
        model = nn.Linear(4, 1)
        optimizer = torch.optim.Adam(model.parameters(), 1e-2)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, 0.9)
        model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
        sink = tensorquill.MemorySink()
        session = tensorquill.init(model, run_id="accelerate-automatic-naming", sink=sink, heartbeat_seconds=None,
                                   start_step=start)
        watch = watch_accelerator(session, loss_name=None, data_wait=False)
        saved = []
        if resume:
            accelerator.load_state()
        for step in range(start, start + steps):
            optimizer.zero_grad()
            accelerator.backward(((model(torch.randn(8, 4)) - 1) ** 2).mean())
            optimizer.step()
            scheduler.step()
            if not resume and step in (3, 6):
                saved.append(accelerator.save_state())
        watch.close()
        session.close()
        return sink.records, saved

    first, saved = attempt(0, 8, resume=False)
    assert [Path(folder).name for folder in saved] == ["checkpoint_0", "checkpoint_1"]
    (tmp_path / "checkpoints" / "checkpoint_0" / "optimizer.bin").unlink()
    time.sleep(0.01)
    second, _ = attempt(7, 4, resume=True)
    loads = [(r["step"], r["checkpoint"]["load"]) for r in second if "load" in (r.get("checkpoint") or {})]
    assert [step for step, _ in loads] == [7]
    manifest = loads[0][1]
    assert set(manifest["components"]) == {"model", "optimizer", "scheduler", "rng"}
    assert manifest["tensors"]["state"] == "compared" and manifest["tensors"]["matched"] == 2
    evidence = ev.build_evidence(first + second)
    assert evidence["kind_checks"]["resume_incomplete"]["value"] == "checked"
    assert evidence["kind_checks"]["resume_incomplete"]["records"] == 3
    assert [i["kind"] for i in evidence["incidents"]] == []


def test_watch_accelerator_refuses_the_old_name_update_adapters_as_an_invented_keyword():
    """`watch_accelerator` takes a session and its own three keywords, none of `init`'s options: `update_adapters=`
    is refused there as a name it does not have, and nothing is wrapped."""
    originals = _patched()
    accelerator, model, optimizer = _setup()
    session = tensorquill.init(model, sink=tensorquill.MemorySink())
    said = {}
    try:
        for name in ("update_adapters", "made_up_option"):
            with pytest.raises(TypeError) as raised:
                watch_accelerator(session, **{name: {}})
            assert f"'{name}'" in str(raised.value)
            said[name] = (type(raised.value), str(raised.value).partition(f"'{name}'")[0])
    finally:
        session.close()
    assert said["update_adapters"] == said["made_up_option"] and _patched() == originals


def test_accelerate_explicit_dry_run():
    accelerator, model, optimizer = _setup()
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink) as session:
        watch_accelerator(session)
        with session.not_a_step():
            accelerator.backward(model(torch.ones(2, 4)).sum() + 99)
            optimizer.zero_grad()
        losses, _ = _loop(accelerator, model, optimizer, torch.randn(2, 8, 4))
    assert [r["step"] for r in sink.records] == [0, 1]
    assert [r["scalars"]["train/loss"] for r in sink.records] == pytest.approx(losses)


def test_backward_with_scaling_explicitly_disabled(monkeypatch):
    # Stand in for the engine boundary. Trainer has already divided a loss on this path.
    def backward(self, loss, *, scale_wrt_gas):
        assert scale_wrt_gas is False
        loss.backward()

    accelerator, model, optimizer = _setup(accumulate=4)
    monkeypatch.setattr(Accelerator, "backward", backward)
    monkeypatch.setattr(Accelerator, "distributed_type", "DEEPSPEED")
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink) as session:
        watch_accelerator(session)
        losses = [model(torch.ones(2, 4)).square().mean() / 4 for _ in range(4)]
        for loss in losses:
            accelerator.backward(loss, scale_wrt_gas=False)
        optimizer.step()
    assert sink.records[0]["scalars"]["train/loss"] == pytest.approx(sum(l.item() for l in losses))


def test_overlapping_unbound_watches_do_not_assign_another_models_loss():
    import warnings

    accel, model, opt = _setup()
    first, other = tensorquill.MemorySink(), tensorquill.MemorySink()
    with tensorquill.init(model, sink=first) as one, tensorquill.init(nn.Linear(4, 2), sink=other, auto_step=False) as two:
        watch_accelerator(one)
        watch_accelerator(two)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _loop(accel, model, opt, torch.randn(2, 3, 4))
        two.step()
    assert len(first.records) == 2 and len(other.records) == 1
    assert all("train/loss" not in r.get("scalars", {}) for r in first.records + other.records)
    assert sum("ambiguous" in str(w.message) for w in caught) == 1


_ONE_OF_TWO_SKIPPED = {"planned": 2, "attempted": 2, "before_session": 0, "recorded": 2,
                       "applied": 1, "skipped": 1, "partly_skipped": 0, "unknown": 0}


def test_accelerate_scaled_boundaries():
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
    accelerator.scaler = torch.amp.GradScaler("cpu", init_scale=16.)
    model = nn.Linear(1, 1)
    model, opt = accelerator.prepare(model, torch.optim.SGD(model.parameters(), lr=0.1))
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, scaler=accelerator.scaler,
                          batch_plan={"microbatches": 2, "tail": "flush", "updates": 2}) as session:
        watch_accelerator(session, loss_name=None)
        for i in range(4):
            with accelerator.accumulate(model):
                before = model.weight.detach().clone()
                accelerator.backward(model(torch.ones(1, 1)).sum() * (float("inf") if i == 0 else 1.))
                opt.step()
                opt.zero_grad()
                assert session.next_step == (i + 1) // 2
                assert torch.equal(before, model.weight) == (i != 3)
    assert [r["step_skipped"] for r in sink.records] == [True, False]
    block = ev.build_evidence(sink.records)["batch_plan"]
    assert block["updates"] == _ONE_OF_TWO_SKIPPED
    assert block["categories"]["grouping"]["not_checked"] == ["batch_count_unknown"]  # an unbound watch counts nothing
    assert block["categories"]["grouping"]["state"] == "unavailable"
    assert "batch_plan_mismatch" not in [i["kind"] for i in ev.build_evidence(sink.records)["incidents"]]


def test_accelerate_sync_is_not_an_applied_update():
    """A loop that reports every sync as an applied update does not hide the one its scaler skipped."""
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
    accelerator.scaler = torch.amp.GradScaler("cpu", init_scale=16.)
    model = nn.Linear(1, 1)
    model, opt = accelerator.prepare(model, torch.optim.SGD(model.parameters(), lr=0.1))
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, auto_step=False, scaler=accelerator.scaler,
                          batch_plan={"microbatches": 2, "tail": "flush", "updates": 2}) as session:
        for i in range(4):
            with accelerator.accumulate(model):
                accelerator.backward(model(torch.ones(1, 1)).sum() * (float("inf") if i == 0 else 1.))
                opt.step()
                if accelerator.sync_gradients:
                    session.step(skipped=False, microbatches=2)
                opt.zero_grad()
    assert [(r["step_skipped"], r.get("step_skipped_by")) for r in sink.records] == [(True, "scaler"), (False, None)]
    assert ev.build_evidence(sink.records)["batch_plan"]["updates"] == _ONE_OF_TWO_SKIPPED


def test_accelerate_bound_backward_count():
    accel, model, optimizer = _setup(accumulate=2)
    other, second, opt = _setup(accumulate=2)
    sink, peer = tensorquill.MemorySink(), tensorquill.MemorySink()
    loader = accel.prepare(torch.utils.data.DataLoader(torch.randn(5, 4), batch_size=1))
    plan = {"microbatches": 2, "tail": "flush", "rows": 2, "updates": 3}
    with tensorquill.init(model, sink=sink, batch_plan=plan) as session, tensorquill.init(second, sink=peer) as two:
        watch_accelerator(session, accelerator=accel, count_microbatches=True, loss_name=None)
        watch_accelerator(two, accelerator=other)
        with session.not_a_step():
            accel.backward(model(torch.ones(1, 4)).sum())
            optimizer.zero_grad()
        with pytest.raises(RuntimeError):
            accel.backward(torch.tensor(12.))
        _loop(other, second, opt, torch.ones(2, 2, 4))
        _loop(accel, model, optimizer, loader)
    assert [r.get("microbatches") for r in sink.records] == [2, 2, 1]
    assert all("train/loss" not in r.get("scalars", {}) for r in sink.records)
    assert len(peer.records) == 1 and "microbatches" not in peer.records[0]
    # Counts alone settle the total. They name no rows, and no end of a pass for the short last update.
    block = ev.build_evidence(sink.records)["batch_plan"]
    assert block["categories"]["total_updates"]["state"] == "matched"
    assert block["categories"]["grouping"]["not_checked"] == ["batch_pass_unknown"]
    assert block["categories"]["units"]["not_checked"] == ["batch_units_unknown"]
    assert {block["categories"][name]["state"] for name in ("grouping", "units")} == {"unavailable"}
    assert "batch_plan_mismatch" not in [i["kind"] for i in ev.build_evidence(sink.records)["incidents"]]
    assert (block["observed"]["microbatches"], block["observed"]["rows"]) == (5, None)


def _plan_pair(tmp_path, case):
    """The records files of an Accelerate loop under a declared plan and of its plain twin."""
    worker = Path(__file__).with_name("_accelerate_plan.py").resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(worker.parents[1] / "src"), env.get("PYTHONPATH", "")])
    actual, plain = (tmp_path / side / "twins.rank0.jsonl" for side in ("accelerate", "plain"))
    subprocess.run([sys.executable, worker, case, actual, plain], cwd=tmp_path, env=env, check=True, timeout=120)
    return actual, plain


# `groups` holds the microbatches, rows, examples and proven pass end of each update. `observed` is the first three in
# all. `unlike` names each comparison that is not matched, by its state or by why it was not made.
_WHOLE_PASS = [(2, 4, None, False), (2, 4, None, False), (1, 1, None, True)]
_PLAN_CASES = {
    "declared": dict(microbatches=[2, 2, 1], groups=_WHOLE_PASS, observed=[5, 9, None], outcomes={"unknown": 3}),
    "scaled": dict(microbatches=[2, 2, 1], groups=_WHOLE_PASS, observed=[5, 9, None],
                   outcomes={"applied": 2, "skipped": 1}, skipped=[True, False, False]),
    "restored": dict(microbatches=[2, 1], groups=_WHOLE_PASS[1:], observed=[3, 5, None], outcomes={"unknown": 2},
                     before=1),
    "packed": dict(microbatches=[2, 2, 1], groups=[(2, 4, 8, False), (2, 4, 8, False), (1, 1, 3, True)],
                   observed=[5, 9, 19], outcomes={"unknown": 3}),
    "stopped": dict(microbatches=[2, 1], groups=[(2, 4, None, False), (1, 2, None, False)], observed=[3, 6, None],
                    outcomes={"unknown": 2}, incidents=[("total_updates", 3, 2)],
                    unlike={"grouping": ["batch_pass_unknown"], "units": ["batch_pass_unknown"],
                            "total_updates": "mismatch"}),
    "counted": dict(microbatches=[2, 2, 1], groups=[], observed=[5, None, None], outcomes={"unknown": 3},
                    unlike={"grouping": ["batch_pass_unknown"], "units": ["batch_units_unknown"]}),
}


@pytest.mark.parametrize("case", _PLAN_CASES)
def test_accelerate_declared_plan_matches_plain_loop(tmp_path, case):
    """Under one declared plan an Accelerate loop and a plain one write the same records, in order and in every field,
    and both readers of the file judge the plan alike. Without a scaler's verdict a sync is an update whose outcome is
    unknown, never an applied one."""
    from tensorquill.mcp_source import Source
    from test_integration_twins import assert_same_records

    expected = _PLAN_CASES[case]
    before, count = expected.get("before", 0), len(expected["microbatches"])
    actual, plain = _plan_pair(tmp_path, case)
    rows = assert_same_records(actual, plain)
    assert [row["step"] for row in rows] == list(range(before, before + count))
    assert [row["microbatches"] for row in rows] == expected["microbatches"]
    assert all("microbatches_noted" not in row for row in rows)
    assert [row.get("step_skipped") for row in rows] == expected.get("skipped", [None] * count)
    assert [(group["n"], group["rows"], group["examples"], group.get("end", False))
            for row in rows for group in row["batch_units"]["groups"]] == expected["groups"]

    evidence = ev.build_evidence(actual)
    block = evidence["batch_plan"]
    assert Source(actual).capture_evidence(actual, 0)["batch_plan"] == block
    assert block["updates"] == {
        "planned": 3, "attempted": before + count, "before_session": before, "recorded": count,
        "applied": 0, "skipped": 0, "partly_skipped": 0, "unknown": 0, **expected["outcomes"]}
    unlike = expected.get("unlike", {})
    assert {name: found.get("not_checked", found["state"]) for name, found in block["categories"].items()} == {
        "grouping": "matched", "units": "matched", "total_updates": "matched", "plan_inconsistent": "matched", **unlike}
    # The codes of a gap stay when its category reads mismatch, so the state is asserted apart from them. The real
    # mismatch of a stopped loop's total hides no gap.
    assert {found["state"] for found in block["categories"].values() if "not_checked" in found} == (
        {"unavailable"} if unlike else set())
    assert evidence["kind_checks"]["batch_plan_mismatch"]["value"] == ("unavailable" if unlike else "checked")
    assert [block["observed"][unit] for unit in ("microbatches", "rows", "examples")] == expected["observed"]
    assert block["tails"] == {"legitimate": int(not unlike), "unresolved": int(bool(unlike))}
    assert [(found["category"], found["planned"], found["observed"]) for found in evidence["incidents"]
            if found["kind"] == "batch_plan_mismatch"] == expected.get("incidents", [])

    if case == "restored":
        assert rows[0]["resume_position"]["source"] == "tensorquill" and "load" in rows[0]["checkpoint"]
        first = actual.with_name("prefix.jsonl")
        prefix, = assert_same_records(first, plain.with_name("prefix.jsonl"))
        assert (prefix["step"], prefix["microbatches"]) == (0, 2) and "save" in prefix["checkpoint"]
        both = ev.build_evidence(ev.load_records(first) + ev.load_records(actual))["batch_plan"]
        assert both["updates"] == {**block["updates"], "recorded": 3, "unknown": 3}
        assert {found["state"] for found in both["categories"].values()} == {"matched"}


def test_accelerate_look_ahead_is_not_counted_as_trained(tmp_path):
    """Accelerate's loader reads one batch ahead. Noted there, the first update holds a batch that it did not train: the
    twin differs, and the evidence compares neither the groups nor the rows of that update."""
    from test_integration_twins import assert_same_records

    actual, plain = _plan_pair(tmp_path, "prefetched")
    with pytest.raises(AssertionError, match="record 0"):
        assert_same_records(actual, plain)
    first = ev.load_records(actual)[0]
    assert (first["microbatches"], first["microbatches_noted"]) == (2, 3)
    evidence = ev.build_evidence(actual)
    categories = evidence["batch_plan"]["categories"]
    assert categories["grouping"]["not_checked"] == ["batch_counts_disagree", "batch_pass_unknown"]
    assert categories["units"]["not_checked"] == ["batch_counts_disagree", "batch_units_unknown"]
    # Those codes stay when the update is compared all the same, so what the reader says of it is asserted apart.
    assert {name: found["state"] for name, found in categories.items()} == {
        "grouping": "unavailable", "units": "unavailable", "total_updates": "matched", "plan_inconsistent": "matched"}
    assert not [found for found in evidence["incidents"] if found["kind"] == "batch_plan_mismatch"]
    assert evidence["kind_checks"]["batch_plan_mismatch"]["value"] == "unavailable"
    assert evidence["run_state"]["state"] == "degraded"


def test_accelerate_prepared_loader_counts_samples_but_not_rows():
    """A batch with no two-dimensional `input_ids` states no rows. PyTorch's own DataLoader is known to make one row of
    each sample index, and the wrapper Accelerate prepares is not. Under the wrapper the groups, samples and pass end
    are those of a plain loop, and the rows are unknown, never a mismatch."""
    from torch.utils.data import DataLoader

    data, plan = torch.randn(9, 4), {"microbatches": 2, "tail": "flush", "rows": 4, "updates": 3}
    sink, twin = tensorquill.MemorySink(), tensorquill.MemorySink()
    accel, model, optimizer = _setup(accumulate=2)
    prepared = accel.prepare(DataLoader(data, batch_size=2))
    assert isinstance(prepared, DataLoader) and type(prepared) is not DataLoader  # it reports PyTorch's class
    with tensorquill.init(model, sink=sink, batch_plan=plan) as session:
        watch_accelerator(session, accelerator=accel, count_microbatches=True, loss_name=None)
        _loop(accel, model, optimizer, session.watch_loader(prepared))

    plain = nn.Linear(4, 1)
    sgd = torch.optim.SGD(plain.parameters(), lr=0.01)
    with tensorquill.init(plain, sink=twin, batch_plan=plan) as session:
        for index, batch in enumerate(session.watch_loader(DataLoader(data, batch_size=2))):
            plain(batch).pow(2).mean().backward()
            session.record_microbatches(index % 2 + 1)
            if index in (1, 3, 4):
                sgd.step()
                sgd.zero_grad()

    groups, known = ([group for r in s.records for group in r["batch_units"]["groups"]] for s in (sink, twin))
    assert [(g["n"], g["rows"], g["indices"], g.get("end", False)) for g in known] == [
        (2, 4, 4, False), (2, 4, 4, False), (1, 1, 1, True)]
    assert groups == [{**group, "rows": None} for group in known]
    assert [r["microbatches"] for r in sink.records] == [r["microbatches"] for r in twin.records] == [2, 2, 1]
    assert [r["data"]["batch_hash"] for r in sink.records] == [r["data"]["batch_hash"] for r in twin.records]

    for records, units, codes, rows, check in (
            (sink.records, "unavailable", ["batch_units_unknown"], None, "unavailable"),
            (twin.records, "matched", None, 9, "checked")):
        evidence = ev.build_evidence(records)
        block = evidence["batch_plan"]
        assert {name: found["state"] for name, found in block["categories"].items()} == {
            "grouping": "matched", "units": units, "total_updates": "matched", "plan_inconsistent": "matched"}
        assert block["categories"]["units"].get("not_checked") == codes
        assert [block["observed"][unit] for unit in ("microbatches", "rows", "indices")] == [5, rows, 9]
        assert block["tails"] == {"legitimate": 1, "unresolved": 0}
        assert evidence["kind_checks"]["batch_plan_mismatch"]["value"] == check
        assert "batch_plan_mismatch" not in [found["kind"] for found in evidence["incidents"]]


def test_accelerate_explicit_log_rows(monkeypatch):
    accel, model, opt = _setup()
    peer = Accelerator(cpu=True)
    sink = tensorquill.MemorySink()
    calls = []

    class Tracker:
        name = "live"

        def log(self, values, **kwargs):
            calls.append(kwargs["step"])
            if kwargs["step"] == 8:
                raise RuntimeError("tracker failed")

    accel.trackers = [Tracker(), Tracker()]
    original = Accelerator.log
    with tensorquill.init(model, sink=sink, mirror_scalars=False) as session:
        watch = watch_accelerator(session, accelerator=accel, metrics=True)
        assert watch_accelerator(session, accelerator=accel, metrics=True) is watch
        log = accel.log
        values = {"rate": 3., "one": torch.tensor([2.]), "bad": True, "": 7, "v": torch.ones(2),
                  "object": {}, "meta": torch.empty((), device="meta"), "sparse": torch.ones(1).to_sparse()}
        for n in (None, -1, True, 1., 0, 9, 9):
            log(values, step=n)
        with pytest.raises(RuntimeError, match="tracker failed"):
            log(values, step=8)
        peer.log(values, step=5)
        with monkeypatch.context() as local:
            local.setattr(Accelerator, "is_main_process", False)
            log(values, step=12)
        _loop(accel, model, opt, torch.ones(1, 2, 4))
        watch.close()
        log(values, step=14)
    assert Accelerator.log is original and calls[-1] == 14
    rows = [r for r in sink.records if "seq" in r]
    assert [(r["step"], r["seq"]) for r in rows] == [(0, 0), (9, 1), (9, 2)]
    assert all(r["scalars"] == {"rate": 3., "one": 2.} and "whole" not in r for r in rows)
    assert [r["step"] for r in sink.records if "seq" not in r] == [0]


def test_unconfirmed_accelerate_save_and_broken_load_cleanup(tmp_path, monkeypatch):
    accel, model, optimizer = _setup()
    sink = tensorquill.MemorySink()
    folder = accel.save_state(str(tmp_path / "old"))

    class Broken:
        def remove(self):
            raise RuntimeError("cleanup")

    monkeypatch.setattr(Accelerator, "save_state", lambda *a, **kw: None)
    monkeypatch.setattr(Accelerator, "register_load_state_pre_hook", lambda *a: Broken())
    with tensorquill.init(model, sink=sink) as session:
        watch_accelerator(session)
        _loop(accel, model, optimizer, torch.randn(1, 2, 4))
        assert accel.save_state(folder) is None
        with pytest.warns(RuntimeWarning, match="load hook cleanup") as seen:
            for _ in range(2):
                with pytest.raises(ValueError, match="does not exist"):
                    accel.load_state(str(tmp_path / "absent"))
        assert len(seen) == 1
    assert len(sink.records) == 1 and "checkpoint" not in sink.records[0]


@pytest.mark.parametrize("automatic", [False, True])
def test_accelerate_resolved_checkpoint_events(tmp_path, automatic):
    for options in ({}, {"record_folder": True}):
        _resolved_events(tmp_path / ("opt-in" if options else "private"), automatic, options)


def _resolved_events(tmp_path, automatic, options):
    from accelerate.utils import ProjectConfiguration

    accel = Accelerator(cpu=True, project_config=ProjectConfiguration(
        project_dir=str(tmp_path), automatic_checkpoint_naming=automatic))
    model = nn.Linear(4, 1)
    model, opt = accel.prepare(model, torch.optim.SGD(model.parameters(), lr=.01))
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink) as session:
        watch_accelerator(session, accelerator=accel, **options)
        _loop(accel, model, opt, torch.randn(1, 2, 4))
        folder = accel.save_state(str(tmp_path / "custom"))
        accel.load_state(None if automatic else folder)
        _loop(accel, model, opt, torch.randn(1, 2, 4))
        def fail(*args):
            raise OSError("failed save")
        handle = accel.register_save_state_pre_hook(fail)
        try:
            with pytest.raises(OSError, match="failed save"):
                accel.save_state(str(tmp_path / "broken"))
        finally:
            handle.remove()
    events = [r["checkpoint"][event] for r, event in zip(sink.records, ("save", "load"))]
    if options:
        assert [event["folder"] for event in events] == [str(folder)] * 2
    else:
        assert all("folder" not in event for event in events)
    assert len(sink.records) == 2 and "save" not in sink.records[-1]["checkpoint"]


def test_integration_capture_keeps_compiled_hooks():
    from test_per_block_compile import _hooks

    graphs = []

    def count(graph, inputs):
        graphs.append(graph)
        return graph.forward

    accel, model, optimizer = _setup()
    model.compile(backend=count, fullgraph=True)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, capture="full", mirror_scalars=False) as session:
        watch_accelerator(session, accelerator=accel, count_microbatches=True, metrics=True)
        _loop(accel, model, optimizer, torch.randn(1, 3, 4))
        initial = _hooks(model)
        for n in range(3):
            accel.log({"score": 5.}, step=n)
            _loop(accel, model, optimizer, torch.randn(1, 3, 4))
            assert _hooks(model) == initial
    assert _hooks(model) == initial and len(graphs) == 1
    assert len([r for r in sink.records if "seq" in r]) == 3
    assert [r["microbatches"] for r in sink.records if "seq" not in r] == [1] * 4


def test_accelerate_metrics_do_not_read_or_wait():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from test_scalar_log_step import _NoRead

    started, release = Event(), Event()

    class Busy(tensorquill.MemorySink):
        def write(self, records):
            started.set()
            release.wait(10)
            super().write(records)

    accel, model, opt = _setup()
    sink = Busy()
    with tensorquill.init(model, sink=sink, mirror_scalars=False) as session, ThreadPoolExecutor(1) as pool:
        watch_accelerator(session, accelerator=accel, metrics=True)
        _loop(accel, model, opt, torch.ones(1, 2, 4))
        session.flush()
        try:
            assert started.wait(5)
            value = torch.tensor(4.)
            with _NoRead():
                pool.submit(accel.log, {"value": value}, step=7).result(timeout=3)
            value.fill_(9.)
        finally:
            release.set()
    assert [r["scalars"] for r in sink.records if "seq" in r] == [{"value": 4.}]


def test_unbound_options_warn_safely_and_leave_facts_absent():
    import warnings

    accel, model, opt = _setup()
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink) as session, warnings.catch_warnings():
        warnings.simplefilter("error")
        watch_accelerator(session, count_microbatches=True, metrics=True, record_folder=True)
        accel.log({"score": 1.}, step=2)
        _loop(accel, model, opt, torch.ones(1, 2, 4))
    assert len(sink.records) == 1 and "microbatches" not in sink.records[0]
    assert "step_skipped" not in sink.records[0]


def test_shared_accelerator_cannot_identify_which_model_reported(tmp_path):
    accel, model, opt = _setup()
    other = nn.Linear(4, 1)
    other, opt2 = accel.prepare(other, torch.optim.SGD(other.parameters(), lr=.01))
    a, b = tensorquill.MemorySink(), tensorquill.MemorySink()
    with tensorquill.init(model, sink=a) as one, tensorquill.init(other, sink=b) as two:
        for session in (one, two):
            watch_accelerator(session, accelerator=accel, metrics=True, count_microbatches=True, record_folder=True)
        with pytest.warns(RuntimeWarning, match="ambiguous") as caught:
            _loop(accel, model, opt, torch.randn(1, 2, 4))
            _loop(accel, other, opt2, torch.randn(1, 2, 4))
            accel.log({"value": 1.}, step=1)
            accel.save_state(str(tmp_path / "shared"))
        assert len(caught) == 1
    assert len(a.records) == len(b.records) == 1
    for record in a.records + b.records:
        assert not {"checkpoint", "microbatches", "scalars"} & set(record)
        assert record["clip_grad_norm"] > 0


def test_closed_watch_releases_its_accelerator():
    import gc
    import weakref

    accel, model, optimizer = _setup()
    weak = weakref.ref(accel)
    with tensorquill.init(model, sink=tensorquill.MemorySink()) as session:
        original = session.close
        watch = watch_accelerator(session, accelerator=accel, metrics=True)
        _loop(accel, model, optimizer, torch.ones(1, 2, 4))
    assert session.close == original
    del accel, model, optimizer
    gc.collect()
    assert weak() is None
    watch.close()


def test_accelerate_interruption_discards_the_abandoned_group():
    _interrupt_then_train(True)


def test_accelerate_interruption_discards_loss_without_counting():
    _interrupt_then_train(False)


def _interrupt_then_train(count):
    import sys
    from test_session_reads import _Cut, _cut_the_step_end_after_its_number_is_taken

    accel, model, opt = _setup()
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink) as session:
        watch_accelerator(session, accelerator=accel, count_microbatches=count)
        trace, fired = _cut_the_step_end_after_its_number_is_taken()
        with pytest.raises(_Cut):
            with accel.accumulate(model):
                accel.backward(model(torch.ones(2, 4)).sum() + 17.)
                sys.settrace(trace)
                try:
                    opt.step()
                finally:
                    sys.settrace(None)
        assert fired and session.next_step == 0
        opt.zero_grad()
        losses, _ = _loop(accel, model, opt, torch.ones(1, 2, 4))
    record, = sink.records
    if count:
        assert record["microbatches"] == 1
    else:
        assert "microbatches" not in record
    assert record["scalars"]["train/loss"] == pytest.approx(losses[0])
    assert record["training_loss"]["contributions"] == 1
    assert record["training_loss"]["value"] == pytest.approx(losses[0])


def test_failed_second_count_does_not_leave_a_partial_update(monkeypatch):
    import warnings

    accel, model, opt = _setup(accumulate=2)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink) as session, warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        watch_accelerator(session, accelerator=accel, count_microbatches=True)
        report = session.record_microbatches

        def fail_second(count):
            if count == 2:
                raise RuntimeError("cannot record the count")
            report(count)

        monkeypatch.setattr(session, "record_microbatches", fail_second)
        before = model[-1].bias.detach().clone()
        _loop(accel, model, opt, torch.ones(2, 2, 4))
        assert not torch.equal(model[-1].bias, before)
    assert not sink.records


def test_accelerate_keeps_valid_metrics_beside_unsupported_tensors(monkeypatch):

    accel, model, opt = _setup()
    sink = tensorquill.MemorySink()
    to = torch.Tensor.to

    def refuse_one_dtype(value, *args, **kwargs):
        if value.dtype == torch.int16:
            raise RuntimeError("unsupported scalar conversion")
        return to(value, *args, **kwargs)
    with tensorquill.init(model, sink=sink) as session:
        watch_accelerator(session, accelerator=accel, metrics=True)
        _loop(accel, model, opt, torch.ones(1, 2, 4))
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "to", refuse_one_dtype)
            accel.log({"valid": 1., "unreadable": torch.ones(1, dtype=torch.int16), "bad": torch.ones(3)}, step=2)
    assert [r["scalars"] for r in sink.records if "seq" in r] == [{"valid": 1.}]


def test_bound_watch_cannot_count_a_step_ended_inside_backward(monkeypatch):
    accelerator, model, optimizer = _setup()

    def internal(self, loss, **kwargs):
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    monkeypatch.setattr(Accelerator, "backward", internal)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink) as session:
        watch_accelerator(session, accelerator=accelerator, count_microbatches=True)
        for _ in range(2):
            accelerator.backward(model(torch.ones(1, 4)).square().mean())
    assert [r["step"] for r in sink.records] == [0, 1]
    assert all("microbatches" not in r and "train/loss" in r["scalars"] for r in sink.records)
    assert all("training_loss" not in row for row in sink.records)


def test_accelerate_observer_failure_warns_once_per_source(tmp_path, monkeypatch):
    import warnings

    class Broken(dict):
        def items(self):
            raise RuntimeError("bad metric mapping")

    def fail(*args, **kwargs):
        raise RuntimeError("bad note")

    accel, model, opt = _setup()
    with tensorquill.init(model, sink=tensorquill.MemorySink()) as session:
        watch_accelerator(session, accelerator=accel, metrics=True)
        monkeypatch.setattr(session, "checkpoint_files", fail)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for n in (1, 2):
                accel.log(Broken(), step=n)
                assert accel.save_state(str(tmp_path / str(n))) is not None
        for source in ("log", "save"):
            assert sum(f"Accelerate {source}" in str(w.message) for w in caught) == 1
        _loop(accel, model, opt, torch.ones(1, 2, 4))
        assert session.next_step == 1


def test_accelerate_restores_selected_progress(tmp_path):
    from accelerate.utils import ProjectConfiguration
    from tensorquill.integrations.accelerator import load_accelerator_state

    def prepared():
        acc = Accelerator(cpu=True, gradient_accumulation_steps=2, project_config=ProjectConfiguration(
            project_dir=str(tmp_path), automatic_checkpoint_naming=True))
        model = nn.Linear(4, 1)
        return acc, *acc.prepare(model, torch.optim.SGD(model.parameters(), lr=0.01))

    acc, model, opt = prepared()
    with tensorquill.init(model, sink=tensorquill.MemorySink(), run_id="grouped") as session:
        watch_accelerator(session, accelerator=acc)
        _loop(acc, model, opt, torch.ones(2, 1, 4))
        old = acc.save_state()
        _loop(acc, model, opt, torch.ones(4, 1, 4))
        latest = acc.save_state()
        assert session.next_step == 3 and acc.step == 6
    acc, model, opt = prepared()
    acc.load_state(old)  # no watch or custom object registration
    with pytest.raises(ValueError):
        load_accelerator_state(acc, str(tmp_path / "absent"))
    for path, expected, folder in ((None, 3, latest), (old, 1, old)):
        progress = load_accelerator_state(acc, path, record_folder=True)
        sink = tensorquill.MemorySink()
        with tensorquill.init(model, resume_state=progress, sink=sink) as session:
            assert session.run.run_id == "grouped"
            _loop(acc, model, opt, torch.ones(2, 1, 4))
        row, = sink.records
        assert row["step"] == expected and row["checkpoint"]["load"]["folder"] == str(folder)
    private = load_accelerator_state(acc, old)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, resume_state=private, sink=sink) as session:
        _loop(acc, model, opt, torch.ones(2, 1, 4))
    row, = sink.records
    assert row["step"] == 1 and "folder" not in row["checkpoint"]["load"]
    (Path(old) / "optimizer.bin").touch()
    stale = load_accelerator_state(acc, old)
    with pytest.warns(RuntimeWarning, match="resume position"):
        assert tensorquill.init(model, resume_state=stale).next_step is None
    acc.project_configuration.automatic_checkpoint_naming = False
    legacy = acc.save_state(str(tmp_path / "legacy"))
    missing = load_accelerator_state(acc, legacy)
    foreign = Path(legacy) / "tensorquill-progress.json"
    foreign.write_bytes(b'{"files":0,"state":{}}')
    with tensorquill.init(model, sink=tensorquill.MemorySink()) as active:
        watch_accelerator(active, accelerator=acc)
        acc.save_state(str(legacy))
    assert foreign.read_bytes() == b'{"files":0,"state":{}}'
    with pytest.warns(RuntimeWarning, match="resume position"):
        assert tensorquill.init(model, resume_state=missing).next_step is None


def test_failed_backward_clears_the_previous_microbatch():
    import warnings

    acc, model, opt = _setup()
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink) as session:
        watch_accelerator(session, accelerator=acc, count_microbatches=True)
        for fail in ("backward", "context"):
            acc.backward(model[0].weight.sum() * 0 + 100)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                if fail == "backward":
                    with pytest.raises(RuntimeError, match="does not require grad"):
                        acc.backward(torch.tensor(7.))
                else:
                    with pytest.raises(ValueError, match="discard"):
                        with acc.accumulate(model):
                            raise ValueError("discard")
            opt.zero_grad()
            for value in (1., 2.):
                acc.backward(model[0].weight.sum() * 0 + value)
            opt.step()
            opt.zero_grad()
    assert [r["scalars"]["train/loss"] for r in sink.records] == [3., 3.]
    assert [tensorquill.training_loss(r) for r in sink.records] == [
        {"value": 3., "name": "train/loss", "contributions": 2}] * 2
    assert [r["microbatches"] for r in sink.records] == [2, 2]

    fresh = tensorquill.MemorySink()
    with tensorquill.init(model, sink=fresh) as session:
        watcher = watch_accelerator(session, accelerator=acc)
        for interrupt in ("raw", "ambiguous", "closed"):
            acc.backward(model[0].weight.sum() * 0 + 100)
            if interrupt == "raw":
                with pytest.raises(RuntimeError):
                    acc.backward(torch.tensor(7.))
                opt.zero_grad()
                model[0].weight.sum().backward()
            elif interrupt == "ambiguous":
                with tensorquill.init(nn.Linear(1, 1), sink=tensorquill.MemorySink()) as other:
                    watch_accelerator(other, accelerator=acc)
                    acc.backward(model[0].weight.sum() * 0 + 3)
            else:
                watcher.close()
            opt.step()
            opt.zero_grad()
    for row in fresh.records:
        assert "training_loss" not in row and "train/loss" not in row.get("scalars", {})


def test_unscale_failure_leaves_the_accelerator_parameter_generator_untouched():
    acc = Accelerator(cpu=True)
    model = nn.Linear(1, 1)
    failure = RuntimeError("already unscaled")

    def already_unscaled():
        raise failure

    acc.unscale_gradients = already_unscaled
    parameters = model.parameters()
    with tensorquill.init(model, sink=tensorquill.MemorySink()) as session:
        watch_accelerator(session, loss_name=None, data_wait=False)
        with pytest.raises(RuntimeError) as raised:
            acc.clip_grad_norm_(parameters, 1.)
        assert raised.value is failure
        assert next(parameters) is model.weight


def test_accelerate_iterates_after_unscale_and_records_the_return_once():
    acc = Accelerator(cpu=True)
    model = nn.Linear(1, 1, bias=False)
    sink = tensorquill.MemorySink()
    events = []

    def unscale():
        events.append("unscale")
        model.weight.grad.div_(2)

    def parameters():
        events.append("parameters")
        yield model.weight

    acc.unscale_gradients = unscale
    with tensorquill.init(model, sink=sink, auto_step=False) as session:
        watch_accelerator(session, loss_name=None, data_wait=False)
        model.weight.grad = torch.tensor([[4.]])
        assert acc.clip_grad_norm_(parameters(), 1.).item() == 2.
        session.step()
    assert events == ["unscale", "parameters"]
    row, = sink.records
    assert row["clip_grad_norm"] == 2. and "clip_calls" not in row


def test_accelerate_empty_list_iterator_is_not_an_empty_generator():
    import warnings

    acc = Accelerator(cpu=True)
    model = nn.Linear(1, 1)
    with tensorquill.init(model, sink=tensorquill.MemorySink()) as session:
        watch_accelerator(session, loss_name=None, data_wait=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert acc.clip_grad_norm_(iter([]), 1.).item() == 0.


def test_accelerate_unscales_before_iteration_and_observes_one_call():
    import accelerate

    def train(enabled):
        torch.manual_seed(7)
        acc = Accelerator(cpu=True)
        model = nn.Linear(1, 1, bias=False)
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.5)
        model, opt = acc.prepare(model, opt)
        events = []
        sink = tensorquill.MemorySink()

        def parameters():
            events.append(("parameters", torch.is_grad_enabled()))
            yield model.weight

        def unscale():
            events.append("unscale")
            model.weight.grad.div_(2)

        acc.unscale_gradients = unscale
        with tensorquill.init(model, enabled=enabled, sink=sink, clip_details=True, layers=()) as session:
            watch_accelerator(session, accelerator=acc, data_wait=False)
            for count in (33, 1):
                for _ in range(count):
                    model.weight.grad = torch.tensor([[4.]])
                    norm = acc.clip_grad_norm_(parameters(), max_norm=1.)
                    assert norm.item() == 2.
                opt.step()
        return (events, model.weight.detach(), model.weight.grad, opt.state[model.weight]["momentum_buffer"],
                torch.get_rng_state()), sink.records

    expected, _ = train(False)
    actual, rows = train(True)
    assert actual[0] == expected[0]
    for observed, original in zip(actual[1:], expected[1:], strict=True):
        assert torch.equal(observed, original)
    for count, row in zip((33, 1), rows, strict=True):
        assert row["clip_grad_norm"] == pytest.approx(2 * count ** 0.5)
        assert row.get("clip_calls", 1) == count
        clipping = row["clipping"]
        assert clipping["omitted"] == count - len(clipping["calls"]) == max(0, count - 32)
        for ordinal, call in enumerate(clipping["calls"], 1):
            assert (call["ordinal"], call["parameters"], call["norm"], call["norm_type"], call["limit"]) == (
                ordinal, [0], 2., 2., 1.)
            assert "coefficient" not in call and "changed" not in call and "optimizer" not in call
            if accelerate.__version__ == "1.1.0":
                assert (call["source"], call["outcome"]) == ("torch", "completed")
            elif accelerate.__version__ == "1.16.0" and torch.distributed.is_available():
                assert (call["source"], call["source_version"], call["outcome"]) == (
                    "accelerate", "1.16.0", "norm_only")


def test_getter_ignores_opaque_parameters_and_preserves_failure(monkeypatch):
    acc = Accelerator(cpu=True)
    model = nn.Linear(1, 1, bias=False)
    model.weight.grad = torch.tensor([[2.]])
    sink = tensorquill.MemorySink()
    result = torch.tensor(2., dtype=torch.float16)
    problem = RuntimeError("already unscaled")

    def getter(self, parameters, max_norm):
        if max_norm < 0:
            raise problem
        return result

    def unused():
        raise AssertionError("this path ignores the parameter source")
        yield

    monkeypatch.setattr(Accelerator, "clip_grad_norm_", getter)
    with tensorquill.init(model, auto_step=False, sink=sink, clip_details=True) as session:
        watch_accelerator(session, loss_name=None, data_wait=False)
        assert acc.clip_grad_norm_(unused(), 1) is result
        assert acc.clip_grad_norm_([nn.Parameter(torch.ones(1))], 1) is result
        assert acc.clip_grad_norm_([model.weight], 1) is result
        with pytest.raises(RuntimeError) as raised:
            acc.clip_grad_norm_([model.weight], -1)
        assert raised.value is problem
        with pytest.warns(RuntimeWarning, match="clipping parameters"):
            session.step()
    row, = sink.records
    assert "clip_grad_norm" not in row and "clip_calls" not in row
    assert row["clipping"] == {"version": 1, "incomplete": "unobserved", "calls": [
        {"ordinal": 1, "source": "custom", "outcome": "norm_only", "algorithm": "custom",
         "parameters": [0], "norm_type": 2., "norm": 2., "dtype": "float16", "limit": 1.},
        {"ordinal": 2, "source": "custom", "outcome": "failed", "algorithm": "custom",
         "parameters": [0], "norm_type": 2., "limit": -1.}]}
    assert model.weight.grad.item() == 2


def test_an_unavailable_accelerator_hook_marks_only_its_active_steps(monkeypatch):
    monkeypatch.delattr(Accelerator, "clip_grad_norm_")
    model = nn.Linear(1, 1, bias=False)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, auto_step=False, sink=sink, clip_details=True) as session:
        session.step()
        watch = watch_accelerator(session, loss_name=None, data_wait=False)
        session.step()
        model.weight.grad = torch.tensor([[2.]])
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        session.step()
        watch.close()
        session.step()
    before, missing, partial, after = (row["clipping"] for row in sink.records)
    assert before == after == {"version": 1, "calls": [], "omitted": 0}
    assert missing == {"version": 1, "calls": [], "incomplete": "unobserved"}
    assert partial["incomplete"] == "unobserved" and "omitted" not in partial
    inner, = partial["calls"]
    assert inner["source"] == "torch" and inner["norm"] == 2


def test_overlapping_optimizer_clips_keep_their_own_return_and_exception(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    acc = Accelerator(cpu=True)
    model = nn.Linear(1, 1)
    opts = [torch.optim.SGD([p], lr=0.1) for p in model.parameters()]
    model.weight.grad = torch.tensor([[2.]])
    model.bias.grad = torch.tensor([3.])
    entered, release = Event(), Event()
    failure = ValueError("second optimizer failed")
    sink = tensorquill.MemorySink()

    def clip(self, parameters, max_norm):
        if parameters[0] is model.bias:
            raise failure
        entered.set()
        assert release.wait(10)
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

    monkeypatch.setattr(Accelerator, "clip_grad_norm_", clip)
    with tensorquill.init(model, auto_step=False, sink=sink, clip_details=True) as session:
        watch_accelerator(session, accelerator=acc, data_wait=False)
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(acc.clip_grad_norm_, opts[0].param_groups[0]["params"], 1.)
            try:
                assert entered.wait(10)
                with pytest.raises(ValueError) as error:
                    acc.clip_grad_norm_(opts[1].param_groups[0]["params"], 0.5)
                assert error.value is failure
            finally:
                release.set()
            assert pending.result().item() == 2.
        session.step()
    row, = sink.records
    assert row["clip_grad_norm"] == 2. and "clip_calls" not in row
    first, second = row["clipping"]["calls"]
    assert (first["ordinal"], first["parameters"], first["source"], first["outcome"]) == (1, [0], "torch", "completed")
    assert (second["ordinal"], second["parameters"], second["outcome"]) == (2, [1], "failed")
    assert "optimizer" not in first and "optimizer" not in second and model.bias.grad.item() == 3.


def test_sharded_return_preserves_only_the_cast_norm():
    from accelerate import DistributedType

    class Delegating(Accelerator):
        sharded = False

        @property
        def distributed_type(self):
            return DistributedType.FSDP if self.sharded else super().distributed_type

        @property
        def is_fsdp2(self):
            return False

    class Cast(nn.Linear):
        def clip_grad_norm_(self, max_norm, norm_type):
            # FSDP computes the multiplier before casting its return to the gradient dtype.
            total = torch.linalg.vector_norm(self.weight.grad.float(), norm_type)
            self.weight.grad.mul_((max_norm / (total + 1.e-6)).clamp(max=1.).half())
            return total.half()

    acc = Delegating(cpu=True)
    model = acc.prepare(Cast(2, 1, bias=False).half())
    model.weight.grad = torch.tensor([[1., 1.]], dtype=torch.float16)
    sink = tensorquill.MemorySink()
    acc.sharded = True
    with tensorquill.init(model, auto_step=False, sink=sink, clip_details=True) as session:
        watch_accelerator(session, accelerator=acc, data_wait=False)
        returned = acc.clip_grad_norm_(model.parameters(), 1.)
        session.step()
    row, = sink.records
    call, = row["clipping"]["calls"]
    assert call["source"] == "accelerate" and call["outcome"] == "norm_only"
    assert call["dtype"] == "float16" and call["norm"] == returned.item() == 1.4140625
    assert (model.weight.grad < 1).all()
    assert "clip_grad_norm_whole" not in row
    assert not {"coefficient", "changed", "scope", "optimizer"}.intersection(call)


def test_accelerate_mesh_scope_requires_the_returned_dtensor():
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate, distribute_tensor

    acc = Accelerator(cpu=True)
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        mesh = init_device_mesh("cpu", (1,))
        model = nn.Linear(2, 1, bias=False)
        model.weight = nn.Parameter(distribute_tensor(torch.ones(1, 2), mesh, [Replicate()]))
        sink = tensorquill.MemorySink()
        with tensorquill.init(model, auto_step=False, sink=sink, clip_details=True, layers=()) as session:
            watch_accelerator(session, accelerator=acc, data_wait=False)
            returns = []
            for limit in (1., float("inf")):
                model.weight.grad = distribute_tensor(torch.tensor([[3., 4.]]), mesh, [Replicate()])
                returns.append(acc.clip_grad_norm_(model.parameters(), limit))
                expected = [[0.6, 0.8]] if limit == 1. else [[3., 4.]]
                torch.testing.assert_close(model.weight.grad.to_local(), torch.tensor(expected))
                session.step()
        for limit, row, returned in zip((1., "inf"), sink.records, returns, strict=True):
            call, = row["clipping"]["calls"]
            assert row["clip_grad_norm"] == 5. and call["limit"] == limit
            assert not {"coefficient", "changed", "scope"}.intersection(call)
            if isinstance(returned, DTensor):
                assert row["clip_grad_norm_whole"] is True and call["source"] == "torch"
            else:
                assert "clip_grad_norm_whole" not in row and call["norm"] == 5.
                assert (call["source"], call["outcome"]) == ("accelerate", "norm_only")
    finally:
        dist.destroy_process_group()


def test_compiled_accelerator_clipping_matches_the_unwatched_graph():
    def run(enabled, details=False):
        torch._dynamo.reset()
        model = nn.Linear(1, 1, bias=False)
        acc = Accelerator(cpu=True)
        graphs = []
        sink = tensorquill.MemorySink()

        def compile_graph(graph, inputs):
            graphs.append(graph)
            return graph.forward

        with tensorquill.init(model, enabled=enabled, auto_step=False, sink=sink, layers=(), clip_details=details) as session:
            watch_accelerator(session, accelerator=acc, data_wait=False)

            @torch.compile(backend=compile_graph, fullgraph=True)
            def clip(parameter):
                return acc.clip_grad_norm_([parameter], 1.)

            for _ in range(3):
                model.weight.grad = torch.tensor([[2.]])
                assert clip(model.weight).item() == 2.
                assert model.weight.grad.item() == pytest.approx(1., abs=1.e-6)
                session.step()
        if details:
            assert len(sink.records) == 3
            for row in sink.records:
                assert row["clipping"]["calls"] == [] and row["clipping"]["incomplete"] == "compiled"
        return len(graphs)

    try:
        assert run(False) == run(True) == run(True, True) == 1
    finally:
        torch._dynamo.reset()


def test_unobservable_bound_clip_and_an_ordinary_watch_have_separate_lifetimes():
    custom, ordinary = Accelerator(cpu=True), Accelerator(cpu=True)
    custom.clip_grad_norm_ = lambda params, limit: torch.tensor(3.)
    model = nn.Linear(1, 1)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, auto_step=False, sink=sink, clip_details=True) as session:
        watch_accelerator(session, accelerator=ordinary, data_wait=False)
        bypass = watch_accelerator(session, accelerator=custom, data_wait=False)
        assert custom.clip_grad_norm_(model.parameters(), 1.).item() == 3.
        session.step()
        bypass.close()
        model.weight.grad = torch.tensor([[2.]])
        ordinary.clip_grad_norm_(model.parameters(), 1.)
        session.step()
    missing, observed = (row["clipping"] for row in sink.records)
    assert missing == {"version": 1, "calls": [], "incomplete": "unobserved"}
    assert len(observed["calls"]) == 1 and observed["omitted"] == 0 and "incomplete" not in observed


def test_accelerate_preserves_ordinary_parameter_sources():
    _ordinary_sources(False)


def test_detailed_accelerate_preserves_ordinary_parameter_sources():
    _ordinary_sources(True)


def _ordinary_sources(details):
    from collections import deque

    model = nn.Linear(1, 1, bias=False)
    acc = Accelerator(cpu=True)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, auto_step=False, layers=(), clip_details=details) as session:
        watch_accelerator(session, accelerator=acc, data_wait=False)
        for parameters in (dict(model.named_parameters()).values(), nn.ParameterList(model.parameters()),
                           deque(model.parameters()), iter(dict(model.named_parameters()).values())):
            session.record_grad_norm(3.)
            model.weight.grad = torch.tensor([[4.]])
            assert acc.clip_grad_norm_(parameters, 1.).item() == 4.
            session.step()
    assert [(row["clip_grad_norm"], row["clip_calls"]) for row in sink.records] == [(5., 2)] * 4
    if details:
        for row in sink.records:
            assert row["clipping"]["omitted"] == 0 and "incomplete" not in row["clipping"]
            first, second = row["clipping"]["calls"]
            assert first["norm"] == 3. and second["norm"] == 4. and second["parameters"] == [0]


def test_accelerate_enters_the_parameter_iterator_once_in_the_original_order():
    def train(enabled):
        acc = Accelerator(cpu=True)
        model = nn.Linear(1, 1, bias=False)
        model.weight.grad = torch.tensor([[4.]])
        events = []

        class Parameters:
            yielded = False

            def __iter__(self):
                events.append(("iter", torch.is_grad_enabled()))
                return self

            def __length_hint__(self):
                events.append(("hint", torch.is_grad_enabled()))
                return 1

            def __next__(self):
                events.append(("next", torch.is_grad_enabled()))
                if self.yielded:
                    raise StopIteration
                self.yielded = True
                return model.weight

        acc.unscale_gradients = lambda: events.append("unscale")
        sink = tensorquill.MemorySink()
        with tensorquill.init(model, enabled=enabled, auto_step=False, sink=sink) as session:
            watch_accelerator(session, accelerator=acc, loss_name=None, data_wait=False)
            norm = acc.clip_grad_norm_(Parameters(), 1.)
            session.step()
        if enabled:
            assert sink.records[0]["clip_grad_norm"] == 4.
        return events, norm.item(), model.weight.grad.item()

    assert train(True) == train(False)


def test_an_unobservable_accelerator_source_withholds_a_partial_aggregate(monkeypatch):
    class Opaque:
        def __iter__(self):
            raise AssertionError("the getter does not read the source")

    source = Opaque()

    def getter(self, parameters, max_norm):
        assert parameters is source
        return torch.tensor(4.)

    monkeypatch.setattr(Accelerator, "clip_grad_norm_", getter)
    acc = Accelerator(cpu=True)
    model = nn.Linear(1, 1)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, auto_step=False, sink=sink) as session:
        watch_accelerator(session, loss_name=None, data_wait=False)
        session.record_grad_norm(3.)
        assert acc.clip_grad_norm_(source, 1.).item() == 4.
        with pytest.warns(RuntimeWarning, match="clipping parameters"):
            session.step()
    assert "clip_grad_norm" not in sink.records[0]


def test_accelerate_detailed_boundaries_match_equivalent_plain_loop_calls():
    import accelerate
    from test_integration_twins import exact

    def run(adapter):
        model = nn.Linear(1, 1, bias=False)
        model.weight.grad = torch.tensor([[2.]])
        sink = tensorquill.MemorySink()
        acc = Accelerator(cpu=True)
        bypass = Accelerator(cpu=True)
        bypass.clip_grad_norm_ = lambda params, limit: None
        with tensorquill.init(model, sink=sink, auto_step=False, clip_details=True) as session:
            if adapter:
                watch_accelerator(session, accelerator=acc, data_wait=False)
                acc.clip_grad_norm_(model.parameters(), 1.)
            else:
                params = list(model.parameters())
                marker = session.before_clip(params, algorithm="norm", limit=1., source="accelerate",
                                             source_version=accelerate.__version__)
                marker.record(acc.clip_grad_norm_(params, 1.))
            session.step()
            if adapter:
                unavailable = watch_accelerator(session, accelerator=bypass, data_wait=False)
            else:
                unavailable = session.before_clip(None, algorithm="norm")
            session.record_grad_norm(3.)
            bypass.clip_grad_norm_(model.parameters(), 1.)
            session.step()
            if adapter:
                unavailable.close()
            else:
                unavailable.record(None)
            session.step()
        return [row["clipping"] for row in sink.records]

    plain = run(False)
    assert plain[0]["calls"][0]["norm"] == 2.
    assert plain[1]["incomplete"] == "unobserved" and "omitted" not in plain[1]
    assert plain[2] == {"version": 1, "calls": [], "omitted": 0}
    assert exact(run(True)) == exact(plain)
