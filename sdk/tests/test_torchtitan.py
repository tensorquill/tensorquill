"""The installed TorchTitan 0.4.0 engine drives a one-rank arithmetic control."""

from importlib.util import find_spec

import pytest

import tensorquill as tq

pytestmark = pytest.mark.skipif(find_spec("torchtitan") is None, reason="TorchTitan is not installed")


def test_only_completed_engine_updates_end_steps(tmp_path, monkeypatch):
    from _titan_cpu import Scale, config
    from tensorquill import manifest
    from tensorquill.evidence_provenance import provenance_summary
    from tensorquill.integrations.torchtitan import build_trainer
    from torchtitan.components.data.loader import DataloaderExhaustedError

    path = tmp_path / "engine.rank0.jsonl"
    declared = {"dirty": False, "seed.data": 3, "requested.batch_size": 8, "effective.batch_size": 2}
    trainer = build_trainer(config(monkeypatch, tmp_path), sink=tq.JsonlSink(path), run_id="engine",
                            every=2, grads=True, provenance=declared)
    try:
        assert trainer.engine.load_checkpoint() is False
        batches = trainer.microbatch_generator(trainer.dataloader)
        for _ in range(3):
            trainer.train_step(batches)
        with pytest.raises(DataloaderExhaustedError):
            trainer.train_step(batches)
    finally:
        trainer.close()
    steps = tq.load_records(path, all_attempts=True)
    assert [r["step"] for r in steps] == [1, 2, 3]
    assert [r["lr"] for r in steps] == [[.25], [.1875], [.125]]
    assert [r["scalars"]["train/loss"] for r in steps] == [2., 1.5, 1.125]
    assert all(r["microbatches"] == 2 and "step_skipped" not in r for r in steps)
    assert all(r["grad_norm"] == r["clip_grad_norm"] == 2 and r["clip_grad_norm_whole"] for r in steps)
    observed = provenance_summary(manifest.read_manifest(tmp_path / "engine.run.json"), steps)
    current = observed["setup_provenance"]["current"]
    assert {r["attempt"] for r in steps} == {current["attempt"]}
    with tq.init(Scale(), sink=tq.MemorySink(), provenance=declared) as plain:
        reference = provenance_summary(plain.manifest)["setup_provenance"]["current"]["fields"]
    for key, value in declared.items():
        assert current["fields"][key] == dict(reference[key], attempt=current["attempt"])
        assert reference[key]["state"] == "declared" and reference[key]["value"] == value
    for name, *case in (
        ("as-planned", "drop", (2, 2, 2), 3, "matched", []),
        ("one-update-short", "drop", (2, 2, 2), 4, "matched", [("total_updates", 3, 4, 3)]),
        ("fewer-groups", "drop", (2, 1, 2), 3, "mismatch", [("grouping", 2, 2, 1)]),
        # Three unnamed groups may be a dropped tail of one and a whole update. Four cannot be.
        ("more-groups", "drop", (2, 4), 2, "mismatch", [("grouping", 2, 2, 4)]),
        ("leftover-or-extra-group", "drop", (2, 3), 2, "unavailable", []),
        ("tail-with-no-known-end", "flush", (2, 2, 1), 3, "unavailable", []),
    ):
        with monkeypatch.context() as patch:
            check_plan_groups(patch, tmp_path / name, *case)


def test_training_inputs_and_update_sizes_use_the_applied_rate(tmp_path, monkeypatch):
    from _titan_cpu import config
    from tensorquill.integrations.torchtitan import build_trainer

    sink = tq.MemorySink()
    trainer = build_trainer(config(monkeypatch, tmp_path), sink=sink, updates=True)
    try:
        trainer.engine.load_checkpoint()
        batches = trainer.microbatch_generator(trainer.dataloader)
        trainer.train_step(batches)
        trainer.train_step(batches)
    finally:
        trainer.close()
    steps = [r for r in sink.records if "seq" not in r]
    assert [r["update_rms"]["layers.0.weight"] for r in steps] == [.25, .1875]
    for row in steps:
        data = row["data"]
        assert data["batches"] == 2
        assert data["input_tokens"] == data["non_pad_tokens"] == data["loss_tokens"] == 4
        assert data["pad_tokens"] == 0
    with monkeypatch.context() as patch:
        check_plan_fields(patch, tmp_path / "planned")


def test_checkpoint_initialization_is_not_an_update(tmp_path, monkeypatch):
    from _titan_cpu import checkpoints, config
    from tensorquill.integrations.torchtitan import build_trainer

    sink = tq.MemorySink()
    trainer = build_trainer(checkpoints(config(monkeypatch, tmp_path)), sink=sink, every=1,
                            updates=True, record_folder=True)
    engine = trainer.engine
    try:
        assert engine.load_checkpoint() is False
        optimizer = next(iter(engine.optim.optimizers))
        assert not optimizer.state
        assert engine.save_checkpoint() is True
        assert optimizer.state and all(v["step"] == 0 for v in optimizer.state.values())
        assert engine.model_parts[0].layers[0].weight.item() == 1
        optimizer.param_groups[0]["lr"] = 0.
        trainer.train_step(trainer.microbatch_generator(trainer.dataloader))
        assert engine.model_parts[0].layers[0].weight.item() == 1
    finally:
        trainer.close()
    rows = [r for r in sink.records if "seq" not in r]
    assert [r["step"] for r in rows] == [1]
    assert rows[0]["lr"] == [0.]
    save = rows[0]["checkpoint"]["save"]
    assert save["after_step"] is None
    assert save["folder"] == str(tmp_path / "checkpoint" / "step-0")


def test_only_confirmed_saves_are_recorded(tmp_path, monkeypatch):
    from concurrent.futures import Future
    from torchtitan.components.checkpointer.dcp import AsyncMode
    from _titan_cpu import checkpoints, config
    from tensorquill.integrations.torchtitan import build_trainer

    sink = tq.MemorySink()
    trainer = build_trainer(checkpoints(config(monkeypatch, tmp_path)), sink=sink, every=2)
    engine = trainer.engine
    manager = engine.checkpointer
    pending = Future()
    try:
        engine.load_checkpoint()
        batches = trainer.microbatch_generator(trainer.dataloader)
        trainer.train_step(batches)
        assert engine.save_checkpoint() is False
        trainer.train_step(batches)
        with monkeypatch.context() as patch:
            def fail(*args, **kwargs):
                raise OSError("storage full")
            patch.setattr(manager, "dcp_save", fail)
            with pytest.raises(OSError, match="storage full"):
                engine.save_checkpoint()
            manager.async_mode = AsyncMode.ASYNC
            patch.setattr(manager, "dcp_save", lambda *args, **kwargs: pending)
            with pytest.warns(RuntimeWarning, match="completion is unknown") as queued:
                assert engine.save_checkpoint() is True
                assert not pending.done()
                pending.set_result(None)
                assert engine.save_checkpoint() is True
            assert len(queued) == 1
        trainer.train_step(batches)
        assert engine.save_checkpoint(last_step=True) is True
    finally:
        pending.cancel()
        trainer.close()
    rows = [r for r in sink.records if "seq" not in r]
    assert [r["checkpoint"]["save"]["after_step"] for r in rows if "save" in r.get("checkpoint", {})] == [3]
    assert "folder" not in rows[-1]["checkpoint"]["save"]


def test_full_restore_starts_a_new_attempt(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import subprocess
    import sys
    import _titan_cpu

    initial = _titan_cpu.attempt(monkeypatch, tmp_path, -1)
    from tensorquill.integrations.torchtitan import build_trainer

    sink = tq.MemorySink()
    trainer = build_trainer(_titan_cpu.checkpoints(_titan_cpu.config(monkeypatch, tmp_path), load=2), sink=sink)
    try:
        assert trainer.engine.load_checkpoint()
        trainer.train_step(trainer.microbatch_generator(trainer.dataloader))
    finally:
        trainer.close()
    row, = [r for r in sink.records if "seq" not in r]
    assert row["step"] == 3 and row["checkpoint"]["load"]["saved_after_step"] == 2
    assert "folder" not in row["checkpoint"]["load"]
    assert [r["step"] for r in initial["steps"]] == [1, 2, 3]
    assert initial["steps"][1]["checkpoint"]["save"]["after_step"] == 2
    subprocess.run([sys.executable, _titan_cpu.__file__, tmp_path], cwd=tmp_path, check=True, timeout=90)
    resumed = json.loads((tmp_path / "restart.json").read_text())
    assert resumed["cursor"] == 4 and resumed["weight"] == initial["weight"] == .4375
    assert len(resumed["steps"]) == 1
    row = resumed["steps"][0]
    assert row["step"] == 3 and row["run_id"] == "restart"
    assert row["attempt"] != initial["steps"][0]["attempt"]
    assert row["lr"] == [.125] and row["scalars"]["train/loss"] == 1.125
    note = row["checkpoint"]["load"]
    assert note["saved_after_step"] == 2 and note["contents"]["state"] == "unavailable"
    assert Path(note["folder"]) == tmp_path / "checkpoint" / "step-2"
    assert note["contents"] == {"state": "unavailable", "why": "layout"}

    from tensorquill import evidence
    from test_integration_twins import assert_same_records

    history = initial["steps"] + resumed["steps"]
    kept = evidence.resolve_attempts(history)
    assert kept == initial["steps"][:2] + resumed["steps"]
    skipped = evidence.build_evidence(history)["not_checked"]
    assert any(item["check"] == "resume_state" and item["step"] == 3 and
               "none of its files is one TensorQuill's folder reader knows" in item["reason"] for item in skipped)
    subprocess.run([sys.executable, _titan_cpu.__file__, tmp_path, "rollback"], cwd=tmp_path, check=True, timeout=90)
    rollback = json.loads((tmp_path / "rollback.json").read_text())
    assert rollback["cursor"] == 2 and rollback["weight"] == .4375
    assert [r["step"] for r in rollback["steps"]] == [2, 3]
    assert rollback["steps"][0]["checkpoint"]["load"]["saved_after_step"] == 1
    assert "load" not in rollback["steps"][1].get("checkpoint", {})
    assert len({r["attempt"] for r in history + rollback["steps"]}) == 3
    assert evidence.resolve_attempts(history + rollback["steps"]) == initial["steps"][:1] + rollback["steps"]
    for load in (-1, 2, 1):
        _titan_cpu.plain(tmp_path, 2, load=load)
        assert_same_records(tmp_path / f"attempt-{load}.jsonl", tmp_path / f"plain-{load}.jsonl")
    with monkeypatch.context() as patch:
        check_plan_restores(patch, tmp_path / "planned")


@pytest.mark.parametrize("excluded", ["train_state", "optimizer", "lr_scheduler", "dataloader"])
def test_incomplete_restore_has_no_position(tmp_path, monkeypatch, excluded):
    from _titan_cpu import attempt

    attempt(monkeypatch, tmp_path, -1)
    with pytest.warns(RuntimeWarning, match="full restore"):
        resumed = attempt(monkeypatch, tmp_path, 2, exclude=[excluded, "lr_scheduler"] if excluded == "optimizer" else [excluded])
    assert not resumed["steps"]


def test_chunked_loss_refuses_head_measurements(tmp_path, monkeypatch):
    import torch
    from _titan_cpu import config, model
    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.training_engine import TrainingEngine
    from tensorquill.integrations.torchtitan import build_trainer

    cfg = config(monkeypatch, tmp_path)

    def chunked(engine, **kwargs):
        model(engine, **kwargs)
        decoder = engine.model_parts[0]
        decoder.lm_head = torch.nn.Linear(1, 2, bias=False)
        torch.nn.init.zeros_(decoder.lm_head.weight)
        engine.loss_fn = ChunkedLossWrapper.Config(num_chunks=2).build()
        engine.loss_fn.set_lm_head(decoder.lm_head)

    monkeypatch.setattr(TrainingEngine, "_initialize_model", chunked)
    sink = tq.MemorySink()
    trainer = build_trainer(cfg, sink=sink, probe=torch.tensor([90, 90]), probe_every=1)
    try:
        with pytest.warns(RuntimeWarning, match="hidden states.*lm_head.*chunked.*logits.*log Z.*BF16/FP32"):
            trainer.engine.load_checkpoint()
        trainer.train_step(trainer.microbatch_generator(trainer.dataloader))
    finally:
        trainer.close()
    row, = [r for r in sink.records if "seq" not in r]
    assert row["step"] == 1 and row["microbatches"] == 2
    assert row["scalars"]["train/loss"] == pytest.approx(.69314718)
    assert row["probe"]["head"].keys() == {"not_read"}
    assert row["probe"]["histograms"] and row["layers"]["layers.0"]["abs_max"] == 3


def test_validation_and_probes_stay_out_of_training(tmp_path, monkeypatch):
    import torch
    from _titan_cpu import config, validation
    from tensorquill.integrations.torchtitan import build_trainer

    phases = []
    sink = tq.MemorySink()
    trainer = build_trainer(validation(monkeypatch, config(monkeypatch, tmp_path)), sink=sink,
                            probe=torch.tensor([100, 100]), probe_every=2)
    engine = trainer.engine
    capture = tq.init

    def opening(*args, **kwargs):
        nonlocal session
        session = capture(*args, **kwargs)
        return session

    session = None
    monkeypatch.setattr(tq, "init", opening)
    model = engine.model_parts[0]
    model.register_forward_pre_hook(lambda *_: phases.append(session.current_phase))
    try:
        engine.load_checkpoint()
        batches = trainer.microbatch_generator(trainer.dataloader)
        trainer.train_step(batches)
        trainer.validator.validate(engine.model_parts, 1)
        assert phases == ["train", "train", "eval"] and session.current_phase == "train"
        trainer.train_step(batches)
        trainer.train_step(batches)
        def fail(*args):
            raise RuntimeError("validation error")
        monkeypatch.setattr(model, "forward", fail)
        with pytest.raises(RuntimeError, match="validation error"):
            trainer.validator.validate(engine.model_parts, 3)
        assert session.current_phase == "train"
    finally:
        trainer.close()
    steps = [r for r in sink.records if "seq" not in r]
    assert [r["step"] for r in steps if "probe" in r] == [2]
    assert [r["layers"]["layers.0"]["abs_max"] for r in steps] == [3., 2.25, 1.6875]


@pytest.mark.parametrize("failure", ["init", "data", "record_grads", "record_updates", "log",
                                    "record_grad_norm", "step", "next_step", "phase", "checkpoint_manifest", "close"])
def test_observation_preserves_training_errors(tmp_path, monkeypatch, failure):
    import warnings
    from _titan_cpu import checkpoints, config, validation
    from tensorquill.integrations.torchtitan import build_trainer

    cfg = validation(monkeypatch, config(monkeypatch, tmp_path))
    if failure == "checkpoint_manifest":
        checkpoints(cfg)
    error = ValueError("training interrupted")
    sink = tq.MemorySink()
    trainer = build_trainer(cfg, sink=sink, updates=True)
    engine = trainer.engine
    original = tq.Session.close
    seen = []

    def broken(*args, **kwargs):
        seen.append(failure)
        if failure == "close":
            original(*args, **kwargs)
        raise RuntimeError("observer failed")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(tq if failure == "init" else tq.Session, failure,
                        property(broken) if failure == "next_step" else broken)
    with warnings.catch_warnings(), pytest.raises(ValueError) as thrown:
        warnings.simplefilter("error")
        try:
            engine.load_checkpoint()
            batches = trainer.microbatch_generator(trainer.dataloader)
            trainer.train_step(batches)
            assert engine.model_parts[0].layers[0].weight.item() == .75
            trainer.validator.validate(engine.model_parts, 1)
            if failure == "checkpoint_manifest":
                monkeypatch.setattr(engine.checkpointer, "save", lambda *a, **kw: True)
                engine.save_checkpoint()
            monkeypatch.setattr(engine.optim, "step", fail)
            trainer.train_step(batches)
        finally:
            trainer.close()
    assert thrown.value is error and seen
    # Without a pre-clip read the core would retry after clipping. Never publish that as the original gradient.
    expected = [] if failure in ("init", "step", "next_step", "record_grads", "data") else [1]
    assert [r["step"] for r in sink.records if "seq" not in r] == expected


@pytest.mark.parametrize("case", ["disabled", "start_step", "optimizer graph", "training graphs", "tensor parallel",
                                  "version", "every", "seed", "invalid step"])
def test_unsupported_capture_cannot_guess_progress(tmp_path, monkeypatch, case):
    from contextlib import nullcontext
    import torchtitan
    from _titan_cpu import checkpoints, config
    from tensorquill.integrations.torchtitan import build_trainer

    cfg = config(monkeypatch, tmp_path)
    if case in ("seed", "invalid step"):
        checkpoints(cfg)
    sink = tq.MemorySink()
    options = {"start_step": 42} if case == "start_step" else {}
    if case == "every":
        options["every"] = 0
    trainer = build_trainer(cfg, sink=sink, enabled=case != "disabled", **options)
    engine = trainer.engine
    disabled = []
    if case == "disabled":
        capture = tq.init

        def opening(*args, **kwargs):
            session = capture(*args, **kwargs)
            disabled.append(session)
            return session

        monkeypatch.setattr(tq, "init", opening)
    if case == "version":
        monkeypatch.setattr(torchtitan, "__version__", "0.5.0")
    elif case == "optimizer graph":
        engine.config.optim.enable_cuda_graph = True
    elif case == "training graphs":
        engine.config.training.disable_cuda_graphs = False
    elif case == "tensor parallel":
        engine.config.parallelism.tensor_parallel_degree = 2
    elif case == "invalid step":
        def restore(step):
            engine.load_state_dict({"step": True, "ntokens_seen": 0})
            return True
        monkeypatch.setattr(engine.checkpointer, "load", restore)
    try:
        if case == "seed":
            assert engine.save_checkpoint() is True
            assert (tmp_path / "checkpoint" / "step-0").is_dir()
        reason = {"every": "every", "version": "0.4.0", "seed": "full restore", "invalid step": "num_completed_steps",
                  "start_step": "start_step", "tensor parallel": "tensor parallel"}.get(case, "CUDA graphs")
        with (nullcontext() if case == "disabled" else pytest.warns(RuntimeWarning, match=reason)):
            loaded = engine.load_checkpoint()
            if case == "seed":
                assert loaded is True
        assert not engine.model_parts[0].layers[0]._forward_hooks
        trainer.train_step(trainer.microbatch_generator(trainer.dataloader))
    finally:
        trainer.close()
    assert not sink.records
    if case == "disabled":
        assert len(disabled) == 1 and isinstance(disabled[0], tq.DisabledSession)
        assert engine.model_parts[0].layers[0].weight.item() == .75
    plans = {"every": ({"microbatches": 2}, 1, "needs a tail"),
             "tensor parallel": ({"microbatches": 2, "tail": "drop"}, 2, "pipeline parallelism")}
    if case in plans:
        with monkeypatch.context() as patch:
            check_plan_refusal(patch, tmp_path / "planned", *plans[case])


def test_sessions_and_hooks_have_one_owner(tmp_path, monkeypatch):
    from unittest.mock import patch

    import torch
    from _titan_cpu import config
    from tensorquill.integrations.torchtitan import build_trainer
    from torchtitan.trainer import Trainer
    from torchtitan.training_engine import TrainingEngine

    left, right = tq.MemorySink(), tq.MemorySink()
    a = build_trainer(config(monkeypatch, tmp_path), sink=left, run_id="a")
    b = build_trainer(config(monkeypatch, tmp_path, values=(2, 4)), sink=right, run_id="b")
    assert Trainer.engine_cls is TrainingEngine
    try:
        # Constructing a tensor from host data on the model device synchronizes CUDA at setup.
        with patch.object(torch, "tensor", wraps=torch.tensor) as from_host:
            a.engine.load_checkpoint()
            b.engine.load_checkpoint()
        assert not [call for call in from_host.call_args_list if call.kwargs.get("device") is not None]
        layer = a.engine.model_parts[0].layers[0]
        hooks = tuple(layer._forward_hooks.values())
        assert hooks
        graphs = []

        def backend(graph, inputs):
            graphs.append(graph)
            return graph.forward

        layer.compile(backend=backend, fullgraph=True)
        batches = a.microbatch_generator(a.dataloader)
        a.train_step(batches)
        b.train_step(b.microbatch_generator(b.dataloader))
        a.train_step(batches)
        replacement = lambda *args: None
        a.metrics_processor.log = replacement
        b.close()
    finally:
        a.close()
        b.close()
    assert len(graphs) == 1 and tuple(layer._forward_hooks.values()) == hooks
    assert a.metrics_processor.log is replacement
    assert [r["scalars"]["train/loss"] for r in left.records if "seq" not in r] == [2., 1.5]
    assert [r["scalars"]["train/loss"] for r in right.records if "seq" not in r] == [3.]
    assert {r["run_id"] for r in left.records} == {"a"} and {r["run_id"] for r in right.records} == {"b"}
    a.engine.load_checkpoint()
    assert tuple(layer._forward_hooks.values()) == hooks


@pytest.mark.parametrize("fault", ["unmatched", "repeated", "jump", "late"])
def test_only_a_matched_forward_and_single_advance_can_commit(tmp_path, monkeypatch, fault):
    import torch
    from _titan_cpu import config
    from tensorquill.integrations.torchtitan import build_trainer

    sink = tq.MemorySink()
    trainer = build_trainer(config(monkeypatch, tmp_path), sink=sink)
    engine = trainer.engine
    batches = iter(trainer.dataloader)

    def forward():
        engine.forward_backward(microbatch_groups=[[next(batches)], [next(batches)]],
                                global_loss_token_counts=4, global_routing_token_counts=torch.tensor([4]))

    try:
        if fault == "late":
            forward()
        engine.load_checkpoint()
        if fault == "unmatched":
            engine.loss = torch.tensor(0.)
        else:
            forward()
        if fault == "repeated":
            forward()
        if fault == "jump":
            engine.num_completed_steps = 9
        engine.optim_step()
    finally:
        trainer.close()
    assert not sink.records
    if fault == "repeated":
        # Closing on a failure writes the step still held. Stopping on a repeat drops it, unless it was flushed.
        for boundary, kept in (("failed", [1, 2]), ("flushed", [1, 2]), ("repeated", [1])):
            with monkeypatch.context() as patch:
                check_plan_unfinished(patch, tmp_path / boundary, boundary, kept)


@pytest.mark.parametrize("targets", [0, 2])
def test_unknown_counts_and_rates_never_read_device_values(tmp_path, monkeypatch, targets):
    import torch
    from _titan_cpu import config
    from tensorquill.integrations.torchtitan import build_trainer

    trainer = build_trainer(config(monkeypatch, tmp_path), sink=(sink := tq.MemorySink()))
    engine = trainer.engine
    try:
        engine.load_checkpoint()
        batches = iter(trainer.dataloader)
        batch, other = next(batches), next(batches)
        batch.loss_token_counts = torch.tensor(targets)
        batch.routing_token_counts = torch.empty(1, device="meta")
        other.loss_token_counts = torch.empty((), device="meta")
        with pytest.warns(RuntimeWarning, match="token counts"):
            engine.forward_backward(microbatch_groups=[[batch], [other]], global_loss_token_counts=4,
                                    global_routing_token_counts=torch.tensor([4]))
        opt = next(iter(engine.optim.optimizers))
        applied = engine.optim.step

        def actual(*args, **kwargs):
            opt.param_groups[0]["lr"] = .25
            return applied(*args, **kwargs)

        monkeypatch.setattr(engine.optim, "step", actual)
        opt.param_groups[0]["lr"] = torch.empty((), device="meta")
        with pytest.warns(RuntimeWarning, match="learning rate"):
            engine.optim_step()
    finally:
        trainer.close()
    row, = sink.records
    assert row["microbatches"] == 2 and "lr" not in row
    data = row["data"]
    assert data["batches"] == 2 and data["input_tokens"] == 4
    if targets:
        assert data["batches_counted"] == 1 and data["loss_tokens"] == 2
    else:
        assert data["batches_counted"] == 0 and "loss_tokens" not in data
    assert data["coverage_complete"] is False and "loss_frac" not in data


def test_failed_cleanup_cannot_replace_a_trainer_exception(tmp_path, monkeypatch):
    from _titan_cpu import config
    from tensorquill.integrations.torchtitan import build_trainer

    sink = tq.MemorySink()
    trainer = build_trainer(config(monkeypatch, tmp_path), sink=sink, updates=True)
    opt = next(iter(trainer.engine.optim.optimizers))
    register = opt.register_step_post_hook

    def lose_observer(callback):
        handle = register(callback)
        remove = handle.remove

        def detach():
            remove()
            raise RuntimeError("observer removal failed")
        handle.remove = detach
        return handle

    monkeypatch.setattr(opt, "register_step_post_hook", lose_observer)
    error = ValueError("failed in training")
    with pytest.raises(ValueError) as raised:
        try:
            trainer.engine.load_checkpoint()
            trainer.train_step(trainer.microbatch_generator(trainer.dataloader))
            raise error
        finally:
            trainer.close()
    assert raised.value is error
    assert sink.records[0]["step"] == 1


def test_slow_writer_does_not_hold_training_or_another_session(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from _titan_cpu import config
    from tensorquill.integrations.torchtitan import build_trainer

    blocked, release = Event(), Event()

    class Slow(tq.MemorySink):
        def write(self, records):
            blocked.set()
            assert release.wait(10)
            super().write(records)

    slow = Slow()
    trainer = build_trainer(config(monkeypatch, tmp_path), sink=slow, every=1)
    with ThreadPoolExecutor() as pool:
        try:
            def train():
                trainer.engine.load_checkpoint()
                batches = trainer.microbatch_generator(trainer.dataloader)
                for _ in range(3):
                    trainer.train_step(batches)

            work = pool.submit(train)
            assert blocked.wait(5)
            work.result(timeout=3)
            closing = pool.submit(trainer.close)
            other = tq.MemorySink()
            second = build_trainer(config(monkeypatch, tmp_path), sink=other)
            try:
                second.engine.load_checkpoint()
                second.train_step(second.microbatch_generator(second.dataloader))
            finally:
                second.close()
            assert other.records[0]["step"] == 1
        finally:
            release.set()
        closing.result(timeout=5)
    assert [r["step"] for r in slow.records if "seq" not in r] == [1, 2, 3]


@pytest.mark.parametrize("case", ["unknown result", "stale marker", "late failure", "model", "optimizer",
                                  "train_state", "lr_scheduler", "dataloader"])
def test_restore_needs_the_live_state_owners_and_this_load(tmp_path, monkeypatch, case):
    from _titan_cpu import config, checkpoints
    from tensorquill.integrations.torchtitan import build_trainer

    sink = tq.MemorySink()
    trainer = build_trainer(checkpoints(config(monkeypatch, tmp_path)), sink=sink)
    engine = trainer.engine
    state = {"step": 1, "ntokens_seen": 4}
    engine.load_state_dict(state)

    def load(step):
        if case != "stale marker":
            engine.load_state_dict(state)
        if case == "late failure":
            raise OSError("model load failed")
        if case in engine.checkpointer.states:
            engine.checkpointer.states[case] = object()
        return 1 if case == "unknown result" else True

    monkeypatch.setattr(engine.checkpointer, "load", load)
    try:
        if case == "late failure":
            with pytest.raises(OSError, match="model load failed"):
                engine.load_checkpoint()
        else:
            with pytest.warns(RuntimeWarning, match="full restore"):
                engine.load_checkpoint()
        assert not engine.model_parts[0].layers[0]._forward_hooks
    finally:
        trainer.close()
    assert not sink.records


@pytest.mark.parametrize("case", ["selector", "no consent", "unknown folder", "update hook"])
def test_load_evidence_survives_optional_observation_failures(tmp_path, monkeypatch, case):
    from _titan_cpu import config, checkpoints
    from tensorquill.integrations.torchtitan import build_trainer
    from torchtitan.tools import filesystem

    cfg = checkpoints(config(monkeypatch, tmp_path), load=2)
    sink = tq.MemorySink()
    trainer = build_trainer(cfg, record_folder="false" if case == "no consent" else True, sink=sink, updates=True)
    checkpoints(cfg, load=5)  # A caller can reuse the config for another trainer.
    engine = trainer.engine

    def load(step):
        assert step == 2
        engine.load_state_dict({"step": 1, "ntokens_seen": 4})
        return True

    def fail(*args):
        raise RuntimeError("observer failed")

    monkeypatch.setattr(engine.checkpointer, "load", load)
    if case == "update hook":
        monkeypatch.setattr(next(iter(engine.optim.optimizers)), "register_step_post_hook", fail)
    elif case == "unknown folder":
        monkeypatch.setattr(filesystem, "join", fail)
    try:
        engine.load_checkpoint()
        trainer.train_step(trainer.microbatch_generator(trainer.dataloader))
    finally:
        trainer.close()
    row, = [r for r in sink.records if "seq" not in r]
    note = row["checkpoint"]["load"]
    assert row["step"] == 2 and note["saved_after_step"] == 1
    if case in ("no consent", "unknown folder"):
        assert "folder" not in note
    else:
        assert note["folder"] == str(tmp_path / "checkpoint" / "step-2")


def test_phase_notification_failure_cannot_leak_into_training(tmp_path, monkeypatch):
    from _titan_cpu import config, validation
    from tensorquill.integrations.torchtitan import build_trainer

    cfg = validation(monkeypatch, config(monkeypatch, tmp_path))
    sink = tq.MemorySink()
    trainer = build_trainer(cfg, sink=sink)
    phases = []
    set_phase = tq.Session.set_phase

    def notify(session, name):
        set_phase(session, name)
        phases.append(session.current_phase)
        if name == "eval":
            raise RuntimeError("heartbeat unavailable")

    monkeypatch.setattr(tq.Session, "set_phase", notify)
    try:
        trainer.engine.load_checkpoint()
        batches = trainer.microbatch_generator(trainer.dataloader)
        trainer.train_step(batches)
        with pytest.warns(RuntimeWarning, match="eval"):
            trainer.validator.validate(trainer.engine.model_parts, 1)
        assert phases[-1] == "train"
        trainer.train_step(batches)
    finally:
        trainer.close()
    assert [r["step"] for r in sink.records if "seq" not in r] == [1, 2]


@pytest.mark.parametrize("case", ["sharding", "replication", "precision", "reductions", "model part", "scheduler"])
def test_refuse_unverified_training_boundaries_by_name(tmp_path, monkeypatch, case):
    from _titan_cpu import config
    from tensorquill.integrations.torchtitan import build_trainer

    trainer = build_trainer(config(monkeypatch, tmp_path), sink=(sink := tq.MemorySink()))
    engine = trainer.engine
    try:
        with monkeypatch.context() as patch:
            owner, field, value = {
                "sharding": (engine.config.parallelism, "data_parallel_shard_degree", 1),
                "replication": (engine.config.parallelism, "data_parallel_replicate_degree", 2),
                "precision": (engine.config.training, "mixed_precision_param", "float32"),
                "reductions": (engine.config.training, "mixed_precision_reduce", "bfloat16"),
                "model part": (engine, "model_parts", engine.model_parts * 2),
                "scheduler": (engine.optim, "lr_schedulers", object()),
            }[case]
            patch.setattr(owner, field, value)
            with pytest.warns(RuntimeWarning, match=case):
                engine.load_checkpoint()
        trainer.train_step(trainer.microbatch_generator(trainer.dataloader))
    finally:
        trainer.close()
    assert not sink.records


def test_native_logging_failure_keeps_the_update_and_matches_capture_off(tmp_path, monkeypatch):
    from _titan_cpu import config
    from tensorquill.integrations.torchtitan import build_trainer

    error = RuntimeError("native logger failed")

    def fail(*args, **kwargs):
        raise error

    active_sink, disabled_sink = tq.MemorySink(), tq.MemorySink()
    off = config(monkeypatch, tmp_path).build()
    active = build_trainer(config(monkeypatch, tmp_path), sink=active_sink)
    disabled = build_trainer(config(monkeypatch, tmp_path), sink=disabled_sink, enabled=False)
    trainers = [off, active, disabled]
    try:
        for trainer in trainers:
            trainer.engine.load_checkpoint()
            monkeypatch.setattr(trainer.metrics_processor.logger, "log", fail)
        for trainer in trainers:
            with pytest.raises(RuntimeError) as raised:
                trainer.train_step(trainer.microbatch_generator(trainer.dataloader))
            assert raised.value is error
        assert [t.engine.model_parts[0].layers[0].weight.item() for t in trainers] == [.75] * 3
    finally:
        for trainer in trainers:
            trainer.close()
    assert [r["step"] for r in active_sink.records] == [1]
    assert not disabled_sink.records


@pytest.mark.parametrize("after", [False, True])
def test_observer_exception_counts_the_stopped_step_once(tmp_path, monkeypatch, after):
    from _titan_cpu import config
    from tensorquill.integrations.torchtitan import build_trainer

    sink = tq.MemorySink()
    trainer = build_trainer(config(monkeypatch, tmp_path), sink=sink)
    step = tq.Session.step
    seen = []

    def interrupted(session, **kwargs):
        seen.append(session.next_step)
        if len(seen) == 1:
            if after:
                step(session, **kwargs)
            raise RuntimeError("boundary observation failed")
        step(session, **kwargs)

    monkeypatch.setattr(tq.Session, "step", interrupted)
    try:
        trainer.engine.load_checkpoint()
        batches = trainer.microbatch_generator(trainer.dataloader)
        for _ in range(3):
            trainer.train_step(batches)
    finally:
        trainer.close()
    assert seen == [1, 2, 3]
    assert len([r for r in sink.records if "seq" not in r]) <= int(after)


def test_titan_recipe_requires_all_three_regions_and_synchronous_saves():
    from _titan_proof import recipe, check_recipe
    from _titan_gpu import documents, expected_batch

    for length in (128, 64):
        cfg = recipe(length, -1)
        check_recipe(cfg, length, -1)
        docs = list(documents(length))
        assert len(set(docs)) == 448
        for rank, amounts in enumerate(((1792, 1536) if length == 128 else (896, 768))):
            pair = [expected_batch(docs, rank, i, length) for i in (0, 1)]
            assert sum(int((~mask).sum()) for _, _, _, mask in pair) == amounts
            assert sum(int((y != -100).sum()) for _, y, _, _ in pair) == amounts - (32 if length == 64 else 0)
        for region in ("loss", "fused_binary_activation", "rope"):
            bad = recipe(length, -1)
            bad.model.local_compile_regions.remove(region)
            with pytest.raises(AssertionError, match=region):
                check_recipe(bad, length, -1)
        for field, value in (("checkpointer", None), ("validator", None)):
            bad = recipe(length, -1)
            setattr(bad, field, value)
            with pytest.raises(AssertionError, match=field):
                check_recipe(bad, length, -1)
        for owner, key, value in (("optim", "max_norm", .5), ("checkpointer", "keep_latest_k", 1),
                                  ("activation_remat", "save_regions", []), ("validator", "dataloader", None),
                                  ("dataloader", "seed", 17), ("optim", "lr_scheduler", None)):
            bad = recipe(length, -1)
            setattr(getattr(bad, owner), key, value)
            with pytest.raises(AssertionError, match=key):
                check_recipe(bad, length, -1)
        cfg.checkpointer.async_mode = "async"
        with pytest.raises(AssertionError, match="synchronous"):
            check_recipe(cfg, length, -1)
        cfg = recipe(length, 2)
        cfg.training.num_tokens_per_train_step //= 2
        with pytest.raises(AssertionError, match="accumulation"):
            check_recipe(cfg, length, 2)


def test_folded_titan_groups_keep_slots_padding_and_targets_separate(tmp_path, monkeypatch):
    from _titan_proof import folded_groups, train_folded

    collate, a, b, short = folded_groups()
    assert a.input.tolist() == [8, 1, 2, 4, 6, 0, 0, 0]
    assert a.labels.tolist() == [1, -100, 3, 6, 1, -100, -100, -100]
    assert a.positions.tolist() == [0, 1, 2, 0, 1, 2, 0, 1]
    assert b.input.tolist() == [2, 2, 2, 0, 0, 0, 0, 0]
    assert b.labels.tolist() == [2, -100, 1, -100, -100, -100, -100, -100]
    assert b.positions.tolist() == [0, 1, 2, 0, 1, 2, 3, 0]
    for batch, real, targets in ((a, 5, 4), (b, 3, 2)):
        assert batch.padding_mask.tolist() == [False] * real + [True] * (8 - real)
        assert batch.routing_token_counts.tolist() == [real]
        assert batch.loss_token_counts.item() == targets
    with pytest.raises(ValueError, match="exceed"):
        collate([short] * 3)
    records, _ = train_folded(monkeypatch, tmp_path, a, b)
    for row, totals in zip(records, [(16, 8, 8, 6), (16, 10, 6, 4)], strict=True):
        data = row["data"]
        assert data["batches"] == row["microbatches"] == 2
        assert tuple(data[key] for key in ("input_tokens", "pad_tokens", "non_pad_tokens", "loss_tokens")) == totals
    with monkeypatch.context() as patch:
        check_folded_units(patch, tmp_path / "planned")


def test_folded_titan_statistics_follow_completed_updates(tmp_path, monkeypatch):
    from math import sqrt
    from _titan_proof import folded_groups, train_folded

    _, a, b, _ = folded_groups()
    rows, weight = train_folded(monkeypatch, tmp_path, a, b)
    assert [r["step"] for r in rows] == [1, 2]
    assert [r["microbatches"] for r in rows] == [2, 2]
    assert [r["scalars"]["train/loss"] for r in rows] == [4., 1.5]
    assert [r["lr"] for r in rows] == [[.25], [.1875]]
    assert weight == .5625
    for r, before, after, peak, norm in zip(rows, [1., .75], [.75, .5625], [8., 1.5], [4., 2.], strict=True):
        assert r["grad_norm"] == r["clip_grad_norm"] == norm and r["clip_grad_norm_whole"]
        assert r["weight_norms"]["layers.0.weight"] == after
        assert r["probe"]["histograms"]
        assert r["layers"]["layers.0"] == pytest.approx({
            "abs_max": peak, "mean": before * .75, "std": before * sqrt(15 / 14), "zero_frac": .625})


def plan_evidence(path):
    """The steps a run with a plan recorded, what its evidence says of the plan, and the plan's incidents."""
    import json

    steps = [r for r in map(json.loads, path.read_text().splitlines()) if "seq" not in r] if path.exists() else []
    assert steps, "capture recorded no step"
    evidence = tq.build_evidence(path)
    hits = [(i["category"], i["step"], i["planned"], i["observed"]) for i in evidence["incidents"]
            if i["kind"] == "batch_plan_mismatch"]
    return steps, evidence["batch_plan"], hits


def train_groups(engine, batches, count):
    """One forward and backward over `count` groups, whatever number the trainer is configured for."""
    import torch

    engine.forward_backward(microbatch_groups=[[next(batches)] for _ in range(count)],
                            global_loss_token_counts=2 * count, global_routing_token_counts=torch.tensor([2 * count]))


def check_plan_groups(patch, root, tail, counts, updates, grouping, expected):
    """A plan is held against the groups each completed update ran, under the engine's own step numbers."""
    from _titan_cpu import checkpoints, config
    from tensorquill.integrations.torchtitan import build_trainer

    root.mkdir()
    path = root / "plan.jsonl"
    trainer = build_trainer(checkpoints(config(patch, root)), sink=tq.JsonlSink(path), run_id="plan",
                            updates=True, batch_plan={"microbatches": 2, "tail": tail, "updates": updates})
    engine = trainer.engine
    try:
        assert trainer.gradient_accumulation_steps == 2 and engine.load_checkpoint() is False
        # The save before training steps the optimizer to make its state. That is no update of the plan.
        assert engine.save_checkpoint() is True and next(iter(engine.optim.optimizers)).state
        batches = iter(trainer.dataloader)
        for count in counts:
            train_groups(engine, batches, count)
            engine.optim_step()
    finally:
        trainer.close()
    steps, found, hits = plan_evidence(path)
    assert [(r["step"], r["microbatches"]) for r in steps] == list(enumerate(counts, 1))
    assert [r["batch_units"]["groups"] for r in steps] == [
        [{"pass": None, "n": n, "rows": None, "examples": None, "indices": None}] for n in counts]
    # The first step is numbered 1 with no update before it. One too many here hides the short run.
    assert [r["batch_plan"]["completed"] for r in steps if "batch_plan" in r] == [0]
    assert found["updates"] == {"planned": updates, "attempted": len(counts), "before_session": 0,
                                "recorded": len(counts), "applied": 0, "skipped": 0, "partly_skipped": 0,
                                "unknown": len(counts)}
    judged = found["categories"]["grouping"]
    assert judged["state"] == grouping and hits == expected
    assert judged.get("not_checked") == (["batch_pass_unknown"] if grouping == "unavailable" else None)


def check_plan_restores(patch, root):
    """Updates done before a restore count once, in the attempt's own records and in the whole history."""
    import _titan_cpu
    from test_integration_twins import assert_same_records

    root.mkdir()
    plan = {"microbatches": 2, "tail": "drop", "updates": 3}
    history = []
    for load, completed in ((-1, 0), (2, 2), (1, 1)):
        rows = _titan_cpu.attempt(patch, root, load, plan=plan)["steps"]
        assert [r["step"] for r in rows] == list(range(completed + 1, 4))
        assert [r["batch_plan"]["completed"] for r in rows if "batch_plan" in r] == [completed]
        history += rows
        path = root / f"attempt-{load}.jsonl"
        for records in (path, history):
            found = tq.build_evidence(records)["batch_plan"]
            assert (found["updates"]["before_session"], found["updates"]["attempted"]) == (completed, 3)
            assert found["categories"]["total_updates"]["state"] == "matched"
        _titan_cpu.plain(root, 2, load=load, plan=plan)
        assert_same_records(path, root / f"plain-{load}.jsonl")


def check_plan_unfinished(patch, root, boundary, kept):
    """An update whose group failed or was repeated is never counted. Exactly the `kept` steps before it are."""
    import time
    from contextlib import nullcontext
    from _titan_cpu import config
    from tensorquill.integrations.torchtitan import build_trainer

    root.mkdir()
    path = root / "plan.jsonl"
    capture, sessions = tq.init, []

    def opening(*args, **kwargs):
        sessions.append(capture(*args, **kwargs))
        return sessions[-1]

    patch.setattr(tq, "init", opening)
    trainer = build_trainer(config(patch, root, values=(1, 3) * 4), sink=tq.JsonlSink(path), run_id="plan",
                            every=1, batch_plan={"microbatches": 2, "tail": "drop", "updates": 3})
    engine = trainer.engine
    error = ValueError("the second group failed")

    def fail(*args, **kwargs):
        raise error

    with (pytest.raises(ValueError) if boundary == "failed" else nullcontext()) as raised:
        try:
            engine.load_checkpoint()
            batches = iter(trainer.dataloader)
            for _ in range(2):
                train_groups(engine, batches, 2)
                engine.optim_step()
            if boundary == "failed":
                losses = iter((engine.loss_fn, fail))
                engine.loss_fn = lambda *args, **kwargs: next(losses)(*args, **kwargs)
            else:
                if boundary == "flushed":
                    sessions[0].flush()
                # The writer has its own thread, and closing a stopped capture waits for it only briefly.
                deadline = time.monotonic() + 30
                while len(tq.load_records(path)) < len(kept) and time.monotonic() < deadline:
                    time.sleep(0.02)
            for _ in range(2):  # No optimizer step follows the first, so the second repeats its update.
                train_groups(engine, batches, 2)
            engine.optim_step()
        finally:
            trainer.close()
    assert boundary != "failed" or raised.value is error
    steps, found, hits = plan_evidence(path)
    assert [r["step"] for r in steps] == kept
    assert all(r["microbatches"] == 2 and [g["n"] for g in r["batch_units"]["groups"]] == [2] for r in steps)
    assert found["updates"]["attempted"] == found["updates"]["recorded"] == len(kept) and not hits
    assert found["categories"]["total_updates"]["not_checked"] == ["batch_plan_incomplete_trace"]


def check_plan_fields(patch, root):
    """A plan adds its own two fields to the records and changes nothing else."""
    import json
    from _titan_cpu import config
    from tensorquill.integrations.torchtitan import build_trainer
    from test_integration_twins import comparable_records

    root.mkdir()
    rows = {}
    for name, options in (("bare", {}), ("planned", {"batch_plan": {"microbatches": 2, "tail": "drop"}})):
        path = root / f"{name}.jsonl"
        trainer = build_trainer(config(patch, root), sink=tq.JsonlSink(path), run_id="control", every=2,
                                grads=True, updates=True, **options)
        try:
            trainer.engine.load_checkpoint()
            batches = trainer.microbatch_generator(trainer.dataloader)
            for _ in range(3):
                trainer.train_step(batches)
            assert trainer.engine.model_parts[0].layers[0].weight.item() == .4375
        finally:
            trainer.close()
        assert path.exists(), f"capture of the {name} run recorded nothing"
        rows[name] = comparable_records(path)
    added = {"batch_plan", "batch_units"}
    assert not any(added & row.keys() for row in rows["bare"])
    assert [added & row.keys() for row in rows["planned"] if "seq" not in row] == [
        added, {"batch_units"}, {"batch_units"}]
    scalars = [row for row in rows["planned"] if "seq" in row]
    assert scalars and not any(added & row.keys() for row in scalars)
    kept = [row if "seq" in row else {k: v for k, v in row.items() if k not in added} for row in rows["planned"]]
    assert kept == rows["bare"]
    for index, (record, reference) in enumerate(zip(kept, rows["bare"], strict=True)):
        # Comparing dicts directly would accept 1.0 in place of 1.
        assert json.dumps(record, sort_keys=True) == json.dumps(reference, sort_keys=True), f"record {index}"


def check_folded_units(patch, root):
    """Folded and padded batches show no rows, examples or pass end. Their token totals stay exact."""
    from dataclasses import replace

    from _titan_cpu import config
    from _titan_proof import batches, folded_groups
    from tensorquill.integrations.torchtitan import build_trainer
    from torchtitan.components.data.loader import DataloaderExhaustedError

    root.mkdir()
    _, a, b, _ = folded_groups()
    cfg = config(patch, root)
    cfg.training = replace(cfg.training, num_tokens_per_microbatch_per_dp_rank=8, num_tokens_per_train_step=16)
    path = root / "folded.jsonl"
    # 16 is the token length of an update and 3 the documents folded into the first. Rows or examples guessed from
    # either would seem to match this plan.
    trainer = build_trainer(cfg, sink=tq.JsonlSink(path), run_id="folded", batch_plan={
        "microbatches": 2, "tail": "drop", "rows": 16, "examples": 3, "updates": 2})
    trainer.dataloader = batches([a, b, b, b, a])
    try:
        trainer.engine.load_checkpoint()
        stream = trainer.microbatch_generator(trainer.dataloader)
        for _ in range(2):
            trainer.train_step(stream)
        with pytest.raises(DataloaderExhaustedError):
            trainer.train_step(stream)
    finally:
        trainer.close()
    steps, found, hits = plan_evidence(path)
    assert [r["step"] for r in steps] == [1, 2] and not hits
    for row in steps:
        units = row["batch_units"]
        assert units["groups"] == [{"pass": None, "n": 2, "rows": None, "examples": None, "indices": None}]
        assert "ended" not in units and "batch_hash" not in row["data"]
    assert found["categories"] == {
        "grouping": {"state": "matched", "compared": 2},
        "units": {"state": "unavailable", "compared": 0, "not_checked": ["batch_units_unknown"]},
        "total_updates": {"state": "matched", "compared": 2},
        "plan_inconsistent": {"state": "matched", "compared": 1}}
    assert found["observed"] == {
        "microbatches": 4, "rows": None, "examples": None, "indices": None,
        "tokens": {"input": 32, "padding": 18, "supervised": 10, "updates_counted": 2, "updates_not_counted": 0}}


def check_plan_refusal(patch, root, plan, degree, reason):
    """An incomplete plan or an unsupported layout opens no capture, and training goes on."""
    from _titan_cpu import config
    from tensorquill.integrations.torchtitan import build_trainer

    root.mkdir()
    trainer = build_trainer(config(patch, root), sink=(sink := tq.MemorySink()), batch_plan=plan)
    engine = trainer.engine
    engine.config.parallelism.pipeline_parallel_degree = degree
    try:
        with pytest.warns(RuntimeWarning, match=reason):
            engine.load_checkpoint()
        assert not engine.model_parts[0].layers[0]._forward_hooks
        trainer.train_step(trainer.microbatch_generator(trainer.dataloader))
        assert engine.model_parts[0].layers[0].weight.item() == .75
    finally:
        trainer.close()
    assert not sink.records


@pytest.fixture(scope="module")
def titan_runs(tmp_path_factory):
    import os
    import subprocess
    import sys
    from pathlib import Path

    import torch

    if not hasattr(sys, "monitoring"):
        pytest.skip("The regional dispatch observer requires Python 3.12 sys.monitoring")
    source = Path(__file__).resolve().parents[1] / "src"
    runs = {}

    def run(arm):
        if arm not in runs:
            directory = tmp_path_factory.mktemp(arm)
            env = dict(os.environ, PYTHONPATH=str(source), TORCHINDUCTOR_CACHE_DIR=str(directory / "inductor"),
                       TRITON_CACHE_DIR=str(directory / "triton"), CUDA_CACHE_PATH=str(directory / "cuda"),
                       PYTHONHASHSEED="42", OMP_NUM_THREADS="2", TORCH_LOGS="graph_breaks,recompiles,guards,cudagraphs")
            driver = Path(__file__).with_name("_titan_components.py").resolve()
            with (directory / "log").open("w") as log:
                process = subprocess.run([sys.executable, "-B", str(driver), arm], env=env, cwd=directory,
                                         stdout=log, stderr=subprocess.STDOUT, timeout=240)
            assert process.returncode == 0, (directory / "log").read_text()[-4000:]
            report = torch.load(directory / "report.pt", map_location="cpu", weights_only=True)
            assert Path(report["interpreter"][-1]).resolve().parent == source / "tensorquill"
            assert report["arm"] == arm
            runs[arm] = report
        return runs[arm]

    return run


def test_titan_hooks_precede_every_regional_trace(titan_runs):
    from _titan_regions import check_hooks

    run = titan_runs("on")
    check_hooks(run, blocks=1)
    assert run["requested_pinned"] is False and run["pinned"] == [False] * 9
    phases = run["intervals"]
    assert phases[:2] == ["construction", "load and setup"] and phases[-1] == "close"
    assert phases.count("fetch group") == 14
    assert phases.count("global train metrics") == phases.count("validation") == phases.count("validation metrics") == 4


def test_titan_executes_the_three_compiled_regions(titan_runs):
    from _titan_regions import check_regions
    from _titan_checks import check_rows

    for arm in ("off", "repeat", "on"):
        check_regions(titan_runs(arm), blocks=1)
    base = titan_runs("off")
    check_rows(base, titan_runs("on"), blocks=1)
    events = list(base["events"])
    index = next(i for i, e in enumerate(events) if e[1:3] == ("rope", "return"))
    events[index] = (*events[index][:3], -1)
    with pytest.raises(AssertionError, match="return"):
        check_regions(dict(base, events=events), blocks=1)
    for arm in ("repeat", "on"):
        other = titan_runs(arm)
        for key in ("events", "caches", "compiler"):
            assert base[key] == other[key], key


def test_titan_comparisons_require_fresh_matched_processes(titan_runs):
    from _titan_proof import check_match

    base = titan_runs("off")
    assert base["seeds"] == (42, 42, 42, 42) and base["seed"] == 42
    for arm in ("repeat", "on"):
        other = titan_runs(arm)
        check_match(base, other)
    from _titan_checks import check_history, check_metrics

    # Replay the observed rows as two overlapping attempts to exercise the offline comparator.
    initial = other["rows"]
    resumed = [dict(r, attempt=2) for r in initial if r["step"] > 2]
    rollback = [dict(r, attempt=3) for r in initial if r["step"] > 1]
    check_history(initial, resumed, rollback)
    with pytest.raises(AssertionError, match="history"):
        check_history(initial, resumed, [dict(r, run_id="different") for r in rollback])
    check_metrics(base, other)
    with pytest.raises(AssertionError, match="metrics"):
        check_metrics(base, dict(other, metrics=other["metrics"][:-1]))
    with pytest.raises(AssertionError, match="process"):
        check_match(base, base)
    for key in ("seed", "backend", "cache", "precision", "rank"):
        bad = dict(other, **{key: base[key] if key == "cache" else "changed"})
        with pytest.raises(AssertionError, match=key):
            check_match(base, bad)
    with pytest.raises(AssertionError, match="initial"):
        check_match(base, dict(other, initial=dict(other["initial"], weights=other["final"])))
    with pytest.raises(AssertionError, match="inputs"):
        check_match(base, dict(other, inputs=list(reversed(other["inputs"]))))


def test_titan_training_reuses_regions_after_the_probe(titan_runs):
    import math
    import torch
    from _titan_proof import check_match, check_probe
    from _titan_checks import check_rows
    from _titan_regions import check_regions

    off = titan_runs("off")
    assert off["steps"] == list(range(1, 8)) and off["validation"] == [1, 2, 4, 6]
    assert off["saves"] == [1, 2, 4, 6, 7]
    assert off["updates"][0]["loss"].item() == pytest.approx(math.log(2), abs=1e-6)
    assert not torch.equal(off["initial"]["weights"]["lm_head.weight"], off["final"]["lm_head.weight"])
    for arm in ("plain_probe", "probe"):
        run = titan_runs(arm)
        check_regions(run, blocks=1)
        check_match(off, run)
        check_probe(off, run, blocks=1)
        with pytest.raises(AssertionError, match="head"):
            check_probe(off, dict(run, probe_forwards=["lm_head"]), blocks=1)
        with pytest.raises(AssertionError, match="RNG"):
            modes, rng = run["after"]
            check_probe(off, dict(run, after=(modes, [rng[0] ^ 1])), blocks=1)
        check_rows(off, run, blocks=1)
    assert titan_runs("plain_probe")["probes"] == titan_runs("probe")["probes"]
