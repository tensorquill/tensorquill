"""The installed TorchTitan 0.4.0 engine drives a one-rank arithmetic control."""

from importlib.util import find_spec

import pytest

import tensorquill as tq

pytestmark = pytest.mark.skipif(find_spec("torchtitan") is None, reason="TorchTitan is not installed")


def test_only_completed_engine_updates_end_steps(tmp_path, monkeypatch):
    from _titan_cpu import config
    from tensorquill.integrations.torchtitan import build_trainer
    from torchtitan.components.data.loader import DataloaderExhaustedError

    sink = tq.MemorySink()
    trainer = build_trainer(config(monkeypatch, tmp_path), sink=sink, every=2, grads=True)
    try:
        assert trainer.engine.load_checkpoint() is False
        batches = trainer.microbatch_generator(trainer.dataloader)
        for _ in range(3):
            trainer.train_step(batches)
        with pytest.raises(DataloaderExhaustedError):
            trainer.train_step(batches)
    finally:
        trainer.close()
    steps = [r for r in sink.records if "seq" not in r]
    assert [r["step"] for r in steps] == [1, 2, 3]
    assert [r["lr"] for r in steps] == [[.25], [.1875], [.125]]
    assert [r["scalars"]["train/loss"] for r in steps] == [2., 1.5, 1.125]
    assert all(r["microbatches"] == 2 and "step_skipped" not in r for r in steps)
    assert all(r["grad_norm"] == r["clip_grad_norm"] == 2 and r["clip_grad_norm_whole"] for r in steps)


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
