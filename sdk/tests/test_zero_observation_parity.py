"""The manual ZeRO example beside a plain PyTorch loop that makes the same public calls.

Each rank and phase trains both sides in a fresh process, placed by RANK and WORLD_SIZE with no process group. The
example drives the CPU engine of test_zero_manual_check, so DeepSpeed is not needed and both stages share one
arithmetic. The plain loop uses neither: it runs both ranks' microbatches itself and steps masters copied from the
weights. Real reductions and partitions stay with the separate torchrun checks: the example's own, and
_zero_master_diagnostic.py for ownership and update sizes. That driver's comparison is tested here over the CPU engine,
also in a two-rank Gloo group, where the SDK gives each session a random launch ID.
"""

import json
import math
import os
import signal
import subprocess
import sys
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import tensorquill as tq
from test_integration_twins import assert_same_records, comparable_records
from test_zero_manual_check import Engine

HERE = Path(__file__).resolve()
SDK = HERE.parents[1]
PLAN = dict(microbatches=2, tail="flush", rows=4, updates=6, scope="rank")
STEPS = {"save": range(4), "resume": range(4, 6), "whole": range(6)}
EXTRA = {"weights": dict(weights=1), "updates": dict(updates=True)}
OFF = {"weight_norms", "optimizer_ownership", "update_rms", "update_not_read", "grads_not_read"}
WITHHELD = "optimizer outcome withheld from the observer"
UNHELD = "no optimizer that has stepped holds this model's parameters"
UNKNOWN = {"state": "unknown", "reason": "auto_step=False, and no optimizer that holds this model's parameters was "
                                         "seen stepping or given as optimizers="}


def observe(model, path, start, plan, weights=False, updates=False):
    return tq.init(model, run_id="zero", sink=tq.JsonlSink(path), every=1, auto_step=False, start_step=start,
                   grads=False, weights=weights, updates=updates, heartbeat_seconds=None, stack_seconds=None,
                   batch_plan=plan)


def microbatch(rank, t, micro):
    return (torch.arange(1.0, 5.0).roll(-t) * (1 + 2 * rank + micro + t)).repeat(2, 1)


def plain_loop(path, state, rank, case, phase, plan=PLAN):
    """Both ranks' microbatches on two replicas, their mean gradient, and AdamW on a copy of each half."""
    saved = dict(applied=0, weights=torch.full((4,), 0.25), optimizers=[])
    if phase == "resume":
        saved = torch.load(state)
    applied = saved["applied"]
    replicas = [torch.nn.Linear(4, 1, bias=False) for _ in range(2)]
    masters = [half.clone().requires_grad_() for half in saved["weights"].chunk(2)]
    optimizers = [torch.optim.AdamW([master], lr=0.0001, weight_decay=0, foreach=False) for master in masters]
    for optimizer, held in zip(optimizers, saved["optimizers"]):
        optimizer.load_state_dict(held)

    def publish():
        with torch.no_grad():
            for replica in replicas:
                replica.weight.copy_(torch.cat(masters))

    publish()
    with observe(replicas[rank], path, STEPS[phase][0], plan, **EXTRA.get(case, {})) as session:
        for t in STEPS[phase]:
            for micro in range(2):
                for owner, replica in enumerate(replicas):
                    loss = replica(microbatch(owner, t, micro)).mean() / 2
                    loss.backward()
                    if owner == rank:
                        session.data(batch_units={"rows": 2})
                        session.record_training_loss(loss, log=True)
            if case == "overflow" and t == 2:
                replicas[1].weight.grad.fill_(math.inf)
            gradient = (replicas[0].weight.grad + replicas[1].weight.grad).flatten() / 2
            for replica in replicas:
                replica.zero_grad()
            norm = torch.linalg.vector_norm(gradient)
            finite = math.isfinite(norm)
            rates = [optimizers[rank].param_groups[0]["lr"]]
            if finite:
                for master, optimizer, part in zip(masters, optimizers, gradient.chunk(2)):
                    master.grad = part / (norm + 1e-6)
                    optimizer.step()
                    optimizer.param_groups[0]["lr"] = 0.0001 + 0.00009 * applied
                applied += 1
                publish()
            if case == "updates":
                session.record_updates(optimizers[rank])
            if case == "unread" and t == 2:
                session.step(step=t, lr=rates, microbatches=2, skip_flag_not_read=WITHHELD)
                continue
            if finite:
                session.record_grad_norm(norm, whole=True)
            session.step(step=t, lr=rates, microbatches=2, skipped=not finite)
    torch.save(dict(applied=applied, weights=torch.cat(masters).detach(),
                    optimizers=[optimizer.state_dict() for optimizer in optimizers]), state)


def run_example(path, state, stage, rank, case, phase):
    """The example itself. A new process restores the engine's weights, moments and global counters only."""
    import zero_manual_check as check

    engine = Engine(stage, rank, case)
    if phase == "resume":
        saved = torch.load(state)
        with torch.no_grad():
            engine.module.weight.copy_(saved["weights"])
            for part, half in zip(engine.parts, saved["weights"].chunk(2)):
                part.copy_(half)
        for opt, held in zip(engine.opts, saved["optimizers"]):
            opt.load_state_dict(held)
        engine.global_steps, engine.skipped_steps, engine.lr_scheduler.last_batch_iteration = saved["counts"]
    trace = check.train(engine, rank, case, phase, path)
    assert trace["stage"] == stage and trace["partition_gradients"] is (stage == 2)
    counts = [engine.global_steps, engine.skipped_steps, engine.lr_scheduler.last_batch_iteration]
    torch.save(dict(weights=torch.cat(engine.parts).detach(), optimizers=[opt.state_dict() for opt in engine.opts],
                    counts=counts), state)


def engine_loop(path, engine, rank, case, plan=PLAN):
    """The example's calls over `engine`, with the one field `case` turns on that the example leaves off.

    An update is recorded only once the AdamW inside has stepped again, on a copy of this rank's half of the weights.
    """
    weight, optimizer, stepped = engine.module.weight, engine.optimizer.optimizer, []
    master, = optimizer.param_groups[0]["params"]
    with (observe(engine.module, path, 0, plan, **EXTRA[case]) as session,
          optimizer.register_step_post_hook(lambda *_: stepped.append(True))):
        for t in STEPS["whole"]:
            for micro in range(2):
                term = engine.backward(engine(microbatch(rank, t, micro)).mean())
                session.data(batch_units={"rows": 2})
                session.record_training_loss(term, log=True)
                # The scheduler inside `step` fills a tensor rate in place.
                rates = [rate.detach().clone() if isinstance(rate, torch.Tensor) else rate for rate in engine.get_lr()]
                engine.step()
            assert len(stepped) == t + 1, f"AdamW stepped {len(stepped)} times in {t + 1} updates"
            assert master.untyped_storage().data_ptr() != weight.untyped_storage().data_ptr(), (
                "the master shares the model's storage")
            assert torch.equal(master, weight.flatten()[2 * rank:2 * rank + 2]), "the master is not this rank's copy"
            if case == "updates":
                session.record_updates(optimizer)
            session.record_grad_norm(engine.get_global_grad_norm(), whole=True)
            session.step(step=t, lr=rates, microbatches=2, skipped=not engine.was_step_applied())


def _worker(folder, stage, case, phase):
    rank = int(os.environ["RANK"])
    if case == "group":
        return grouped_driver(folder, stage, rank, phase)
    engine, plain = (folder / side / f"zero.rank{rank}.jsonl" for side in ("engine", "plain"))
    if case in EXTRA:
        engine_loop(engine, Engine(stage, rank, "clean"), rank, case)
    else:
        run_example(engine, folder / f"engine-{rank}.pt", stage, rank, case, phase)
    plain_loop(plain, folder / f"plain-{rank}.pt", rank, case, phase)
    assert "deepspeed" not in sys.modules


def run_pairs(folder, stage, case, *phases):
    """Run both ranks of each phase and give each rank's two record files, the engine's and the plain loop's."""
    found = os.pathsep.join([str(SDK / "src"), str(SDK / "examples"), os.environ.get("PYTHONPATH", "")])
    for phase in phases:
        ranks = []
        try:
            for rank in (0, 1):
                ranks.append(subprocess.Popen(
                    [sys.executable, HERE, folder, str(stage), case, phase], cwd=folder, text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    env={**os.environ, "PYTHONPATH": found, "RANK": str(rank), "WORLD_SIZE": "2"}))
            said = [process.communicate(timeout=120)[0] for process in ranks]
        finally:
            for process in ranks:
                process.kill()  # Does nothing to a rank that has ended.
            for process in ranks:
                process.wait()
                process.stdout.close()
        assert [process.returncode for process in ranks] == [0, 0], "\n".join(said)
    return [[folder / side / f"zero.rank{rank}.jsonl" for side in ("engine", "plain")] for rank in (0, 1)]


def same_sessions(engine, plain):
    """`assert_same_records` takes one session a file, so a resumed run is compared a session at a time."""
    split = []
    for path in (engine, plain):
        lines = path.read_text().splitlines(keepends=True)
        split.append([list(own) for _, own in groupby(lines, key=lambda line: json.loads(line)["attempt"])])
    assert len(split[0]) == len(split[1])
    sessions = []
    for n, pair in enumerate(zip(*split)):
        files = [path.parent.with_name(f"{path.parent.name}-{n}-{path.name}") for path in (engine, plain)]
        for file, lines in zip(files, pair):
            file.write_text("".join(lines))
        sessions.append(assert_same_records(*files))
    return sessions


def assert_gradients_unjudged(paths):
    """A reader of either weights file names the weight and its unknown owner, and rules out no gradient spike."""
    for path in paths:
        evidence = tq.build_evidence(path)
        gaps = evidence.get("not_checked", [])
        assert [(gap["check"], gap.get("parameters")) for gap in gaps] == [("gradients", ["weight"])], (
            f"not_checked is {gaps}")
        assert f"whether an optimizer holds it is not known ({UNKNOWN['reason']})" in gaps[0]["reason"]
        assert evidence["kind_checks"]["grad_spike"]["value"] == "unavailable"
        assert evidence["run_state"]["state"] == "degraded"


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("case, third, counts, gaps", [
    ("clean", (False, None, None), (6, 0, 0), []),
    ("overflow", (True, "caller", None), (5, 1, 0), [("resume_lr", 4)]),
    ("unread", (True, "optimizer", WITHHELD), (5, 0, 1), [("skip_flag", 2)]),
], ids=["clean", "overflow", "unread"])
def test_manual_boundary_trace_matches_public_loop(tmp_path, stage, case, third, counts, gaps):
    """Four updates, a save, then two more once restored. The third is applied, skipped on overflow, or withheld."""
    for rank, pair in enumerate(run_pairs(tmp_path, stage, case, "save", "resume")):
        sessions = same_sessions(*pair)
        assert [[row["step"] for row in rows] for rows in sessions] == [[0, 1, 2, 3], [4, 5]]
        for row in sessions[0] + sessions[1]:
            told = tuple(row.get(key) for key in ("step_skipped", "step_skipped_by", "step_skipped_not_read"))
            assert told == (third if row["step"] == 2 else (False, None, None))
            assert row["rank"] == rank and "launch" not in row["batch_units"]
            assert not OFF & row.keys()  # Not asked for, so absent and never told as refused.
        for path in pair:
            evidence = tq.build_evidence(path)
            updates, checks = evidence["batch_plan"]["updates"], evidence["kind_checks"]
            assert (updates["applied"], updates["skipped"], updates["unknown"]) == counts
            missing = evidence.get("not_checked", [])
            assert [(gap["check"], gap.get("first_step", gap.get("step"))) for gap in missing] == gaps
            assert not evidence["incidents"] and evidence["run_state"]["state"] == ("degraded" if gaps else "healthy")
            assert checks["update_spike"]["value"] == checks["stalled_weights"]["value"] == "not_configured"


@pytest.mark.parametrize("skipped", [False, True], ids=["applied", "skipped"])
def test_a_withheld_outcome_told_as_known_fails_at_its_own_record(tmp_path, monkeypatch, skipped):
    """The planted fault: the example's withheld update is reported as applied, or as a skip somebody saw."""
    monkeypatch.syspath_prepend(str(SDK / "examples"))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    import zero_manual_check as check

    step = tq.Session.step

    def told_as_known(session, *, skip_flag_not_read=None, **given):
        if skip_flag_not_read is not None:
            given["skipped"] = skipped
        step(session, **given)

    plain, planted, restored = (tmp_path / f"{name}.jsonl" for name in ("plain", "planted", "restored"))
    plain_loop(plain, tmp_path / "state.pt", 0, "unread", "save")
    with monkeypatch.context() as fault:
        fault.setattr(tq.Session, "step", told_as_known)
        check.train(Engine(1, 0, "unread"), 0, "unread", "save", planted)
    with pytest.raises(AssertionError, match="^record 2"):
        assert_same_records(planted, plain)
    check.train(Engine(1, 0, "unread"), 0, "unread", "save", restored)
    assert len(assert_same_records(restored, plain)) == 4


@pytest.mark.parametrize("stage", [1, 2])
def test_weight_checks_leave_the_ownership_of_copied_masters_unknown(tmp_path, stage):
    """The optimizers that step hold copies, so a weight that moves is called neither held nor unheld."""
    for pair in run_pairs(tmp_path, stage, "weights", "whole"):
        rows, = same_sessions(*pair)
        assert "batch_plan" in rows[0] and all("batch_units" in row for row in rows)
        assert [row["optimizer_ownership"] for row in rows] == [UNKNOWN] * 6
        assert "whether an optimizer holds it is not known" in rows[1]["grads_not_read"]["weight"]
        assert_gradients_unjudged(pair)


@pytest.mark.parametrize("stage", [1, 2])
def test_updates_of_a_master_partition_are_refused_and_never_measured(tmp_path, stage):
    """`record_updates` gets the optimizer that really stepped. It holds no parameter of the model."""
    for pair in run_pairs(tmp_path, stage, "updates", "whole"):
        rows, = same_sessions(*pair)
        assert "batch_plan" in rows[0] and all("batch_units" in row for row in rows)
        assert len(rows) == 6 and not any("update_rms" in row for row in rows)
        assert [list(row.get("update_not_read", {})) for row in rows] == [["no optimizer"], [], [], [], [], []]
        assert rows[0]["update_not_read"]["no optimizer"].startswith(UNHELD)
        for path in pair:
            evidence = tq.build_evidence(path)
            gap, = evidence["not_checked"]
            assert gap["check"] == "update_size" and gap["reason"].startswith(f"no optimizer: {UNHELD}")
            assert evidence["kind_checks"]["update_spike"]["value"] == "unavailable"
            assert evidence["run_state"]["state"] == "degraded"


@pytest.mark.parametrize("failure", ["timeout", "interrupt", "spawn"])
def test_run_pairs_ends_every_rank_it_started_and_keeps_the_error(tmp_path, monkeypatch, failure):
    """A rank that hangs, an interrupted wait, or a second rank that never starts. The processes are real."""
    error = dict(timeout=subprocess.TimeoutExpired("rank", 120), interrupt=KeyboardInterrupt(),
                 spawn=OSError("no second rank"))[failure]
    pending, ranks = [error], []

    class Rank(subprocess.Popen):
        def __init__(self, command, **options):
            if failure == "spawn" and ranks:
                raise pending.pop()
            super().__init__([sys.executable, "-c", "import time; time.sleep(60)"], **options)
            ranks.append(self)

        def communicate(self, *args, **options):
            if pending:
                raise pending.pop()
            return super().communicate(*args, **options)

    monkeypatch.setattr(subprocess, "Popen", Rank)
    try:
        with pytest.raises(type(error)) as caught:
            run_pairs(tmp_path, 1, "clean", "save")
        codes = [rank.returncode for rank in ranks]  # None until somebody has waited for it.
    finally:
        for rank in ranks:
            with rank:
                rank.kill()
    assert caught.value is error
    assert codes == [-signal.SIGKILL] * (1 if failure == "spawn" else 2), "a rank was left running"


def manual_driver(monkeypatch, rank):
    """The torchrun driver with the CPU engine behind the example's `initialize`, which alone may load DeepSpeed."""
    monkeypatch.syspath_prepend(str(SDK / "examples"))
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setitem(sys.modules, "deepspeed", None)  # Importing it raises.
    import _zero_master_diagnostic as driver
    import zero_manual_check as check

    native = SimpleNamespace(driver=driver, asked=[], engines=[], destroyed=[], plant=lambda engine: None)

    def initialize(stage, device):
        engine = Engine(stage, rank, "clean")
        engine.destroy = lambda: native.destroyed.append(engine)
        native.asked.append((stage, device))
        native.engines.append(engine)
        native.plant(engine)
        return engine

    monkeypatch.setattr(check, "initialize", initialize)
    return native


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("stage", [1, 2])
def test_the_manual_driver_diagnoses_the_engine_the_example_initializes(tmp_path, monkeypatch, stage, rank):
    """One launch runs both cases. `record_updates` gets the AdamW that stepped, once after each of its steps."""
    native = manual_driver(monkeypatch, rank)
    handed, record = [], tq.Session.record_updates

    def record_updates(session, optimizer):
        master, = optimizer.param_groups[0]["params"]
        handed.append((optimizer, optimizer.state[master]["step"].item()))
        record(session, optimizer)

    monkeypatch.setattr(tq.Session, "record_updates", record_updates)
    native.driver.main([str(stage), str(tmp_path)])
    assert native.asked == [(stage, "cpu")] * 2 and native.destroyed == native.engines
    counts = [[count for optimizer, count in handed if optimizer is engine.optimizer.optimizer]
              for engine in native.engines]
    assert counts == [[], [1, 2, 3, 4, 5, 6]]
    weights, updates = ([tmp_path / case / side / f"zero.rank{rank}.jsonl" for side in ("engine", "plain")]
                        for case in EXTRA)
    rows, = same_sessions(*weights)
    assert [row["optimizer_ownership"] for row in rows] == [UNKNOWN] * 6
    assert_gradients_unjudged(weights)
    rows, = same_sessions(*updates)
    assert len(rows) == 6 and not any("update_rms" in row for row in rows)
    assert rows[0]["update_not_read"]["no optimizer"].startswith(UNHELD)


@pytest.mark.parametrize("fault, case, message", [
    ("stage", "updates", "stage is 2, not 1"),
    ("idle", "updates", "AdamW stepped 0 times"),
    ("peer", "updates", "not this rank's copy"),
    ("shared", "updates", "shares the model's storage"),
    ("norm", "updates", "^record 0"),
    ("rate", "updates", "^record 0"),
    ("measured", "updates", "update_rms"),
    ("silent", "updates", "update_not_read"),
    ("known", "weights", "optimizer_ownership"),
    ("cleared", "weights", "not_checked"),
])
def test_the_manual_driver_fails_at_the_planted_fault(tmp_path, monkeypatch, fault, case, message):
    """All but the norm and the rate leave both files alike, so agreeing with the plain loop is not enough to pass."""
    native = manual_driver(monkeypatch, 0)
    claims = dict(measured=dict(update_rms={"weight": 0.1}), silent=dict(update_not_read={}),
                  known=dict(optimizer_ownership={"state": "known", "unheld": ["weight"], "unheld_count": 1}),
                  cleared=dict(grads_not_read={}))
    write = tq.JsonlSink.write

    def plant(engine):
        if fault == "stage":
            engine.stage = 2
        elif fault == "idle":
            engine.optimizer.optimizer = torch.optim.AdamW([torch.full((2,), 0.25, requires_grad=True)])
        elif fault == "peer":
            engine.optimizer.optimizer = engine.opts[1]
        elif fault == "shared":
            engine.parts[0] = engine.module.weight.detach().view(-1)[:2].requires_grad_()
            engine.opts[0] = torch.optim.AdamW([engine.parts[0]], lr=0.0001, weight_decay=0, foreach=False)
            engine.optimizer.optimizer = engine.opts[0]
        elif fault == "norm":
            engine.get_global_grad_norm = lambda: engine.norm * (1 + 1e-5)
        elif fault == "rate":
            read = engine.get_lr
            engine.get_lr = lambda: [math.nextafter(rate, 1) for rate in read()]

    with monkeypatch.context() as planted:
        planted.setattr(native, "plant", plant)
        planted.setattr(tq.JsonlSink, "write",
                        lambda sink, rows: write(sink, [{**row, **claims.get(fault, {})} for row in rows]))
        with pytest.raises(AssertionError, match=message):
            native.driver.diagnose(tmp_path / "planted", 1, 0, case)
    native.driver.diagnose(tmp_path / "restored", 1, 0, case)
    assert native.asked == [(1, "cpu")] * 2 and native.destroyed == native.engines


@pytest.mark.parametrize("field, case", [
    ("lr", "updates"), ("clip_grad_norm", "updates"), ("training_loss", "updates"), ("scalars", "updates"),
    ("weight_norms", "weights"),
])
def test_the_manual_driver_rejects_the_last_bit_of_a_measured_field(tmp_path, monkeypatch, field, case):
    """One field of the engine's fourth record moves to the next float. No rounding between the files is allowed."""
    native, write = manual_driver(monkeypatch, 0), tq.JsonlSink.write

    def next_float(value):
        if isinstance(value, dict):
            return {key: next_float(item) for key, item in value.items()}
        if isinstance(value, list):
            return [next_float(item) for item in value]
        return math.nextafter(value, math.inf) if type(value) is float else value

    def drift(sink, rows):
        write(sink, [{**row, field: next_float(row[field])}
                     if sink.path.parent.name == "engine" and row["step"] == 3 else row for row in rows])

    with monkeypatch.context() as planted:
        planted.setattr(tq.JsonlSink, "write", drift)
        with pytest.raises(AssertionError, match="^record 3"):
            native.driver.diagnose(tmp_path / "planted", 1, 0, case)
    engine, plain = (comparable_records(tmp_path / "planted" / case / side / "zero.rank0.jsonl")
                     for side in ("engine", "plain"))
    changed = [(step, key) for step, row in enumerate(engine) for key in row if row[key] != plain[step].get(key)]
    assert changed == [(3, field)]
    native.driver.diagnose(tmp_path / "restored", 1, 0, case)
    assert_same_records(*(tmp_path / "restored" / case / side / "zero.rank0.jsonl" for side in ("engine", "plain")))


@pytest.mark.parametrize("shape", [(), (1,)], ids=["scalar", "one-element"])
def test_a_tensor_rate_is_recorded_as_it_was_before_the_step_that_fills_it(tmp_path, monkeypatch, shape):
    """DeepSpeed's schedulers fill a tensor rate of either shape in place. The plain loop's rates are floats."""
    native = manual_driver(monkeypatch, 0)
    import zero_manual_check as check

    def plant(engine):
        group, step = engine.optimizer.optimizer.param_groups[0], engine.step
        rate = torch.full(shape, group["lr"], dtype=torch.float64)

        def fill():
            group["lr"] = rate.item()  # AdamW in PyTorch 2.6 does not reduce a one-element rate to a scalar.
            step()
            group["lr"] = rate.fill_(group["lr"])

        group["lr"], engine.step = rate, fill

    native.plant = plant
    for case in EXTRA:
        native.driver.diagnose(tmp_path, 1, 0, case)

    engine, files = Engine(1, 0, "clean"), [tmp_path / f"{side}.jsonl" for side in ("engine", "plain")]
    plant(engine)
    trace = check.train(engine, 0, "clean", "save", files[0])
    plain_loop(files[1], tmp_path / "state.pt", 0, "clean", "save")
    assert_same_records(*files)
    check._check_trace([trace])


def grouped_driver(folder, stage, rank, claimed):
    """The manual driver as one of two Gloo ranks. The SDK writes no launch ID for a planned session in a smaller group.

    With `claimed` sides, every record of theirs names a launch and the driver must refuse the files.
    """
    group, write = torch.distributed, tq.JsonlSink.write

    def claim(sink, rows):
        if sink.path.parent.name in claimed:
            rows = [{**row, "batch_units": {**row.get("batch_units", {}), "launch": "corrupted"}} for row in rows]
        write(sink, rows)

    group.init_process_group("gloo", store=group.FileStore(str(folder / "store"), 2), rank=rank, world_size=2)
    try:
        with pytest.MonkeyPatch.context() as patch:
            driver = manual_driver(patch, rank).driver
            if claimed == "none":
                driver.main([str(stage), str(folder)])
            else:
                patch.setattr(tq.JsonlSink, "write", claim)
                with pytest.raises(AssertionError, match="launch"):
                    driver.diagnose(folder, stage, rank, "updates")
    finally:
        group.destroy_process_group()


@pytest.mark.parametrize("stage", [1, 2])
def test_the_manual_driver_compares_whole_records_in_a_process_group(tmp_path, stage):
    """The files agree as they were written. They name no launch, so nothing has to be taken out to compare them."""
    run_pairs(tmp_path, stage, "group", "none")
    for case in EXTRA:
        for rank in (0, 1):
            pair = [tmp_path / case / side / f"zero.rank{rank}.jsonl" for side in ("engine", "plain")]
            assert not any('"launch"' in path.read_text() for path in pair), f"rank {rank} {case} names a launch"
            assert len(assert_same_records(*pair)) == 6


@pytest.mark.parametrize("claimed", ["engine", "plain", "engine+plain"])
def test_the_manual_driver_rejects_a_launch_in_its_records(tmp_path, claimed):
    """One file names a corrupted launch, or both name the same one, so comparing the files is not enough."""
    run_pairs(tmp_path, 1, "group", claimed)
    for rank in (0, 1):
        named = [side for side in ("engine", "plain")
                 if '"corrupted"' in (tmp_path / "updates" / side / f"zero.rank{rank}.jsonl").read_text()]
        assert "+".join(named) == claimed


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
