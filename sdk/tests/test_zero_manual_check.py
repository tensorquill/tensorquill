"""Exercise the manual observer and its comparisons without installing DeepSpeed.

The two ranks here are independent CPU fixtures. Only the separate torchrun
check exercises real reductions, checkpoint I/O and ZeRO dispatch.
"""

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import warnings

import pytest
import torch

import tensorquill as tq
from test_integration_twins import assert_same_records


@pytest.fixture(autouse=True)
def _examples(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    monkeypatch.setenv("WORLD_SIZE", "2")


class Engine:
    """Two copies of the optimizer, one per half. The other rank's input is known."""

    def __init__(self, stage, rank, case):
        self.rank, self.stage, self.case = rank, stage, case
        self.module = torch.nn.Linear(4, 1, bias=False)
        torch.nn.init.constant_(self.module.weight, 0.25)
        self.parts = [torch.full((2,), 0.25, requires_grad=True) for _ in range(2)]
        self.opts = [torch.optim.AdamW([p], lr=0.0001, weight_decay=0, foreach=False) for p in self.parts]
        self.optimizer = SimpleNamespace(optimizer=self.opts[rank], loss_scale=1.0,
                                         partition_gradients=stage == 2, overflow=False)
        self.lr_scheduler = SimpleNamespace(last_batch_iteration=-1)
        self.global_steps = self.skipped_steps = self.micro_steps = 0
        self.device = torch.device("cpu")
        self.applied = False

    def zero_optimization_stage(self):
        return self.stage

    def __call__(self, x):
        return self.module(x)

    def backward(self, loss):
        term = loss / 2
        term.backward()
        return term

    def get_lr(self):
        return [self.opts[self.rank].param_groups[0]["lr"]]

    def is_gradient_accumulation_boundary(self):
        return self.micro_steps % 2 == 1

    def was_step_applied(self):
        return self.applied

    def get_global_grad_norm(self):
        return self.norm

    @torch.no_grad()
    def step(self):
        self.micro_steps += 1
        self.applied = False
        if self.micro_steps % 2:
            return
        t = self.global_steps
        self.global_steps += 1
        peer = torch.arange(1., 5.).roll(-t) * (1.5 + 2 * (1 - self.rank) + t)
        if self.case == "overflow" and t == 2 and self.rank == 0:
            peer.fill_(math.inf)
        gradient = (self.module.weight.grad.flatten() + peer) / 2
        self.module.zero_grad()
        self.norm = torch.linalg.vector_norm(gradient)
        self.optimizer.overflow = not math.isfinite(self.norm)
        if self.optimizer.overflow:
            self.skipped_steps += 1
            return
        self.applied = True
        self.lr_scheduler.last_batch_iteration += 1
        for opt, part, grad in zip(self.opts, self.parts, gradient.chunk(2)):
            part.grad = grad / (self.norm + 1e-6)
            opt.step()
            opt.zero_grad()
            opt.param_groups[0]["lr"] = 0.0001 + 0.00009 * self.lr_scheduler.last_batch_iteration
        self.module.weight.copy_(torch.cat(self.parts))


def _run(folder, monkeypatch, stage, case, launches=None):
    import zero_manual_check as check

    # These independent fixtures have no distributed store to share a launch ID.
    write = tq.JsonlSink.write

    def write_with_launch(sink, records):
        for row in records:
            ids = {0: "first", 4: "second"} if launches is None else launches[row["rank"]]
            if row["step"] in ids:
                row["batch_units"]["launch"] = ids[row["step"]]
        write(sink, records)

    monkeypatch.setattr(tq.JsonlSink, "write", write_with_launch)
    for rank in (0, 1):
        monkeypatch.setenv("RANK", str(rank))
        path = folder / f"zero.rank{rank}.jsonl"
        for arm in ("off", "on"):
            engine = Engine(stage, rank, case)
            for phase in ("save", "resume"):
                engine.micro_steps = 0  # A new process restores the global counters only.
                trace = check.train(engine, rank, case, phase, path if arm == "on" else None)
                if launches is not None:
                    trace["environment"] = {"backend": "gloo", "world": 2}
                (folder / f"{arm}-{phase}-{rank}.json").write_text(json.dumps(trace))
            if arm == "off":
                assert not path.exists()
    check.compare(folder)
    return [folder / f"zero.rank{rank}.jsonl" for rank in (0, 1)]


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _replace(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("stage", [1, 2])
def test_zero_manual_two_microbatches_make_one_attempt(tmp_path, monkeypatch, stage):
    import zero_manual_check as check

    paths = _run(tmp_path, monkeypatch, stage, "clean")
    for path in paths:
        rows = _rows(path)
        assert len(rows) == 6, f"{len(rows)} reports for 6 attempts"
        assert [row["step"] for row in rows] == list(range(6))
        assert all(row["microbatches"] == row["training_loss"]["contributions"] == 2 for row in rows)
        assert all(row["step_skipped"] is False for row in rows)
        assert [row["attempt"] for row in rows] == [rows[0]["attempt"]] * 4 + [rows[4]["attempt"]] * 2
        assert rows[0]["attempt"] != rows[4]["attempt"]
        plan = tq.build_evidence(path)["batch_plan"]
        assert (plan["observed"]["microbatches"], plan["observed"]["rows"]) == (12, 24)
        assert plan["updates"]["attempted"] == plan["updates"]["applied"] == 6
        assert all(category["state"] == "matched" for category in plan["categories"].values())

    # Even a second delivery with the same coordinates must be seen before history resolution.
    original = path.read_bytes()
    for broken, message in ((rows + rows, "12 reports for 6 attempts"), (rows[:-1], "5 reports for 6 attempts")):
        _replace(path, broken)
        with pytest.raises(AssertionError, match=message):
            check.compare(tmp_path)
    path.write_bytes(original)
    check.compare(tmp_path)
    missing = path.rename(tmp_path / "missing-rank.jsonl")
    with pytest.raises(FileNotFoundError, match="rank1"):
        check.compare(tmp_path)
    missing.rename(path)
    check.compare(tmp_path)


@pytest.mark.parametrize("stage", [1, 2])
def test_zero_manual_rejects_reporting_each_microbatch_then_recovers(tmp_path, monkeypatch, stage):
    # Fault only the observer. The real fixture boundaries, optimizer calls and traces stay intact.
    init, advance = tq.init, Engine.step
    report = None

    def faulty_init(*args, **options):
        nonlocal report
        session = init(*args, **options)
        report = session.step if options["enabled"] else None
        if report:
            def odd(*, step, microbatches, **given):
                report(step=2 * step + 1, microbatches=1, **given)
            session.step = odd
        return session

    def every_micro(engine):
        advance(engine)
        if report and engine.micro_steps % 2:
            report(step=2 * engine.global_steps, microbatches=1, lr=engine.get_lr(), skipped=False)

    broken = tmp_path / "broken"
    broken.mkdir()
    with monkeypatch.context() as fault:
        fault.setattr(tq, "init", faulty_init)
        fault.setattr(Engine, "step", every_micro)
        with pytest.raises(AssertionError, match="12 reports for 6 attempts"):
            _run(broken, fault, stage, "clean", [{0: "first", 8: "second"}] * 2)
    for rank in (0, 1):
        rows = _rows(broken / f"zero.rank{rank}.jsonl")
        assert [row["step"] for row in rows] == list(range(12))
        assert all(row["microbatches"] == row["training_loss"]["contributions"] == 1 for row in rows)
        micros = [m for phase in ("save", "resume")
                  for m in json.loads((broken / f"on-{phase}-{rank}.json").read_text())["micros"]]
        assert [m["boundary"] for m in micros] == [False, True] * 6
    for path in _run(tmp_path, monkeypatch, stage, "clean"):
        assert [row["step"] for row in _rows(path)] == list(range(6))
        assert tq.build_evidence(path)["run_state"]["state"] == "healthy"


@pytest.mark.parametrize("case", ["clean", "unread", "overflow"])
def test_zero_manual_limits_and_reference_norms_in_the_report(tmp_path, monkeypatch, case):
    _run(tmp_path, monkeypatch, 2, case)
    report = json.loads((tmp_path / "result.json").read_text())
    limits = report["unavailable"]
    for key, reason in (("rank_local_norm", "analytic"), ("parameter_gradients", "disabled"),
                        ("optimizer_ownership", "copies"), ("parameter_updates", "disabled"),
                        ("skip_cause", "overflow flag"), ("restart", "sample order")):
        assert reason in limits[key].lower()
    assert [item["rank"] for item in report["ranks"]] == [0, 1]
    for rank, item in enumerate(report["ranks"]):
        assert len(item["norms"]) == 6
        for step, norms in enumerate(item["norms"]):
            if case == "overflow" and step == 2:
                # Rank 1's own gradient is infinite too, so a finite local reference would also be wrong.
                assert norms and norms.keys() == {"not_recorded"} and "overflow" in norms["not_recorded"]
                continue
            direction = torch.arange(1., 5.).roll(-step)
            shard = direction.chunk(2)[rank] * (2.5 + step)
            local = direction * (1.5 + 2 * rank + step)
            assert norms["shard_reference"] == pytest.approx(shard.norm().item())
            assert norms["local_reference"] == pytest.approx(local.norm().item())
            assert norms["global_preclip"] == pytest.approx((2.5 + step) * math.sqrt(30))
            if case == "unread" and step == 2:
                assert "withheld" in norms["not_recorded"]
            else:
                assert "not_recorded" not in norms


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_zero_manual_requires_the_exact_torch_build_for_the_device(monkeypatch, device):
    import zero_manual_check as check

    def reached_engine(**kwargs):
        raise RuntimeError("reached engine initialization")

    monkeypatch.setitem(sys.modules, "deepspeed", SimpleNamespace(
        initialize=reached_engine, __git_hash__="892ed83e4", __version__="0.20.1+892ed83e4"))
    monkeypatch.setitem(sys.modules, "deepspeed.runtime.zero.stage_1_and_2",
                        SimpleNamespace(DeepSpeedZeroOptimizer=object))
    accepted = ("2.15.0", "2.15.0+cpu") if device == "cpu" else ("2.15.0+cu130",)
    version_type = type(torch.__version__)
    for build in ("2.15.0", "2.15.0+cpu", "2.15.0+cu130", "2.15.0+cu129", "2.15.0.0", "2.15.1", "2.15.0+cpu.dev"):
        monkeypatch.setattr(torch, "__version__", version_type(build))
        if build in accepted:
            with pytest.raises(RuntimeError, match="reached engine initialization"):
                check.initialize(1, device)
        else:
            with pytest.raises(AssertionError):
                check.initialize(1, device)
    monkeypatch.setattr(torch, "__version__", version_type(accepted[0]))
    for field, bad in (("__version__", "0.20.0+892ed83e4"), ("__git_hash__", "892ed83e5")):
        with monkeypatch.context() as fault:
            fault.setattr(sys.modules["deepspeed"], field, bad)
            with pytest.raises(AssertionError):
                check.initialize(1, device)
    with pytest.raises(RuntimeError, match="reached engine initialization"):
        check.initialize(1, device)


@pytest.mark.parametrize("stage", [1, 2])
def test_zero_manual_overflow_recovery_and_restored_prefix(tmp_path, monkeypatch, stage):
    import zero_manual_check as check

    for path in _run(tmp_path, monkeypatch, stage, "overflow"):
        rows = _rows(path)
        assert [row["step_skipped"] for row in rows] == [False, False, True, False, False, False]
        assert "step_skipped_not_read" not in rows[2] and "clip_grad_norm" not in rows[2]
        assert rows[3]["clip_grad_norm"] == pytest.approx(5.5 * math.sqrt(30))
        assert rows[4]["lr"] == pytest.approx([0.00028])
        evidence = tq.build_evidence(path)
        updates = evidence["batch_plan"]["updates"]
        assert (updates["before_session"], updates["applied"], updates["skipped"], updates["unknown"]) == (4, 5, 1, 0)
        assert [(gap["check"], gap["step"]) for gap in evidence["not_checked"]] == [("resume_lr", 4)]

    # Check the restored state before the resumed process takes its first step.
    originals = {path: path.read_bytes() for path in tmp_path.glob("*-resume-0.json")}
    assert len(originals) == 2
    for trace, contents in originals.items():
        saved = json.loads(contents)
        saved["initial"]["exp_avg"][0] += 0.1
        trace.write_text(json.dumps(saved))
    with pytest.raises(AssertionError, match="restore differs from saved state"):
        check.compare(tmp_path)
    for trace, contents in originals.items():
        trace.write_bytes(contents)
    check.compare(tmp_path)


def test_zero_manual_uninterrupted_reference_catches_matching_trace_errors(tmp_path, monkeypatch):
    import zero_manual_check as check

    _run(tmp_path, monkeypatch, 2, "overflow")
    # Change both arms identically. Leave the checkpoint and restored initial state untouched.
    def perturb(phase, index, field, message=None, *, within_tolerance=False):
        originals = {path: path.read_bytes() for path in tmp_path.glob(f"*-{phase}-0.json")}
        assert len(originals) == 2
        for path, contents in originals.items():
            trace = json.loads(contents)
            micro = trace["micros"][index]
            after = micro["after"]
            if field in ("model", "exp_avg"):
                after[field][0] += 0.1
            elif field == "lr":
                after["lr"] = 0.00028  # The rate if the scheduler advanced on the skip.
            elif field == "norm":
                # At the first norm (~13.69), +1e-5 absolute is within 1e-6 relative tolerance.
                micro["norm"] += 1e-5 if within_tolerance else micro["norm"] * 1e-5
            elif field == "calls":
                micro["calls"] += 1
            else:
                after[field] += 1
            path.write_text(json.dumps(trace))
        if within_tolerance:
            check.compare(tmp_path)
        else:
            with pytest.raises(AssertionError) as failed:
                check.compare(tmp_path)
            if message:
                assert message in str(failed.value)
            else:
                # Either the message names the field or, without one, the statement that failed in _check_trace does.
                site = next(entry for entry in reversed(failed.traceback) if entry.name == "_check_trace")
                assert f"{field} was" in str(failed.value) or f'["{field}"]' in str(site.statement)
        for path, contents in originals.items():
            path.write_bytes(contents)
        check.compare(tmp_path)

    perturb("resume", -1, "exp_avg", "exp_avg was")
    perturb("save", 1, "norm", within_tolerance=True)
    perturb("save", 1, "norm", "global norm was")
    # Microbatch 5 ends the third attempt, when overflow prevents the optimizer step.
    perturb("save", 5, "model", "model changed without an update")
    perturb("save", 5, "lr", "lr changed without an update")
    for field in ("iteration", "calls", "global_steps", "micro_steps", "skipped_steps", "scale"):
        perturb("save", 5, field)


@pytest.mark.parametrize("stage", [1, 2])
def test_zero_manual_global_norm_and_unknown_ownership(tmp_path, monkeypatch, stage):
    import zero_manual_check as check

    path, other = _run(tmp_path, monkeypatch, stage, "clean")
    for rank_path in (path, other):
        for t, row in enumerate(_rows(rank_path)):
            assert row["clip_grad_norm_whole"] is True
            assert row["clip_grad_norm"] == pytest.approx((2.5 + t) * math.sqrt(30))
            assert not row["grad_norms"] and row["grad_norm"] is None
            assert not {"update_rms", "update_not_read", "weight_norms", "optimizer_ownership"} & row.keys()
    rows, original = _rows(path), path.read_bytes()
    for changed in ({"clip_grad_norm_whole": False}, {"clip_grad_norm": 1.5 * math.sqrt(30)},
                    {"clip_grad_norm": 2.5 * math.sqrt(5)}):
        _replace(path, [{**rows[0], **changed}, *rows[1:]])
        with pytest.raises(AssertionError, match="norm"):
            check.compare(tmp_path)
        path.write_bytes(original)
        check.compare(tmp_path)


@pytest.mark.parametrize("stage", [1, 2])
def test_zero_manual_unread_outcome_is_degraded(tmp_path, monkeypatch, stage):
    for path in _run(tmp_path, monkeypatch, stage, "unread"):
        row = _rows(path)[2]
        assert row["step_skipped"] is True and "clip_grad_norm" not in row
        evidence = tq.build_evidence(path)
        updates = evidence["batch_plan"]["updates"]
        assert (updates["attempted"], updates["applied"], updates["skipped"], updates["unknown"]) == (6, 5, 0, 1)
        gap, = evidence["not_checked"]
        assert gap["check"] == "skip_flag" and gap["first_step"] == 2
        assert gap["reason"] == row["step_skipped_not_read"] and "withheld" in gap["reason"]
        assert evidence["run_state"]["state"] == "degraded"


def test_zero_manual_rejects_control_drift(tmp_path, monkeypatch):
    import zero_manual_check as check

    _run(tmp_path, monkeypatch, 1, "clean")
    trace = tmp_path / "on-save-1.json"
    original = trace.read_bytes()
    saved = json.loads(original)
    saved["micros"][0]["loss"] += 1e-9  # Within the reference tolerance, but different from capture off.
    trace.write_text(json.dumps(saved))
    with pytest.raises(AssertionError, match="control"):
        check.compare(tmp_path)
    trace.write_bytes(original)
    check.compare(tmp_path)


@pytest.mark.parametrize("place, name, kind", [
    ("row", "microbatches", float), ("data", "train_batches", float),
    ("row", "step", bool), ("row", "rank", bool), ("row", "attempt", float),
    ("end", "rank", bool), ("end", "last_step", float), ("end", "attempt", float), ("end", "records_bytes", float),
])
def test_zero_manual_rejects_a_float_or_bool_equal_to_its_integer(tmp_path, monkeypatch, place, name, kind):
    """Python calls 2.0 and 2 equal, and False and 0. The files stay whole, so only this comparison can refuse one."""
    import zero_manual_check as check

    path, _ = _run(tmp_path, monkeypatch, 1, "clean")
    traces = [json.loads((tmp_path / f"on-{phase}-0.json").read_text()) for phase in check.STEPS]
    rows, norms = _rows(path), check._check_trace(traces)
    held = dict(row=rows[1], data=rows[1]["data"], end=traces[1]["end"])[place]
    whole = held[name]
    assert type(whole) is int and kind(whole) == whole
    held[name] = kind(whole)
    with pytest.raises(AssertionError, match=f"^{name} was {held[name]}, expected {whole}"):
        check._check_records(path, traces, rows, norms)
    held[name] = whole
    check._check_records(path, traces, rows, norms)


@pytest.mark.parametrize("kind", [bool, float])
@pytest.mark.parametrize("phase", ["save", "resume"])
def test_zero_manual_rejects_a_mistyped_counter_that_both_arms_share(tmp_path, monkeypatch, phase, kind):
    """The control holds the same value, so it cannot tell. Every counter of rank 0 is planted on its own."""
    import zero_manual_check as check

    _run(tmp_path, monkeypatch, 1, "overflow")
    off, on = (tmp_path / f"{arm}-{phase}-0.json" for arm in ("off", "on"))
    trace, end = json.loads(off.read_text()), json.loads(on.read_text())["end"]

    def compare():
        off.write_text(json.dumps(trace))
        on.write_text(json.dumps({**trace, "end": end}))
        check.compare(tmp_path)

    states = [trace["initial"], *(micro["after"] for micro in trace["micros"])]
    counters = [(name, state, name) for state in states
                for name in ("global_steps", "micro_steps", "skipped_steps", "iteration")]
    for micro in trace["micros"]:
        counters += [("calls", micro, "calls"), *(("before", micro["before"], i) for i in range(3))]
    accepted = []
    for name, held, key in counters:
        whole = held[key]
        if kind(whole) != whole:
            continue  # No bool equals -1 or 2.
        held[key] = kind(whole)
        message = f"{name} was {held[key]}, expected {whole}"
        try:
            compare()
            accepted.append(message)
        except AssertionError as refused:
            assert str(refused) == message
        held[key] = whole
    compare()
    # Adam's step and the loss scale are floats in the traces that pass. Neither is a counter.
    assert all(type(micro["after"][key]) is float for micro in trace["micros"][1:] for key in ("step", "scale"))
    assert not accepted, f"{len(accepted)} accepted: {'; '.join(accepted)}"


def test_zero_manual_save_marker_counts_its_own_four_records(tmp_path, monkeypatch):
    """The resumed process only appends, so the file still begins with the bytes that the save marker counted."""
    import zero_manual_check as check

    path, _ = _run(tmp_path, monkeypatch, 1, "clean")
    on = tmp_path / "on-save-0.json"
    original = on.read_bytes()
    trace = json.loads(original)
    whole = len(b"".join(path.read_bytes().splitlines(keepends=True)[:4]))
    assert trace["end"]["records_bytes"] == whole < path.stat().st_size
    for wrong in (False, float(whole), whole - 1, path.stat().st_size):
        trace["end"]["records_bytes"] = wrong
        on.write_text(json.dumps(trace))
        with pytest.raises(AssertionError, match=f"^records_bytes was {wrong}, expected {whole}$"):
            check.compare(tmp_path)
    on.write_bytes(original)
    check.compare(tmp_path)


def test_zero_manual_rejects_a_resume_marker_that_differs_from_its_file(tmp_path, monkeypatch):
    """No other check reads the closing time or the version, so only comparing the whole marker can refuse them."""
    import zero_manual_check as check

    path, _ = _run(tmp_path, monkeypatch, 1, "clean")
    on = tmp_path / "on-resume-0.json"
    original = on.read_bytes()
    trace, marker = json.loads(original), json.loads(path.with_suffix(".end.json").read_text())
    assert trace["end"] == marker and type(marker["version"]) is int
    # The closing time moves to the next float. Python calls the version 1.0 equal to 1.
    for name, wrong in (("closed_at", math.nextafter(marker["closed_at"], math.inf)),
                        ("version", float(marker["version"]))):
        on.write_text(json.dumps({**trace, "end": {**marker, name: wrong}}))
        with pytest.raises(AssertionError, match="^end marker differs from its trace$"):
            check.compare(tmp_path)
        on.write_bytes(original)
        check.compare(tmp_path)


def test_zero_manual_rejects_a_shared_loss_offset(tmp_path, monkeypatch):
    # Both engines and the SDK see the same shifted loss. Gradients still agree with the reference.
    forward = Engine.__call__
    broken = tmp_path / "broken"
    broken.mkdir()
    with monkeypatch.context() as fault:
        fault.setattr(Engine, "__call__", lambda self, x: forward(self, x) + 7.0)
        with pytest.raises(AssertionError, match="objective"):
            _run(broken, fault, 1, "clean")
    row = _rows(broken / "zero.rank0.jsonl")[0]
    assert tq.training_loss(row)["value"] == 3.75 + 7
    assert row["clip_grad_norm"] == pytest.approx(2.5 * math.sqrt(30))
    path, _ = _run(tmp_path, monkeypatch, 1, "clean")
    assert tq.training_loss(_rows(path)[0])["value"] == 3.75


def test_zero_manual_objective_uses_the_projected_weight_and_fp16_output():
    import zero_manual_check as check

    # Replay the FP16 arithmetic on CPU. The mean reads two identical rounded outputs.
    trace = check.train(Engine(2, 1, "clean"), 1, "clean", "save", None)
    trace["device"] = "cuda"
    previous = trace["initial"]
    previous["scale"] = 256
    for micro in trace["micros"]:
        exact = sum(x * w for x, w in zip(micro["inputs"][0], previous["model"]))
        rounded = torch.tensor(exact, dtype=torch.float16).item()
        micro.update(forward=rounded, loss=rounded / 2)
        previous = micro["after"]
        previous.update(model=torch.tensor(previous["model"]).half().tolist(), scale=256)
    check._check_trace([trace])
    # Adjacent FP16 values are 2**-13 apart between 0.125 and 0.25.
    weight = previous["model"][0]
    assert 0.125 < weight < 0.25
    previous["model"][0] = weight + 2**-13
    check._check_trace([trace])
    previous["model"][0] = weight + 2 * 2**-13
    with pytest.raises(AssertionError, match="model differs by more than one FP16 value"):
        check._check_trace([trace])
    previous["model"][0] = weight
    check._check_trace([trace])
    assert abs(rounded - exact) > 1e-4
    micro.update(forward=exact, loss=exact / 2)
    with pytest.raises(AssertionError, match="objective"):
        check._check_trace([trace])
    micro.update(forward=rounded, loss=rounded / 2)
    check._check_trace([trace])


@pytest.mark.parametrize("fault", ["late", "missing", "empty", "contradictory", "peer", "reused"])
def test_zero_manual_launch_identity_covers_the_entire_attempt(tmp_path, monkeypatch, fault):
    first = {0: "" if fault == "empty" else "first", 4: "first" if fault == "reused" else "second"}
    peer = first.copy()
    if fault == "late":
        _run(tmp_path, monkeypatch, 1, "clean", [first, {1: "first", 5: "second"}])
        return
    if fault == "missing":
        del peer[4]
    elif fault == "contradictory":
        peer[3] = "different"
    elif fault == "peer":
        peer[4] = "different"
    broken = tmp_path / "broken"
    broken.mkdir()
    with monkeypatch.context() as planted, pytest.raises(AssertionError, match="launch"):
        _run(broken, planted, 1, "clean", [first, peer])
    _run(tmp_path, monkeypatch, 1, "clean", [{0: "first", 4: "second"}] * 2)


@pytest.mark.parametrize("stage", [1, 2])
def test_zero_manual_rejects_the_wrong_partition_mode(tmp_path, monkeypatch, stage):
    import zero_manual_check as check

    _run(tmp_path, monkeypatch, stage, "clean")
    originals = {trace: trace.read_bytes() for trace in tmp_path.glob("*-*-*.json")}
    for trace, contents in originals.items():
        saved = json.loads(contents)
        saved["partition_gradients"] = stage == 1
        trace.write_text(json.dumps(saved))
    with pytest.raises(AssertionError, match="partition"):
        check.compare(tmp_path)
    for trace, contents in originals.items():
        trace.write_bytes(contents)
    check.compare(tmp_path)


@pytest.mark.parametrize("signal, overflow", [
    ("absent", False), ("raises", False), ("non-boolean", False), ("contradictory", False),
    ("applied", None), ("absent", None), ("applied", True),
], ids=["absent", "raises", "non-boolean", "contradictory", "overflow-unread", "both-unread", "both-true"])
def test_unreliable_outcome_never_becomes_an_observed_skip(tmp_path, monkeypatch, signal, overflow):
    import zero_manual_check as check

    engine = Engine(1, 0, "clean")
    step = engine.step

    def advance():
        step()
        engine.optimizer.overflow = overflow  # The engine is done with its own flag. Only the observer reads this.

    engine.step = advance
    if signal == "absent":
        monkeypatch.delattr(Engine, "was_step_applied")
    elif signal == "raises":
        engine.was_step_applied = lambda: 1 / 0
    elif signal != "applied":
        engine.was_step_applied = lambda: 1 if signal == "non-boolean" else False
    path = tmp_path / "zero.rank0.jsonl"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check.train(engine, 0, "clean", "save", path)
    rows = _rows(path)
    assert len(rows) == 4 and engine.global_steps == 4
    assert all(row["step_skipped_not_read"] and "clip_grad_norm" not in row for row in rows)
    contradictory = signal == "contradictory" or overflow is True
    said, unsaid = ("contradict", "missing") if contradictory else ("missing or unreadable", "contradict")
    reason, = {row["step_skipped_not_read"] for row in rows}
    assert said in reason and unsaid not in reason
    evidence = tq.build_evidence(path)
    updates = evidence["batch_plan"]["updates"]
    assert (updates["applied"], updates["skipped"], updates["unknown"]) == (0, 0, 4)
    assert [gap["reason"] for gap in evidence["not_checked"] if gap["check"] == "skip_flag"] == [reason]


@pytest.mark.parametrize("getter, value, case", [
    *(("get_global_grad_norm", value, "clean") for value in ("bad", -1.0, math.nan, math.inf, True)),
    *(("get_lr", value, "clean") for value in (
        "bad", ["bad"], [None], [True], [math.nan], [math.inf], [-0.1], [0.0001, "bad"])),
    ("get_lr", ["bad"], "overflow"), ("get_lr", ["bad"], "unread"),
    # Engine values can be tensors. DeepSpeed marks an invalid norm with -1, and its schedulers keep a tensor rate.
    *(("get_global_grad_norm", torch.tensor(value), "clean") for value in (-1.0, math.nan, math.inf, -math.inf)),
    *(("get_lr", [torch.tensor(value)], "clean") for value in (-1.0, math.nan, math.inf, -math.inf)),
    ("get_lr", [0.0001, torch.tensor(-1.0)], "clean"),
    ("get_lr", [torch.tensor(-1.0)], "overflow"), ("get_lr", [torch.tensor(-1.0)], "unread"),
], ids=str)
def test_invalid_host_observation_is_left_out_while_training_goes_on(tmp_path, caplog, getter, value, case):
    import zero_manual_check as check

    def save(path, valid=False):
        engine = Engine(1, 0, case)
        read = getattr(engine, getter)
        if not valid:  # Only the observer reads these getters. The fault covers the third update alone.
            setattr(engine, getter, lambda: value if engine.micro_steps in (5, 6) else read())
        caplog.clear()
        with warnings.catch_warnings(), caplog.at_level("WARNING", logger="tensorquill"):
            warnings.simplefilter("error")
            trace = check.train(engine, 0, case, "save", path)
        return trace, any("observation unavailable" in message for message in caplog.messages)

    path, control = (tmp_path / name / "zero.rank0.jsonl" for name in ("faulty", "valid"))
    path.parent.mkdir()
    control.parent.mkdir()
    (off, _), (on, refused), (valid, warned) = save(None), save(path), save(control, valid=True)
    assert on.pop("end")["outcome"] == "closed" and on == off
    after = on["micros"][-1]["after"]
    assert after["global_steps"] == 4 and after == valid["micros"][-1]["after"]

    # Only the refused value is missing, and only from its own update. Every other field keeps its value and type.
    rows, expected = _rows(control), tmp_path / "expected.jsonl"
    for key in ("lr",) if getter == "get_lr" else ("clip_grad_norm", "clip_grad_norm_whole"):
        del rows[2][key]
    _replace(expected, rows)
    assert len(assert_same_records(path, expected)) == 4
    assert refused and not warned

    # Plant the next float in the logged loss, then a count of the wrong type. Python calls 2 and 2.0 equal.
    rows, original = _rows(path), path.read_bytes()
    loss = math.nextafter(rows[3]["scalars"]["train/loss"], math.inf)
    for planted in ({"scalars": {**rows[3]["scalars"], "train/loss": loss}}, {"microbatches": 2.0}):
        _replace(path, [*rows[:3], {**rows[3], **planted}])
        with pytest.raises(AssertionError, match="^record 3"):
            assert_same_records(path, expected)
        path.write_bytes(original)
        assert_same_records(path, expected)

    evidence, reference = tq.build_evidence(path), tq.build_evidence(control)
    for key in ("applied", "skipped", "unknown"):
        assert evidence["batch_plan"]["updates"][key] == reference["batch_plan"]["updates"][key]
    assert [i["kind"] for i in evidence["incidents"]] == [i["kind"] for i in reference["incidents"]]


@pytest.mark.parametrize("getter, value, key", [
    ("get_global_grad_norm", 0.0, "clip_grad_norm"), ("get_global_grad_norm", 3, "clip_grad_norm"),
    ("get_lr", [0.0], "lr"), ("get_lr", [0, 1], "lr"),
], ids=str)
def test_valid_host_zeros_and_integers_stay_recorded(tmp_path, getter, value, key):
    import zero_manual_check as check

    engine, path = Engine(1, 0, "clean"), tmp_path / "zero.rank0.jsonl"
    setattr(engine, getter, lambda: value)
    check.train(engine, 0, "clean", "save", path)
    assert [row[key] for row in _rows(path)] == [value] * 4


@pytest.mark.parametrize("planted", [False, True])
def test_tensor_rates_and_norms_reach_the_session_without_a_host_read(tmp_path, monkeypatch, planted):
    from test_optimizer_skip_flag import _Syncs
    import zero_manual_check as check

    engine, reads, init = Engine(2, 0, "clean"), _Syncs(), tq.init
    rates, norm = engine.get_lr, engine.get_global_grad_norm
    mark, spans = 0, []

    def apart(call):
        # The engine and session steps read tensors of their own. Count only what happens between them.
        def counted(*args, **options):
            nonlocal mark
            spans.append(reads.count - mark)
            call(*args, **options)
            mark = reads.count
        return counted

    def observe(*args, **options):
        nonlocal mark
        session = init(*args, **options)
        session.step, mark = apart(session.step), reads.count
        return session

    monkeypatch.setattr(tq, "init", observe)
    engine.step = apart(engine.step)
    engine.get_lr = lambda: [torch.tensor(rate, dtype=torch.float64) for rate in rates()]
    if planted:  # Prove the counter sees one read for each update.
        engine.get_global_grad_norm = lambda: norm() if norm().item() else None
    path = tmp_path / "zero.rank0.jsonl"
    with reads:
        check.train(engine, 0, "clean", "save", path)
    assert (len(spans), sum(spans)) == (12, 4 if planted else 0)
    rows = _rows(path)
    assert [row["lr"] for row in rows] == [[pytest.approx(rate)] for rate in (0.0001, 0.0001, 0.00019, 0.00028)]
    assert [row["clip_grad_norm"] for row in rows] == pytest.approx([(2.5 + t) * math.sqrt(30) for t in range(4)])
    assert all(row["clip_grad_norm_whole"] is True and row["step_skipped"] is False for row in rows)


def test_a_tensor_rate_filled_in_place_is_kept_as_it_was_before_each_step(tmp_path):
    """DeepSpeed's `get_lr` gives the optimizer's own tensor, which the scheduler inside `step` then fills."""
    import zero_manual_check as check

    shared = torch.tensor(0.0001, dtype=torch.float64)

    def save(side):
        engine, path = Engine(2, 0, "clean"), tmp_path / side / "zero.rank0.jsonl"
        group, step = engine.optimizer.optimizer.param_groups[0], engine.step

        def fill():
            step()
            shared.fill_(group["lr"])
            group["lr"] = shared

        if side == "tensor":
            group["lr"], engine.step = shared, fill
        path.parent.mkdir()
        trace = check.train(engine, 0, "clean", "save", path)
        assert trace.pop("end")["outcome"] == "closed"
        return engine, trace, path

    def rates(trace, path):
        states = [trace["initial"], *(micro["after"] for micro in trace["micros"])]
        return dict(captured=[micro["lr"] for micro in trace["micros"]], states=[state["lr"] for state in states],
                    recorded=[row["lr"] for row in _rows(path)])

    (engine, trace, path), (_, control, plain) = save("tensor"), save("float")
    last = control["micros"][-1]["after"]["lr"]
    assert engine.get_lr()[0] is shared and shared.item() == last > 0.0001  # It was filled in place.
    assert rates(trace, path) == rates(control, plain)
    check._check_trace([trace])
    assert trace == control
    assert_same_records(path, plain)

    # The snapshot is a copy on the rate's own device. Reading the number there could wait for that device.
    held = check._state(engine)["lr"]
    shared.fill_(1.0)
    assert isinstance(held, torch.Tensor) and held.item() == last


@pytest.mark.parametrize("unread", [False, True])
def test_failed_step_preserves_the_training_error_and_commits_no_partial_update(tmp_path, unread):
    import zero_manual_check as check

    engine = Engine(2, 0, "clean")
    step = engine.step

    def fail():
        if engine.micro_steps == 3:
            raise RuntimeError("training failed")
        step()

    engine.step = fail
    if unread:
        engine.is_gradient_accumulation_boundary = lambda: 1 / 0
    path = tmp_path / "zero.rank0.jsonl"
    with warnings.catch_warnings(), pytest.raises(RuntimeError, match="training failed"):
        warnings.simplefilter("error")
        check.train(engine, 0, "clean", "save", path)
    assert engine.global_steps == 1
    rows = _rows(path) if path.exists() else []
    assert [row["step"] for row in rows] == ([] if unread else [0])
    assert not engine.opts[0]._optimizer_step_post_hooks


@pytest.mark.parametrize("failure", ["raises", "non-boolean"])
def test_unknown_boundary_stops_capture_but_later_boundaries_still_count(tmp_path, monkeypatch, failure):
    import zero_manual_check as check

    engine = Engine(2, 0, "clean")
    calls, sessions = [], []
    init = tq.init

    def observe(*args, **kwargs):
        session = init(*args, **kwargs)
        sessions.append(session)
        step = session.step

        def counted(*args, **options):
            calls.append(options.get("step", args[0] if args else None))
            step(*args, **options)
            if calls == [0]:
                session.flush()  # Hand the complete prefix to the writer before the fault.

        session.step = counted
        return session

    def boundary():
        if engine.micro_steps == 3:
            if failure == "raises":
                raise RuntimeError("cannot read boundary")
            return 1
        return engine.micro_steps % 2 == 1

    monkeypatch.setattr(tq, "init", observe)
    engine.is_gradient_accumulation_boundary = boundary
    path = tmp_path / "zero.rank0.jsonl"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check.train(engine, 0, "clean", "save", path)
    assert engine.global_steps == 4 and not engine.opts[0]._optimizer_step_post_hooks
    assert [row["step"] for row in _rows(path)] == [0]
    assert not path.with_suffix(".end.json").exists()
    assert json.loads(path.with_suffix(".stop.json").read_text())["step"] == 0
    session, = sessions
    assert session.closed and session.writer_error is not None
    assert calls == [0, 2, 3] and session.next_step == 4
    state = tq.build_evidence(path)["run_state"]
    assert state["state"] == "unknown" and "capture_stopped" in {reason["code"] for reason in state["reasons"]}


@pytest.mark.parametrize("failure", ["initialize", "validation", "engine_destroy", "group_destroy",
                                     "both_destroy", "existing_group"])
def test_zero_manual_worker_releases_owned_resources_and_preserves_the_error(tmp_path, monkeypatch, failure):
    import zero_manual_check as check

    engine = Engine(1, 0, "clean")
    events = []
    joined = failure == "existing_group"

    def create(**kwargs):
        nonlocal joined
        joined = True
        if failure == "initialize":
            raise RuntimeError("initialization failed")
        events.append("created")
        return engine, engine.optimizer, None, None

    def destroy_engine():
        events.append("engine")
        if failure in ("engine_destroy", "both_destroy"):
            raise RuntimeError("engine cleanup failed")

    def destroy_group():
        events.append("group")
        if failure in ("group_destroy", "both_destroy"):
            raise RuntimeError("group cleanup failed")

    def fail_training(*args):
        raise RuntimeError("training failed")

    engine.destroy = destroy_engine
    monkeypatch.setitem(sys.modules, "deepspeed", SimpleNamespace(
        initialize=create, __git_hash__="892ed83e4", __version__="0.20.1+892ed83e4"))
    monkeypatch.setitem(sys.modules, "deepspeed.runtime.zero.stage_1_and_2",
                        SimpleNamespace(DeepSpeedZeroOptimizer=object))  # deliberately wrong wrapper
    monkeypatch.setattr(torch, "__version__", "2.15.0")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: joined)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", destroy_group)
    if failure not in ("initialize", "validation"):
        monkeypatch.setattr(check, "initialize", lambda stage, device: create()[0])
    monkeypatch.setattr(check, "train", fail_training)
    if failure == "validation":
        expected = pytest.raises(AssertionError)
    else:
        expected = pytest.raises(RuntimeError, match="initialization failed" if failure == "initialize" else "training failed")
    with warnings.catch_warnings(), expected as caught:
        warnings.simplefilter("error")
        check._worker(1, "cpu", "clean", "off", "save", tmp_path)
    if failure == "both_destroy":
        assert len(caught.value.__notes__) == 2
        assert "engine cleanup failed" in caught.value.__notes__[0]
        assert "group cleanup failed" in caught.value.__notes__[1]
    if failure == "initialize":
        assert events == ["group"]
    elif failure == "existing_group":
        assert events == ["created", "engine"]
    else:
        assert events == ["created", "engine", "group"]


@pytest.mark.parametrize("failing", [["engine"], ["group"], ["engine", "group"]], ids="+".join)
def test_zero_manual_worker_raises_a_failed_cleanup_after_training(tmp_path, monkeypatch, failing):
    """Training raised nothing, so the failed cleanup is the error. The group is destroyed all the same."""
    import zero_manual_check as check

    engine, joined, events = Engine(1, 0, "clean"), [], []

    def destroy(name):
        events.append(name)
        if name in failing:
            raise RuntimeError(f"{name} cleanup failed")

    engine.destroy = lambda: destroy("engine")
    engine.save_checkpoint = lambda *args, **options: True
    monkeypatch.setattr(check, "initialize", lambda *args: joined.append(True) or engine)
    monkeypatch.setitem(sys.modules, "deepspeed", SimpleNamespace(__version__="", __git_hash__="", __file__=""))
    for name, call in dict(is_initialized=lambda: bool(joined), get_rank=lambda: 0, get_world_size=lambda: 1,
                           get_backend=lambda: "gloo", destroy_process_group=lambda: destroy("group")).items():
        monkeypatch.setattr(torch.distributed, name, call)
    with pytest.raises(RuntimeError, match=f"^{failing[0]} cleanup failed") as caught:
        check._worker(1, "cpu", "clean", "off", "save", tmp_path)
    assert events == ["engine", "group"]
    assert len(json.loads((tmp_path / "off-save-0.json").read_text())["micros"]) == 8  # Training had finished.
    notes = getattr(caught.value, "__notes__", [])
    assert ["group cleanup failed" in note for note in notes] == [True] * (len(failing) - 1)
