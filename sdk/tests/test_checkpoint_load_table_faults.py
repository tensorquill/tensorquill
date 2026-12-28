"""The fault table of checkpoint loads (lane H1, round 4, Dec 5, 2026): runs that make a real fault, each a real run on the
CPU with its reading written out. The contract: a fault is named where the records show it (`incident: ...`); where they
cannot (a load inside an attempt that no recorded save or `global_step` places, an optimizer with no step counter), the
comparison is `not_checked`; a row the third review marked missed that this round does not name reads as it truly
does, with its reason on the row. Each row's record set also holds the prefix rule at every cut."""

from __future__ import annotations

import copy
import io
import math
import threading
import time
import warnings

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

import tensorquill
from tensorquill import evidence as ev
from tensorquill.sink import MemorySink

import _checkpoint_runs as runs
from _checkpoint_runs import OPTIMIZERS, reading, run
from test_lane_ad11_costs import _text
import test_review_h1_round2_faults as r2
import test_review_h1_round3_faults as r3


def _owner(left_out="2.weight"):
    """The owner's case: nn.Sequential(Linear, ReLU, Linear), a load at step 20 of 30 without `2.weight`."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    sink = MemorySink()
    session = tensorquill.init(model, run_id="c", sink=sink, capture="full", heartbeat_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for step in range(30):
        if step == 20:
            state = {k: v for k, v in model.state_dict().items() if k != left_out}
            session.checkpoint({"model": state}, event="load", model_state=state)
            model.load_state_dict(state, strict=False)
        loss = model(torch.randn(3, 4)).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    session.close()
    return sink.records


def _another_runs_checkpoint():
    """A checkpoint of another run with the same shapes loaded inside an attempt (no save of this run is it)."""
    other: dict = {}
    run(loads=(), steps=12, kept_out=other)
    return run(loads=(20,), given={**other[9]}, record_save=False)


def _resumed(optimizer, fault=None):
    """A first attempt keeps its state after step 9 (no save recorded); a second starts at step 10 from it."""
    kept: dict = {}
    first = run(optimizer, "none", loads=(), steps=12, kept_out=kept)
    time.sleep(0.01)
    return run(optimizer, "none", loads=(10,), steps=10, given=kept[9], record_save=False, fault=fault,
               session_kwargs={"start_step": 10}, records_before=first)


def _scheduler_of_an_earlier_save(scheduler, record):
    """A first attempt of 12 steps keeps its state after steps 3 and 9, `record` naming those recorded as saves; a second
    starts at step 10 from the state of step 9 with the scheduler of step 3 put in its place (a stale scheduler)."""
    kept: dict = {}
    first = run("adam", scheduler, loads=(), steps=12, saves=(3,), kept_out=kept)
    for found in first:
        save = (found.get("checkpoint") or {}).get("save")
        if isinstance(save, dict) and save.get("after_step") not in record:
            del found["checkpoint"]
    time.sleep(0.01)
    given = {**kept[9], "scheduler": copy.deepcopy(kept[3]["scheduler"])}
    return run("adam", scheduler, loads=(10,), steps=10, given=given, record_save=False,
               session_kwargs={"start_step": 10}, records_before=first)


def _gan_twins(where):
    kept: dict = {}
    if where == "inside":
        return r3._gan(loads=(20,), kept=kept, d_loaded=False)
    first = r3._gan(steps=14, kept=kept)
    time.sleep(0.01)
    return r3._gan(start=10, steps=20, loads=(10,), given=kept[9], d_loaded=False, records_before=first)


# Each row's reading, written out. A row that names nothing says why on `UNNAMED`.
EXPECTED = {
    "SGD with momentum never loaded, at a start": "incident: resume_incomplete optimizer/empty",
    "LBFGS never loaded, at a start": "incident: resume_incomplete optimizer/empty",
    "a fresh SGD with momentum built at the load and never loaded, inside": "incident: resume_incomplete optimizer/empty",
    "a fresh LBFGS built at the load and never loaded, inside": "incident: resume_incomplete optimizer/empty",
    "stale adam save": "incident: resume_incomplete scheduler/position",
    "stale adam no save": "not_checked: resume_lr, resume_state",
    "not_loaded adam save": "incident: resume_incomplete optimizer/not_loaded; resume_lr_change",
    "not_loaded adam no save": "incident: resume_incomplete optimizer/not_loaded | not_checked: resume_lr, resume_state",
    "stale adamw save": "incident: resume_incomplete scheduler/position",
    "stale adamw no save": "not_checked: resume_lr, resume_state",
    "not_loaded adamw save": "incident: resume_incomplete optimizer/not_loaded; resume_lr_change",
    "not_loaded adamw no save": "incident: resume_incomplete optimizer/not_loaded | not_checked: resume_lr, resume_state",
    "stale adafactor save": "incident: resume_incomplete scheduler/position",
    "stale adafactor no save": "not_checked: resume_lr, resume_state",
    "not_loaded adafactor save": "incident: resume_incomplete optimizer/not_loaded; resume_lr_change",
    "not_loaded adafactor no save": "incident: resume_incomplete optimizer/not_loaded | not_checked: resume_lr, resume_state",
    "stale sgd save": "not_checked: resume_lr, resume_state",
    "stale sgd no save": "not_checked: resume_lr, resume_state",
    "not_loaded sgd save": "not_checked: resume_lr, resume_state",
    "not_loaded sgd no save": "not_checked: resume_lr, resume_state",
    "stale sgdm save": "not_checked: resume_lr, resume_state",
    "stale sgdm no save": "not_checked: resume_lr, resume_state",
    "not_loaded sgdm save": "not_checked: resume_lr, resume_state",
    "not_loaded sgdm no save": "not_checked: resume_lr, resume_state",
    "stale lbfgs save": "not_checked: resume_lr, resume_state",
    "stale lbfgs no save": "not_checked: resume_lr, resume_state",
    "not_loaded lbfgs save": "not_checked: resume_lr, resume_state",
    "not_loaded lbfgs no save": "not_checked: resume_lr, resume_state",
    "stale own save": "not_checked: resume_lr, resume_state",
    "stale own no save": "not_checked: resume_lr, resume_state",
    "not_loaded own save": "not_checked: resume_lr, resume_state",
    "not_loaded own no save": "not_checked: resume_lr, resume_state",
    "the owner's case: a tensor left out, inside": "incident: resume_incomplete model/missing_tensors",
    "a step counter reset in the checkpoint, inside": "incident: resume_incomplete optimizer/step_reset | not_checked: resume_lr, resume_state",
    "a step counter reset in the checkpoint, at a start": "incident: resume_incomplete optimizer/step_reset",
    "a GAN's critic of the generator's shapes never loaded, at a start": "incident: resume_incomplete optimizer/empty",
    "a GAN's critic of the generator's shapes never loaded, inside": "incident: resume_incomplete optimizer/not_loaded",
    "a GAN's critic never loaded, ends_step": "incident: resume_incomplete optimizer/not_loaded",
    "a scheduler stale on a flat part of its schedule, at a start": "incident: resume_incomplete scheduler/position",
    "SGD with momentum never loaded, no scheduler, inside": "not_checked: resume_state",
    "a kept dict of SGD with momentum and a scheduler loaded twice": "incident: resume_incomplete optimizer/changed_since_loaded | not_checked: resume_lr, resume_state",
    "a kept dict of Adam loaded twice": "incident: resume_incomplete optimizer/changed_since_loaded | not_checked: resume_lr, resume_state",
    "a kept dict of SGD with momentum loaded twice, no save": "incident: resume_incomplete optimizer/changed_since_loaded | not_checked: resume_state",
    "a save taken with no copy and loaded later": "incident: resume_incomplete optimizer/changed_since_saved",
    "a loader moved back too far, Adam, flat rate, no save": "not_checked: resume_data",
    "a loader moved back too far, SGD, its save recorded": "not_checked: resume_data",
    "a loader moved forward, Adam, StepLR, no save": "not_checked: resume_data, resume_lr, resume_state",
    "a loader moved back too far, Adam, its save recorded": "incident: resume_data_mismatch repeated",
    "a loader moved back too far, SGD, StepLR, no save": "not_checked: resume_data, resume_lr, resume_state",
    "a second optimizer of other shapes never loaded (GAN)": "incident: resume_incomplete optimizer/not_loaded",
    "another run's checkpoint of the same shapes": "not_checked: resume_lr, resume_state",
    "a scheduler stepped every step left at an earlier save, at a start, its save recorded":
        "incident: resume_incomplete scheduler/position",
    "a scheduler stepped every step left at an earlier save, at a start, an earlier save recorded":
        "incident: resume_incomplete scheduler/position",
    "an epoch scheduler left at an earlier save, at a start, its save recorded":
        "incident: resume_incomplete scheduler/position",
    "an epoch scheduler left at an earlier save, at a start, an earlier save recorded": "not_checked: resume_state",
    "an epoch scheduler left at an earlier save, at a start, no save recorded": "not_checked: resume_state",
}
_PLACE = "a load inside an attempt no recorded save or global_step places: the comparisons that need a place are listed"
UNNAMED = {
    **{f"{f} {o} {s}": ("SGD, SGD with momentum, LBFGS and an optimizer of the caller's own keep no step counter, so no"
                        " save is shown to be the one loaded and the load is not placed: " + _PLACE)
       for f in ("stale", "not_loaded") for o in ("sgd", "sgdm", "lbfgs", "own") for s in ("save", "no save")},
    **{f"stale {o} no save": _PLACE for o in ("adam", "adamw", "adafactor")},
    "SGD with momentum never loaded, no scheduler, inside":
        "it keeps state and no step counter: whether it was loaded is listed (resume_state)",
    "a loader moved back too far, Adam, flat rate, no save": _PLACE,
    "a loader moved back too far, SGD, its save recorded": "SGD keeps no step counter: " + _PLACE,
    "a loader moved forward, Adam, StepLR, no save": _PLACE,
    "a loader moved back too far, SGD, StepLR, no save": _PLACE,
    "another run's checkpoint of the same shapes":
        "a checkpoint from a wrong source with the right shapes is a complete load (README: what the kind does not"
        " judge); no save of this run places it, so the comparisons that need a place are listed",
    "an epoch scheduler left at an earlier save, at a start, an earlier save recorded":
        "no save of this run is at the step the attempt resumes at, and the save recorded shows a scheduler stepped"
        " other than once an optimizer step, so its last_epoch is compared with nothing (resume_state)",
    "an epoch scheduler left at an earlier save, at a start, no save recorded":
        "no save of this run shows how the scheduler is stepped, so its last_epoch, far from the step, is compared with"
        " nothing (resume_state)",
}

ROWS: list[tuple[str, object, str]] = []
for _o in OPTIMIZERS:
    for _fault in ("stale", "not_loaded"):
        for _save in (True, False):
            ROWS.append((f"{_fault} {_o} {'save' if _save else 'no save'}",
                         lambda o=_o, f=_fault, save=_save: run(o, "step", record_save=save, fault=f), None))
ROWS += [
    ("the owner's case: a tensor left out, inside", _owner, None),
    ("a step counter reset in the checkpoint, inside", lambda: r3._attempt("adam", "step", loads=(20,),
                                                                           fault="step_reset"), None),
    ("a step counter reset in the checkpoint, at a start", lambda: r3._resumed("adam", "step", fault="step_reset"), None),
    ("a GAN's critic of the generator's shapes never loaded, at a start", lambda: _gan_twins("start"), None),
    ("a GAN's critic of the generator's shapes never loaded, inside", lambda: _gan_twins("inside"), None),
    ("a GAN's critic never loaded, ends_step", lambda: runs._gan(ends_step=True), None),
    ("a scheduler stale on a flat part of its schedule, at a start", lambda: r3._resumed("adam", "flat",
                                                                                          fault="stale"), None),
    ("SGD with momentum never loaded, no scheduler, inside", lambda: r3._attempt("sgdm", None, loads=(20,),
                                                                                  fault="not_loaded"), None),
    ("a kept dict of SGD with momentum and a scheduler loaded twice", lambda: r3._attempt(
        "sgdm", "step", loads=(15, 25), copy_each=False), None),
    ("a kept dict of Adam loaded twice", lambda: run(loads=(15, 25), copy_each=False), None),
    ("a kept dict of SGD with momentum loaded twice, no save", lambda: runs._loop(optimizer="sgdm", kept="kept",
                                                                                  loads=(15, 25)), None),
    ("a save taken with no copy and loaded later", lambda: runs._loop(kept="kept", save_live=True), None),
    ("a loader moved back too far, Adam, flat rate, no save", lambda: r3._attempt(
        "adam", None, loads=(20,), record_save=False, loader=True, fault="moved"), None),
    ("a loader moved back too far, SGD, its save recorded", lambda: r3._attempt(
        "sgd", None, loads=(20,), loader=True, fault="moved"), None),
    ("a loader moved forward, Adam, StepLR, no save", lambda: r3._attempt(
        "adam", "step", loads=(20,), record_save=False, loader=True, fault="forward"), None),
    ("a loader moved back too far, Adam, its save recorded", lambda: r3._attempt(
        "adam", "step", loads=(20,), loader=True, fault="moved"), None),
    ("a loader moved back too far, SGD, StepLR, no save", lambda: run("sgd", "step", record_save=False,
                                                                       loader="moved_too_far"), None),
    ("a second optimizer of other shapes never loaded (GAN)", lambda: _review_gan(), None),
    ("another run's checkpoint of the same shapes", _another_runs_checkpoint, None),
    ("a scheduler stepped every step left at an earlier save, at a start, its save recorded",
     lambda: _scheduler_of_an_earlier_save("step", (3, 9)), None),
    ("a scheduler stepped every step left at an earlier save, at a start, an earlier save recorded",
     lambda: _scheduler_of_an_earlier_save("step", (3,)), None),
    ("an epoch scheduler left at an earlier save, at a start, its save recorded",
     lambda: _scheduler_of_an_earlier_save("every_4", (3, 9)), None),
    ("an epoch scheduler left at an earlier save, at a start, an earlier save recorded",
     lambda: _scheduler_of_an_earlier_save("every_4", (3,)), None),
    ("an epoch scheduler left at an earlier save, at a start, no save recorded",
     lambda: _scheduler_of_an_earlier_save("every_4", ()), None),
    ("SGD with momentum never loaded, at a start", lambda: _resumed("sgdm", "not_loaded"), None),
    ("LBFGS never loaded, at a start", lambda: _resumed("lbfgs", "not_loaded"), None),
    ("a fresh SGD with momentum built at the load and never loaded, inside", lambda: run("sgdm", "none",
                                                                                        fault="rebuilt"), None),
    ("a fresh LBFGS built at the load and never loaded, inside", lambda: run("lbfgs", "none", fault="rebuilt"), None),
]


def _review_gan():
    holder = []

    class Sink(MemorySink):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            holder.append(self)

    original = r2.MemorySink
    r2.MemorySink = Sink
    try:
        try:
            r2.test_a_second_optimizer_never_loaded_is_named()
        except AssertionError:
            pass
    finally:
        r2.MemorySink = original
    return holder[0].records


ROWS = [(name, make, EXPECTED[name]) for name, make, _ in ROWS]


def test_a_row_that_names_nothing_says_why():
    assert {n for n, e in EXPECTED.items() if not e.startswith("incident")} == set(UNNAMED)


@pytest.mark.parametrize("name,make,expected", ROWS, ids=[r[0] for r in ROWS])
def test_a_faulty_load_reads_as_its_row_says(name, make, expected):
    assert reading(ev.build_evidence(make())) == expected, name


def test_an_epoch_scheduler_left_at_an_earlier_save_is_named_against_the_save_it_should_be():
    """The finding names the save's `last_epoch` beside the checkpoint's: every 4 steps, the save after step 9 holds 2,
    the scheduler of step 3 loaded holds 1."""
    evidence = ev.build_evidence(_scheduler_of_an_earlier_save("every_4", (3, 9)))
    [hit] = [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]
    assert hit["changes"][0]["findings"] == [{"component": "scheduler", "finding": "position", "last_epoch": 1,
                                              "saved_last_epoch": 2}]


def _fused_device() -> str | None:
    """A device where a fused Adam steps (its step counter lives there): CUDA, or MPS where this torch has the kernels
    and the capture's hooks have the kernels they use."""
    for device, available in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available())):
        if available:
            # Two fused Adams over two parts of a model under a session, stepped as the test below steps them: until
            # Dec 10, 2026 the capture stopped there with torch 2.6.0 on MPS (`index_copy` has no MPS kernel).
            try:
                parts = nn.ModuleDict({"a": nn.Linear(2, 2), "b": nn.Linear(2, 1)}).to(device)
                session = tensorquill.init(parts, run_id="h1-probe", sink=MemorySink(), heartbeat_seconds=None)
                try:
                    for part in (parts["b"], parts["a"]):
                        optimizer = torch.optim.Adam(part.parameters(), fused=True)
                        part(torch.ones(1, 2, device=device)).sum().backward()
                        optimizer.step()
                finally:
                    session.close()
                return device
            except (NotImplementedError, RuntimeError):
                continue
    return None


_DEVICE = _fused_device()


@pytest.mark.skipif(_DEVICE is None, reason="needs a CUDA or MPS device where a fused Adam steps")
def test_a_second_optimizer_whose_step_counter_is_on_a_device_is_read_after_the_load():
    """A GAN of fused Adams on the device (their step counters live there, not on the CPU), the critic's never loaded:
    each optimizer's counter after the step is read at the flush, as the lead's is, so the critic is named. Before
    round 4 only the lead's device counter was read and the critic's step_after was none. Run on the MPS device of an
    Apple M1 Pro, Dec 5, 2026."""
    torch.manual_seed(0)
    generator, critic = nn.Linear(4, 4).to(_DEVICE), nn.Linear(4, 1).to(_DEVICE)
    model, sink = nn.ModuleDict({"g": generator, "d": critic}), MemorySink()
    session = tensorquill.init(model, run_id="h1-device", sink=sink, heartbeat_seconds=None)
    lead = torch.optim.Adam(generator.parameters(), 1e-3, fused=True)
    second = torch.optim.Adam(critic.parameters(), 1e-3, fused=True)
    kept: dict = {}
    for step in range(30):
        if step == 20:
            state = copy.deepcopy(kept)
            session.checkpoint(state, event="load", model_state=state["model"])
            model.load_state_dict(state["model"])
            lead.load_state_dict(state["g"])  # the critic's optimizer is never loaded
        x = torch.randn(8, 4, device=_DEVICE)
        second.zero_grad()
        critic(generator(x).detach()).mean().backward()
        second.step()
        lead.zero_grad()
        (-critic(generator(x))).mean().backward()
        lead.step()
        if step == 9:
            kept = copy.deepcopy({"model": model.state_dict(), "g": lead.state_dict(), "d": second.state_dict()})
    session.close()
    [row] = [r for r in sink.records if r["step"] == 20]
    assert all(s["step_after"] is not None for s in row["checkpoint"]["optimizers"])
    assert reading(ev.build_evidence(sink.records)) == "incident: resume_incomplete optimizer/not_loaded"


def test_the_pinned_paths_gather_and_settle_carry_every_optimizers_step_counter():
    """`init(pinned_flush=True)` moves a block's tensors in one copy (`_checkpoints_gather` on the training thread,
    `_checkpoints_settle` on the writer): each optimizer's step counter after a load of a checkpoint holding several is
    planned and settled as the lead's is, on a copy of the row. Run on the CPU, which stands for the device here: the
    plan is the same."""
    from tensorquill.capture import _checkpoints_gather, _checkpoints_settle, _Moves

    row = {"optimizer": {"entries_before": 2, "step_after": torch.tensor(21.0)},
           "optimizers": [{"entries_before": 2, "step_after": torch.tensor(21.0)},
                          {"entries_before": 2, "step_after": torch.tensor(11.0)},
                          {"entries_before": 2, "step_after": torch.tensor([1.0, 2.0])},
                          {"entries_before": 0, "step_after": None}]}
    moves = _Moves()
    gathered = _checkpoints_gather([None, row], moves)
    assert isinstance(row["optimizers"][1]["step_after"], torch.Tensor)  # the training thread's row is not changed
    [_, settled] = _checkpoints_settle(gathered, [t.clone() for t in moves.parts])
    assert settled["optimizer"]["step_after"] == 21.0 and type(settled["optimizer"]["step_after"]) is float
    assert [s["step_after"] for s in settled["optimizers"]] == [21.0, 11.0, None, None]
    assert [type(s["step_after"]) for s in settled["optimizers"][:2]] == [float, float]  # a number, not a tensor


class _OnADevice(torch.Tensor):
    """A CPU tensor that says it is on a CUDA device: it stands for a checkpoint's counter on a device where there is
    none (CI). Its value is still read on the host, without a device to wait for, and its copy to the host dispatches
    nothing (a CPU tensor's `.cpu()` is itself), so `_HostReads` cannot see that copy. While `seen` is a list, each call
    on it that would read it on the host or copy it there from a device (`.cpu()`, `.to()` the CPU, `.item()`,
    `.tolist()`, `.numpy()`, `float()`, `int()`, `bool()`) adds its name there."""

    seen: list[str] | None = None

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        name = getattr(func, "__name__", "")
        to_host = name == "to" and any(isinstance(a, (str, torch.device)) and torch.device(a).type == "cpu"
                                       for a in (*args[1:], *(kwargs or {}).values()))
        if cls.seen is not None and (to_host or name in (
                "cpu", "item", "tolist", "numpy", "__float__", "__int__", "__bool__", "__index__")):
            cls.seen.append(name)
        return super().__torch_function__(func, types, args, kwargs)

    @property
    def device(self):
        return torch.device("cuda")

    def __deepcopy__(self, memo):  # a device tensor's deep copy is a clone on its device (the readers' layout makes one)
        return self.clone()


@pytest.mark.parametrize("path", ["blocking", "pinned", "fallback"])
def test_checkpoint_numbers_on_other_devices_never_wait_on_the_training_thread(monkeypatch, path):
    from test_pinned_flush import FakeCopies

    class SecondDevice(_OnADevice):
        @property
        def device(self):
            return torch.device("cuda:1")

    class Reads(list):
        def append(self, name):
            super().append((threading.get_ident(), name))

    copies = FakeCopies(fail_copy=lambda _: path == "fallback")
    monkeypatch.setattr(tensorquill.capture, "_pinned_backend", lambda device: copies)
    training, sink = threading.get_ident(), MemorySink()
    session = tensorquill.init(nn.Linear(2, 2), sink=sink, heartbeat_seconds=None, every=2,
                               auto_step=False, pinned_flush=path != "blocking")
    wide = 2**53 + 1
    counter = torch.tensor(wide).as_subclass(_OnADevice)
    epoch = torch.tensor(wide + 1).as_subclass(SecondDevice)
    scale = torch.tensor(-0.0).as_subclass(SecondDevice)
    _OnADevice.seen = reads = Reads()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            session.checkpoint({"global_step": counter}, event="load")
            counter.add_(2)
            session.step(step=0)
            session.checkpoint({"global_step": counter, "epoch": epoch,
                                "scaler": {"scale": scale, "_growth_tracker": 3}}, path="first")
            counter.add_(2)
            epoch.zero_()
            scale.fill_(4)
            session.checkpoint({"step": counter}, path="second")
            counter.zero_()
            session.step(step=1)
            session.checkpoint({"iteration": epoch})
            epoch.add_(1)
            session.flush()
            session.step(step=2)
            session.close()
    finally:
        _OnADevice.seen = None
        session.close()

    assert [r["step"] for r in sink.records] == [0, 1, 2]
    first, second, last = sink.records
    row = first["checkpoint"]
    assert row["load"]["counters"] == {"global_step": wide}
    assert row["save"]["counters"] == {"step": wide + 4}
    [earlier] = row["more_saves"]
    assert earlier["counters"] == {"global_step": wide + 2, "epoch": wide + 1}
    assert all(type(value) is int for value in earlier["counters"].values())
    saved = earlier["components"]["scaler"]["scale"]
    assert type(saved) is float and saved == 0 and math.copysign(1, saved) < 0
    assert second["checkpoint"]["save"]["counters"] == {"iteration": 0}
    assert "checkpoint" not in last
    assert _tensors_in(sink.records) == 0
    assert len([w for w in caught if "pinned flush" in str(w.message)]) == (path == "fallback")
    assert not [name for thread, name in reads if thread == training]
    assert reads


def test_a_counter_copy_failure_stops_at_the_last_written_step(tmp_path):
    _counter_copy_failure(tmp_path, interrupted=False)


def test_a_counter_copy_failure_cannot_end_cleanly_when_its_message_raises(tmp_path):
    _counter_copy_failure(tmp_path, interrupted=True)


def _counter_copy_failure(tmp_path, *, interrupted):
    import json

    from tensorquill.sink import JsonlSink, end_marker_path, stop_notice_path

    where = []
    training = threading.get_ident()
    formatting, release = threading.Event(), threading.Event()

    class CopyError(RuntimeError):
        def __str__(self):
            if threading.get_ident() != training:
                formatting.set()
                release.wait(10)
                if interrupted:
                    raise SystemExit
            return super().__str__()

    failure = CopyError("counter copy failed")

    class Broken(_OnADevice):
        def cpu(self, *args, **kwargs):
            where.append(threading.get_ident())
            raise failure

    path = tmp_path / "counters.rank0.jsonl"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(nn.Linear(2, 2), run_id="counters", sink=JsonlSink(path),
                                   heartbeat_seconds=None, auto_step=False)
        session.step(step=0)
        session.flush()
        session.step(step=1)
        session.checkpoint({"step": torch.tensor(13).as_subclass(Broken)})
        session.flush()
        try:
            assert formatting.wait(10)
            session.step(step=2)
        finally:
            release.set()
            session.close()
    assert where and training not in where
    assert [json.loads(line)["step"] for line in path.read_text().splitlines()] == [0]
    assert not end_marker_path(path).exists()
    notice = json.loads(stop_notice_path(path).read_text())
    assert notice["reason"] == "flush_error" and notice["step"] == 0
    assert session.writer_error is failure
    message = "moving a block of steps off the device failed" if interrupted else "counter copy failed"
    assert sum(message in str(w.message) for w in caught) == 1


def test_a_delayed_writer_gets_the_counter_snapshots_in_flush_order():
    release = threading.Event()
    training = threading.get_ident()

    class Slow(_OnADevice):
        def cpu(self, *args, **kwargs):
            assert threading.get_ident() != training and release.wait(10)
            return self.as_subclass(torch.Tensor).clone()

    counter = torch.tensor(5).as_subclass(Slow)
    sink = MemorySink()
    session = tensorquill.init(nn.Linear(2, 2), sink=sink, heartbeat_seconds=None, auto_step=False)
    try:
        for step in range(3):
            session.step(step=step)
            if step == 1:
                session.checkpoint_manifest({"counters": {"step": counter}})
            else:
                session.checkpoint({"step": counter, "epoch": torch.tensor(float("nan")).as_subclass(_OnADevice),
                                    "steps": torch.empty((), device="meta")})
            session.flush()
            counter.add_(1)
    finally:
        release.set()
        session.close()
    assert [(row["step"], row["checkpoint"]["save"]["counters"]) for row in sink.records] == [
        (0, {"step": 5}), (1, {"step": 6}), (2, {"step": 7})]


@pytest.mark.parametrize("path", ["blocking", "packed", "copy_failed", "xpu"])
def test_a_checkpoint_read_follows_the_stream_that_cloned_the_counter(monkeypatch, path):
    """The CPU stands in for the session device and the copy stream. A packed snapshot needs a
    device-side dependency and allocator protection. A writer copy must use the producing stream."""
    from contextlib import contextmanager

    from test_pinned_flush import FakeCopies

    calls = []
    training = threading.get_ident()
    producer = object()
    active = threading.local()

    @contextmanager
    def stream(chosen):
        previous = getattr(active, "stream", None)
        active.stream = chosen
        try:
            yield
        finally:
            active.stream = previous

    class Stream:
        def wait_stream(self, stream):
            calls.append(("wait", stream))

    device = torch.device("xpu:1" if path == "xpu" else "cuda")
    backend = torch.xpu if path == "xpu" else torch.cuda
    pinned = path in ("packed", "copy_failed")

    class Counter(_OnADevice):
        @property
        def device(self):
            return device

        @property
        def is_cuda(self):
            return device.type == "cuda"

        @property
        def is_xpu(self):
            return device.type == "xpu"

        def record_stream(self, stream):
            calls.append(("keep", stream))

        def cpu(self, *args, **kwargs):
            calls.append(("read", (threading.get_ident() == training, getattr(active, "stream", None))))
            return self.as_subclass(torch.Tensor).clone()

    copies, sink = FakeCopies(fail_copy=lambda _: path == "copy_failed"), MemorySink()
    monkeypatch.setattr(tensorquill.capture, "_pinned_backend", lambda device: copies)
    session = tensorquill.init(nn.Linear(2, 2), sink=sink, auto_step=False, heartbeat_seconds=None,
                               pinned_flush=pinned)
    current = Stream()
    empty = torch.empty

    def allocate(*args, **kwargs):
        if kwargs.get("device") == torch.device("cuda"):
            kwargs["device"] = "cpu"
        return empty(*args, **kwargs)

    try:
        with monkeypatch.context() as m, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m.setattr(backend, "current_stream", lambda on: producer if on == device else None)
            session.step(step=0)
            counter = torch.tensor(2**53 + 1).as_subclass(Counter)
            session.checkpoint({"global_step": counter, "epoch": torch.tensor(11).as_subclass(Counter)})
            counter.zero_()
            if path == "xpu":
                session.checkpoint_manifest({"counters": {"step": torch.tensor(17).as_subclass(Counter)}},
                                            folder="later")
            m.setattr(session, "device", device)
            m.setattr(torch, "empty", allocate)
            m.setattr(backend, "current_stream", lambda on: current if on == device else None)
            m.setattr(backend, "stream", stream)
            session.flush()
            session.close()
    finally:
        session.close()

    row = sink.records[0]["checkpoint"]
    reads = [read for kind, read in calls if kind == "read"]
    if path == "xpu":
        assert row["save"]["counters"] == {"step": 17}
        assert reads.count((False, current)) == 1
        reads.remove((False, current))
        saved, = row["more_saves"]
    else:
        saved = row["save"]
    assert saved["counters"] == {"global_step": 2**53 + 1, "epoch": 11}
    assert copies.copies == int(pinned) and copies.waits == int(path == "packed")
    assert len([w for w in caught if "pinned flush" in str(w.message)]) == int(path == "copy_failed")
    if pinned:
        assert ("wait", producer) in calls and ("keep", current) in calls
    assert reads == ([] if path == "packed" else [(False, producer)] * 2)


def _tensors_in(value) -> int:
    if isinstance(value, torch.Tensor):
        return 1
    items = value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else ()
    return sum(_tensors_in(item) for item in items)


class _HostReads(TorchDispatchMode):
    """Counts the reads of a tensor's value on the host (`.item()`, `bool()`, `float()`) and its copies from a device
    to the host: on a GPU each waits for the device."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        elif func in (torch.ops.aten._to_copy.default, torch.ops.aten.copy_.default):
            source = args[1] if func is torch.ops.aten.copy_.default else args[0]
            target = args[0].device if func is torch.ops.aten.copy_.default else (kwargs or {}).get("device")
            if isinstance(source, torch.Tensor) and source.device.type != "cpu" and target is not None and (
                    torch.device(target).type == "cpu"):
                self.count += 1
        return func(*args, **(kwargs or {}))


def test_a_checkpoints_counters_on_a_device_are_kept_at_the_call_and_read_at_the_flush():
    """The GAN of the device test above on the CPU, the checkpoint's step counters and its `global_step` standing for
    ones on a device: `checkpoint()` reads none of them on the host (no `.item()`, which on a GPU waits for the device,
    also under `-W error`), and the record holds each as a number, read where the flush reads the step's other device
    values, so the critic's optimizer never loaded is named. Until Dec 25, 2026 a counter that was not on the CPU was
    left out of the record, and the load read `not_checked`. A copy to the host at the call (`.cpu()`), which on the
    CPU dispatches nothing, is seen by the stand-in itself (`_OnADevice.seen`)."""
    torch.manual_seed(0)
    generator, critic = nn.Linear(4, 4), nn.Linear(4, 1)
    model, sink = nn.ModuleDict({"g": generator, "d": critic}), MemorySink()
    session = tensorquill.init(model, run_id="h1-stand-in", sink=sink, heartbeat_seconds=None)
    lead = torch.optim.Adam(generator.parameters(), 1e-3)
    second = torch.optim.Adam(critic.parameters(), 1e-3)
    kept: dict = {}
    reads = _HostReads()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for step in range(30):
            if step == 20:
                state = copy.deepcopy(kept)
                for name in ("g", "d"):
                    for entry in state[name]["state"].values():
                        entry["step"] = entry["step"].as_subclass(_OnADevice)
                state["global_step"] = torch.tensor(10).as_subclass(_OnADevice)
                _OnADevice.seen = copied = []
                try:
                    with reads:
                        session.checkpoint(state, event="load", model_state=state["model"])
                finally:
                    _OnADevice.seen = None
                assert copied == []  # nothing copied to the host or read there at the call
                kept = session._pending_checkpoint["load"]["counters"]["global_step"]  # as it stays on a device
                assert type(kept) is _OnADevice and kept is not state["global_step"]
                model.load_state_dict(state["model"])
                lead.load_state_dict(state["g"])  # its step is the loaded tensor, stepped in place; the critic's is never loaded
            x = torch.randn(8, 4)
            second.zero_grad()
            critic(generator(x).detach()).mean().backward()
            second.step()
            lead.zero_grad()
            (-critic(generator(x))).mean().backward()
            lead.step()
            if step == 9:
                kept = copy.deepcopy({"model": model.state_dict(), "g": lead.state_dict(), "d": second.state_dict()})
        session.close()
    assert reads.count == 0
    [row] = [r for r in sink.records if r["step"] == 20]
    load = row["checkpoint"]["load"]
    assert _tensors_in(row["checkpoint"]) == 0
    assert [o["step"] for o in load["optimizers"]] == [10.0, 10.0] and load["components"]["optimizer"]["step"] == 10.0
    assert load["counters"] == {"global_step": 10} and type(load["counters"]["global_step"]) is int
    assert reading(ev.build_evidence(sink.records)) == "incident: resume_incomplete optimizer/not_loaded"


def test_the_gather_and_settle_carry_a_checkpoints_numbers_kept_on_a_device():
    """`checkpoint()` keeps a checkpoint's number that is on a device as a one-element tensor in its place (a
    component's, each optimizer's, a counter); the flush adds it to the block's moves (`_checkpoints_gather`, on the
    training thread) and writes its number (`_checkpoints_settle`, on the writer on the pinned path), on copies, so the
    training thread's notes keep their tensors. A counter is a whole number. Run on the CPU, which stands for the
    device here: the plan is the same."""
    from tensorquill.capture import _checkpoints_gather, _checkpoints_settle, _Moves

    step = torch.tensor(10.0)
    load = {"components": {"optimizer": {"entries": 2, "step": step, "keys": ["g", "d"]},
                           "scheduler": {"last_epoch": torch.tensor(3)}},
            "optimizers": [{"step": step, "key": "g"}, {"step": torch.tensor(9.0), "key": "d"}],
            "counters": {"global_step": torch.tensor(10.0), "epoch": 2}}
    save = {"components": {"optimizer": {"step": torch.tensor(30.0)}}, "after_step": 29}
    earlier = {"counters": {"step": torch.tensor(7)}, "after_step": 6}
    row = {"load": load, "save": save, "more_saves": [earlier],
           "optimizer": {"entries_before": 2, "step_after": torch.tensor(11.0)}}
    moves = _Moves()
    gathered = _checkpoints_gather([None, row], moves)
    assert all(isinstance(t, torch.Tensor) for t in (load["optimizers"][1]["step"], load["counters"]["global_step"],
                                                       save["components"]["optimizer"]["step"],
                                                       earlier["counters"]["step"], row["optimizer"]["step_after"]))
    [none, settled] = _checkpoints_settle(gathered, [t.clone() for t in moves.parts])
    assert none is None and settled["optimizer"]["step_after"] == 11.0 and _tensors_in(settled) == 0
    assert settled["load"] == {"components": {"optimizer": {"entries": 2, "step": 10.0, "keys": ["g", "d"]},
                                              "scheduler": {"last_epoch": 3}},
                               "optimizers": [{"step": 10.0, "key": "g"}, {"step": 9.0, "key": "d"}],
                               "counters": {"global_step": 10, "epoch": 2}}
    assert type(settled["load"]["counters"]["global_step"]) is int
    assert settled["save"] == {"components": {"optimizer": {"step": 30.0}}, "after_step": 29}
    assert settled["more_saves"] == [{"counters": {"step": 7}, "after_step": 6}]


@pytest.mark.skipif(_DEVICE is None, reason="needs a CUDA or MPS device where a fused Adam steps")
@pytest.mark.parametrize("restored,expected", [(False, "incident: resume_incomplete optimizer/not_loaded"),
                                               (True, "clean")], ids=["not_restored", "restored"])
def test_a_resume_whose_state_was_loaded_to_the_device_is_judged_by_its_step_counter(restored, expected):
    """A plain Adam on the device, its state saved after step 9 and loaded at step 20 with `map_location` to the device,
    as a job on a GPU resumes: the checkpoint's step counter is on the device. `checkpoint()` makes no host read or copy
    of it, and its number is read at the flush, so an optimizer left as it was is named and one restored is not. Run
    on the MPS device of an Apple M1 Pro, Dec 25, 2026."""
    torch.manual_seed(0)
    model, sink = nn.Linear(4, 1).to(_DEVICE), MemorySink()
    session = tensorquill.init(model, run_id="h1-map-location", sink=sink, heartbeat_seconds=None)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    saved, reads = io.BytesIO(), _HostReads()
    for step in range(30):
        if step == 20:
            saved.seek(0)
            state = torch.load(saved, map_location=_DEVICE)
            assert state["optimizer"]["state"][0]["step"].device.type == _DEVICE
            with reads:
                session.checkpoint(state, event="load", model_state=state["model"])
            kept = session._pending_checkpoint["load"]["components"]["optimizer"]["step"]  # on its device until the flush
            assert kept.device.type == _DEVICE and kept is not state["optimizer"]["state"][0]["step"]
            model.load_state_dict(state["model"])
            if restored:
                optimizer.load_state_dict(state["optimizer"])
        optimizer.zero_grad()
        model(torch.randn(8, 4, device=_DEVICE)).mean().backward()
        optimizer.step()
        if step == 9:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, saved)
    session.close()
    assert reads.count == 0
    [row] = [r for r in sink.records if r["step"] == 20]
    assert row["checkpoint"]["load"]["components"]["optimizer"]["step"] == 10.0
    assert reading(ev.build_evidence(sink.records)) == expected


@pytest.mark.parametrize("name,make,expected", ROWS, ids=[r[0] for r in ROWS])
def test_the_rows_hold_the_prefix_rule_at_every_cut(name, make, expected):
    records = make()
    whole = _text(ev.build_evidence([dict(r) for r in records]))
    compared = 0
    for cut in range(1, len(records)):
        judge = ev.RankJudge()
        if judge.feed([dict(r) for r in records[:cut]]) != "ok":
            continue
        assert _text(judge.evidence()) == _text(ev.build_evidence([dict(r) for r in records[:cut]])), (name, cut)
        if judge.feed([dict(r) for r in records[cut:]]) == "ok":
            assert _text(judge.evidence()) == whole, (name, cut)
            compared += 1
    # A second piece that resumes below the first's top starts the judge over (its records are then judged from the
    # store again); every row has cuts where it does not, and those are compared whole.
    assert compared > 0, (name, len(records))


def test_a_step_counter_that_holds_no_value_is_said_unread_not_absent():
    """An Adam whose checkpoint's step counter is on `meta`, which holds no value: the counter is not read (no device
    is waited for, none is faked), so whether the optimizer was loaded is listed, and the reason says the checkpoint's
    manifest gives no step counter, not that the optimizer keeps none (it keeps one)."""
    torch.manual_seed(0)
    model, sink = nn.Linear(4, 1), MemorySink()
    session = tensorquill.init(model, run_id="h1-meta", sink=sink, heartbeat_seconds=None)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    kept: dict = {}
    for step in range(30):
        if step == 20:
            state = copy.deepcopy(kept)
            state["optimizer"]["state"][0]["step"] = torch.empty((), device="meta")
            session.checkpoint(state, event="load", model_state=state["model"])
            model.load_state_dict(state["model"])
        optimizer.zero_grad()
        model(torch.randn(8, 4)).mean().backward()
        optimizer.step()
        if step == 9:
            kept = copy.deepcopy({"model": model.state_dict(), "optimizer": optimizer.state_dict()})
    session.close()
    reasons = [n["reason"] for n in ev.build_evidence(sink.records)["not_checked"] if n["check"] == "resume_state"]
    assert any(r.endswith("whether the optimizer was loaded (it keeps state, and the checkpoint's manifest gives no step"
                          " counter for it)") for r in reasons), reasons
    assert not any("(it keeps state and no step counter)" in r for r in reasons), reasons
