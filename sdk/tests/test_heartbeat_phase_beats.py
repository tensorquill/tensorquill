"""Which `set_phase` calls the heartbeat tells the server: none that names the phase it already has, and every real
change at once, by a beat of its own, also when a beat has only just gone. The beat of every interval, the stop's
beat, the counter's beat and the close are as they were.

Until Dec 23, 2026 every call sent a beat, whether or not the phase changed: against a local tensorquill-server at a
1 s interval, 5 s of `session.set_phase("train")` once a step sent 10,695 beats, where 5 s of steps alone sent 5
(macOS, arm64, CPU, Python 3.12.3, pyarrow 26.0.1). A first correction also held a real change back until a quarter
second had gone since the beat before it, and told the changes inside that time as one. That is gone: a change is a
fact the server dates from the beat that tells it (`server/src/watchdog/progress.rs`), so none is held back. The
waits below are bounded by their median over many changes, far under that quarter second and far over a round trip
on this machine (about half a millisecond)."""
from __future__ import annotations

import json
import threading
import time

import pytest

from tensorquill import flight


@pytest.fixture
def server():
    """A Flight server that takes beats and keeps what they say and when."""
    fl = pytest.importorskip("pyarrow.flight")

    class Beats(fl.FlightServerBase):
        def __init__(self) -> None:
            super().__init__("grpc://127.0.0.1:0")
            self.bodies: list[dict] = []
            self.times: list[float] = []

            self.refuse = False
            self.refused = 0

        def do_action(self, context, action):
            if self.refuse:
                self.refused += 1
                raise fl.FlightUnavailableError("not now")
            self.bodies.append(json.loads(action.body.to_pybytes()))
            self.times.append(time.monotonic())
            return iter([])

    served = Beats()
    threading.Thread(target=served.serve, daemon=True).start()
    served.endpoint = f"grpc://127.0.0.1:{served.port}"
    yield served
    served.shutdown()


def _until(condition, timeout: float = 30.0) -> None:
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out waiting"
        time.sleep(0.001)


def _started(server, interval: float = 30.0) -> flight.Heartbeat:
    """A heartbeat whose first beat was taken, with nothing more owed."""
    beat = flight.Heartbeat(server.endpoint, "run", 0, interval=interval, stack_seconds=None)
    beat.counter = lambda: 0
    _until(lambda: beat.sent >= 1)
    return beat


def _median(values: list[float]) -> float:
    return sorted(values)[len(values) // 2]


def test_a_phase_the_heartbeat_already_has_sends_no_beat(server):
    beat = _started(server)
    try:
        time.sleep(0.2)
        before = len(server.bodies)
        for _ in range(2000):
            beat.set_phase("train")
        time.sleep(0.6)
        assert len(server.bodies) == before
        beat.set_phase("eval")
        _until(lambda: server.bodies[-1]["phase"] == "eval")
        told = len(server.bodies)
        for _ in range(2000):
            beat.set_phase("eval")
        time.sleep(0.6)
        assert len(server.bodies) == told == before + 1
    finally:
        beat.close()


def test_the_same_phase_given_as_another_spelling_of_it_sends_no_beat(server):
    beat = _started(server)
    try:
        beat.set_phase("e" * 60)  # told as its first 40 characters
        _until(lambda: server.bodies[-1]["phase"] == "e" * 40)
        beat.set_phase("train")
        _until(lambda: server.bodies[-1]["phase"] == "train")
        before = len(server.bodies)
        for _ in range(500):
            beat.set_phase("")  # an empty name is `train`
        time.sleep(0.5)
        assert len(server.bodies) == before
    finally:
        beat.close()


def test_each_real_change_is_told_at_once_also_right_after_a_beat(server):
    """Twenty changes, each made the moment the server took the beat for the one before: the worst time for a rule
    that spaces beats apart. Each is told by one beat of its own, in order, with the work of that moment."""
    work = {"done": 0}
    beat = flight.Heartbeat(server.endpoint, "run", 0, interval=30.0, stack_seconds=None)
    try:
        beat.counter = lambda: work["done"]
        _until(lambda: beat.sent >= 1)
        before = len(server.bodies)
        names = ["not_a_step", "train", "eval", "train", "checkpoint", "train", "not_a_step", "train", "probe", "train"] * 2
        waits = []
        for place, name in enumerate(names):
            work["done"] += 30
            asked = time.monotonic()
            beat.set_phase(name)
            _until(lambda: len(server.bodies) > before + place)
            waits.append(server.times[before + place] - asked)
        time.sleep(0.4)
        told = server.bodies[before:]
        assert [body["phase"] for body in told] == names  # one beat a change: none joined, none told twice
        assert [body["work"] for body in told] == [30 * (place + 1) for place in range(len(names))]
        assert _median(waits) < 0.1, waits
        assert sum(waits) < 2.5, waits
        assert beat.last_error is None
    finally:
        beat.close()


def test_a_change_right_after_the_beat_of_an_interval_is_told_at_once(server):
    beat = _started(server, interval=0.3)
    try:
        waits = []
        for name in ["eval", "train"] * 4:
            seen = len(server.bodies)
            _until(lambda: len(server.bodies) > seen and server.bodies[-1]["phase"] != name)  # the interval's beat
            asked = time.monotonic()
            beat.set_phase(name)
            _until(lambda: server.bodies[-1]["phase"] == name)
            waits.append(server.times[-1] - asked)
        assert _median(waits) < 0.1, waits
    finally:
        beat.close()


def test_changes_closer_together_than_a_beat_takes_end_with_the_phase_of_that_moment(server):
    """One thread sends one beat at a time, so changes made while a beat is on its way are told by the next beat,
    which names the phase of its moment. Nothing waits beyond that, and nothing follows the last change's beat."""
    beat = _started(server)
    try:
        before = len(server.bodies)
        began = time.monotonic()
        changes = 0
        while time.monotonic() - began < 1.0:
            beat.set_phase("not_a_step")
            beat.set_phase("train")
            changes += 2
        beat.set_phase("eval")
        _until(lambda: server.bodies[-1]["phase"] == "eval")
        time.sleep(0.5)
        told = [body["phase"] for body in server.bodies[before:]]
        assert changes > 1000
        assert told[-1] == "eval" and told.count("eval") == 1
        assert set(told[:-1]) <= {"not_a_step", "train"}
        assert len(told) <= changes + 1
    finally:
        beat.close()


def test_a_change_made_while_no_beat_is_taken_is_told_by_the_first_beat_that_is(server):
    beat = _started(server, interval=0.1)
    try:
        before = len(server.bodies)
        server.refuse = True
        beat.set_phase("eval")
        _until(lambda: server.refused >= 3)
        assert beat.last_error is not None
        server.refuse = False
        _until(lambda: len(server.bodies) > before)
        assert server.bodies[before]["phase"] == "eval"
        _until(lambda: beat.last_error is None)
    finally:
        beat.close()


def test_the_beat_of_every_interval_goes_on_under_calls_that_change_nothing(server):
    beat = _started(server, interval=0.2)
    try:
        before = len(server.bodies)
        began = time.monotonic()
        while time.monotonic() - began < 1.2:
            beat.set_phase("train")
        sent = len(server.bodies) - before
        assert 3 <= sent <= 8, sent
    finally:
        beat.close()


def test_the_beat_of_every_interval_goes_on_after_a_change_is_told(server):
    beat = _started(server, interval=0.2)
    try:
        beat.set_phase("eval")
        _until(lambda: server.bodies[-1]["phase"] == "eval")
        before = len(server.bodies)
        time.sleep(1.2)
        after = server.bodies[before:]
        assert 3 <= len(after) <= 8, len(after)
        assert {body["phase"] for body in after} == {"eval"}
    finally:
        beat.close()


def test_a_counter_handed_over_and_a_stop_are_told_at_once_right_after_a_beat(server):
    beat = flight.Heartbeat(server.endpoint, "run", 0, interval=30.0, stack_seconds=None)
    try:
        _until(lambda: beat.sent >= 1, timeout=flight.FIRST_BEAT_HOLD_SECONDS + 30.0)
        assert "work" not in server.bodies[-1]
        asked = time.monotonic()
        beat.counter = lambda: 7
        _until(lambda: server.bodies[-1].get("work") == 7)
        assert server.times[-1] - asked < 5.0
        beat.set_phase("eval")
        _until(lambda: server.bodies[-1]["phase"] == "eval")
        asked = time.monotonic()
        beat.stop_capture("sink_error", step=3)
        _until(lambda: server.bodies[-1].get("capture_stopped") == "sink_error")
        assert server.times[-1] - asked < 5.0
        assert server.bodies[-1]["phase"] == "eval" and server.bodies[-1]["capture_stopped_step"] == 3
        asked = time.monotonic()
        beat.set_phase("train")  # a change after the stop is told as any other, and says the stop too
        _until(lambda: server.bodies[-1]["phase"] == "train")
        assert server.times[-1] - asked < 5.0
        assert server.bodies[-1]["capture_stopped"] == "sink_error" and server.bodies[-1]["work"] == 7
    finally:
        beat.close()


def test_a_close_right_after_a_change_ends_the_thread_and_no_beat_follows_it(server):
    beat = _started(server, interval=0.05)
    name = beat._thread.name
    try:
        beat.set_phase("eval")
        closing = time.monotonic()
        beat.close()
        assert time.monotonic() - closing < 2.0
        assert beat.exit_thread() is None
        assert name not in [thread.name for thread in threading.enumerate()]
        time.sleep(0.2)
        after = len(server.bodies)
        beat.set_phase("checkpoint")  # nothing is left to tell it, and nothing is raised
        beat.set_phase("checkpoint")
        time.sleep(0.4)
        assert len(server.bodies) == after
        assert name not in [thread.name for thread in threading.enumerate()]
    finally:
        beat.close()


def test_a_session_that_names_the_phase_it_is_in_every_step_sends_no_beat_for_it(server, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import tensorquill

    monkeypatch.chdir(tmp_path)
    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    session = tensorquill.init(model, run_id="names", endpoint=server.endpoint, heartbeat_seconds=30.0)
    try:
        heartbeat = session._sink.heartbeat
        _until(lambda: heartbeat.sent >= 1)
        time.sleep(0.3)
        before = len(server.bodies)
        began = time.monotonic()
        steps = 0
        while time.monotonic() - began < 1.0:
            session.set_phase("train")
            optimizer.zero_grad()
            model(torch.randn(2, 4)).pow(2).mean().backward()
            optimizer.step()
            steps += 1
        time.sleep(0.4)
        assert steps > 50
        assert len(server.bodies) == before, (len(server.bodies) - before, steps)
    finally:
        session.close()


def test_each_not_a_step_stretch_of_a_session_is_told_as_it_begins_and_as_it_ends(server, tmp_path, monkeypatch):
    """A stretch marked every step is two real changes a step. Both are told at once, every time: the server reads
    `not_a_step` as a pause and dates it from that beat, so none is held back or joined with the one after it."""
    torch = pytest.importorskip("torch")
    import tensorquill

    monkeypatch.chdir(tmp_path)
    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    session = tensorquill.init(model, run_id="marks", endpoint=server.endpoint, heartbeat_seconds=30.0)
    try:
        heartbeat = session._sink.heartbeat
        _until(lambda: heartbeat.sent >= 1)
        time.sleep(0.3)
        before = len(server.bodies)
        rounds = 15
        waits = []
        for turn in range(rounds):
            asked = time.monotonic()
            with session.not_a_step():
                _until(lambda: len(server.bodies) > before + 2 * turn)
                waits.append(server.times[before + 2 * turn] - asked)
                with torch.no_grad():
                    model(torch.randn(2, 4))
                asked = time.monotonic()
            _until(lambda: len(server.bodies) > before + 2 * turn + 1)
            waits.append(server.times[before + 2 * turn + 1] - asked)
            optimizer.zero_grad()
            model(torch.randn(2, 4)).pow(2).mean().backward()
            optimizer.step()
        time.sleep(0.4)
        told = server.bodies[before:]
        assert [body["phase"] for body in told] == ["not_a_step", "train"] * rounds
        works = [body["work"] for body in told]
        assert works == sorted(works) and works[-1] > works[0]  # each beat carries the work of its moment
        assert _median(waits) < 0.1, waits
    finally:
        session.close()
