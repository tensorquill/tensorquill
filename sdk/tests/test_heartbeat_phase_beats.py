"""How many beats the heartbeat sends for `set_phase`: none for a phase it already has, and at most two every
`PHASE_GAP_SECONDS` for changes, the latest phase last, while the beat of every interval goes on. Two, not one: a
phase left and entered again since the last beat is told as left first, since the server dates a pause from the beat
at which the phase changed and reads work that moved after it as the pause's end.

Until Dec 23, 2026 every call sent a beat, whether or not the phase changed, with no pause between them: against a
local tensorquill-server at a 1 s interval, 5 s of `session.set_phase("train")` once a step sent 10,695 beats and 5 s
of one `session.not_a_step()` a step sent 13,078, where 5 s of steps alone sent 5 (macOS, arm64, CPU, Python 3.12.3,
pyarrow 26.0.1). The beat file already left out a phase it had and kept its phase writes a gap apart."""
from __future__ import annotations

import json
import threading
import time

import pytest

from tensorquill import flight, flight_heartbeat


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
        time.sleep(0.01)


def _started(server, interval: float = 30.0) -> flight.Heartbeat:
    """A heartbeat whose first beat was taken, with nothing more owed."""
    beat = flight.Heartbeat(server.endpoint, "run", 0, interval=interval, stack_seconds=None)
    beat.counter = lambda: 0
    _until(lambda: beat.sent >= 1)
    return beat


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


def test_a_changed_phase_is_told_long_before_the_next_interval(server):
    beat = _started(server)
    try:
        time.sleep(flight.PHASE_GAP_SECONDS + 0.1)
        asked = time.monotonic()
        beat.set_phase("checkpoint")
        _until(lambda: server.bodies[-1]["phase"] == "checkpoint")
        assert server.times[-1] - asked < 5.0
        assert beat.last_error is None
    finally:
        beat.close()


def test_changes_are_told_at_most_once_a_gap_and_the_latest_phase_last(server):
    beat = _started(server)
    try:
        before = len(server.bodies)
        began = time.monotonic()
        changes = 0
        while time.monotonic() - began < 1.5:
            beat.set_phase("not_a_step")
            beat.set_phase("train")
            changes += 2
        beat.set_phase("eval")
        _until(lambda: server.bodies[-1]["phase"] == "eval")
        lasted = server.times[-1] - began
        sent = len(server.bodies) - before
        assert changes > 1000
        assert 1 <= sent <= 2 * (lasted / flight.PHASE_GAP_SECONDS + 2), (sent, lasted, changes)
        times = server.times[before:]
        apart = [later - earlier for earlier, later in zip(times, times[2:])]
        assert all(gap >= flight.PHASE_GAP_SECONDS * 0.8 for gap in apart), apart  # never three beats inside a gap
        time.sleep(0.6)
        assert server.bodies[-1]["phase"] == "eval" and len(server.bodies) == before + sent
    finally:
        beat.close()


def test_a_pause_left_and_entered_again_inside_the_gap_is_told_as_left_first(server, monkeypatch):
    monkeypatch.setattr(flight_heartbeat, "PHASE_GAP_SECONDS", 1.0)
    work = {"done": 0}
    beat = flight.Heartbeat(server.endpoint, "run", 0, interval=30.0, stack_seconds=None)
    try:
        beat.counter = lambda: work["done"]
        _until(lambda: beat.sent >= 1)
        time.sleep(1.1)
        beat.set_phase("not_a_step")
        _until(lambda: server.bodies[-1]["phase"] == "not_a_step")
        before = len(server.bodies)
        beat.set_phase("train")  # the pause ends, steps are taken and the next pause begins, all inside the gap
        work["done"] = 30
        beat.set_phase("not_a_step")
        _until(lambda: len(server.bodies) >= before + 2)
        time.sleep(0.3)
        told = server.bodies[before:]
        assert [body["phase"] for body in told] == ["train", "not_a_step"]
        assert "work" not in told[0] and "stack" not in told[0]  # the work is counted with the phase of this moment
        assert told[1]["work"] == 30
        assert server.times[before + 1] - server.times[before] < 0.5
    finally:
        beat.close()


def test_a_stretch_of_another_phase_over_inside_the_gap_is_told_too(server, monkeypatch):
    monkeypatch.setattr(flight_heartbeat, "PHASE_GAP_SECONDS", 1.0)
    beat = _started(server)
    try:
        before = len(server.bodies)
        beat.set_phase("eval")
        beat.set_phase("checkpoint")
        beat.set_phase("train")
        _until(lambda: len(server.bodies) >= before + 2)
        time.sleep(0.3)
        assert [body["phase"] for body in server.bodies[before:]] == ["checkpoint", "train"]
    finally:
        beat.close()


def test_a_change_to_a_phase_the_server_has_not_is_one_beat(server, monkeypatch):
    monkeypatch.setattr(flight_heartbeat, "PHASE_GAP_SECONDS", 1.0)
    beat = _started(server)
    try:
        before = len(server.bodies)
        beat.set_phase("eval")
        beat.set_phase("train")
        beat.set_phase("checkpoint")
        _until(lambda: len(server.bodies) > before)
        time.sleep(0.5)
        assert [body["phase"] for body in server.bodies[before:]] == ["checkpoint"]
    finally:
        beat.close()


def test_a_phase_entered_again_while_no_beat_is_taken_is_still_told_as_left_once_one_is(server):
    beat = _started(server, interval=0.1)
    try:
        beat.set_phase("not_a_step")
        _until(lambda: server.bodies[-1]["phase"] == "not_a_step")
        before = len(server.bodies)
        server.refuse = True
        beat.set_phase("train")
        beat.set_phase("not_a_step")
        _until(lambda: server.refused >= 3)
        assert beat.last_error is not None
        server.refuse = False
        _until(lambda: len(server.bodies) >= before + 2)
        assert [body["phase"] for body in server.bodies[before:before + 2]] == ["train", "not_a_step"]
        _until(lambda: len(server.bodies) >= before + 4)
        assert {body["phase"] for body in server.bodies[before + 2:]} == {"not_a_step"}  # told once, not at every beat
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


def test_an_interval_shorter_than_the_gap_is_not_slowed_to_the_gap(server):
    beat = _started(server, interval=0.05)
    try:
        before = len(server.bodies)
        began = time.monotonic()
        while time.monotonic() - began < 1.0:
            beat.set_phase("not_a_step")
            beat.set_phase("train")
        sent = len(server.bodies) - before
        assert 8 <= sent <= 30, sent
    finally:
        beat.close()


def test_a_stop_the_attempt_and_the_close_do_not_wait_for_the_gap(server, monkeypatch):
    monkeypatch.setattr(flight_heartbeat, "PHASE_GAP_SECONDS", 20.0)
    beat = flight.Heartbeat(server.endpoint, "run", 0, interval=30.0, stack_seconds=None)
    try:
        _until(lambda: beat.sent >= 1, timeout=flight.FIRST_BEAT_HOLD_SECONDS + 30.0)
        asked = time.monotonic()
        beat.counter = lambda: 7  # just after a beat, with no changed phase waiting
        _until(lambda: server.bodies[-1].get("work") == 7)
        beat.set_phase("eval")
        time.sleep(0.4)
        assert server.bodies[-1]["phase"] == "train"  # held back: a beat has just gone
        beat.stop_capture("sink_error", step=3)
        _until(lambda: server.bodies[-1].get("capture_stopped") == "sink_error")
        assert server.bodies[-1]["phase"] == "eval" and server.bodies[-1]["capture_stopped_step"] == 3
        assert server.times[-1] - asked < 10.0
        beat.set_phase("train")
        time.sleep(0.4)
        assert server.bodies[-1]["phase"] == "eval"
        closing = time.monotonic()
        beat.close()
        assert time.monotonic() - closing < 2.0 and beat.exit_thread() is None
    finally:
        beat.close()


def test_a_session_that_marks_a_stretch_every_step_sends_a_few_beats_not_one_a_step(server, tmp_path, monkeypatch):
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
        began = time.monotonic()
        steps = 0
        while time.monotonic() - began < 1.5:
            with session.not_a_step():
                with torch.no_grad():
                    model(torch.randn(2, 4))
            session.set_phase("train")
            optimizer.zero_grad()
            model(torch.randn(2, 4)).pow(2).mean().backward()
            optimizer.step()
            steps += 1
        lasted = time.monotonic() - began
        sent = len(server.bodies) - before
        assert steps > 50
        assert sent <= 2 * (lasted / flight.PHASE_GAP_SECONDS + 2), (sent, steps, lasted)
    finally:
        session.close()
