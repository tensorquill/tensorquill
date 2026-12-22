"""The interval `init(heartbeat_seconds=)` gives the heartbeat's thread: a number it can wait, or the default, said once.

Until Dec 22, 2026 the value was used as it came: -1 sent beats with no wait between them (4,282 in 2 s against a local
server), 1e-9 sent as many, infinity and a text ended the thread at its first wait, and NaN had the server refuse every
beat."""
from __future__ import annotations

import json
import math
import threading
import time
import warnings
from fractions import Fraction

import pytest
from torch import nn

import tensorquill
from _said import nothing_said
from tensorquill import flight


@pytest.fixture
def server():
    """A Flight server that takes beats and keeps what they say."""
    fl = pytest.importorskip("pyarrow.flight")

    class Beats(fl.FlightServerBase):
        def __init__(self) -> None:
            super().__init__("grpc://127.0.0.1:0")
            self.bodies: list[dict] = []

        def do_action(self, context, action):
            self.bodies.append(json.loads(action.body.to_pybytes()))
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
        time.sleep(0.02)


UNUSABLE = {"negative": -1, "a negative fraction": -0.5, "a billionth": 1e-9, "the least float": 5e-324,
            "a thousandth": 0.001, "infinity": math.inf, "nan": math.nan, "text": "15", "bool": True,
            "longer than a wait": 1e300, "past a float": 10**400, "past what python prints": 10**5000, "list": [15],
            "complex": 15j}


@pytest.mark.parametrize("seconds", UNUSABLE.values(), ids=UNUSABLE.keys())
def test_an_interval_that_is_no_wait_is_said_once_and_the_default_used(server, seconds):
    with pytest.warns(RuntimeWarning, match="heartbeat_seconds") as said:
        beat = flight.Heartbeat(server.endpoint, "run", 0, interval=seconds, stack_seconds=None)
    try:
        assert len(said) == 1
        assert beat.interval == flight.HEARTBEAT_SECONDS
        beat.counter = lambda: 0  # the first beat goes at once
        _until(lambda: beat.sent >= 1)
        # A beat asked for (a phase) goes at once, so the thread lives and waits; none goes on its own in between.
        beat.set_phase("eval")
        _until(lambda: any(body["phase"] == "eval" for body in server.bodies))
        assert len(server.bodies) <= 4
        assert {body["interval_seconds"] for body in server.bodies} == {flight.HEARTBEAT_SECONDS}
        assert beat.exit_thread() is not None and beat.last_error is None
    finally:
        beat.close()


@pytest.mark.parametrize("seconds", [30, 0.25, 0.01, Fraction(1, 4), 1e6], ids=str)
def test_a_number_of_seconds_a_beat_can_keep_to_is_kept(server, seconds):
    with nothing_said():
        beat = flight.Heartbeat(server.endpoint, "run", 0, interval=seconds, stack_seconds=None)
    try:
        assert beat.interval == float(seconds)
        beat.counter = lambda: 0
        _until(lambda: server.bodies)
        assert server.bodies[0]["interval_seconds"] == float(seconds)
    finally:
        beat.close()


def test_a_numpy_number_of_seconds_is_kept(server):
    np = pytest.importorskip("numpy")
    beat = flight.Heartbeat(server.endpoint, "run", 0, interval=np.float32(0.25), stack_seconds=None)
    try:
        beat.counter = lambda: 0
        _until(lambda: beat.sent >= 2)  # json takes no numpy number, so before no beat of such an interval was sent
        assert beat.last_error is None
    finally:
        beat.close()


def test_init_says_it_at_the_callers_line_and_never_raises_it(server, tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)

    def start(run_id):
        return tensorquill.init(nn.Linear(2, 1), run_id=run_id, endpoint=server.endpoint, heartbeat_seconds=-1)

    with pytest.warns(RuntimeWarning, match="heartbeat_seconds") as said:
        session = start("said")
    session.close()
    about = [warning for warning in said if "heartbeat_seconds" in str(warning.message)]
    assert len(about) == 1 and about[0].filename == __file__
    # Under `python -W error` it is logged, and training goes on with its heartbeat.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        session = start("logged")
    try:
        assert "heartbeat_seconds" in caplog.text
        assert session._sink.heartbeat.interval == flight.HEARTBEAT_SECONDS
    finally:
        session.close()


@pytest.mark.parametrize("off", [None, 0])
def test_none_and_zero_still_turn_the_heartbeat_off(server, tmp_path, monkeypatch, off):
    monkeypatch.chdir(tmp_path)
    session = tensorquill.init(nn.Linear(2, 1), run_id="off", endpoint=server.endpoint, heartbeat_seconds=off)
    assert session._sink.heartbeat is None
    session.close()
