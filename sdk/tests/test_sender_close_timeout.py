"""The `timeout` of `FlightSender.close` and `flight.send_file`: a number of seconds a thread can wait is kept, and
anything else (infinity, NaN, a number past `threading.TIMEOUT_MAX`, a text, None) is said once and the default
waited, so the close always returns and always ends its sender's thread.

Until Dec 23, 2026 infinity and 1e300 raised OverflowError and NaN raised ValueError out of both calls, after the
sender had been told to close with no end to its retries: with nothing listening at the address, the thread opened 37
more streams in the 8 s after `close(inf)` raised, and went on until the process ended (macOS, arm64, Python 3.12.3,
pyarrow 26.0.1; Python 3.12 also reads that thread as not alive once its join has raised)."""
from __future__ import annotations

import math
import socket
import threading
import time
import warnings
from pathlib import Path

import pytest

pytest.importorskip("pyarrow.flight")

from _said import nothing_said  # noqa: E402
from flight_fake_server import ProofServer  # noqa: E402
from tensorquill import flight, flight_sender  # noqa: E402

RUN = "r"
MOST = threading.TIMEOUT_MAX
UNWAITABLE = {"infinity": math.inf, "nan": math.nan, "1e300": 1e300, "ten billion": 1e10,
              "the next float past a wait": math.nextafter(MOST, math.inf), "past a float": 10**400, "text": "60",
              "none": None}
FROM_THE_FINDING = {name: UNWAITABLE[name] for name in ("infinity", "nan", "1e300")}


@pytest.fixture
def server():
    served = ProofServer()
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()
    yield served
    served.shutdown()
    thread.join(10)


def _file(folder: Path, steps: int = 4) -> Path:
    path = folder / "r.rank0.jsonl"
    path.write_bytes(b"".join(b'{"run_id":"r","rank":0,"attempt":1,"step":%d,"loss":0.5}\n' % n for n in range(steps)))
    return path


def _sender(path: Path, endpoint: str) -> flight.FlightSender:
    return flight.FlightSender(path, endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02, backoff_base=0.01,
                               backoff_cap=0.05, keepalive_seconds=0)


def _nothing_listens() -> str:
    """An endpoint on a loopback port that was free a moment ago."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"grpc://127.0.0.1:{probe.getsockname()[1]}"


def _counting_streams(sender: flight.FlightSender) -> list[float]:
    """The times at which `sender` starts a stream, from now on."""
    started: list[float] = []
    stream = sender._stream

    def counted() -> None:
        started.append(time.monotonic())
        stream()

    sender._stream = counted
    return started


@pytest.mark.parametrize("timeout", UNWAITABLE.values(), ids=UNWAITABLE.keys())
def test_close_with_a_timeout_no_thread_can_wait_says_so_and_waits_its_default(server, tmp_path, timeout):
    path = _file(tmp_path)
    sender = _sender(path, server.endpoint)
    try:
        with pytest.warns(RuntimeWarning, match="timeout=") as said:
            confirmed = sender.close(timeout)
    finally:
        sender._stop_sending()  # a close that raised leaves the stream open, and the server's shutdown waits for it
    about = [w for w in said if "timeout=" in str(w.message)]
    assert len(about) == 1 and about[0].filename == __file__
    assert f"{flight.CLOSE_TIMEOUT:g} s" in str(about[0].message)
    assert confirmed is True
    assert sender.acked_offset == path.stat().st_size
    assert sender.exit_thread() is None and not sender._thread.is_alive()


@pytest.mark.parametrize("timeout", UNWAITABLE.values(), ids=UNWAITABLE.keys())
def test_send_file_with_a_timeout_no_thread_can_wait_says_so_and_sends_the_file(server, tmp_path, timeout):
    path = _file(tmp_path)
    before = set(threading.enumerate())  # other tests of the process may have left a sender's thread
    with pytest.warns(RuntimeWarning, match="timeout=") as said:
        confirmed = flight.send_file(path, server.endpoint, RUN, timeout=timeout)
    about = [w for w in said if "timeout=" in str(w.message)]
    assert len(about) == 1 and about[0].filename == __file__
    assert "60 s" in str(about[0].message)
    assert confirmed is True
    assert flight.read_binding(flight.offset_path(path))["offset"] == path.stat().st_size
    assert [t.name for t in set(threading.enumerate()) - before if t.name.startswith("tensorquill-flight")] == []


@pytest.mark.parametrize("timeout", FROM_THE_FINDING.values(), ids=FROM_THE_FINDING.keys())
def test_with_nothing_listening_the_close_returns_false_and_its_thread_opens_no_stream_after_it(
        tmp_path, monkeypatch, capfd, timeout):
    monkeypatch.setattr(flight_sender, "CLOSE_TIMEOUT", 0.6)
    path = _file(tmp_path)
    sender = _sender(path, _nothing_listens())
    started = _counting_streams(sender)
    end = time.monotonic() + 30
    while len(started) < 3:
        assert time.monotonic() < end, "the sender never retried"
        time.sleep(0.01)
    began = time.monotonic()
    with pytest.warns(RuntimeWarning, match="timeout="):
        confirmed = sender.close(timeout)
    returned = time.monotonic()
    assert confirmed is False
    assert returned - began < 5.0
    time.sleep(1.0)
    assert [at for at in started if at > returned] == []
    assert not sender._thread.is_alive() and sender.exit_thread() is None
    assert "were not confirmed" in capfd.readouterr().err


@pytest.mark.parametrize("timeout", [MOST, 20, 20.5, True], ids=["the longest wait", "int", "float", "bool"])
def test_a_number_of_seconds_a_thread_can_wait_is_kept_and_nothing_is_said(server, tmp_path, timeout):
    path = _file(tmp_path)
    sender = _sender(path, server.endpoint)
    with nothing_said():
        assert sender.close(timeout) is True
    assert sender.exit_thread() is None


@pytest.mark.parametrize("timeout", [0, -1, -math.inf], ids=["zero", "negative", "minus infinity"])
def test_a_timeout_of_zero_or_less_waits_for_nothing_as_before(tmp_path, timeout):
    path = _file(tmp_path)
    sender = _sender(path, _nothing_listens())
    began = time.monotonic()
    with nothing_said():
        assert sender.close(timeout) is False
    assert time.monotonic() - began < 2.0
    sender._thread.join(10)
    assert not sender._thread.is_alive()


def test_under_warnings_as_errors_the_line_is_logged_and_the_close_still_returns(server, tmp_path, caplog):
    path = _file(tmp_path)
    sender = _sender(path, server.endpoint)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert sender.close(math.nan) is True
    assert "timeout=nan" in caplog.text
