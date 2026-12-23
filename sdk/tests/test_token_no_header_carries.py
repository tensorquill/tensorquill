"""A token that gRPC cannot put in a request header (a character outside printable ASCII: the line break a secret
file mounted as a variable ends with is the usual one) is named as the cause on the sender's failure lines, by where
it was given and never by its value. It is still sent as given: nothing is trimmed, since the server compares tokens
whole, and a token that can be sent is sent byte for byte.

Until Dec 23, 2026 such a token failed every stream and every beat for the whole run with gRPC's "Invalid metadata"
alone: 48 to 60 refusals in 4.5 s against a local tensorquill-server and two lines from the sender, neither naming the
token (macOS, arm64, Python 3.12.3, pyarrow 26.0.1, where every byte outside 0x20 to 0x7e was refused at any place
in the value and every byte inside it arrived unchanged)."""
from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import pytest

fl = pytest.importorskip("pyarrow.flight")

from flight_fake_server import ProofServer  # noqa: E402
from tensorquill import flight  # noqa: E402

RUN = "r"
SECRET = "s3cr3t-T0ken-9f"
ENDS_WITH_A_BREAK = {"a newline": SECRET + "\n", "a carriage return and newline": SECRET + "\r\n",
                     "two newlines": SECRET + "\n\n"}
HOLDS_ANOTHER = {"a newline inside": "s3cr3t\nT0ken-9f", "a tab": SECRET + "\t", "a delete": SECRET + "\x7f",
                 "a letter outside ascii": SECRET + "\u00e9", "a newline first": "\n" + SECRET}


class _Headers(fl.ServerMiddlewareFactory):
    def __init__(self) -> None:
        self.seen: list[list[str]] = []

    def start_call(self, info, headers):
        self.seen.append(list(headers.get("authorization", [])))
        return None


class _KeepsHeaders(fl.FlightServerBase):
    def __init__(self, location: str) -> None:
        super().__init__(location, middleware={"headers": self.headers})


class _Serving(ProofServer, _KeepsHeaders):
    """The stand-in server, keeping the authorization header of every call it is sent."""

    def __init__(self) -> None:
        self.headers = _Headers()
        super().__init__()


@pytest.fixture
def server():
    served = ProofServer()
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()
    yield served
    served.shutdown()
    thread.join(10)


def _file(folder: Path) -> Path:
    path = folder / "r.rank0.jsonl"
    path.write_bytes(b"".join(b'{"run_id":"r","rank":0,"attempt":1,"step":%d,"loss":0.5}\n' % n for n in range(3)))
    return path


def _sender(path: Path, endpoint: str, **more) -> flight.FlightSender:
    return flight.FlightSender(path, endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02, backoff_base=0.01,
                               backoff_cap=0.05, keepalive_seconds=0, **more)


def _nothing_listens() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"grpc://127.0.0.1:{probe.getsockname()[1]}"


def _failed_and_closed(sender: flight.FlightSender, capfd) -> list[str]:
    """The sender's own lines on standard error, from a first failed stream to the end of its close."""
    end = time.monotonic() + 30
    while sender.last_error is None:
        assert time.monotonic() < end, "no stream failed"
        time.sleep(0.01)
    assert sender.close(0.5) is False
    return [line for line in capfd.readouterr().err.splitlines() if line.startswith("tensorquill:")]


def _kept(sender: flight.FlightSender) -> str:
    return f"{sender.last_error} {sender.last_error!r} {sender.last_stream_end}"


@pytest.mark.parametrize("token", ENDS_WITH_A_BREAK.values(), ids=ENDS_WITH_A_BREAK.keys())
def test_a_token_argument_that_ends_with_a_line_break_is_named_on_both_failure_lines(server, tmp_path, capfd, token):
    sender = _sender(_file(tmp_path), server.endpoint, token=token)
    lines = _failed_and_closed(sender, capfd)
    failing = [line for line in lines if "is failing" in line]
    unconfirmed = [line for line in lines if "were not confirmed" in line]
    assert len(failing) == 1 and len(unconfirmed) == 1, lines
    for line in (failing[0], unconfirmed[0]):
        assert "token=" in line and "ends with a line break" in line and "Invalid metadata" in line
        assert "not trimmed" in line
    assert all(SECRET not in line and "s3cr3t" not in line and "Bearer" not in line for line in lines)
    assert "s3cr3t" not in _kept(sender)


@pytest.mark.parametrize("token", HOLDS_ANOTHER.values(), ids=HOLDS_ANOTHER.keys())
def test_a_token_that_holds_another_character_no_header_carries_is_named_without_saying_where(
        server, tmp_path, capfd, token):
    sender = _sender(_file(tmp_path), server.endpoint, token=token)
    lines = _failed_and_closed(sender, capfd)
    named = [line for line in lines if "token=" in line]
    assert len(named) == 2, lines
    assert all("not printable ASCII" in line and "ends with a line break" not in line for line in named)
    assert all("s3cr3t" not in line and "T0ken" not in line for line in lines)
    assert "s3cr3t" not in _kept(sender) and "T0ken" not in _kept(sender)


def test_a_token_from_the_environment_is_named_by_its_variable(server, tmp_path, capfd, monkeypatch):
    monkeypatch.setenv(flight.TOKEN_ENV, SECRET + "\n")
    sender = _sender(_file(tmp_path), server.endpoint)
    lines = _failed_and_closed(sender, capfd)
    named = [line for line in lines if flight.TOKEN_ENV in line]
    assert len(named) == 2 and all("ends with a line break" in line for line in named), lines
    assert all("token=" not in line and SECRET not in line for line in lines)


def test_the_token_is_sent_as_given_and_never_trimmed_to_make_it_fit(tmp_path, capfd):
    served = _Serving()
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()
    try:
        streams: list[float] = []
        sender = _sender(_file(tmp_path), served.endpoint, token=SECRET + "\n")
        stream = sender._stream

        def counted() -> None:
            streams.append(time.monotonic())
            stream()

        sender._stream = counted
        _failed_and_closed(sender, capfd)
        assert len(streams) >= 2  # the sender goes on trying, as for any failing stream
        assert served.headers.seen == []  # and no call left this machine, with or without the line break
        # A blank at the end is a character a header carries: it arrives, byte for byte, and nothing is said of it.
        path = _file(tmp_path)
        assert _sender(path, served.endpoint, token=SECRET + " ").close(20) is True
        assert served.headers.seen and all(seen == [f"Bearer {SECRET} "] for seen in served.headers.seen)
        assert capfd.readouterr().err == ""
    finally:
        served.shutdown()
        thread.join(10)


def test_a_token_a_header_carries_is_not_named_when_the_stream_fails_for_another_reason(tmp_path, capfd):
    sender = _sender(_file(tmp_path), _nothing_listens(), token=SECRET + " ")
    lines = _failed_and_closed(sender, capfd)
    assert len(lines) == 2, lines
    assert all("token=" not in line and "line break" not in line and "ASCII" not in line for line in lines), lines


def test_naming_the_token_never_raises_with_standard_error_closed(server, tmp_path, monkeypatch):
    import sys

    sender = _sender(_file(tmp_path), server.endpoint, token=SECRET + "\n")
    closed = open(tmp_path / "gone", "w")
    closed.close()
    monkeypatch.setattr(sys, "stderr", closed)
    end = time.monotonic() + 30
    while sender.last_error is None:
        assert time.monotonic() < end, "no stream failed"
        time.sleep(0.01)
    assert sender.close(0.5) is False
    assert sender._thread.is_alive() is False
