"""What a sender reports as confirmed while a stream it opened again has had no answer yet.

A stream that breaks is opened again from the confirmed offset, and the new stream asks the server which store it is
before it uses that offset. Until Dec 26, 2026 the sender set what the store had confirmed (`acked_offset`,
`left_out_lines`, `refused_in_file`, `verdicts_in_file`, `unaccounted_records`) to nothing at every stream start, so a
`close()` that gave up while the new stream had no answer said the whole file was unconfirmed and the properties read
nothing confirmed, though the store had confirmed most of the file on the stream before. The values are now kept until
the new stream's first answer says where the store stands, and only while the offset file still names those bytes of
this file: an answer that names another store, a file whose bytes are not the ones confirmed and an offset file that
says something else (another offset, run, store or count) each give the lower value, never the kept one. Where every
byte had been confirmed and the rank's end is still to be sent, the close says only the end is not
known to have been taken. Once the same store answers the stream opened again, the close sends the end there and
returns True.

Held against `ProofServer` in this process; no server binary is needed.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("pyarrow.flight")

from flight_fake_server import ProofServer  # noqa: E402
from tensorquill import flight  # noqa: E402

RUN = "r"
STORE_REPLACED = "the server's store is not the one the offset was saved for"
NOTHING = {"acked_offset": 0, "left_out_lines": 0, "refused_in_file": 0, "verdicts_in_file": {},
           "unaccounted_records": 0}


class QuietServer(ProofServer):
    """`ProofServer`, whose calls from number `quiet_from` on (counted from 1) read nothing and answer nothing until
    the server shuts down: a server that takes a stream and never answers it. `quieted` is set when one comes."""

    def __init__(self) -> None:
        super().__init__()
        self.quiet_from: int | None = None
        self.calls = 0
        self.quieted = threading.Event()

    def do_put(self, context, descriptor, reader, writer):
        with self.lock:
            self.calls += 1
            quiet = self.quiet_from is not None and self.calls >= self.quiet_from
        if not quiet:
            return super().do_put(context, descriptor, reader, writer)
        self.quieted.set()
        self.release.wait(60)


@pytest.fixture
def server():
    served = QuietServer()
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()
    yield served
    served.shutdown()
    thread.join(10)


def _lines(steps: range, loss: bytes = b"0.5") -> bytes:
    return b"".join(b'{"run_id":"r","rank":0,"attempt":1,"step":%d,"loss":%s}\n' % (n, loss) for n in steps)


def _wait(condition, what: str) -> None:
    end = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < end, what
        time.sleep(0.01)


def _readings(sender: flight.FlightSender) -> dict:
    return {"acked_offset": sender.acked_offset, "left_out_lines": sender.left_out_lines,
            "refused_in_file": sender.refused_in_file, "verdicts_in_file": sender.verdicts_in_file,
            "unaccounted_records": sender.unaccounted_records}


def _confirmed(server: QuietServer, path: Path) -> tuple[flight.FlightSender, dict]:
    """A sender of `path`'s steps 0 to 3, all confirmed by the store, one record answered late; and its readings."""
    path.write_bytes(_lines(range(4)))
    server.extra_verdicts = lambda metadata, rows: {"stored": -1, "late": 1}
    sender = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                 backoff_base=0.01, backoff_cap=0.05, keepalive_seconds=0)
    size = path.stat().st_size
    _wait(lambda: sender.acked_offset == size and sender.unaccounted_records == 0, "the store never confirmed the file")
    server.extra_verdicts = None
    readings = _readings(sender)
    assert readings == {**NOTHING, "acked_offset": size, "verdicts_in_file": {"late": 1}}
    return sender, readings


def _break_the_stream(server: QuietServer, sender: flight.FlightSender, path: Path, *, quiet: bool = True,
                      before=None, after=None) -> None:
    """Steps 4 to 7 written, and the stream that sends them ended with UNAVAILABLE, so the sender opens another. With
    `quiet` that one is never answered (this returns once it reached the server). `before` and `after` run just
    before and just after the new stream reads the offset file."""
    resume = sender._resume
    once: list[bool] = []

    def resumed() -> int:
        first = not once
        once.append(True)
        if first and before is not None:
            before()
        found = resume()
        if first and after is not None:
            after()
        return found

    sender._resume = resumed
    with server.lock:
        server.unavailable = True
        if quiet:
            server.quiet_from = server.calls + 1
    with path.open("ab") as file:
        file.write(_lines(range(4, 8)))
    if quiet:
        assert server.quieted.wait(30), "the sender never opened the stream again"


def _close(sender: flight.FlightSender) -> bool:
    confirmed = sender.close(timeout=0.5)
    sender._thread.join(10)
    assert not sender._thread.is_alive()
    return confirmed


def test_a_close_while_the_stream_opened_again_has_no_answer_reports_what_the_store_confirmed(server, tmp_path, capfd):
    path = tmp_path / "r.rank0.jsonl"
    sender, confirmed = _confirmed(server, path)
    first = confirmed["acked_offset"]
    _break_the_stream(server, sender, path)
    assert _close(sender) is False
    size = path.stat().st_size
    assert _readings(sender) == confirmed  # before the fix: NOTHING
    assert sender.unacked_bytes() == size - first
    assert sender.last_stream_end["last_acked_offset"] == first
    err = capfd.readouterr().err
    assert f"tensorquill: {size - first} bytes of {path} were not confirmed by {server.endpoint}" in err
    assert f" {size} bytes of {path}" not in err


def test_a_stream_opened_again_on_another_store_reports_what_that_store_holds(server, tmp_path, capfd):
    path = tmp_path / "r.rank0.jsonl"
    sender, _ = _confirmed(server, path)
    with server.lock:
        server.store_id = "store-new"  # the store behind the address lost the file: a new one, holding none of it
    _break_the_stream(server, sender, path, quiet=False)
    _wait(lambda: sender.replayed == STORE_REPLACED, "the sender never asked the new store")
    assert _close(sender) is False
    size = path.stat().st_size
    assert _readings(sender) == NOTHING
    assert sender.unacked_bytes() == size
    assert f"tensorquill: {size} bytes of {path} were not confirmed by {server.endpoint}" in capfd.readouterr().err


def _replaced(path: Path) -> None:
    path.write_bytes(_lines(range(8), b"0.25"))


def _cut(path: Path) -> None:
    path.write_bytes(_lines(range(2)))


def _offset_lower(path: Path) -> None:
    binding = {k: v for k, v in flight.read_binding(flight.offset_path(path)).items() if k not in ("version", "offset")}
    lower = len(_lines(range(1)))
    flight.write_offset(flight.offset_path(path), lower, {**binding, **flight.file_identity(path, lower)})


def _offset_of_another_run(path: Path) -> None:
    binding = flight.read_binding(flight.offset_path(path))
    rest = {k: v for k, v in binding.items() if k not in ("version", "offset")}
    flight.write_offset(flight.offset_path(path), binding["offset"], {**rest, "run_id": "another"})


def _offset_rewritten(**keys):
    """The offset file written again at the same offset, with `keys` changed: another sender of the file wrote it."""
    def rewrite(path: Path) -> None:
        binding = flight.read_binding(flight.offset_path(path))
        rest = {k: v for k, v in binding.items() if k not in ("version", "offset")}
        flight.write_offset(flight.offset_path(path), binding["offset"], {**rest, **keys})
    return rewrite


CHANGES = {"the file replaced by other bytes": _replaced, "the file cut shorter": _cut,
           "an offset file at a lower offset": _offset_lower, "an offset file of another run": _offset_of_another_run,
           "an offset file at the same offset for another store": _offset_rewritten(store_id="store-other"),
           "an offset file at the same offset with other counts": _offset_rewritten(refused=1,
                                                                                    verdicts={"conflict": 2})}


@pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES.keys())
def test_what_was_confirmed_is_not_kept_for_another_file_or_offset_file(server, tmp_path, capfd, change):
    path = tmp_path / "r.rank0.jsonl"
    sender, _ = _confirmed(server, path)
    _break_the_stream(server, sender, path, before=lambda: change(path))
    assert _close(sender) is False
    size = path.stat().st_size
    assert _readings(sender) == NOTHING
    assert sender.unacked_bytes() == size
    assert f"tensorquill: {size} bytes of {path} were not confirmed by {server.endpoint}" in capfd.readouterr().err


def test_a_file_cut_shorter_than_the_kept_bytes_is_said_as_shorter(server, tmp_path, capfd):
    path = tmp_path / "r.rank0.jsonl"
    sender, confirmed = _confirmed(server, path)
    first = confirmed["acked_offset"]
    _break_the_stream(server, sender, path, after=lambda: _cut(path))
    assert _close(sender) is False
    assert sender.acked_offset == first
    err = capfd.readouterr().err
    assert (f"tensorquill: {path} is shorter than the {first} bytes {server.endpoint} confirmed (cut or replaced since "
            "they were sent), so whether it has all of the file is not known.") in err
    assert "were not confirmed" not in err


@pytest.mark.parametrize("sends_end, unknown, explicit", [
    pytest.param(True, False, False, id="the rank's end to send"),
    pytest.param(False, False, False, id="no end to send"),
    pytest.param(False, True, False, id="unknown end"),
    pytest.param(False, True, True, id="unknown end supplied at close"),
])
def test_a_close_after_every_byte_was_confirmed_and_the_stream_opened_again_has_no_answer(
        server, tmp_path, capfd, sends_end, unknown, explicit):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(_lines(range(4)))
    sender = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                 backoff_base=0.01, backoff_cap=0.05, keepalive_seconds=1, sends_end=sends_end,
                                 end_unknown=unknown)
    size = path.stat().st_size
    _wait(lambda: sender.acked_offset == size and sender.unaccounted_records == 0, "the store never confirmed the file")
    with server.lock:
        server.answer_keepalive = "none"  # the quiet stream is taken as dead and opened again
        server.quiet_from = server.calls + 1
    assert server.quieted.wait(30), "the sender never opened the stream again"
    if explicit:
        sender.rank_end = flight.CLOSED_END
    confirmed = _close(sender)
    assert sender.acked_offset == size and sender.unacked_bytes() == 0
    err = capfd.readouterr().err
    message = f"tensorquill: the end of the rank was not confirmed by {server.endpoint}"
    if sends_end or explicit:
        assert confirmed is False
        assert err.count(message) == 1
        assert f"streaming resumes from {sender.offset_path.name}" in err
    else:
        assert confirmed is True
        assert message not in err
    assert "were not confirmed" not in err


def test_a_close_with_the_ranks_end_after_the_same_store_answered_the_stream_opened_again_is_true(server, tmp_path,
                                                                                                  capfd):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(_lines(range(4)))
    sender = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                 backoff_base=0.01, backoff_cap=0.05, keepalive_seconds=1, sends_end=True)
    size = path.stat().st_size
    _wait(lambda: sender.acked_offset == size and sender.unaccounted_records == 0, "the store never confirmed the file")
    confirmed = _readings(sender)
    with server.lock:
        server.answer_keepalive = "none"  # the quiet stream is taken as dead and opened again
    _wait(lambda: any(stream >= 2 for stream, _ in server.answers), "the same store never answered a stream opened again")
    with server.lock:
        server.answer_keepalive = "new"
    assert sender.close(timeout=10.0) is True  # with the answer not taken as one: False, every byte said not confirmed
    sender._thread.join(10)
    assert _readings(sender) == confirmed
    assert "not confirmed" not in capfd.readouterr().err
    ends = [metadata for metadata, _ in server.batches if "rank_end" in metadata]
    assert ends and ends[-1]["rank_end"] == {"state": "closed", "outcome": "closed"}
