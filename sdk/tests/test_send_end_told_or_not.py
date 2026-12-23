"""Which files `python -m tensorquill send` tells the end of, and which it declares as an end not known
(`send.send_one`, `send._end_options`): held here branch by branch, after a review of Dec 5, 2026 found that only
two of them were held by a test, and that a marker whose end is not told left the line reading as a finished run.
Each case makes the real sender and reads what it was made with and what its close was given; those whose end is
not told make it against an endpoint nothing listens on, and nothing is sent. Run on an Apple M1 Pro, Dec 2026.

The two cases whose end is told send the file for real, to the in-process stand-in `ProofServer`, and also read the
metadata of every message it got (since Dec 23, 2026). A file is an archive, not a process: no message of it names
a `sender_attempt`, which only a live session does and which claims the rank; each says `file_replay`; and the end's
attempt goes beside the end as `file_end_attempt`, for the server to tell the end only when the file's newest session
is that attempt. Until then both cases held what the command did before Dec 22, 2026, when it set the sender's own
attempt from the marker and waited for it, and failed on what it does now."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("pyarrow.flight")

from flight_fake_server import ProofServer  # noqa: E402
from tensorquill import flight_sender, send  # noqa: E402
from tensorquill.flight_sender import END_VERSION, END_VERSION_KEY, RANK_END_KEY  # noqa: E402
from tensorquill.sink import end_marker_path, write_end_marker, write_stop_notice  # noqa: E402

RUN = "ends"


def records(path: Path, steps: range, attempt: int | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as out:
        for step in steps:
            record = {"schema_version": 1, "run_id": RUN, "rank": 0, "step": step, "ts": 1.0, "grad_norm": 0.5}
            if attempt is not None:
                record["attempt"] = attempt
            out.write(json.dumps(record) + "\n")


def sent(monkeypatch, path: Path, newest: int | None, endpoint: str = "grpc://127.0.0.1:9",
         timeout: float = 0.2) -> tuple[dict, dict, dict]:
    """`send_one` on `path`: the keyword arguments its sender was made with, what its close was given (and the
    attempt the sender itself named when it closed, None when it named none), and its result."""
    made: dict = {}
    closed: dict = {}

    class Recorded(flight_sender.FlightSender):
        def __init__(self, *args, **kwargs):
            made.update(kwargs)
            super().__init__(*args, **kwargs)

        def close(self, _timeout=5.0, **kwargs):
            closed.update(kwargs, attempt=self.attempt)
            return super().close(timeout, **kwargs)

    monkeypatch.setattr(flight_sender, "FlightSender", Recorded)
    file = send._File(path, RUN, 0, "send")
    send._scan(file)
    result = send.send_one(file, endpoint, timeout, None, newest)
    return made, closed, result


def taken(monkeypatch, path: Path, newest: int | None) -> tuple[dict, dict, dict, dict, list[dict]]:
    """`send_one` on `path` to a server that takes it: what `sent` gives, then the end message's metadata as the
    server got it and the rows it got. Held of every message on the way: none names a `sender_attempt` (the file
    claims the rank for no process), each one of the file says it is a replay and declares that an end is told, and
    the end is told once, last, at the file's last byte, with no rows."""
    server = ProofServer()
    try:
        made, closed, result = sent(monkeypatch, path, newest, server.endpoint, 30.0)
        batches, others = list(server.batches), [*server.asked, *server.keepalives]
    finally:
        server.shutdown()
    assert result["outcome"] == "sent", result
    size = path.stat().st_size
    wire = [metadata for metadata, _ in batches]
    assert not any("sender_attempt" in metadata for metadata in [*wire, *others])
    assert wire and all(m["file_replay"] is True and m[END_VERSION_KEY] == END_VERSION for m in wire)
    assert [m for m in wire if RANK_END_KEY in m or "file_end_attempt" in m] == wire[-1:]
    end, end_rows = batches[-1]
    assert end_rows == [] and (end["start_byte_offset"], end["end_byte_offset"]) == (size, size)
    return made, closed, result, end, [row for _, rows in batches for row in rows]


def told_nothing(made: dict, closed: dict) -> bool:
    return made.get("end_unknown") is True and "sends_end" not in made and "end" not in closed


def test_a_closed_marker_of_the_newest_attempt_is_told_with_its_attempt(tmp_path, monkeypatch):
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), 1000)
    assert write_end_marker(path, run_id=RUN, rank=0, attempt=1000)
    made, closed, result, end, rows = taken(monkeypatch, path, 1000)
    assert made.get("sends_end") is True and not made.get("await_attempt") and "end_unknown" not in made
    assert closed["end"] == {"state": "closed", "outcome": "closed", "attempt": 1000} and closed["attempt"] is None
    assert not any("not told" in note for note in result["notes"])
    assert end[RANK_END_KEY] == {"state": "closed", "outcome": "closed"} and end["file_end_attempt"] == 1000
    assert [(row["attempt"], row["step"]) for row in rows] == [(1000, step) for step in range(5)]


def test_a_stop_notice_of_the_newest_attempt_is_told_as_capture_stopped(tmp_path, monkeypatch):
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), 1000)
    assert write_stop_notice(path, run_id=RUN, rank=0, attempt=1000, reason="queue_full", step=4)
    made, closed, result, end, rows = taken(monkeypatch, path, 1000)
    assert made.get("sends_end") is True and not made.get("await_attempt") and "end_unknown" not in made
    assert closed["end"] == {"state": "capture_stopped", "reason": "queue_full", "step": 4, "attempt": 1000}
    assert closed["attempt"] is None
    assert not any("not told" in note for note in result["notes"])
    assert end[RANK_END_KEY] == {"state": "capture_stopped", "reason": "queue_full", "step": 4}
    assert end["file_end_attempt"] == 1000
    assert [(row["attempt"], row["step"]) for row in rows] == [(1000, step) for step in range(5)]  # 4: the last written


def test_no_marker_is_an_end_not_known(tmp_path, monkeypatch):
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), 1000)
    made, closed, result = sent(monkeypatch, path, 1000)
    assert told_nothing(made, closed)
    assert result["end"]["state"] == "not_closed" and "does not look finished" in send._end_note(result["end"])


def test_a_marker_that_cannot_be_read_is_an_end_not_known(tmp_path, monkeypatch):
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), 1000)
    end_marker_path(path).write_text("{not json", encoding="utf-8")
    made, closed, result = sent(monkeypatch, path, 1000)
    assert told_nothing(made, closed)
    assert result["end"]["state"] == "unreadable" and "cannot be read" in send._end_note(result["end"])


def test_a_file_written_after_its_close_is_an_end_not_known(tmp_path, monkeypatch):
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), 1000)
    assert write_end_marker(path, run_id=RUN, rank=0, attempt=1000)
    records(path, range(5, 7), 1000)
    made, closed, result = sent(monkeypatch, path, 1000)
    assert told_nothing(made, closed)
    assert result["end"]["state"] == "written_after_close" and "after its session closed" in send._end_note(result["end"])


def test_an_earlier_attempts_marker_is_not_told_and_the_line_says_so(tmp_path, monkeypatch):
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), 1000)
    assert write_end_marker(path, run_id=RUN, rank=0, attempt=1000)
    made, closed, result = sent(monkeypatch, path, 2000)  # another file of the rank holds attempt 2000
    assert told_nothing(made, closed)
    note = [n for n in result["notes"] if "not told" in n]
    assert len(note) == 1 and "attempt 1000" in note[0] and "2000" in note[0] and "without notice" in note[0]


def test_a_closed_marker_beside_records_that_name_no_attempt_is_not_told_and_the_line_says_so(tmp_path, monkeypatch):
    """The review's case: the marker reads closed, so the line added nothing, while the file was sent with its end
    not known and the server showed the rank ended without notice. The end is still not told (the server would be
    told an attempt no record of the file names); the line now says so."""
    path = tmp_path / f"{RUN}.rank0.jsonl"
    records(path, range(5), None)
    assert write_end_marker(path, run_id=RUN, rank=0, attempt=1000)
    made, closed, result = sent(monkeypatch, path, None)
    assert told_nothing(made, closed)
    assert send._end_note(result["end"]) is None  # the marker itself reads as a session closed as usual
    note = [n for n in result["notes"] if "not told" in n]
    assert len(note) == 1 and "name no attempt" in note[0] and "without notice" in note[0]
