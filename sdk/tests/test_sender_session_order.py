"""Which attempt a sender names on its batches (`sender_attempt`) when no session gave it one, as `send_file` makes it:
the attempt a batch brings only where its number, a session's start on the host's clock, is lower than that of the
session before it in the file. By numbers alone the server would take that later session for the older one. The batches
are read by `flight_fake_server.ProofServer` in this process; what the real server makes of them is in
`test_records_folder_sessions.py`."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("pyarrow.flight")

from flight_fake_server import ProofServer  # noqa: E402
from tensorquill.flight import FlightSender, offset_path  # noqa: E402

RUN = "sessions"


def rows(attempts) -> str:
    """Two steps of each session, one session after another; a session listed again goes on where it was."""
    steps = {}
    text = ""
    for attempt in attempts:
        for _ in range(2):
            steps[attempt] = steps.get(attempt, -1) + 1
            text += json.dumps({"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": attempt,
                                "step": steps[attempt], "ts": 1.0, "grad_norm": 1.0}) + "\n"
    return text


def named(path, batch_steps, server) -> list:
    """The file sent to its end by one sender: the attempt each batch of rows names."""
    before = len(server.batches)
    sender = FlightSender(path, server.endpoint, RUN, batch_steps=batch_steps)
    assert sender.close(30), sender.last_error
    return [metadata.get("sender_attempt") for metadata, _ in server.batches[before:]]


@pytest.mark.parametrize("sessions, batch_steps, want", [
    ([100, 200, 300], 2, [None, None, None]),
    ([100, 200, 300], 100, [None]),
    ([300, 100, 200, 50], 2, [None, 100, None, 50]),
    ([300, 100, 200, 50], 100, [50]),
    ([300, 100, 200], 100, [200]),  # 200 is above 100 and still has to go after 300 and 100
    ([300, 100, 200], 4, [100, None]),
    ([100, 200, 100], 100, [None]),  # rows of the earlier session written after the later one began: no new session
    ([100, 200, 100], 2, [None, None, None]),
    ([300, 100, 300], 100, [100]),
], ids=str)
def test_a_session_is_named_only_where_its_number_would_misplace_it(tmp_path, sessions, batch_steps, want):
    server = ProofServer()
    path = tmp_path / f"{RUN}.rank0.jsonl"
    path.write_text(rows(sessions), encoding="utf-8")
    try:
        assert named(path, batch_steps, server) == want
    finally:
        server.shutdown()


def test_the_sessions_before_a_saved_offset_are_known_to_the_next_send(tmp_path):
    server = ProofServer()
    path = tmp_path / f"{RUN}.rank0.jsonl"
    path.write_text(rows([100, 300]), encoding="utf-8")
    try:
        assert named(path, 100, server) == [None]
        assert json.loads(offset_path(path).read_text())["attempts"] == [100, 300]
        for sessions, want in (([100, 300, 100], [None]),  # more rows of the first session, no new one
                               ([100, 300, 100, 200], [200]),
                               ([100, 300, 100, 200, 400], [None])):
            path.write_text(rows(sessions), encoding="utf-8")
            assert named(path, 100, server) == want, sessions
        assert json.loads(offset_path(path).read_text())["attempts"] == [100, 300, 200, 400]
    finally:
        server.shutdown()
