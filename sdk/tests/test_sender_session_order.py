"""A file carries evidence of session order. Only a live session names its own process on the stream."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("pyarrow.flight")

from _store_server import Server, line, needs_server, rank_of, stored  # noqa: E402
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
    assert all(m["file_replay"] is True for m, _ in server.batches[before:])
    return [metadata.get("sender_attempt") for metadata, _ in server.batches[before:]]


@pytest.mark.parametrize("sessions, batch_steps, want", [
    ([100, 200, 300], 2, [None, None, None]),
    ([100, 200, 300], 100, [None]),
    ([300, 100, 200, 50], 2, [None, None, None, None]),
    ([300, 100, 200, 50], 100, [None]),
    ([300, 100, 200], 100, [None]),  # 200 is above 100 and still has to go after 300 and 100
    ([300, 100, 200], 4, [None, None]),
    ([100, 200, 100], 100, [None]),  # rows of the earlier session written after the later one began: no new session
    ([100, 200, 100], 2, [None, None, None]),
    ([300, 100, 300], 100, [None]),
], ids=str)
def test_file_order_never_claims_a_live_session(tmp_path, sessions, batch_steps, want):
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
                               ([100, 300, 100, 200], [None]),
                               ([100, 300, 100, 200, 400], [None])):
            path.write_text(rows(sessions), encoding="utf-8")
            assert named(path, 100, server) == want, sessions
        assert json.loads(offset_path(path).read_text())["attempts"] == [100, 300, 200, 400]
    finally:
        server.shutdown()


@pytest.mark.parametrize("resume", [False, True])
def test_an_unanswered_store_question_mentions_an_offset_only_when_resuming(tmp_path, resume):
    from _store_server import until

    class NoAnswer(ProofServer):
        def do_put(self, context, descriptor, reader, writer):
            reader.read_chunk()

    path = tmp_path / f"{RUN}.rank0.jsonl"
    path.write_text(rows([100, 200]))
    if resume:
        first = ProofServer()
        try:
            assert FlightSender(path, first.endpoint, RUN).close(10)
        finally:
            first.shutdown()
    server = NoAnswer()
    sender = FlightSender(path, server.endpoint, RUN, batch_steps=1)
    try:
        assert until(lambda: sender.last_error)
        message = str(sender.last_error)
        assert "did not answer" in message
        assert ("saved offset" in message) == resume
    finally:
        sender.close(0)
        server.shutdown()


@needs_server
@pytest.mark.parametrize("batch_steps", [1, 50])
@pytest.mark.parametrize("middle", [False, True])
def test_an_unsupported_record_cannot_own_the_rank(tmp_path, batch_steps, middle):
    from test_records_folder_sessions import order, stop

    path, store = tmp_path / f"{RUN}.rank0.jsonl", tmp_path / "store"
    path.write_text(line(RUN, 0, attempt=200) + line(RUN, 1, attempt=100, schema_version=3)
                    + (line(RUN, 2, attempt=200) if middle else ""))
    with Server(store, tmp_path / "state") as server:
        sender = FlightSender(path, server.endpoint, RUN, batch_steps=batch_steps)
        assert not sender.close(30)
        stop(server)
    assert stored(store, RUN) == ([0, 2] if middle else [0])
    rank = rank_of(store, RUN)
    assert order(store, RUN) == [200]
    assert (rank["attempt"], rank["last_step"]) == (200, 2 if middle else 0)
    assert (rank["dropped_rows"], rank.get("superseded_rows", 0)) == (1, 0)


@needs_server
@pytest.mark.parametrize("batch_steps", [1, 2, 50])
@pytest.mark.parametrize("prior", [None, 400])
def test_file_order_survives_batch_cuts_and_a_restart(tmp_path, batch_steps, prior):
    from test_records_folder_sessions import order, owner, stop

    path, store = tmp_path / f"{RUN}.rank0.jsonl", tmp_path / "store"
    if prior:
        path.write_text(line(RUN, 0, attempt=prior))
        with Server(store, tmp_path / "state") as server:
            assert FlightSender(path, server.endpoint, RUN).close(30)
            stop(server)
    path.write_text("".join(line(RUN, step, attempt=a) for step, a in enumerate([300, 100, 400, 300], 1)))
    with Server(store, tmp_path / "state") as server:
        assert FlightSender(path, server.endpoint, RUN, batch_steps=batch_steps).close(30)
        stop(server)
    assert stored(store, RUN) == ([0, 1, 2, 3, 4] if prior else [1, 2, 3, 4])
    assert order(store, RUN) == [300, 100, 400]
    assert owner(store, RUN) == (400, 3)


@needs_server
@pytest.mark.parametrize("gzip,scalar", [(False, False), (True, True)])
@pytest.mark.parametrize("legacy", [False, True])
def test_a_matching_offset_resumes_after_the_accepted_prefix(tmp_path, legacy, gzip, scalar):
    from tensorquill.sink import gzip_member
    from test_records_folder_sessions import order, owner, stop

    path = tmp_path / (f"{RUN}.rank0.jsonl" + (".gz" if gzip else ""))
    store = tmp_path / "store"
    prefix = (line(RUN, 99, attempt=200, record="scalars", schema_version=2, seq=0, scalars={"x": 4})
              if scalar else line(RUN, 0, attempt=200)).encode()
    suffix = line(RUN, 9, attempt=100).encode()
    if gzip:
        prefix, suffix = gzip_member(prefix + b"\n"), gzip_member(suffix)
    path.write_bytes(prefix)
    with Server(store, tmp_path / "state") as server:
        assert FlightSender(path, server.endpoint, RUN).close(30)
        stop(server)
    offset = offset_path(path)
    saved = json.loads(offset.read_text())
    assert saved["offset"] == len(prefix)
    if legacy:
        del saved["attempts"]
        offset.write_text(json.dumps(saved))
    path.write_bytes(prefix + suffix)
    with Server(store, tmp_path / "state") as server:
        sender = FlightSender(path, server.endpoint, RUN)
        assert sender.close(30), sender.last_error
        assert sender.verdicts["stored"] == 1 and sender.verdicts["replayed"] == 0
        stop(server)
    assert order(store, RUN) == [200, 100]
    assert owner(store, RUN) == (100, 9)
    assert stored(store, RUN) == ([9] if scalar else [0, 9])


@needs_server
@pytest.mark.parametrize("offset", ["current", "legacy", "absent"])
@pytest.mark.parametrize("appended", [300, 50])
def test_resuming_an_earlier_file_keeps_its_position_among_other_uploads(tmp_path, offset, appended):
    from test_records_folder_sessions import order, owner, stop

    path, store = tmp_path / f"{RUN}.rank0.jsonl", tmp_path / "store"
    other = tmp_path / "other" / path.name
    other.parent.mkdir()
    prefix = line(RUN, 0, attempt=100)
    path.write_text(prefix)
    other.write_text(line(RUN, 1, attempt=200))
    with Server(store, tmp_path / "state") as server:
        for upload in (path, other):
            assert FlightSender(upload, server.endpoint, RUN).close(30)
        stop(server)
    assert order(store, RUN) == [100, 200]
    saved = offset_path(path)
    if offset == "absent":
        saved.unlink()
    elif offset == "legacy":
        data = json.loads(saved.read_text())
        del data["attempts"]
        saved.write_text(json.dumps(data))
    path.write_text(prefix + line(RUN, 2, attempt=appended))
    with Server(store, tmp_path / "state") as server:
        sender = FlightSender(path, server.endpoint, RUN)
        assert sender.close(30), sender.last_error
        assert sender.verdicts["stored"] == 1 and sender.verdicts["replayed"] == (offset == "absent")
        stop(server)
    assert stored(store, RUN) == [0, 1, 2]
    assert (order(store, RUN), owner(store, RUN)) == ([100, appended, 200], (200, 1))


@needs_server
@pytest.mark.parametrize("way,archive", [("send_file", [200, 100]), ("send", [200, 100]),
                                          ("send_file", [500, 400]), ("send", [500, 400])])
def test_an_archive_cannot_end_a_live_trainer_without_heartbeats(tmp_path, way, archive):
    import subprocess
    import sys

    from _held_stream import Sender
    from _store_server import end_marker, until
    from tensorquill.flight import send_file
    from test_records_folder_sessions import order, owner

    path, store = tmp_path / f"{RUN}.rank0.jsonl", tmp_path / "store"
    path.write_text("".join(line(RUN, i, attempt=a) for i, a in enumerate(archive)))
    end_marker(tmp_path, RUN, path.stat().st_size, attempt=archive[-1])
    with Server(store, tmp_path / "state", "--flush-steps", "1") as server:
        trainer = Sender(server.endpoint, RUN, attempt=300)
        try:
            trainer.batch([8], world_size=1)
            assert until(lambda: owner(store, RUN) == (300, 8))
            if way == "send_file":
                assert send_file(path, server.endpoint, RUN, timeout=30)
            else:
                done = subprocess.run([sys.executable, "-m", "tensorquill", "send", str(path),
                                       "--endpoint", server.endpoint], capture_output=True, text=True, timeout=60)
                assert done.returncode == 0, done.stdout + done.stderr
            assert order(store, RUN) == archive + [300]
            trainer.batch([9], world_size=1)
            assert until(lambda: owner(store, RUN) == (300, 9))
            rank = rank_of(store, RUN)
            assert rank["state"] == "active" and not rank.get("ended")
            assert stored(store, RUN) == [0, 1, 8, 9]
        finally:
            trainer.kill()


@needs_server
@pytest.mark.parametrize("batch_steps", [1, 2, 50])
def test_replacing_a_session_with_its_full_history_keeps_the_known_suffix(tmp_path, batch_steps):
    from test_records_folder_sessions import order, owner, stop

    path, store = tmp_path / f"{RUN}.rank0.jsonl", tmp_path / "store"
    latest = line(RUN, 9, attempt=100)
    path.write_text(latest)
    with Server(store, tmp_path / "state") as server:
        assert FlightSender(path, server.endpoint, RUN).close(30)
        stop(server)
    path.write_text(line(RUN, 0, attempt=300) + line(RUN, 1, attempt=200) + latest + line(RUN, 10, attempt=100))
    for send in range(2):
        with Server(store, tmp_path / "state") as server:
            sender = FlightSender(path, server.endpoint, RUN, batch_steps=batch_steps)
            assert not sender.close(30)  # step 9 moved to another place in the file
            assert sender.verdicts["conflict"] == 1
            assert sender.verdicts["replayed"] == (3 if send else 0)
            stop(server)
        assert stored(store, RUN) == [0, 1, 9, 10]
        assert order(store, RUN) == [300, 200, 100]
        assert owner(store, RUN) == (100, 10)
        offset_path(path).unlink()


@needs_server
def test_an_appended_scalar_session_owns_the_rank_without_inheriting_a_step(tmp_path):
    from test_records_folder_sessions import order, owner, stop

    path, store = tmp_path / f"{RUN}.rank0.jsonl", tmp_path / "store"
    prefix = line(RUN, 8, attempt=300)
    path.write_text(prefix)
    with Server(store, tmp_path / "state") as server:
        assert FlightSender(path, server.endpoint, RUN).close(30)
        path.write_text(prefix + line(RUN, 1000, attempt=100, schema_version=2, record="scalars", seq=0, scalars={"x": 2}))
        assert FlightSender(path, server.endpoint, RUN).close(30)
        stop(server)
    assert order(store, RUN) == [300, 100]
    assert owner(store, RUN) == (100, None)
    assert stored(store, RUN) == [8]


@needs_server
@pytest.mark.parametrize("discard", ["blank", "unsupported", "unsupported_suffix"])
def test_only_readable_records_can_place_a_known_session_in_a_split_file(tmp_path, discard):
    from test_records_folder_sessions import order, owner, stop

    path, store = tmp_path / f"{RUN}.rank0.jsonl", tmp_path / "store"
    path.write_text(line(RUN, 8, attempt=300))
    with Server(store, tmp_path / "state") as server:
        assert FlightSender(path, server.endpoint, RUN).close(30)
        valid_suffix = discard != "unsupported_suffix"
        prefix = {"blank": "\n", "unsupported": line(RUN, 2, attempt=200, schema_version=3), "unsupported_suffix": ""}[discard]
        path.write_text(prefix + line(RUN, 3, attempt=500) + line(RUN, 9, attempt=300, schema_version=1 if valid_suffix else 3))
        sender = FlightSender(path, server.endpoint, RUN, batch_steps=1)
        assert sender.close(30) == (discard == "blank")
        assert sender.verdicts["dropped"] == (0 if discard == "blank" else 1)
        stop(server)
    assert order(store, RUN) == ([500, 300] if valid_suffix else [300, 500])
    assert owner(store, RUN) == ((300, 9) if valid_suffix else (500, 3))


@needs_server
@pytest.mark.parametrize("discard", ["null_step", "missing_seq", "another_source", "new_hint"])
def test_a_replay_anchor_survives_a_batch_without_accepted_rows_only_for_its_source(tmp_path, discard):
    import pyarrow as pa
    import pyarrow.flight as fl

    from conftest import ProofSource
    from tensorquill import flight
    from test_records_folder_sessions import order, owner, stop

    path, store = tmp_path / f"{RUN}.rank0.jsonl", tmp_path / "store"
    path.write_text(line(RUN, 0, attempt=100))
    source = ProofSource(RUN)
    schema = pa.schema([field.with_nullable(True) if field.name == "step" else field for field in flight.sent_schema()])
    fields = pa.schema([field for field in schema if field.name not in flight.PROOF_COLUMNS])
    with Server(store, tmp_path / "state") as server:
        assert FlightSender(path, server.endpoint, RUN).close(30)
        with fl.FlightClient(server.endpoint) as client:
            writer, reader = client.do_put(fl.FlightDescriptor.for_path("runs", RUN, "rank=0"), schema)

            def send(rows, end, **extra):
                batch, proof = source.prove(pa.RecordBatch.from_pylist(rows, schema=fields), end)
                metadata = {"schema_version": 3, "run_id": RUN, "rank": 0, "file_replay": True,
                            "end_byte_offset": end, **proof, **extra}
                writer.write_with_metadata(batch, pa.py_buffer(json.dumps(metadata).encode()))

            send([], 0, file_before=[100])
            if discard in ("another_source", "new_hint"):
                source.source_id = "1" * 64
            if discard == "new_hint":
                send([], 0, file_before=[100])
            row = {"schema_version": 2, "run_id": RUN, "rank": 0, "attempt": 500, "step": 1, "record_version": 1}
            send([{**row, **({"record_version": 2} if discard == "missing_seq" else {"step": None})}], 100)
            send([{**row, "attempt": 300, "step": 2}], 200)
            send([{**row, "attempt": 100, "step": 3}], 300)
            writer.done_writing()
            replies = []
            while (reply := reader.read()) is not None:
                replies.append(json.loads(reply.to_pybytes()))
            writer.close()
            assert replies[-1]["end_byte_offset"] == 300
        stop(server)
    assert stored(store, RUN) == [0, 2, 3]
    assert rank_of(store, RUN)["dropped_rows"] == 1
    if discard == "another_source":
        assert (order(store, RUN), owner(store, RUN)) == ([100, 300], (300, 2))
    else:
        assert (order(store, RUN), owner(store, RUN)) == ([300, 100], (100, 3))


@needs_server
@pytest.mark.parametrize("batch_steps", [1, 50])
@pytest.mark.parametrize("first", [0, 500])
def test_the_first_known_session_places_an_entire_prefix(tmp_path, batch_steps, first):
    from test_records_folder_sessions import order, owner, stop

    path, store = tmp_path / f"{RUN}.rank0.jsonl", tmp_path / "store"
    path.write_text(line(RUN, 1, attempt=100) + line(RUN, 2, attempt=400))
    with Server(store, tmp_path / "state") as server:
        assert FlightSender(path, server.endpoint, RUN).close(30)
        path.write_text(line(RUN, 0, attempt=first) + line(RUN, 3, attempt=100) + line(RUN, 4, attempt=400))
        assert FlightSender(path, server.endpoint, RUN, batch_steps=batch_steps).close(30)
        stop(server)
    assert order(store, RUN) == [first, 100, 400]
    assert owner(store, RUN) == (400, 4)


@needs_server
@pytest.mark.parametrize("batch_steps", [1, 2, 3, 50])
def test_archived_rows_of_a_live_session_are_not_a_handover(tmp_path, batch_steps):
    from _held_stream import Sender
    from _store_server import until
    from test_records_folder_sessions import order, owner

    path, store = tmp_path / f"{RUN}.rank0.jsonl", tmp_path / "store"
    path.write_text(line(RUN, 9, attempt=300) + line(RUN, 0, attempt=100))
    with Server(store, tmp_path / "state", "--flush-steps", "1") as server:
        trainer = Sender(server.endpoint, RUN, attempt=300)
        try:
            trainer.batch([8], world_size=1)
            assert until(lambda: owner(store, RUN) == (300, 8))
            archive = FlightSender(path, server.endpoint, RUN, batch_steps=batch_steps, sends_end=True)
            assert archive.close(30, end={"attempt": 100, "state": "closed", "outcome": "closed"})
            assert order(store, RUN) == [100, 300]
            trainer.batch([10], world_size=1)
            assert until(lambda: owner(store, RUN) == (300, 10))
            assert rank_of(store, RUN)["state"] == "active"
        finally:
            trainer.kill()

    # Its rows at the front of a file leave the sessions after them where every batch cut puts them.
    seed, store = tmp_path / "seed.jsonl", tmp_path / "seeded"
    seed.write_text(line(RUN, 0, attempt=100))
    path.write_text("".join(line(RUN, step, attempt=a) for a, step in [(300, 9), (300, 10), (200, 1), (100, 2)]))
    with Server(store, tmp_path / "seeded-state", "--flush-steps", "1") as server:
        assert FlightSender(seed, server.endpoint, RUN).close(30)
        trainer = Sender(server.endpoint, RUN, attempt=300)
        try:
            trainer.batch([8], world_size=1)
            assert until(lambda: owner(store, RUN) == (300, 8))
            archive = FlightSender(path, server.endpoint, RUN, batch_steps=batch_steps)
            assert archive.close(30), archive.last_error
            assert order(store, RUN) == [200, 100, 300]
            trainer.batch([11], world_size=1)
            assert until(lambda: owner(store, RUN) == (300, 11))
            assert rank_of(store, RUN)["state"] == "active"
        finally:
            trainer.kill()


@needs_server
@pytest.mark.parametrize("resume", [False, True])
def test_a_conflict_cannot_place_the_next_session(tmp_path, resume):
    from test_records_folder_sessions import order, owner, stop

    # Step 1 is either a changed copy of the stored step or a late step with no stored copy.
    for verdict, seed in [("conflict", 1), ("late", 3)]:
        folder = tmp_path / verdict
        folder.mkdir()
        path, other, store = folder / "a.jsonl", folder / "b.jsonl", folder / "store"
        other.write_text(line(RUN, seed, attempt=200))
        prefix = line(RUN, 0, attempt=100) + line(RUN, 1, attempt=200, loss=42.0)
        path.write_text(prefix)
        with Server(store, folder / "state") as server:
            assert FlightSender(other, server.endpoint, RUN).close(30)
            sender = FlightSender(path, server.endpoint, RUN)
            assert not sender.close(30)
            assert (sender.verdicts["stored"], sender.verdicts[verdict]) == (1, 1)
            assert order(store, RUN) == [100, 200]
            stop(server)
        if not resume:
            offset_path(path).unlink()
        path.write_text(prefix + line(RUN, 2, attempt=300))
        with Server(store, folder / "state") as server:
            sender = FlightSender(path, server.endpoint, RUN)
            assert not sender.close(30)
            assert sender.verdicts_in_file[verdict] == 1
            assert sender.verdicts["stored"] == 1
            assert sender.verdicts[verdict] == sender.verdicts["replayed"] == int(not resume)
            assert sender.verdicts["dropped"] == 0
            stop(server)
        assert stored(store, RUN) == sorted([0, seed, 2])
        assert (order(store, RUN), owner(store, RUN)) == ([100, 300, 200], (200, seed))

    # Two rejected sessions must not hide the earlier stored row when replay starts at the saved offset.
    from _store_server import until
    from test_records_folder_sessions import records

    positions = {}
    for route in ("flight", "folder"):
        root = tmp_path / route
        folder, store = root / "records", root / "store"
        folder.mkdir(parents=True)
        path, other = folder / f"{RUN}.rank0.jsonl", root / "other.jsonl"
        other.write_text(line(RUN, 1, attempt=200) + line(RUN, 2, attempt=300))
        with Server(store, root / "state") as server:
            assert FlightSender(other, server.endpoint, RUN).close(30)
            stop(server)
        prefix = line(RUN, 0, attempt=100) + line(RUN, 1, attempt=200, loss=42.0) + line(RUN, 2, attempt=300, loss=42.0)
        saved = offset_path(path) if route == "flight" else store / "folder" / f"{path.name}.json"
        for suffix in ("", line(RUN, 3, attempt=400)):
            if suffix and not resume:
                saved.unlink()
            path.write_text(prefix + suffix)
            with Server(store, root / "state", records=folder if route == "folder" else None) as server:
                if route == "flight":
                    sender = FlightSender(path, server.endpoint, RUN)
                    assert not sender.close(30)
                    assert sender.verdicts_in_file["conflict"] == 2
                else:
                    assert until(lambda: records(server)["bytes_stored"] == path.stat().st_size)
                stop(server)
            assert json.loads(saved.read_text())["offset"] == path.stat().st_size
        assert stored(store, RUN) == [0, 1, 2, 3]
        positions[route] = order(store, RUN), owner(store, RUN)
    assert positions == dict.fromkeys(("flight", "folder"), ([100, 400, 200, 300], (300, 2)))

    # A conflict at the front of a file is no anchor either: the next session goes where a resumed file puts it.
    path, other, store = tmp_path / "c.jsonl", tmp_path / "d.jsonl", tmp_path / "front"
    other.write_text(line(RUN, 1, attempt=200))
    prefix = line(RUN, 1, attempt=200, loss=42.0)
    path.write_text(prefix)
    with Server(store, tmp_path / "front-state") as server:
        assert FlightSender(other, server.endpoint, RUN).close(30)
        assert not FlightSender(path, server.endpoint, RUN).close(30)
        if not resume:
            offset_path(path).unlink()
        path.write_text(prefix + line(RUN, 2, attempt=300))
        sender = FlightSender(path, server.endpoint, RUN)
        assert not sender.close(30)
        assert sender.verdicts_in_file["conflict"] == 1
        stop(server)
    assert stored(store, RUN) == [1, 2]
    assert (order(store, RUN), owner(store, RUN)) == ([200, 300], (300, 2))


@needs_server
@pytest.mark.parametrize("resume", [False, True])
def test_a_live_session_in_the_saved_prefix_does_not_move_the_files_position(tmp_path, resume):
    from _held_stream import Sender
    from _store_server import until
    from test_records_folder_sessions import order, owner

    path, other, store = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "store"
    prefix = line(RUN, 0, attempt=100) + line(RUN, 2, attempt=300)
    path.write_text(prefix)
    other.write_text(line(RUN, 1, attempt=200))
    with Server(store, tmp_path / "state", "--flush-steps", "1") as server:
        for upload in (path, other):
            assert FlightSender(upload, server.endpoint, RUN).close(30)
        assert order(store, RUN) == [100, 200, 300]
        trainer = Sender(server.endpoint, RUN, attempt=300)
        try:
            trainer.batch([8], world_size=1)
            assert until(lambda: owner(store, RUN) == (300, 8))
            if not resume:
                offset_path(path).unlink()
            path.write_text(prefix + line(RUN, 3, attempt=400))
            assert FlightSender(path, server.endpoint, RUN).close(30)
            assert order(store, RUN) == [100, 400, 200, 300]
            trainer.batch([9], world_size=1)
            assert until(lambda: owner(store, RUN) == (300, 9))
        finally:
            trainer.kill()


@needs_server
def test_a_member_refused_for_a_changed_line_count_places_no_session(tmp_path):
    from tensorquill import flight
    from test_sender_record_proof import RUN as run, _put
    from test_records_folder_sessions import order, owner, stop

    store = tmp_path / "store"

    def send(*attempts):
        lines = [line(run, i, attempt=a).rstrip().encode() if a else b"" for i, a in enumerate(attempts)]
        proof = flight.prove_batch([flight.Unit(0, 100, lines)], run)
        metadata = {"schema_version": 3, "run_id": run, "rank": 0, "file_replay": True, "source_id": "1" * 64,
                    "start_byte_offset": 0, "end_byte_offset": 100, "skipped": proof.skipped_units}
        return _put(server.endpoint, metadata, proof.batch)

    with Server(store, tmp_path / "state") as server:
        assert not send(200, None, None)
        assert "source_lines" in send(200, 100)
        stop(server)
    assert order(store, run) == [200]
    assert owner(store, run) == (200, 0)
