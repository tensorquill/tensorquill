"""What the real server makes of a records folder (`--records`) whose files change between its looks: a job whose other
ranks left no file, a session started again under its run ID, a file cut or written again, and a last write cut short.
Where a sender of the same file says the same thing to the server, `send_file` and `python -m tensorquill send` are held
to it as well."""
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from _store_server import Server, beat, end_marker, get, judge_put, lines, needs_server, rank_of, report, status, stored, until

pytestmark = needs_server

FIRST, SECOND = 1797917000000, 1797916990000  # the second session started on a clock ten seconds behind the first's


def records(server):
    return get(server, "/v1/status")[1]["records"]


def order(store, run):
    return [entry["attempt"] for entry in json.loads((store / "runs" / run / "rank=0" / "attempts.json").read_text())["attempts"]]


def stop(server):
    """SIGTERM, and the exit waited for: what the server holds is stored."""
    server.process.send_signal(signal.SIGTERM)
    assert server.process.wait(30) == 0, server.said()


# --- The run's manifest -----------------------------------------------------------------------------------------------


def test_ranks_with_no_file_are_missing_from_a_folder_whose_manifest_names_more(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    (folder / "job4.run.json").write_text(json.dumps({"manifest_version": 1, "run_id": "job4", "project": "p", "world_size": 4}))
    for rank in (0, 1):
        path = folder / f"job4.rank{rank}.jsonl"
        path.write_text(lines("job4", range(50), rank=rank))
        beat(folder, "job4", rank=rank)
        end_marker(folder, "job4", path.stat().st_size, rank=rank)
    with Server(store, tmp_path / "state", "--silent-seconds", "3", records=folder):
        assert until(lambda: len(stored(store, "job4", 1)) == 50 and len(status(store, "job4")["ranks"]) == 2)
        until(lambda: status(store, "job4")["missing_ranks"], 20)
        found = status(store, "job4")
    assert (found["world_size"], found["missing_ranks"], found["summary"]) == (4, [2, 3], "degraded"), \
        f"world_size {found['world_size']}, missing_ranks {found['missing_ranks']}, summary {found['summary']}, " \
        f"run_state {found['run_state']}"


@pytest.mark.parametrize("way", ["records", "send"])
@pytest.mark.parametrize("clock", [None, 3_600_000, -3_600_000], ids=["fixed", "an_hour_ahead", "an_hour_behind"])
def test_a_smaller_job_whose_files_are_read_after_both_sessions_is_judged_by_its_own_world_size(tmp_path, way, clock):
    """Four ranks killed, then two of them started again under the run ID and closed. The folder holds one run manifest,
    the newer job's, so what is read of the old ranks says its world size too. The status looked at is the one written
    at the stop: one written before the last old rows were judged can say the same. The sessions' numbers are fixed ones
    of an earlier day, or taken from a senders' clock an hour ahead of the server's or an hour behind it, with the newer
    job begun 30 s before the files are read: the server first sees the old ranks before the newer job's numbers, by
    its own clock, when the senders' clock is ahead."""
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    first = FIRST if clock is None else int(time.time() * 1000) + clock - 630_000
    (folder / "job.run.json").write_text(json.dumps({"manifest_version": 1, "run_id": "job", "project": "p", "world_size": 2}))
    for rank in range(4):
        path = folder / f"job.rank{rank}.jsonl"
        path.write_text(lines("job", range(20), rank=rank, attempt=first + rank))
        if rank < 2:
            with path.open("a") as out:
                out.write(lines("job", range(20, 40), rank=rank, attempt=first + 600_000 - rank))
            end_marker(folder, "job", path.stat().st_size, attempt=first + 600_000 - rank, rank=rank)

    def said():
        found = status(store, "job")
        return found["summary"], found["world_size"], [rank["rank"] for rank in found["ranks"]], [i["kind"] for i in found["incidents"]]

    quick = "--silent-seconds 2 --critical-seconds 4 --start-seconds 2 --silent-factor 0".split()
    with Server(store, tmp_path / "state", *quick, records=folder if way == "records" else None) as server:
        if way == "send":
            done = subprocess.run([sys.executable, "-m", "tensorquill", "send", str(folder), "--endpoint", server.endpoint],
                                  capture_output=True, text=True, timeout=120)
            assert done.returncode == 0, done.stdout + done.stderr
        assert until(lambda: [len(stored(store, "job", rank)) for rank in range(4)] == [40, 40, 20, 20])
        until(lambda: said()[0] == "finished", 10)
        stop(server)
    assert said() == ("finished", 2, [0, 1], [])


@pytest.mark.parametrize("way", ["records", "send"])
def test_the_last_lines_of_a_larger_job_read_after_the_smaller_one_began_do_not_hold_the_run(tmp_path, way):
    """The server read the job of four live and was stopped before its ranks 2 and 3 wrote their last lines. What was left
    is read, or sent, once two ranks started again have closed: beside a run manifest that says a world of two. The
    status looked at is the one written at the stop, as above."""
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()

    def wrote(rank, steps, attempt, world):
        (folder / "job.run.json").write_text(json.dumps({"manifest_version": 1, "run_id": "job", "project": "p", "world_size": world}))
        with (folder / f"job.rank{rank}.jsonl").open("a") as out:
            out.write(lines("job", steps, rank=rank, attempt=attempt))

    def said():
        found = status(store, "job")
        return found["summary"], found["world_size"], [rank["rank"] for rank in found["ranks"]]

    quick = "--silent-seconds 2 --critical-seconds 4 --start-seconds 2 --silent-factor 0".split()
    first = int(time.time() * 1000)  # as a session's attempt is taken: the server sees it live a moment later
    for rank in range(4):
        wrote(rank, range(20), first + rank, 4)
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: [len(stored(store, "job", rank)) for rank in range(4)] == [20] * 4 and len(said()[2]) == 4)
        stop(server)
    assert said()[1] == 4
    for rank in (2, 3):
        wrote(rank, range(20, 25), first + rank, 4)
    second = int(time.time() * 1000)
    for rank in (0, 1):
        wrote(rank, range(20, 40), second + rank, 2)
        end_marker(folder, "job", (folder / f"job.rank{rank}.jsonl").stat().st_size, attempt=second + rank, rank=rank)
    with Server(store, tmp_path / "state", *quick, records=folder if way == "records" else None) as server:
        if way == "send":
            done = subprocess.run([sys.executable, "-m", "tensorquill", "send", str(folder), "--endpoint", server.endpoint],
                                  capture_output=True, text=True, timeout=120)
            assert done.returncode == 0, done.stdout + done.stderr
        assert until(lambda: [len(stored(store, "job", rank)) for rank in range(4)] == [40, 40, 25, 25])
        until(lambda: said()[0] == "finished", 10)
        stop(server)
    assert said() == ("finished", 2, [0, 1])


@pytest.mark.parametrize("batch_steps", [1, 50])
@pytest.mark.parametrize("prefix", ["", "bad line\n"], ids=["valid", "skipped"])
def test_a_split_archive_does_not_start_a_new_job(tmp_path, batch_steps, prefix):
    from tensorquill.flight import FlightSender

    store = tmp_path / "store"
    with Server(store, tmp_path / "state") as server:
        for rank, attempts in [(1, [SECOND + 1]), (0, [FIRST, SECOND])]:
            path = tmp_path / f"job.rank{rank}.jsonl"
            rows = "".join(lines("job", [step], rank=rank, attempt=a) for step, a in enumerate(attempts))
            path.write_text(rows if rank else prefix + rows)
            assert FlightSender(path, server.endpoint, "job", rank, world_size=2, batch_steps=batch_steps).close(30)
        stop(server)
    found = status(store, "job")
    assert found["summary"] == "finished"
    assert [r["attempt"] for r in found["ranks"]] == [SECOND, SECOND + 1]


def test_a_folder_retry_needs_each_rank_to_return_even_after_restart(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    (folder / "job.run.json").write_text(json.dumps({"manifest_version": 1, "run_id": "job", "project": "p", "world_size": 2}))

    def append(rank, attempt, step, close=True):
        path = folder / f"job.rank{rank}.jsonl"
        with path.open("a") as out:
            out.write(lines("job", [step], rank=rank, attempt=attempt))
        if close:
            end_marker(folder, "job", path.stat().st_size, attempt=attempt, rank=rank)

    def start():
        return Server(store, tmp_path / "state", "--silent-seconds", "2", records=folder, judge=True)

    def missing():
        retry = status(store, "job")
        return retry["summary"] == "degraded" and retry["missing_ranks"] == [1]

    append(0, FIRST, 0, close=False)
    append(1, FIRST + 1, 0)
    with start() as server:
        assert until(lambda: len(status(store, "job")["ranks"]) == 2 and rank_of(store, "job", 0)["last_step"] == 0
                     and rank_of(store, "job", 1)["state"] == "finished")
        append(0, SECOND, 9)
        assert until(lambda: rank_of(store, "job")["last_step"] == 9 and rank_of(store, "job")["state"] == "finished")
        assert judge_put(server, "job", 0, report("job", 0, SECOND, 9)) == 204
        assert judge_put(server, "job", 1, report("job", 1, FIRST + 1, 0)) == 204
        retry = status(store, "job")
        assert (retry["summary"], retry["run_state"]["state"]) == ("active", "unknown")
        assert [r["rank"] for r in retry["ranks"]] == [0]
        assert until(missing)
    with start() as server:
        assert until(missing)
        append(1, SECOND + 1, 9)
        assert until(lambda: any(r["rank"] == 1 and r["last_step"] == 9 for r in status(store, "job")["ranks"]))
        assert judge_put(server, "job", 1, report("job", 1, SECOND + 1, 9)) == 204
        assert until(lambda: status(store, "job")["summary"] == "finished"
                     and status(store, "job")["run_state"]["state"] == "healthy")


def test_the_manifest_of_a_session_started_after_a_killed_one_is_stored_with_its_rows(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    path = folder / "resumed.rank0.jsonl"

    def manifest(lr):
        aside = folder / "aside"
        aside.write_text(json.dumps({"manifest_version": 1, "run_id": "resumed", "project": "p", "config": {"lr": lr}}))
        os.replace(aside, folder / "resumed.run.json")

    def kept():
        return get(server, "/v1/runs/resumed")[1]["manifest"]["config"]["lr"]

    manifest(0.1)
    path.write_text(lines("resumed", range(5), attempt=1000))
    beat(folder, "resumed", attempt=1000)
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: len(stored(store, "resumed")) == 5 and kept() == 0.1)
        manifest(0.5)
        beat(folder, "resumed", attempt=2000)
        with path.open("a") as out:
            out.write(lines("resumed", range(5), attempt=2000))
        assert until(lambda: len(stored(store, "resumed")) == 10)
        until(lambda: kept() == 0.5, 10)
        lr = kept()
    assert lr == 0.5, f"both sessions' rows are stored, and the run's manifest still says lr {lr}"


# --- Which session is the later one ------------------------------------------------------------------------------------


def two_sessions(folder, run):
    """One rank's file: steps 0 to 99 of the first session, then 100 to 149 of one whose attempt number is lower."""
    folder.mkdir()
    path = folder / f"{run}.rank0.jsonl"
    path.write_text(lines(run, range(100), attempt=FIRST) + lines(run, range(100, 150), attempt=SECOND))
    return path


def owner(store, run):
    rank = rank_of(store, run)
    return rank["attempt"], rank["last_step"]


@pytest.mark.parametrize("beats", [True, False], ids=["with_a_beat_file", "without_one"])
def test_the_session_a_file_holds_last_owns_its_rank_though_its_number_is_lower(tmp_path, beats):
    folder, store = tmp_path / "rec", tmp_path / "store"
    path = two_sessions(folder, "r")
    if beats:
        beat(folder, "r", attempt=SECOND)
    end_marker(folder, "r", path.stat().st_size, attempt=SECOND)
    with Server(store, tmp_path / "state", records=folder):
        assert until(lambda: len(stored(store, "r")) == 150)
        until(lambda: rank_of(store, "r")["state"] == "finished" and owner(store, "r") == (SECOND, 149), 15)
        found, state = owner(store, "r"), rank_of(store, "r")["state"]
    assert order(store, "r") == [FIRST, SECOND], f"the order kept is {order(store, 'r')}: the later session is taken for the older"
    assert (found, state) == ((SECOND, 149), "finished")


def test_a_session_appended_while_the_server_was_down_comes_after_the_one_it_had_read(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    path = two_sessions(folder, "r")
    whole = path.read_text()
    path.write_text(lines("r", range(100), attempt=FIRST))
    first = Server(store, tmp_path / "state", records=folder)
    with first:
        assert until(lambda: len(stored(store, "r")) == 100)
        stop(first)
    path.write_text(whole)
    with Server(store, tmp_path / "state", records=folder):
        assert until(lambda: len(stored(store, "r")) == 150)
        until(lambda: owner(store, "r") == (SECOND, 149), 15)
        assert (order(store, "r"), owner(store, "r")) == ([FIRST, SECOND], (SECOND, 149))


@pytest.mark.parametrize("route, offset", [
    ("folder", "absent"), ("folder", "current"),
    ("flight", "absent"), ("flight", "current"), ("flight", "legacy"),
])
def test_an_append_uses_the_sessions_in_the_replacement_file(tmp_path, route, offset):
    from tensorquill.flight import FlightSender, offset_path

    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    path = folder / "r.rank0.jsonl"
    saved = offset_path(path) if route == "flight" else store / "folder" / "r.rank0.jsonl.json"

    def upload(text, steps, new, replayed):
        path.write_text(text)
        with Server(store, tmp_path / "state", records=folder if route == "folder" else None) as server:
            if route == "flight":
                sender = FlightSender(path, server.endpoint, "r")
                assert sender.close(30), sender.last_error
                assert (sender.verdicts["stored"], sender.verdicts["replayed"]) == (new, replayed)
            else:
                assert until(lambda: records(server)["bytes_stored"] == path.stat().st_size
                             and stored(store, "r") == steps)
            stop(server)
        assert stored(store, "r") == steps
        assert json.loads(saved.read_text())["offset"] == path.stat().st_size

    front = lines("r", [0], attempt=100)
    upload(front + lines("r", [1], attempt=200), [0, 1], 2, 0)
    changed = front + lines("r", [2], attempt=150)
    upload(changed, [0, 1, 2], 1, 1)
    assert order(store, "r") == [100, 150, 200]
    if offset == "absent":
        saved.unlink()
    elif offset == "legacy":
        data = json.loads(saved.read_text())
        del data["attempts"]
        saved.write_text(json.dumps(data))
    upload(changed + lines("r", [3], attempt=300), [0, 1, 2, 3], 1, 2 if offset == "absent" else 0)
    assert (order(store, "r"), owner(store, "r")) == ([100, 150, 300, 200], (200, 1))


@pytest.mark.parametrize("resume", [True, False])
@pytest.mark.parametrize("appended", [300, 50])
def test_a_folder_keeps_its_place_after_another_file_was_sent(tmp_path, resume, appended):
    from tensorquill.flight import send_file

    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    path = folder / "r.rank0.jsonl"

    def read(text):
        path.write_text(text)
        with Server(store, tmp_path / "state", records=folder) as server:
            assert until(lambda: records(server)["bytes_stored"] == path.stat().st_size)
            stop(server)

    prefix = lines("r", [0], attempt=100)
    read(prefix)
    other = tmp_path / "r.rank0.jsonl"
    other.write_text(lines("r", [1], attempt=200))
    with Server(store, tmp_path / "state") as server:
        assert send_file(other, server.endpoint, "r", timeout=30)
        stop(server)
    assert order(store, "r") == [100, 200]
    if not resume:
        (store / "folder" / "r.rank0.jsonl.json").unlink()
    read(prefix + lines("r", [2], attempt=appended))
    assert stored(store, "r") == [0, 1, 2]
    assert (order(store, "r"), owner(store, "r")) == ([100, appended, 200], (200, 1))


def test_a_file_read_again_from_its_start_by_a_server_started_again_keeps_the_sessions_order(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    path = two_sessions(folder, "r")
    end_marker(folder, "r", path.stat().st_size, attempt=SECOND)
    first = Server(store, tmp_path / "state", records=folder)
    with first:
        assert until(lambda: len(stored(store, "r")) == 150)
        until(lambda: owner(store, "r") == (SECOND, 149), 15)
        stop(first)
    assert order(store, "r") == [FIRST, SECOND]
    (store / "folder" / "r.rank0.jsonl.json").unlink()  # its offset: the file is read from byte 0 again
    with Server(store, tmp_path / "state", records=folder) as again:
        assert until(lambda: records(again)["caught_up"] == 1 and records(again)["bytes_stored"] == path.stat().st_size)
        until(lambda: owner(store, "r") == (SECOND, 149) and status(store, "r")["summary"] == "finished", 15)
        assert (order(store, "r"), owner(store, "r")) == ([FIRST, SECOND], (SECOND, 149))
    assert stored(store, "r") == list(range(150))


@pytest.mark.parametrize("way", ["another_folder", "the_whole_file_in_its_place"])
def test_an_older_session_read_after_a_newer_one_does_not_take_the_rank(tmp_path, way):
    """No clock was set back: the older session has the lower number, and is read later. The newer one's rows came from
    another node's folder, or from this file while it held its last session alone."""
    older, newer, store = tmp_path / "older", tmp_path / "newer", tmp_path / "store"
    older.mkdir()
    newer.mkdir()
    path = newer / "r.rank0.jsonl"
    path.write_text(lines("r", range(100, 150), attempt=FIRST))
    end_marker(newer, "r", path.stat().st_size, attempt=FIRST)
    first = Server(store, tmp_path / "state", records=newer)
    with first:
        assert until(lambda: rank_of(store, "r")["state"] == "finished" and len(stored(store, "r")) == 50)
        stop(first)
    if way == "another_folder":
        path = older / "r.rank0.jsonl"
        path.write_text(lines("r", range(100), attempt=SECOND))
        end_marker(older, "r", path.stat().st_size, attempt=SECOND)
    else:
        path.write_text(lines("r", range(100), attempt=SECOND) + path.read_text())
        end_marker(newer, "r", path.stat().st_size, attempt=FIRST)
    with Server(store, tmp_path / "state", records=path.parent) as again:
        assert until(lambda: len(stored(store, "r")) == 150 and records(again)["bytes_stored"] == path.stat().st_size)
        stop(again)  # its last status is of all it stored
    found = owner(store, "r")
    assert (order(store, "r"), found) == ([SECOND, FIRST], (FIRST, 149)), \
        f"the order kept is {order(store, 'r')}, and the rank reads attempt {found[0]}, last step {found[1]}"


@pytest.mark.parametrize("way", ["send_file", "send", "send_of_a_gzip_file"])
def test_a_file_sent_later_keeps_its_sessions_in_the_order_it_holds_them(tmp_path, way):
    from tensorquill.flight import send_file
    from tensorquill.sink import gzip_member

    folder, store = tmp_path / "rec", tmp_path / "store"
    path = two_sessions(folder, "r")
    split = len(lines("r", range(100), attempt=FIRST))
    first, second = path.read_bytes()[:split], path.read_bytes()[split:]
    if way == "send_of_a_gzip_file":
        path.unlink()
        path = folder / "r.rank0.jsonl.gz"
        first, second = gzip_member(first), gzip_member(second)

    def sent(server):
        if way == "send_file":
            assert send_file(path, server.endpoint, "r", timeout=30)
            return
        done = subprocess.run([sys.executable, "-m", "tensorquill", "send", str(folder), "--endpoint", server.endpoint],
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stdout + done.stderr

    with Server(store, tmp_path / "state") as server:
        path.write_bytes(first)
        sent(server)
        path.write_bytes(first + second)  # the second session's rows go from the offset saved after the first send
        sent(server)
        assert until(lambda: len(stored(store, "r")) == 150)
        until(lambda: owner(store, "r") == (SECOND, 149), 15)
        assert (order(store, "r"), owner(store, "r")) == ([FIRST, SECOND], (SECOND, 149))


def test_the_end_of_the_session_a_file_holds_last_is_sent_though_its_number_is_lower(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    path = two_sessions(folder, "r")
    end_marker(folder, "r", path.stat().st_size, attempt=SECOND)
    with Server(store, tmp_path / "state") as server:
        done = subprocess.run([sys.executable, "-m", "tensorquill", "send", str(folder), "--endpoint", server.endpoint],
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stdout + done.stderr
        until(lambda: rank_of(store, "r")["state"] == "finished", 15)
        rank = rank_of(store, "r")
    assert (order(store, "r"), rank["attempt"], rank["last_step"], rank["state"]) == ([FIRST, SECOND], SECOND, 149, "finished"), \
        f"{rank['state']}, attempt {rank['attempt']}; the command said: {done.stdout.strip()}"


# --- A session that ends within one look ---------------------------------------------------------------------------------


@pytest.mark.parametrize("way", ["folder", "send_file", "send"])
def test_an_end_marker_cannot_make_a_discarded_session_own_the_rank(tmp_path, way):
    check_discarded_end(tmp_path, way, {"schema_version": 3}, dropped=1)
    if way == "folder":
        for field, value in (("schema_version", 2**31), ("step", None)):
            check_discarded_end(tmp_path / field, way, {field: value}, dropped=0)


def check_discarded_end(tmp_path, way, fields, dropped):
    from tensorquill.flight import send_file

    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir(parents=True)
    path = folder / "r.rank0.jsonl"
    discarded = json.loads(lines("r", [1], attempt=100))
    discarded.update(fields)
    path.write_text(lines("r", [0], attempt=200) + json.dumps(discarded) + "\n")
    end_marker(folder, "r", path.stat().st_size, attempt=100)
    with Server(store, tmp_path / "state", records=folder if way == "folder" else None) as server:
        if way == "folder":
            assert until(lambda: records(server)["caught_up"] == 1 and records(server)["lines_left_out"] == 1 - dropped
                         and rank_of(store, "r").get("dropped_rows", 0) == dropped)
        elif way == "send_file":
            assert not send_file(path, server.endpoint, "r", timeout=30)
        else:
            sent = subprocess.run([sys.executable, "-m", "tensorquill", "send", str(path), "--endpoint", server.endpoint],
                                  capture_output=True, text=True, timeout=60)
            assert sent.returncode == 1, sent.stdout + sent.stderr
        stop(server)
    assert stored(store, "r") == [0]
    assert (order(store, "r"), owner(store, "r")) == ([200], (200, 0)), fields
    rank = rank_of(store, "r")
    assert (rank.get("dropped_rows", 0), rank.get("superseded_rows", 0)) == (dropped, 0)
    if way == "folder":
        assert rank["state"] == "active" and not rank.get("ended")
        with Server(store, tmp_path / "state", records=folder) as server:
            assert until(lambda: records(server)["caught_up"] == 1)
            stop(server)
        assert order(store, "r") == [200]
        assert rank_of(store, "r")["state"] == "active"


def test_an_unsupported_first_record_cannot_claim_the_rank_while_ingest_waits(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    path = folder / "r.rank0.jsonl"
    path.write_text(lines("r", [0], attempt=100, schema_version=3))
    end_marker(folder, "r", path.stat().st_size, attempt=100)
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: records(server)["caught_up"] == 1)
        stop(server)
    assert stored(store, "r") == []
    assert not (store / "runs" / "r" / "rank=0" / "attempts.json").exists()
    # The marker says whose the line is and no more: it is dropped and counted by its reason, under an attempt that has
    # no place in the rank's order and no end, also once a server started again has looked at the folder.
    told = {"dropped_rows": 1, "dropped_row_keys": {"unsupported_schema_version": 1}, "lines_left_out": None, "attempt": 0,
            "state": "active", "ended": None}
    assert {key: rank_of(store, "r").get(key) for key in told} == told
    assert list((store / "runs" / "r" / "rank=0").glob("attempt=*/ledger/*.json"))
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: records(server)["caught_up"] == 1)
        stop(server)
    assert {key: rank_of(store, "r").get(key) for key in told} == told
    assert not (store / "runs" / "r" / "rank=0" / "attempts.json").exists()


@pytest.mark.parametrize("marker", [100, 50])
def test_a_resumed_folder_accepts_an_end_after_a_discard_or_for_a_session_without_rows(tmp_path, marker):
    check_resumed_end(tmp_path, marker)
    if marker == 100:
        for name, suffix in (("unsupported", lines("r", [3], attempt=100, schema_version=3)),
                             ("older", lines("r", [3], attempt=200))):
            for offset in ("absent", "saved"):
                check_resumed_end(tmp_path / name / offset, marker, suffix, offset)


def check_resumed_end(tmp_path, marker, suffix="", offset="saved"):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir(parents=True)
    path = folder / "r.rank0.jsonl"
    path.write_text(lines("r", [0], attempt=200) + lines("r", [1], attempt=100, schema_version=3)
                    + lines("r", [2], attempt=100))
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: records(server)["bytes_stored"] == path.stat().st_size)
        stop(server)
    assert order(store, "r") == [200, 100]
    saved = store / "folder" / "r.rank0.jsonl.json"
    assert json.loads(saved.read_text())["offset"] == path.stat().st_size
    if offset == "absent":
        saved.unlink()
    if suffix:
        with path.open("a") as out:
            out.write(suffix)
    end_marker(folder, "r", path.stat().st_size, attempt=marker)
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: records(server)["caught_up"] == 1)
        stop(server)
    assert order(store, "r") == ([200, 100] if marker == 100 else [200, 100, 50])
    assert owner(store, "r") == (marker, 2 if marker == 100 else None)
    assert rank_of(store, "r")["state"] == "finished", (suffix, offset)


def test_the_end_of_a_session_that_wrote_no_record_is_taken_though_its_marker_has_the_earlier_ones_size(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    path = folder / "again.rank0.jsonl"
    path.write_text(lines("again", range(5)))
    size = path.stat().st_size
    beat(folder, "again", attempt=1, n=3)
    end_marker(folder, "again", size, attempt=1)
    with Server(store, tmp_path / "state", records=folder):
        assert until(lambda: rank_of(store, "again")["state"] == "finished")
        beat(folder, "again", attempt=2, n=1)
        (folder / "again.rank0.end.json").unlink()
        end_marker(folder, "again", size, attempt=2, outcome="raised", exception="OutOfMemoryError")
        until(lambda: rank_of(store, "again")["attempt"] == 2 and rank_of(store, "again")["state"] == "finished", 15)
        rank = rank_of(store, "again")
    end = rank.get("ended") or {}
    assert (rank["attempt"], rank["state"], end.get("exception")) == (2, "finished", "OutOfMemoryError"), \
        f"15 s after session 2 ended in OutOfMemoryError its rank reads {rank['state']} (attempt {rank['attempt']}, " \
        f"its end {end})"


def test_a_run_with_no_beat_file_that_goes_on_after_a_restart_has_its_liveness_not_judged(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    path = folder / "r.rank0.jsonl"
    path.write_text(lines("r", range(5)))
    end_marker(folder, "r", path.stat().st_size)
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: rank_of(store, "r")["state"] == "finished" and records(server)["bytes_stored"] == path.stat().st_size)
        stop(server)
    with Server(store, tmp_path / "state", "--silent-seconds", "1", records=folder) as server:
        assert until(lambda: records(server)["caught_up"] == 1)
        (folder / "r.rank0.end.json").unlink()
        with path.open("a") as out:
            out.write(lines("r", range(5, 9), attempt=2))
        assert until(lambda: rank_of(store, "r")["last_step"] == 8)
        until(lambda: rank_of(store, "r").get("liveness") or rank_of(store, "r")["state"] != "active", 15)
        rank = rank_of(store, "r")
    assert (rank["state"], rank.get("liveness"), rank.get("liveness_reason")) == \
        ("active", "not_checked", "no beat file beside the records file"), f"the rank reads {rank['state']} ({rank['severity']})"


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes into a read-only folder")
def test_an_end_the_store_refused_is_handed_on_once_it_takes_writes(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    path = folder / "shut.rank0.jsonl"
    path.write_text(lines("shut", range(5)))
    size = path.stat().st_size
    beat(folder, "shut", attempt=1, n=3)
    end_marker(folder, "shut", size, attempt=1)
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: rank_of(store, "shut")["state"] == "finished" and records(server)["bytes_stored"] == size)
        rank_folder = store / "runs" / "shut" / "rank=0"
        rank_folder.chmod(0o555)  # the second session's place in the rank's order cannot be stored
        try:
            beat(folder, "shut", attempt=2, n=1)
            end_marker(folder, "shut", size, attempt=2, outcome="raised", exception="RuntimeError")
            assert until(lambda: "its end could not be handed on" in server.said()), server.said()
        finally:
            rank_folder.chmod(0o755)
        until(lambda: rank_of(store, "shut")["attempt"] == 2 and rank_of(store, "shut")["state"] == "finished", 20)
        rank = rank_of(store, "shut")
    assert (rank["attempt"], rank["state"], (rank.get("ended") or {}).get("exception")) == (2, "finished", "RuntimeError"), \
        f"20 s after the store took writes again the rank reads attempt {rank['attempt']}, {rank['state']}; {server.said()}"


# --- A last write cut short -----------------------------------------------------------------------------------------------


def write(path, steps, attempt=1):
    """`steps` of run `r` as the SDK writes them, ten a write (a gzip member each in that form)."""
    from tensorquill import sink

    out = sink.JsonlSink(path)
    for at in range(steps.start, steps.stop, 10):
        out.write([json.loads(text) for text in lines("r", range(at, at + 10), attempt=attempt).splitlines()])
    out.close()


@pytest.mark.parametrize("how, written", [("plain_cut", 100), ("gzip_cut", 100), ("gzip_damaged", 100), ("gzip_cut", 510)],
                         ids=["plain_cut", "gzip_cut", "gzip_damaged", "gzip_cut_after_a_full_batch"])
def test_the_lines_lost_with_a_rank_s_last_write_are_counted_as_the_sdk_counts_them(tmp_path, how, written):
    from tensorquill import evidence, sink

    folder, store = tmp_path / "rec", tmp_path / "store"
    path = folder / ("r.rank0.jsonl" + ("" if how == "plain_cut" else ".gz"))
    write(path, range(written))
    if how == "gzip_damaged":
        data = bytearray(path.read_bytes())
        data[-6] ^= 1
        path.write_bytes(data)
    else:
        os.truncate(path, path.stat().st_size - 30)
        sink.JsonlSink(path).close()  # the job started again, and ended before its first step
    sink.write_end_marker(path, run_id="r", rank=0, attempt=1)
    with Server(store, tmp_path / "state", records=folder) as server:
        until(lambda: rank_of(store, "r")["state"] == "finished" and rank_of(store, "r").get("lines_skipped"), 15)
        rank, steps, read = rank_of(store, "r"), len(stored(store, "r")), records(server)
    assert (steps, evidence.build_evidence(path)["lines_left_out"]) == (written - (1 if how == "plain_cut" else 10), 1)
    assert (rank["state"], rank.get("lines_skipped")) == ("finished", 1), \
        f"{steps} of {written} steps stored, the rank {rank['state']}, and lines_skipped {rank.get('lines_skipped')}"
    assert (read["bytes_stored"], read["behind"]) == (read["bytes_present"], [])


@pytest.mark.parametrize("second", ["with_records", "failed_before_its_first"])
def test_the_lines_lost_with_an_earlier_session_stay_counted_when_the_run_goes_on_after_a_restart(tmp_path, second):
    folder, store = tmp_path / "rec", tmp_path / "store"
    path = folder / "r.rank0.jsonl.gz"
    write(path, range(50))
    os.truncate(path, path.stat().st_size - 30)
    beat(folder, "r", attempt=1)
    end_marker(folder, "r", path.stat().st_size, attempt=1)
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: rank_of(store, "r")["state"] == "finished" and rank_of(store, "r").get("lines_skipped") == 1)
        assert until(lambda: records(server)["bytes_stored"] == path.stat().st_size)
        stop(server)
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: records(server)["caught_up"] == 1)
        (folder / "r.rank0.end.json").unlink()
        beat(folder, "r", attempt=2)
        if second == "with_records":
            write(path, range(50, 80), attempt=2)
        end_marker(folder, "r", path.stat().st_size, attempt=2, outcome="closed" if second == "with_records" else "raised")
        assert until(lambda: (rank_of(store, "r")["attempt"], rank_of(store, "r")["state"]) == (2, "finished"))
        until(lambda: rank_of(store, "r").get("lines_skipped"), 5)
        rank, read = rank_of(store, "r"), records(server)
    assert (rank.get("lines_skipped"), read["lines_skipped"]) == (1, 1), \
        f"the rank's lines_skipped {rank.get('lines_skipped')} after its second session, /v1/status {read['lines_skipped']}"


# --- A file cut or written again -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("way", ["cut_and_appended_to", "deleted_and_written_again"])
def test_lines_written_where_a_longer_torn_line_stood_are_stored(tmp_path, way):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    path = folder / "cut.rank0.jsonl"
    whole = lines("cut", range(3)) if way == "cut_and_appended_to" else ""
    torn = '{"schema_version":1,"run_id":"cut","rank":0,"attempt":1,"step":3,"pad":"' + "x" * 20000
    path.write_text(whole + torn)
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: records(server)["caught_up"] == 1 and records(server)["bytes_present"] == len(whole + torn))
        if way == "cut_and_appended_to":
            os.truncate(path, len(whole))
            assert until(lambda: records(server)["bytes_present"] == len(whole))
            with path.open("a") as out:
                out.write(lines("cut", range(3, 20), attempt=2))
        else:
            path.unlink()
            path.write_text(lines("cut", range(20), attempt=2))
        end_marker(folder, "cut", path.stat().st_size, attempt=2)
        until(lambda: len(stored(store, "cut")) == 20, 15)
        found, state, read = stored(store, "cut"), rank_of(store, "cut")["state"], records(server)
    assert found == list(range(20)), \
        f"stored {found} of 20 steps, the rank {state}, caught_up {read['caught_up']}, behind {read['behind']}, " \
        f"bytes read {read['bytes_read']} of {read['bytes_present']}"


def test_an_old_beat_does_not_stall_a_smaller_job_after_a_retry(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    paths = [folder / f"job.rank{rank}.jsonl" for rank in range(3)]

    def manifest(size):
        (folder / "job.run.json").write_text(json.dumps({"manifest_version": 1, "run_id": "job", "project": "p", "world_size": size}))

    def start():
        return Server(store, tmp_path / "state", "--silent-seconds", "2", "--start-seconds", "3", records=folder)

    def ranks():
        return [(entry["rank"], entry["attempt"], entry["last_step"]) for entry in status(store, "job")["ranks"]]

    manifest(3)
    for rank, path in enumerate(paths):
        path.write_text(lines("job", [0], rank=rank, attempt=FIRST + rank))
        beat(folder, "job", attempt=FIRST + rank, rank=rank)
    retry = FIRST + 600_000
    with start() as server:
        assert until(lambda: ranks() == [(0, FIRST, 0), (1, FIRST + 1, 0), (2, FIRST + 2, 0)])
        manifest(2)
        for rank in range(2):
            beat(folder, "job", attempt=retry + rank, rank=rank)
            with paths[rank].open("a") as out:
                out.write(json.dumps({"schema_version": 2, "record": "scalars", "run_id": "job", "rank": rank,
                                      "attempt": retry + rank, "seq": 0, "step": 10, "ts": 1., "scalars": {"eval/loss": 1.}}) + "\n")
        assert until(lambda: records(server)["bytes_stored"] == sum(path.stat().st_size for path in paths))
        assert until(lambda: ranks() == [(0, retry, None), (1, retry + 1, None)]), ranks()
        stop(server)

    with start() as server:
        assert until(lambda: records(server)["caught_up"] == 3)
        stop(server)
        assert ranks() == [(0, retry, None), (1, retry + 1, None)]
    with start():
        for rank in range(2):
            with paths[rank].open("a") as out:
                out.write(lines("job", [39], rank=rank, attempt=retry + rank))
            end_marker(folder, "job", paths[rank].stat().st_size, attempt=retry + rank, rank=rank)
        assert until(lambda: all(rank_of(store, "job", i)["state"] == "finished" for i in range(2))), ranks()
        assert ranks() == [(0, retry, 39), (1, retry + 1, 39)]
        found = status(store, "job")
        assert (found["summary"], found["incidents"]) == ("finished", [])


@pytest.mark.parametrize("prefix,marker", [(1, True), (500, False), (500, True)])
def test_prepending_history_keeps_the_known_session_even_in_a_later_batch(tmp_path, prefix, marker):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    path = folder / "r.rank0.jsonl"
    tail = lines("r", [9], attempt=100)
    history = lines("r", range(prefix), attempt=300) + tail

    def read(text, attempt):
        path.write_text(text)
        if marker:
            end_marker(folder, "r", path.stat().st_size, attempt=attempt)
        with Server(store, tmp_path / "state", records=folder) as server:
            assert until(lambda: records(server)["bytes_stored"] == path.stat().st_size)
            stop(server)

    read(tail, 100)
    read(history, 100)
    assert len(stored(store, "r")) == prefix + 1
    assert (order(store, "r"), owner(store, "r")) == ([300, 100], (100, 9))
    if marker:
        assert rank_of(store, "r")["state"] == "finished"
    read(history + lines("r", [10], attempt=50), 50)
    assert (order(store, "r"), owner(store, "r")) == ([300, 100, 50], (50, 10))


@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "gzip"])
def test_only_readable_rows_of_this_rank_can_place_a_prefix_before_a_known_session(tmp_path, compressed):
    from tensorquill.sink import gzip_member

    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    path = folder / ("r.rank0.jsonl.gz" if compressed else "r.rank0.jsonl")

    def read(*chunks):
        path.write_bytes(b"".join(gzip_member(text.encode()) if compressed else text.encode() for text in chunks))
        with Server(store, tmp_path / "state", records=folder) as server:
            assert until(lambda: records(server)["bytes_stored"] == path.stat().st_size)
            stop(server)

    tail = lines("r", [8], attempt=100) + lines("r", [9], attempt=200)
    read(tail)
    discarded = lines("r", [6], attempt=200, schema_version=3) + lines("r", [7], attempt=200, rank=1)
    scalar = lines("r", [999], attempt=100, schema_version=2, record="scalars", scalars={"loss": 1.0}, seq=1)
    read(lines("r", range(500), attempt=300), discarded + scalar + lines("r", [9], attempt=200))
    assert (order(store, "r"), owner(store, "r")) == ([300, 100, 200], (200, 9))
    assert rank_of(store, "r")["dropped_rows"] == 1


# --- A job of four started again under its run ID, with the server started again in between ---------------------------

QUICK = "--silent-seconds 2 --critical-seconds 4 --silent-factor 0".split()


class JobOfFour:
    """A records folder that holds a killed job of four ranks, 20 steps each, and what the store's status says of the run."""

    def __init__(self, tmp_path):
        self.folder, self.store, self.state = tmp_path / "rec", tmp_path / "store", tmp_path / "state"
        self.folder.mkdir()
        self.first = int(time.time() * 1000)
        self.manifest(4)
        for rank in range(4):
            self.add(rank, lines("job", range(20), rank=rank, attempt=self.first + rank))

    def manifest(self, world):
        (self.folder / "job.run.json").write_text(json.dumps({"manifest_version": 1, "run_id": "job", "project": "p", "world_size": world}))

    def path(self, rank):
        return self.folder / f"job.rank{rank}.jsonl"

    def add(self, rank, text):
        with self.path(rank).open("a") as out:
            out.write(text)

    def scalar(self, rank, attempt):
        """A scalar logged with an explicit step before the attempt's first training step."""
        self.add(rank, json.dumps({"schema_version": 2, "record": "scalars", "run_id": "job", "rank": rank, "attempt": attempt, "seq": 0,
                                   "step": 0, "ts": 1.0, "scalars": {"eval/loss": 1.0}}) + "\n")

    def close(self, rank, attempt):
        end_marker(self.folder, "job", self.path(rank).stat().st_size, attempt=attempt, rank=rank)

    def serve(self, *flags, folder=True):
        return Server(self.store, self.state, *QUICK, *flags, records=self.folder if folder else None)

    def send(self, server, ranks=None):
        """`python -m tensorquill send` of the folder, or of a copy that holds the files of `ranks` alone."""
        sent = self.folder
        if ranks is not None:
            sent = self.folder.parent / f"sent-{time.time_ns()}"
            sent.mkdir()
            for name in ["job.run.json", *(f"job.rank{rank}.{end}" for rank in ranks for end in ("jsonl", "end.json"))]:
                (sent / name).write_bytes((self.folder / name).read_bytes())
        done = subprocess.run([sys.executable, "-m", "tensorquill", "send", str(sent), "--endpoint", server.endpoint],
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stdout + done.stderr

    def said(self):
        """(summary, world size, [(rank, attempt, last step, state)], [(incident kind, the ranks it names)])."""
        found = status(self.store, "job")
        return (found["summary"], found["world_size"],
                [(entry["rank"], entry["attempt"], entry["last_step"], entry["state"]) for entry in found["ranks"]],
                [(incident["kind"], [entry["rank"] for entry in incident["ranks"]]) for incident in found["incidents"]])

    def members(self):
        """(world size, [(rank, attempt, last step)])."""
        _, world, ranks, _ = self.said()
        return world, [entry[:3] for entry in ranks]

    def steps(self):
        return [len(stored(self.store, "job", rank)) for rank in range(4)]

    def old(self):
        return 4, [(rank, self.first + rank, 19) for rank in range(4)]


@pytest.mark.parametrize("ending", ["train", "die"])
def test_two_ranks_that_log_scalars_before_training_keep_a_job_of_four_theirs_through_two_restarts(tmp_path, ending):
    """Four ranks are killed. Two start again under the run ID and log a scalar before their first training step, and the
    server is started again twice before that step. The status names the two alone throughout, with no step and no
    incident, and the old pair's beat files, read again at each start, bring no rank back. `train`: the two train and
    close, and the run is finished. `die`: they stop beating before any step, and the run is stalled for the two alone:
    a scalar row is no training step."""
    job, interval = JobOfFour(tmp_path), 15 if ending == "train" else 1
    for rank in range(4):
        beat(job.folder, "job", attempt=job.first + rank, rank=rank, interval=interval)
    with job.serve("--start-seconds", "60") as server:
        assert until(lambda: job.steps() == [20] * 4 and job.members() == job.old()), job.said()
        second = int(time.time() * 1000)
        job.manifest(2)
        for rank in range(2):
            beat(job.folder, "job", attempt=second + rank, n=2, rank=rank, interval=interval)
            job.scalar(rank, second + rank)
        waiting = ("active", 2, [(0, second, None, "starting"), (1, second + 1, None, "starting")], [])
        assert until(lambda: records(server)["bytes_stored"] == sum(job.path(rank).stat().st_size for rank in range(4)))
        assert until(lambda: job.said() == waiting), job.said()
        stop(server)
    for last in (False, True):
        with job.serve("--start-seconds", "60") as server:
            assert until(lambda: records(server)["caught_up"] == 4)
            for rank in range(2):
                beat(job.folder, "job", attempt=second + rank, n=3 + last, rank=rank, interval=interval)
            assert until(lambda: job.said() == waiting), job.said()
            assert job.steps() == [20] * 4
            if not last:
                stop(server)
                continue
            if ending == "die":
                assert until(lambda: job.said()[0] == "stalled", 40), job.said()
                assert job.said() == ("stalled", 2, [(0, second, None, "lost"), (1, second + 1, None, "lost")], [("job_stalled", [0, 1])])
                assert job.steps() == [20] * 4
                return
            for rank in range(2):
                job.add(rank, lines("job", range(20, 40), rank=rank, attempt=second + rank))
            assert until(lambda: job.members() == (2, [(0, second, 39), (1, second + 1, 39)])), job.said()
            for rank in range(2):
                job.close(rank, second + rank)
            done = ("finished", 2, [(0, second, 39, "finished"), (1, second + 1, 39, "finished")], [])
            assert until(lambda: job.said() == done), job.said()
            assert job.steps() == [40, 40, 20, 20]
            stop(server)
    assert job.said() == done
    with job.serve("--start-seconds", "60") as server:
        assert until(lambda: records(server)["caught_up"] == 4)
        time.sleep(1)
        assert job.said() == done


@pytest.mark.parametrize("restart", [False, True], ids=["no_restart", "restart"])
def test_four_ranks_that_only_beat_again_do_not_hold_the_two_that_train_after_them(tmp_path, restart):
    """Four ranks are killed and started again: each beats under a new attempt and dies before its first step. Two ranks
    are then started again, train and close, with the server started again in between or not. The four are judged while
    they are the newest job; the two finish the run, and the old pair owes it nothing."""
    job = JobOfFour(tmp_path)
    for rank in range(4):
        beat(job.folder, "job", attempt=job.first + rank, rank=rank, interval=1)
    server = job.serve("--start-seconds", "4")
    try:
        assert until(lambda: job.steps() == [20] * 4 and job.members() == job.old()), job.said()
        second = int(time.time() * 1000)
        for rank in range(4):
            beat(job.folder, "job", attempt=second + rank, n=2, rank=rank, interval=1)
        assert until(lambda: job.members() == (4, [(rank, second + rank, None) for rank in range(4)])), job.said()
        if restart:
            stop(server)
            server = job.serve("--start-seconds", "4")
            assert until(lambda: records(server)["caught_up"] == 4)
            assert job.members() == (4, [(rank, second + rank, None) for rank in range(4)])
        third = int(time.time() * 1000)
        job.manifest(2)
        for rank in range(2):
            beat(job.folder, "job", attempt=third + rank, n=3, rank=rank, interval=1)
        # A session beats before it writes its first row.
        assert until(lambda: job.members()[1][:2] == [(0, third, None), (1, third + 1, None)]), job.said()
        for rank in range(2):
            job.add(rank, lines("job", range(20, 40), rank=rank, attempt=third + rank))
        assert until(lambda: job.members() == (2, [(0, third, 39), (1, third + 1, 39)])), job.said()
        for rank in range(2):
            job.close(rank, third + rank)
        done = ("finished", 2, [(0, third, 39, "finished"), (1, third + 1, 39, "finished")], [])
        assert until(lambda: job.said() == done), job.said()
        time.sleep(3)  # past --silent-seconds: a rank still owed a step would be called lost by now
        assert job.said() == done
        assert job.steps() == [40, 40, 20, 20]
    finally:
        server.__exit__()


@pytest.mark.parametrize("restart", [False, True], ids=["no_restart", "restart"])
def test_ranks_that_beat_beside_one_that_says_a_world_of_one_are_judged_while_they_beat(tmp_path, restart):
    """Four ranks are killed and started again as four processes that share no process group: each beats under an attempt
    of its own and says a world of one. Rank 0, started again last, trains and closes while the other three beat and have
    stored no step, with the server started again before rank 0's rows or not. The three may be training: all four are
    judged, and the run is not finished until the three have trained and closed too."""
    job = JobOfFour(tmp_path)
    for rank in range(4):
        beat(job.folder, "job", attempt=job.first + rank, rank=rank, interval=1)
    alive, count = [1, 2, 3], [1]

    def beating(check, seconds=20):
        """`check`, waited for while the ranks in `alive` beat."""
        def beat_then_check():
            count[0] += 1
            for rank in alive:
                beat(job.folder, "job", attempt=second + rank, n=count[0], rank=rank, interval=5)
            return check()
        return until(beat_then_check, seconds, every=0.4)

    server = job.serve("--start-seconds", "60")
    try:
        assert until(lambda: job.steps() == [20] * 4 and job.members() == job.old()), job.said()
        second = int(time.time() * 1000)
        job.manifest(1)
        waiting = [(rank, second + rank, None, "starting") for rank in range(1, 4)]
        assert beating(lambda: job.members() == (4, [(0, job.first, 19), *(entry[:3] for entry in waiting)])), job.said()
        alive.insert(0, 0)
        assert beating(lambda: job.said() == ("active", 4, [(0, second, None, "starting"), *waiting], [])), job.said()
        if restart:
            stop(server)
            server = job.serve("--start-seconds", "60")
            assert until(lambda: records(server)["caught_up"] == 4)
            assert beating(lambda: job.said() == ("active", 4, [(0, second, None, "starting"), *waiting], [])), job.said()
        job.add(0, lines("job", range(20, 40), rank=0, attempt=second))
        assert beating(lambda: job.members() == (1, [(0, second, 39), *(entry[:3] for entry in waiting)])), job.said()
        job.close(0, second)
        alive.remove(0)
        closed = ("active", 1, [(0, second, 39, "finished"), *waiting], [])
        assert beating(lambda: job.said() == closed), job.said()
        assert not beating(lambda: job.said() != closed, 3), job.said()
        for rank in range(1, 4):
            job.add(rank, lines("job", range(20, 40), rank=rank, attempt=second + rank))
            job.close(rank, second + rank)
        done = ("finished", 1, [(rank, second + rank, 39, "finished") for rank in range(4)], [])
        assert until(lambda: job.said() == done), job.said()
        assert job.steps() == [40] * 4
    finally:
        server.__exit__()


def test_the_send_route_keeps_a_job_of_four_with_the_two_that_log_scalars_first_through_two_restarts(tmp_path):
    """The same four ranks killed and two started again with a scalar before their first step, sent with
    `python -m tensorquill send` to a server that is started again twice before that step. A sender that has ended
    leaves no stream, so the two may read lost between sends: what is held is who is judged, that no step is counted
    and that no incident names the old pair, then the finished run."""
    job = JobOfFour(tmp_path)

    def others_named():
        return [kind for kind, named in job.said()[3] if set(named) - {0, 1}]

    with job.serve("--start-seconds", "60", folder=False) as server:
        job.send(server)
        assert until(lambda: job.steps() == [20] * 4 and job.members() == job.old()), job.said()
        second = int(time.time() * 1000)
        job.manifest(2)
        for rank in range(2):
            job.scalar(rank, second + rank)
        job.send(server)
        waiting = (2, [(0, second, None), (1, second + 1, None)])
        assert until(lambda: job.members() == waiting), job.said()
        stop(server)
    for last in (False, True):
        with job.serve("--start-seconds", "60", folder=False) as server:
            job.send(server)
            time.sleep(1)
            assert job.members() == waiting
            assert others_named() == []
            assert job.steps() == [20] * 4
            if not last:
                stop(server)
                continue
            for rank in range(2):
                job.add(rank, lines("job", range(20, 40), rank=rank, attempt=second + rank))
                job.close(rank, second + rank)
            job.send(server)
            done = ("finished", 2, [(0, second, 39, "finished"), (1, second + 1, 39, "finished")], [])
            assert until(lambda: job.said() == done), job.said()
            assert job.steps() == [40, 40, 20, 20]
            stop(server)
    assert job.said() == done


def beat_only_then_two_sent(tmp_path, restart, ranks, after=None):
    """The four killed ranks are started again as the SDK's heartbeat alone, each naming a new attempt, with no stream
    and no batch, and die. Two ranks then train and close, sent with `python -m tensorquill send`, with the server
    started again in between or not. `ranks`: whose files that last send holds, every file of the folder when None.
    `after(job, server, done)` runs once the run is finished, with the server still up."""
    from tensorquill import flight

    job = JobOfFour(tmp_path)
    server = job.serve("--start-seconds", "4", folder=False)
    beats = []
    try:
        job.send(server)
        assert until(lambda: job.steps() == [20] * 4 and job.members() == job.old()), job.said()
        second = int(time.time() * 1000)
        for rank in range(4):
            made = flight.Heartbeat(server.endpoint, "job", rank, interval=1.0, stack_seconds=None)
            made.attempt = second + rank
            beats.append(made)
        assert until(lambda: all(made.sent for made in beats))
        assert until(lambda: job.members() == (4, [(rank, second + rank, None) for rank in range(4)])), job.said()
        while beats:
            beats.pop().close()
        if restart:
            stop(server)
            server = job.serve("--start-seconds", "4", folder=False)
            assert until(lambda: status(job.store, "job")["server_running"])
            assert job.members() == (4, [(rank, second + rank, None) for rank in range(4)])
        third = int(time.time() * 1000)
        job.manifest(2)
        for rank in range(2):
            made = flight.Heartbeat(server.endpoint, "job", rank, interval=1.0, stack_seconds=None)
            made.attempt = third + rank
            beats.append(made)
        # A session's heartbeat names its attempt before its stream opens.
        assert until(lambda: job.members()[1][:2] == [(0, third, None), (1, third + 1, None)]), job.said()
        for rank in range(2):
            job.add(rank, lines("job", range(20, 40), rank=rank, attempt=third + rank))
            job.close(rank, third + rank)
        job.send(server, ranks=ranks)
        while beats:
            beats.pop().close()
        done = ("finished", 2, [(0, third, 39, "finished"), (1, third + 1, 39, "finished")], [])
        assert until(lambda: job.said() == done), job.said()
        time.sleep(3)  # past --silent-seconds, as above
        assert job.said() == done
        assert job.steps() == [40, 40, 20, 20]
        if after:
            after(job, server, done)
    finally:
        for made in beats:
            made.close()
        server.__exit__()


@pytest.mark.parametrize("restart", [False, True], ids=["no_restart", "restart"])
def test_the_send_route_leaves_out_four_ranks_that_only_beat_again_when_two_train_after_them(tmp_path, restart):
    """This sends the two ranks' files and not the whole folder: the old pair's files are not sent again."""
    beat_only_then_two_sent(tmp_path, restart, ranks=(0, 1))


@pytest.mark.parametrize("restart", [False, True], ids=["no_restart", "restart"])
def test_the_whole_folder_sent_leaves_out_four_ranks_that_only_beat_again_when_two_train_after_them(tmp_path, restart):
    """The same, with the whole folder sent: the old pair's files go again, with the run manifest of the job of two, and
    the old pair owes that job nothing."""
    beat_only_then_two_sent(tmp_path, restart, ranks=None)


@pytest.mark.parametrize("how", ["send_file", "named_old", "manifest_without_size"])
def test_the_old_pairs_files_sent_again_leave_the_finished_job_of_two_finished(tmp_path, how):
    """Once the job of two is finished, the old pair's files are sent again, twice: by a sender as `flight.send_file`
    makes it (no attempt, no world size), by a sender that names the old attempt, or as the whole folder whose run
    manifest names no world size. Rows of an attempt that no longer owns the rank say nothing of its owner, which only
    beat: the run stays finished with ranks 0 and 1, and the store holds no more steps."""
    from tensorquill.flight_sender import FlightSender

    def again(job, server, done):
        for round_ in range(2):
            if how == "manifest_without_size":
                (job.folder / "job.run.json").write_text(json.dumps({"manifest_version": 1, "run_id": "job", "project": "p"}))
                job.send(server)
            else:
                for rank in (2, 3):
                    sender = FlightSender(job.path(rank), server.endpoint, "job", rank, **({"world_size": 2} if how == "named_old" else {}))
                    sender.offset_path = job.folder.parent / f"offset-{rank}-{round_}"
                    if how == "named_old":
                        sender.attempt = job.first + rank
                    assert sender.close(30)
            time.sleep(6)  # past --critical-seconds after the old pair's beats
            assert job.said() == done, round_
            assert job.steps() == [40, 40, 20, 20]

    beat_only_then_two_sent(tmp_path, False, ranks=(0, 1), after=again)


def test_processes_of_one_that_log_a_scalar_and_die_before_their_first_step_are_a_stall(tmp_path):
    """Four ranks are killed and started again as processes of one. Ranks 1 to 3 beat, log a scalar before their first
    step and die; rank 0, started again last, trains and closes. A process's own rows with no step make it a member that
    says its size: the three are judged, and the run is stalled for them."""
    job = JobOfFour(tmp_path)
    for rank in range(4):
        beat(job.folder, "job", attempt=job.first + rank, rank=rank, interval=1)
    with job.serve("--start-seconds", "60"):
        assert until(lambda: job.steps() == [20] * 4 and job.members() == job.old()), job.said()
        second = int(time.time() * 1000)
        job.manifest(1)
        for rank in (1, 2, 3):
            beat(job.folder, "job", attempt=second + rank, n=2, rank=rank, interval=1)
            job.scalar(rank, second + rank)
        assert until(lambda: job.members()[1][1:] == [(rank, second + rank, None) for rank in (1, 2, 3)]), job.said()
        beat(job.folder, "job", attempt=second, n=2, rank=0, interval=1)
        job.add(0, lines("job", range(20, 40), rank=0, attempt=second))
        job.close(0, second)
        assert until(lambda: job.said()[0] == "stalled", 60), job.said()
        summary, world, ranks, incidents = job.said()
        assert (summary, world, [entry[:3] for entry in ranks], incidents) == (
            "stalled", 1, [(0, second, 39), *((rank, second + rank, None) for rank in (1, 2, 3))], [("job_stalled", [1, 2, 3])])
        assert job.steps() == [40, 20, 20, 20]


def test_processes_of_one_that_send_a_scalar_and_close_stay_in_the_finished_run(tmp_path):
    """The same processes of one on the send route: each has its own sender, which names its attempt and says a world of
    one. Ranks 1 to 3 send a scalar before their first step and close; rank 0 trains and closes. Each process's own rows
    make it a member, so the finished run names all four, also once their beats are stale."""
    from tensorquill import flight
    from tensorquill.flight_sender import FlightSender

    job = JobOfFour(tmp_path)
    beats = []
    with job.serve("--start-seconds", "60", folder=False) as server:
        try:
            job.send(server)
            assert until(lambda: job.steps() == [20] * 4 and job.members() == job.old()), job.said()
            second = int(time.time() * 1000)
            new = tmp_path / "new"
            new.mkdir()
            for rank in range(4):
                made = flight.Heartbeat(server.endpoint, "job", rank, interval=1.0, stack_seconds=None)
                made.attempt = second + rank
                beats.append(made)
            assert until(lambda: all(made.sent for made in beats))
            for rank in range(4):
                path = new / f"job.rank{rank}.jsonl"
                if rank:
                    path.write_text(json.dumps({"schema_version": 2, "record": "scalars", "run_id": "job", "rank": rank,
                                                "attempt": second + rank, "seq": 0, "step": 0, "ts": 1.0, "scalars": {"eval/loss": 1.0}}) + "\n")
                else:
                    path.write_text(lines("job", range(20, 40), rank=0, attempt=second))
                sender = FlightSender(path, server.endpoint, "job", rank, world_size=1, sends_end=not rank)
                sender.offset_path = tmp_path / f"offset-{rank}"
                sender.attempt = second + rank
                end = None if rank else {"state": "closed", "outcome": "closed", "attempt": second}
                assert sender.close(30, end=end)
            while beats:
                beats.pop().close()
            done = ("finished", 1, [(0, second, 39, "finished"), *((rank, second + rank, None, "finished") for rank in (1, 2, 3))], [])
            assert until(lambda: job.said() == done), job.said()
            time.sleep(6)  # past the beats' stale window
            assert job.said() == done
        finally:
            for made in beats:
                made.close()
