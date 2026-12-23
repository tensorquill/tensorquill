"""What the status of a run says after its job was started again under the same run ID, with the real server: a late stream of
the earlier attempt, a job with fewer ranks, and a finished run's file sent again after a restart of the server."""

import json
import time

from _held_stream import Sender, Server, needs_server, until
from tensorquill.flight import send_file

pytestmark = needs_server

QUICK = "--watchdog-seconds 0.1 --flush-seconds 0.2 --silent-seconds 2 --critical-seconds 4 --start-seconds 2 --silent-factor 0".split()


def test_an_earlier_attempts_stream_leaves_a_finished_rank_finished(tmp_path):
    with Server(tmp_path, *QUICK) as server:
        first = Sender(server.endpoint, "again", attempt=100)
        first.batch(range(5))
        assert until(lambda: server.status("again")["ranks"][0]["last_step"] == 4), server.status("again")
        first.kill()
        second = Sender(server.endpoint, "again", attempt=200)
        second.batch(range(9))
        second.end()
        assert until(lambda: server.status("again")["summary"] == "finished"), server.status("again")
        late = Sender(server.endpoint, "again", attempt=100, start=100)
        late.batch(range(5, 7))
        late.end()
        assert until(lambda: server.status("again")["summary"] == "finished"), server.status("again")
        # The rank would read lost once the start window and the silence floor (2 s each) are over.
        assert not until(lambda: server.status("again")["summary"] != "finished", 5), server.status("again")
        status = server.status("again")
        rank = status["ranks"][0]
        assert (rank["state"], rank["attempt"], rank["last_step"], status["incidents"]) == ("finished", 200, 8, [])


def test_a_job_started_again_with_fewer_ranks_reads_active_and_then_finished(tmp_path):
    with Server(tmp_path, "--flush-steps", "1", *QUICK) as server:
        def said():
            status = server.status("resized")
            return status["summary"], status["world_size"], {rank["rank"]: (rank["attempt"], rank["state"]) for rank in status["ranks"]}

        killed = [Sender(server.endpoint, "resized", rank, attempt=100) for rank in range(3)]
        for sender in killed:
            sender.batch([0, 1], world_size=3)
        # On a slow machine the first rank may be silent again before the third is heard: what counts is who is known.
        assert until(lambda: said()[1] == 3 and [attempt for attempt, _ in said()[2].values()] == [100] * 3), said()
        for sender in killed:
            sender.kill()
        assert until(lambda: said()[0] == "stalled"), said()
        again = Sender(server.endpoint, "resized", 0, attempt=200, start=1000)
        again.batch([2], world_size=1)
        smaller = ("active", 1, {0: (200, "active")})
        assert until(lambda: said() == smaller, 5), said()
        for step in range(3, 9):  # past --silent-seconds
            again.batch([step], world_size=1)
            time.sleep(0.5)
        assert (said(), server.status("resized")["incidents"]) == (smaller, [])
        again.end()
        assert until(lambda: said() == ("finished", 1, {0: (200, "finished")}), 5), said()
        # The listing comes from the catalog, which is told just after the status is written.
        assert until(lambda: server.get("/v1/runs")[1]["runs"][0]["state"] == "finished"), server.get("/v1/runs")


def test_a_finished_runs_file_sent_again_after_a_restart_still_shows_its_last_step(tmp_path):
    records = tmp_path / "file.rank0.jsonl"
    with records.open("w") as lines:
        for step in range(20):
            record = {"schema_version": 1, "run_id": "file", "rank": 0, "attempt": 1000, "step": step, "ts": float(step), "grad_norm": 1.0}
            lines.write(json.dumps(record) + "\n")

    def shown(server):
        status = server.status("file")
        rank = status["ranks"][0]
        return status["server_running"], rank["state"], rank["last_step"]

    with Server(tmp_path, *QUICK) as server:
        assert send_file(str(records), server.endpoint, "file", 0, timeout=20)
        assert until(lambda: shown(server) == (True, "finished", 19)), shown(server)
    before = server.status("file")["written_at_ms"]
    with Server(tmp_path, *QUICK) as server:
        assert send_file(str(records), server.endpoint, "file", 0, timeout=20)
        assert until(lambda: server.status("file")["written_at_ms"] > before and shown(server)[:2] == (True, "finished")), shown(server)
        assert shown(server) == (True, "finished", 19), "the store holds steps 0 to 19, and the status said so before the restart"


def test_enabling_recording_keeps_a_completed_file_finished(tmp_path):
    path = tmp_path / "file.rank0.jsonl"
    path.write_text(json.dumps({"schema_version": 1, "run_id": "file", "rank": 0, "attempt": 1,
                                "step": 3, "ts": 1.0, "loss": 1.0}) + "\n")
    with Server(tmp_path, "--watchdog-seconds", "0") as server:
        assert send_file(path, server.endpoint, "file", timeout=20)
    assert not (server.store / "runs/file/watchdog.json").exists()
    with Server(tmp_path, *QUICK) as server:
        assert until(lambda: server.status("file")["server_running"])
        status = server.status("file")
        assert (status["summary"], status["ranks"][0]["last_step"], status["incidents"]) == ("finished", 3, [])
