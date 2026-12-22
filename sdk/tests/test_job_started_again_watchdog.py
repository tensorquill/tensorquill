"""What the status of a run says after its job was started again under the same run ID, with the real server: a late stream of
the earlier attempt, and a finished run's file sent again after a restart of the server."""

import json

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
