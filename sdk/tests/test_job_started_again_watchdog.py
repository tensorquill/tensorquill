"""What the status of a run says after its job was started again under the same run ID, with the real server: a late stream of
the earlier attempt."""

from _held_stream import Sender, Server, needs_server, until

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
