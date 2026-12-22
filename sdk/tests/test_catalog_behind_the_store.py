"""A catalog that is behind the store, on the real server: while another program holds the write lock of the catalog's SQLite file (a full
disk under it is the same to the server), and for a judge's report whose sender goes away as it is stored."""
import json
import socket
import sqlite3
import struct
import time

from _held_stream import Sender, Server, needs_server, put, until

pytestmark = needs_server

TOKEN = "judge-token-0123456789abcdef0123456789"
FLAGS = "--flush-steps 1 --flush-seconds 0.1 --watchdog-seconds 0.5 --silent-seconds 2 --critical-seconds 4 --silent-factor 0".split()


def test_a_catalog_that_cannot_be_written_does_not_answer_for_the_store(tmp_path):
    """Until Dec 22, 2026 the listing went on from the catalog as it was, so a run that had stalled read `active` and a new run was not
    listed, with nothing in the answer to say so."""
    catalog = tmp_path / "catalog.sqlite3"
    with Server(tmp_path, *FLAGS, "--catalog", catalog) as server:
        def listed():
            return {run["run_id"]: run["state"] for run in server.get("/v1/runs?limit=100")[1]["runs"]}

        def behind():
            return server.get("/v1/status")[1]["catalog"]["stale"]

        sick = Sender(server.endpoint, "sick")
        sick.batch(range(5))
        assert until(lambda: listed().get("sick") == "active")
        late = Sender(server.endpoint, "late")
        other = sqlite3.connect(catalog, isolation_level=None)
        other.execute("BEGIN IMMEDIATE")
        try:
            late.batch(range(5))
            assert until(lambda: server.status("sick")["summary"] == "stalled" and server.status("late"))
            # The server counts itself behind once its write has waited 5 s for the lock.
            assert until(behind, 30)
            runs, one = listed(), server.get("/v1/runs/sick")[1]["state"]
            told = server.get("/v1/status")[1]["catalog"]
            assert runs.get("sick") == "stalled" and "late" in runs, (
                f"the status file says stalled; the list says {json.dumps(runs)}; /v1/status says {told}")
            assert one == "stalled", f"the status file says stalled; the run's own answer says {one}"
        finally:
            other.execute("ROLLBACK")
            other.close()
            sick.kill()
            late.kill()
        assert until(lambda: behind() == 0, 30), "the catalog is level again once it can be written"


def test_a_report_that_is_stored_is_in_the_catalog_though_its_sender_went_away(tmp_path):
    """Until Dec 22, 2026 a judge's PUT whose connection was reset while its report was being stored was dropped between the store's write
    and the catalog's: the report was stored, the catalog kept the one before it, and nothing was counted as behind."""
    with Server(tmp_path, "--flush-seconds", "0.2", "--watchdog-seconds", "0.5", env={"TENSORQUILL_JUDGE_TOKEN": TOKEN}) as server:
        put(server.endpoint, "r", 0, range(200))
        assert until(lambda: server.get("/v1/runs/r/ranks")[1]["ranks"])
        assert until(lambda: server.get("/v1/status")[1]["catalog"]["state"] == "ready")
        stored = server.store / "runs" / "r" / "rank=0" / "incidents.json"

        def both():
            report = server.get("/v1/runs/r/ranks")[1]["ranks"][0]["report"]
            return json.loads(stored.read_text())["last_step"] if stored.exists() else None, report and report["last_step"]

        host, port = server.http.rsplit(":", 1)
        for last in range(20):
            body = json.dumps({"schema_version": 1, "source": "tensorquill-server", "run_id": "r", "rank": 0, "attempt": 1, "last_step": last,
                               "steps": last + 1, "incidents": [{"kind": "non_finite", "class": "critical", "step": last, "pad": "x" * 50_000}],
                               "not_checked": [], "kind_checks": {}, "engine": "python"}).encode()
            sender = socket.create_connection((host, int(port)))
            sender.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # its close is a reset
            sender.sendall(f"PUT /v1/judge/runs/r/ranks/0/report HTTP/1.1\r\nHost: {server.http}\r\nAuthorization: Bearer {TOKEN}\r\n"
                           f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
            time.sleep(0.003)
            sender.close()
            time.sleep(0.1)
            assert until(lambda: both()[0] == both()[1], 25), (  # the catalog reads a run it counts as behind again within 10 s
                f"report {last} is in the store and the catalog answers another: store, catalog = {both()}; "
                f"{server.get('/v1/status')[1]['catalog']}")
