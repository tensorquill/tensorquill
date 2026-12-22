"""While the catalog cannot be written, the read API answers from the store, on the real server: another program holds the write lock of
the catalog's SQLite file (a full disk under it is the same to the server). Until Dec 22, 2026 the listing went on from the catalog as
it was, so a run that had stalled read `active` and a new run was not listed, with nothing in the answer to say so."""
import json
import sqlite3

from _held_stream import Sender, Server, needs_server, until

pytestmark = needs_server

FLAGS = "--flush-steps 1 --flush-seconds 0.1 --watchdog-seconds 0.5 --silent-seconds 2 --critical-seconds 4 --silent-factor 0".split()


def test_a_catalog_that_cannot_be_written_does_not_answer_for_the_store(tmp_path):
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
