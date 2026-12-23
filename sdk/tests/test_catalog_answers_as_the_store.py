"""The catalog answers what the store holds, on the real server: after a start of the server that wrote the store without this catalog,
for a run whose manifest was written again with another world size, after a crash and a run taken out of the store, and once the
catalog's file is gone from under the running server."""
import collections
import json
import shutil
import threading

import pytest

from _store_server import TOKEN, Server, catalog_ready, get, judge_put, listed, needs_server, put, report, request, status, stored, until

pytestmark = needs_server

BAD = {"kind": "non_finite", "class": "critical", "step": 150, "reportable_step": 150}


@pytest.mark.parametrize("between", ["the catalog off", "another state folder"])
def test_a_store_written_without_this_catalog_is_read_again_at_its_next_start(tmp_path, between):
    """Until Dec 22, 2026 a catalog left by a clean stop was opened as level with the store whoever had written it since: the run
    with a critical incident was missing from the listing for good, and `/v1/status` said ready with nothing behind."""
    store, state = tmp_path / "store", tmp_path / "state"
    with Server(store, state, judge=True) as first:
        assert catalog_ready(first)
        put(first.endpoint, "seen", 0, range(100))
        assert until(lambda: len(stored(store, "seen")) == 100)
        assert judge_put(first, "seen", 0, report("seen", 0, 1, 99)) == 204
        assert until(lambda: listed(first)["seen"]["kind_checks"])
    assert first.process.returncode == 0
    flags, place = (["--catalog", "off"], state) if between == "the catalog off" else ([], tmp_path / "other-state")
    with Server(store, place, *flags, judge=True) as second:
        put(second.endpoint, "missed", 0, range(200))
        assert until(lambda: len(stored(store, "missed")) == 200)
        assert judge_put(second, "missed", 0, report("missed", 0, 1, 199, [BAD])) == 204
        assert until(lambda: listed(second)["missed"]["incidents"] == {"critical": 1})
    assert second.process.returncode == 0
    with Server(store, state, judge=True) as third:
        assert catalog_ready(third)
        runs = listed(third)
    assert runs.get("missed", {}).get("incidents") == {"critical": 1}, \
        f"the catalog says ready and level, and lists only {sorted(runs)}: the run with a critical incident is missing"


def test_a_status_larger_than_the_judges_request_limit_survives_a_build_and_a_resync(tmp_path):
    store, state = tmp_path / "store", tmp_path / "rebuild"
    with Server(store, tmp_path / "writer", judge=True) as server:
        put(server.endpoint, "large", 0, [1])
        assert until(lambda: status(store, "large")["summary"] == "finished")
        extra = [1] * 323000
        for _ in range(110):
            extra = [extra]
        body = json.dumps({"replica": None, "duplicate_batches": None, "ranks_compared": [], "new_field": extra}).encode()
        headers = {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"}
        assert request(server.http, "PUT", "/v1/judge/runs/large/cross-rank", headers, body)[0] == 204
        assert until(lambda: listed(server)["large"]["state"] == "finished")
    # Indenting the nested array expands a sub-MiB request past the limit for a single judge upload.
    assert (store / "runs/large/watchdog.json").stat().st_size > 64 * 1024 * 1024 + 1024
    with Server(store, tmp_path / "viewer", viewer=True) as viewer:
        expected = listed(viewer)["large"]
        assert (expected["state"], expected["last_step"]) == ("finished", 1)
        detail = get(viewer, "/v1/runs/large")
        assert detail[0] == 200
        for cold in (True, False):
            with Server(store, state) as server:
                assert catalog_ready(server), server.said()
                assert listed(server)["large"] == expected
                assert get(server, "/v1/runs/large") == detail
                if cold:
                    server.kill()


def test_a_manifest_written_again_changes_the_world_size_the_catalog_gives(tmp_path):
    """Until Dec 22, 2026 the catalog kept the first manifest's world size beside the new manifest."""
    store = tmp_path / "store"
    with Server(store, tmp_path / "state") as server, Server(store, tmp_path / "viewer", viewer=True) as viewer:
        assert catalog_ready(server)
        for attempt, size in ((1, 2), (2, 4)):
            put(server.endpoint, "elastic", 0, range(10), attempt=attempt,
                metadata={"run_manifest": {"run_id": "elastic", "project": "p", "world_size": size}})
            assert until(lambda: get(server, "/v1/runs/elastic")[1]["manifest"]["world_size"] == size)
        with_catalog, from_store = (get(s, "/v1/runs/elastic")[1]["world_size"] for s in (server, viewer))
    assert from_store == 4
    assert with_catalog == 4, f"the catalog gives world_size {with_catalog} beside a manifest that says 4"


def test_a_start_that_reads_every_run_again_lists_only_the_runs_the_store_holds(tmp_path):
    """Until Dec 22, 2026 a run taken out of the store by hand stayed in the listing, with its state and its incidents, at every
    start after a crash, though that start says it reads every run again from the store."""
    store, state = tmp_path / "store", tmp_path / "state"
    with Server(store, state) as server:
        assert catalog_ready(server)
        for run in ("kept", "gone"):
            put(server.endpoint, run, 0, range(10))
        assert until(lambda: len(listed(server)) == 2 and stored(store, "gone"))
        server.kill()
    shutil.move(store / "runs" / "gone", tmp_path / "gone")
    with Server(store, state) as server:
        assert "reading every run again from the store" in server.said()
        assert catalog_ready(server)
        runs, gone = sorted(listed(server)), get(server, "/v1/runs/gone")[0]
    assert runs == ["kept"], f"every run was read again from the store, which holds only 'kept', and the list is {runs}"
    assert gone == 404


def test_reads_at_once_are_answered_after_the_catalogs_file_is_deleted(tmp_path):
    """The server opens a further connection to the catalog's file when several clients read at once. Until Dec 22, 2026 each of those
    reads was answered 500 once the file was gone, until a restart, while `/v1/status` said the catalog was ready."""
    state = tmp_path / "state"
    with Server(tmp_path / "store", state) as server:
        assert catalog_ready(server)
        for i in range(30):
            put(server.endpoint, f"r{i}", 0, range(5))
        assert until(lambda: len(listed(server)) == 30)
        for path in (state / "tensorquill").glob("*.sqlite3*"):
            path.unlink()
        seen = collections.Counter()

        def read():
            for _ in range(20):
                code, body = get(server, "/v1/runs?limit=1000")
                seen[code, len(body.get("runs", ()))] += 1

        threads = [threading.Thread(target=read) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        says, log = get(server, "/v1/status")[1]["catalog"]["state"], server.said()
    assert not [code for code, _ in seen if code == 500], f"(status, runs listed): {dict(seen)} while /v1/status says the catalog is {says}"
    assert {runs for code, runs in seen if code == 200} == {30}, f"(status, runs listed): {dict(seen)}"
    assert log.count("the catalog cannot be read") == 1, log
