"""The catalog answers what the store holds, on the real server: after a start of the server that wrote the store without this catalog,
and for a run whose manifest was written again with another world size."""
import pytest

from _store_server import Server, catalog_ready, get, judge_put, listed, needs_server, put, report, stored, until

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
