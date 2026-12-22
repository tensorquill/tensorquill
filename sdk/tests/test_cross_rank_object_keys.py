"""The judge's cross-rank object with a `kind` in its `duplicate_batches`, given to the real server over its intake."""
import json

import pytest

from _store_server import TOKEN, Server, needs_server, put, request, status, until

pytestmark = needs_server

DUPLICATES = {"step": 3, "ranks": [0, 1], "duplicated_steps": 1, "ranks_compared": 2}
OBJECT = {"duplicate_batches": DUPLICATES, "ranks_compared": [0, 1], "replica": None}


def give(server, run, body):
    headers = {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"}
    return request(server.http, "PUT", f"/v1/judge/runs/{run}/cross-rank", headers, json.dumps(body).encode())


def finished(server, store, run):
    for rank in range(2):
        put(server.endpoint, run, rank, range(5))
    assert until(lambda: status(store, run)["summary"] == "finished" and len(status(store, run)["ranks"]) == 2), server.said()


@pytest.mark.parametrize("kind", ["job_stalled", None, 7])
def test_a_kind_in_duplicate_batches_is_refused_by_name(tmp_path, kind):
    """The status lists the object as the `duplicate_batches` incident, and a `kind` of its own took that one's place: a
    finished run read `job_stalled`."""
    store = tmp_path / "store"
    with Server(store, tmp_path / "state", judge=True) as server:
        finished(server, store, "r")
        code, answer = give(server, "r", {**OBJECT, "duplicate_batches": {**DUPLICATES, "kind": kind}})
        kinds = [incident["kind"] for incident in status(store, "r")["incidents"]]
        assert (code, kinds) == (400, []), answer
        assert "`kind`" in answer["error"]["message"], answer
        assert give(server, "r", {**OBJECT, "duplicate_batches": {**DUPLICATES, "kind": "duplicate_batches"}})[0] == 204
        assert [incident["kind"] for incident in status(store, "r")["incidents"]] == ["duplicate_batches"]
