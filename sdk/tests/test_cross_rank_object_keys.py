"""The judge's cross-rank object with keys the server does not read, and with a `kind` in its `duplicate_batches`, given to the
real server over its intake."""
import json

import pytest

from _held_stream import Sender
from _store_server import TOKEN, Server, get, needs_server, put, request, status, until
from tensorquill import evidence as ev

pytestmark = needs_server

DUPLICATES = {"step": 3, "ranks": [0, 1], "duplicated_steps": 1, "ranks_compared": 2}
OBJECT = {"duplicate_batches": DUPLICATES, "ranks_compared": [0, 1], "replica": None}
# Names a later version may use, a status's own among them.
UNREAD = {"later": {"a": [1, None, "x"]}, "summary": "stalled", "missing_ranks_omitted": 3, "abandoned": True, "run_state": {"state": "healthy"}}


def give(server, run, body):
    headers = {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"}
    return request(server.http, "PUT", f"/v1/judge/runs/{run}/cross-rank", headers, json.dumps(body).encode())


def said(store, run):
    """What a status says that a verdict or the page is made of, and its keys; no clock."""
    found = status(store, run)
    ranks = [(rank["rank"], rank["state"], rank["last_step"], rank["severity"]) for rank in found["ranks"]]
    return ranks, {key: found.get(key) for key in ("summary", "abandoned", "missing_ranks", "missing_ranks_omitted", "ranks_compared",
                                                    "replica", "duplicate_batches", "incidents", "run_state")}, set(found)


def finished(server, store, run):
    for rank in range(2):
        put(server.endpoint, run, rank, range(5))
    assert until(lambda: status(store, run)["summary"] == "finished" and len(status(store, run)["ranks"]) == 2), server.said()


def listed(server, run):
    """The run as the page's list reads it."""
    entry = next(entry for entry in get(server, "/v1/runs")[1]["runs"] if entry["run_id"] == run)
    return {key: entry.get(key) for key in ("state", "incidents", "last_step", "ranks")}


def test_a_key_the_server_does_not_read_is_kept_and_changes_nothing_else(tmp_path):
    store = tmp_path / "store"
    with Server(store, tmp_path / "state", judge=True) as server:
        finished(server, store, "r")
        assert give(server, "r", OBJECT)[0] == 204
        ranks, verdict, keys = said(store, "r")
        assert [incident["kind"] for incident in verdict["incidents"]] == ["duplicate_batches"]
        page = listed(server, "r")
        assert give(server, "r", {**OBJECT, **UNREAD}) == (204, b"")
        assert status(store, "r")["cross_rank_unread"] == UNREAD
        assert said(store, "r") == (ranks, verdict, keys | {"cross_rank_unread"})
        assert ev.detect_watchdog_incidents(status(store, "r")) == verdict["incidents"]
        assert listed(server, "r") == page
        assert give(server, "r", OBJECT)[0] == 204
        assert said(store, "r") == (ranks, verdict, keys)


def test_a_key_the_server_does_not_read_is_kept_over_a_restart(tmp_path):
    store = tmp_path / "store"
    with Server(store, tmp_path / "state", judge=True) as server:
        sender = Sender(server.endpoint, "open")
        sender.batch(range(3))
        # A status counts a step once it has come; the intake takes an object once a part of the run is stored.
        assert until(lambda: any(store.rglob("*.parquet")) and give(server, "open", OBJECT)[0] == 204), server.said()
        assert give(server, "open", {**OBJECT, **UNREAD}) == (204, b"")
    sender.kill()
    stopped = status(store, "open")["written_at_ms"]
    with Server(store, tmp_path / "state", judge=True) as server:
        assert until(lambda: status(store, "open")["written_at_ms"] > stopped and status(store, "open")["server_running"]), server.said()
        again = status(store, "open")
        assert (again.get("cross_rank_unread"), again["duplicate_batches"]) == (UNREAD, DUPLICATES)


def test_integer_extensions_keep_their_exact_values_after_a_kill_and_rewrite(tmp_path):
    store = tmp_path / "store"
    numbers = [2**64 - 1, 2**64, 2**64 + 1, -(2**63), -(2**63) - 1]
    unread = {"summary": numbers, "later": {"ids": numbers}, "$serde_json::private::Number": "123"}
    duplicates = {**DUPLICATES, "later": {"ids": numbers}, "class": 2**64 + 1}
    replica = {"steps": [], "replica_drift": [], "tolerance": 0.1, "ids": numbers}
    body = {**OBJECT, **unread, "duplicate_batches": duplicates, "replica": replica}

    def check(server):
        code, reply = get(server, "/v1/runs/r/status")
        assert code == 200
        for document in (status(store, "r"), reply):
            assert document["summary"] == "finished"
            assert document["cross_rank_unread"] == unread
            assert all(type(number) is int for number in document["cross_rank_unread"]["summary"])
            assert document["replica"] == replica
            assert document["duplicate_batches"] == duplicates
            assert document["incidents"] == [{**duplicates, "kind": "duplicate_batches", "class": "invariant"}]

    with Server(store, tmp_path / "state", judge=True) as server:
        finished(server, store, "r")
        headers = {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"}
        # The same extension twice takes the last value, as an ordinary key does.
        text = b'{"summary": 1, ' + json.dumps(body).encode()[1:]
        path = "/v1/judge/runs/r/cross-rank"
        assert request(server.http, "PUT", path, headers, text) == (204, b"")
        check(server)
        for invalid in (2**64 + 1, {"$serde_json::private::Number": "1"}, 1.0):
            assert give(server, "r", {**body, "ranks_compared": [invalid]})[0] == 400
        # The server's JSON reader keeps this name for itself. A status that held it was answered 204 and not read back, and
        # the write after a restart dropped the whole comparison; held alone, its object was replaced by the number in its text.
        reserved = {"$serde_json::private::RawValue": "123"}
        for held in ({**body, **reserved}, {**body, "later": {"ids": numbers, **reserved}}, {**body, "later": reserved}):
            code, answer = give(server, "r", held)
            assert code == 400 and "`$serde_json::private::RawValue`" in answer["error"]["message"], (code, answer)
        assert request(server.http, "PUT", path, headers, text.replace(b"0.1", b"1e999"))[0] == 400
        check(server)
        server.kill()
    with Server(store, tmp_path / "state", judge=True) as server:
        put(server.endpoint, "r", 0, range(5, 7))
        # A status written while the stream is still open reads rank 0 active with these steps; its clean end is written
        # at the next watchdog pass.
        assert until(lambda: status(store, "r")["ranks"][0]["last_step"] == 6 and status(store, "r")["summary"] == "finished"), \
            server.said()
        check(server)


def nested(depth):
    value = 1
    for _ in range(depth):
        value = [value]
    return value


def test_a_key_nested_too_deep_for_the_status_is_refused_by_name(tmp_path):
    """A status holds a key the server does not read, and `duplicate_batches` in its incidents, one level deeper than the object
    does. The server reads 127 levels of either: one level more was answered 204, and the server could not read its own status."""
    store = tmp_path / "store"
    with Server(store, tmp_path / "state", judge=True) as server:
        finished(server, store, "r")
        for key, value in (("later", nested(126)), ("duplicate_batches", {**DUPLICATES, "x": nested(125)})):
            code, answer = give(server, "r", {**OBJECT, key: value})
            assert code == 400, (key, answer)
            assert f"`{key}`" in answer["error"]["message"], answer
        replica = {"steps": [], "replica_drift": [], "tolerance": 0.1, "x": nested(125)}
        deepest = {"later": nested(125), "duplicate_batches": {**DUPLICATES, "x": nested(124)}, "ranks_compared": [0, 1], "replica": replica}
        assert give(server, "r", deepest) == (204, b"")
    with Server(store, tmp_path / "state", judge=True) as server:
        # Rows after the restart: the status is written again, from the one before it.
        put(server.endpoint, "r", 0, range(5, 7))
        assert until(lambda: status(store, "r")["ranks"][0]["last_step"] == 6), server.said()
        again = status(store, "r")
        assert [rank["last_step"] for rank in again["ranks"]] == [6, 4]
        assert {**{key: again.get(key) for key in OBJECT}, **again.get("cross_rank_unread", {})} == deepest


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
