"""What the read API answers for what the real server stored: a rank's end, and a document that is cut short."""
import json

import pytest

from _store_server import (Server, catalog_ready, end_marker, get, judge_put, lines, needs_server, put, rank_of, report, stored, until)

pytestmark = needs_server


@pytest.mark.parametrize("flags", [[], ["--catalog", "off"]], ids=["the catalog", "the store"])
def test_a_ranks_row_gives_its_end_as_the_status_holds_it(tmp_path, flags):
    """Until Dec 22, 2026 `end_state` was read from a key no server writes, so a rank that closed on an exception read `finished` with
    no end."""
    folder, store = tmp_path / "records", tmp_path / "store"
    folder.mkdir()
    for rank in (0, 1):
        (folder / f"r.rank{rank}.jsonl").write_text(lines("r", range(3), rank=rank))
    end_marker(folder, "r", (folder / "r.rank0.jsonl").stat().st_size, outcome="raised", exception="RuntimeError")
    with Server(store, tmp_path / "state", *flags, records=folder) as server:
        if not flags:
            assert catalog_ready(server)
        assert until(lambda: rank_of(store, "r").get("ended") and rank_of(store, "r", 1))
        rows = until(lambda: (lambda ranks: ranks if len(ranks) == 2 and ranks[0]["state"] == "finished" else None)(
            get(server, "/v1/runs/r/ranks")[1]["ranks"]))
    ended = rank_of(store, "r")["ended"]
    assert ended == {"state": "closed", "outcome": "raised", "exception": "RuntimeError"}
    assert rows[0]["end_state"] is not None, f"the status holds {ended}, the row {rows[0]}"
    assert json.loads(rows[0]["end_state"]) == ended
    assert rows[1]["end_state"] is None


@pytest.fixture(scope="module")
def judged(tmp_path_factory):
    """A store of one run with a rank of two attempts, judged with one incident, left by a clean stop."""
    folder = tmp_path_factory.mktemp("judged")
    with Server(folder / "store", folder / "state", judge=True) as server:
        for attempt in (1, 2):
            put(server.endpoint, "r", 0, range(3 * attempt - 3, 3 * attempt), attempt=attempt,
                metadata={"run_manifest": {"run_id": "r", "project": "p", "world_size": 1}})
        assert until(lambda: len(stored(folder / "store", "r")) == 6)
        spike = {"kind": "grad_spike", "class": "anomaly", "step": 4}
        assert judge_put(server, "r", 0, report("r", 0, 2, 5, [spike])) == 204
    assert server.process.returncode == 0
    return folder / "store"


SUMMARIES = ("/v1/runs", "/v1/runs/r", "/v1/runs/r/ranks", "/v1/runs/r/incidents", "/v1/runs/r/ranks/0/series?kind=grad_norm")


@pytest.mark.parametrize("name", ["watchdog.json", "run.json", "rank=0/incidents.json", "rank=0/attempts.json"])
def test_a_document_that_is_cut_short_is_named_in_the_log(judged, tmp_path, name):
    """A summary takes a document that is not JSON as one that is not there, and answers 200. Until Dec 22, 2026 nothing said so: a
    judged run whose report was cut read as one with no incident, and the log was empty."""
    path = judged / "runs" / "r" / name
    whole = path.read_text()
    path.write_text(whole[:-20])
    try:
        with Server(judged, tmp_path / "state", viewer=True) as server:
            codes = [get(server, question)[0] for _ in range(2) for question in SUMMARIES]
            log = server.said()
    finally:
        path.write_text(whole)
    assert codes == [200] * 10, codes
    said = [entry for entry in log.splitlines() if f"runs/r/{name} cannot be read" in entry]
    assert len(said) == 1, f"{name} was cut, every answer is 200, and the log says: {log}"


def test_a_report_that_is_cut_short_is_named_when_the_catalog_is_built(judged, tmp_path):
    path = judged / "runs" / "r" / "rank=0" / "incidents.json"
    whole = path.read_text()
    path.write_text(whole[:-20])
    try:
        with Server(judged, tmp_path / "state") as server:
            assert catalog_ready(server)
            incidents, log = get(server, "/v1/runs/r/incidents"), server.said()
    finally:
        path.write_text(whole)
    assert incidents == (200, {"run_id": "r", "incidents": []})
    assert [entry for entry in log.splitlines() if "the catalog cannot read" in entry and "runs/r/rank=0/incidents.json" in entry], log
