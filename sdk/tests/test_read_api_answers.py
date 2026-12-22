"""What the read API answers for what the real server stored: a rank's end."""
import json

import pytest

from _store_server import Server, catalog_ready, end_marker, get, lines, needs_server, rank_of, until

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
