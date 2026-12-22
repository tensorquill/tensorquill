"""A records folder whose rank file begins with lines the server cannot store, and nothing beside it says whose they are: records of
a `schema_version` it does not read, and no beat file. Ingest refuses a batch of such lines alone, as no attempt is known to count
them under. The reader leaves such lines out, counted (`lines_left_out`), and reads on; those it sends with a line that is taken are
dropped and counted under that line's attempt (`dropped_rows`). Before Dec 22, 2026 it took the refusal for one that passes and tried
the first line again for ever, so the lines after them were never stored."""
import json

import pytest

from _row_stream import Server, needs_server, until

pytestmark = needs_server


def lines(version, steps):
    return "".join(json.dumps({"schema_version": version, "run_id": "r", "rank": 0, "attempt": 1, "step": step, "ts": float(step),
                               "grad_norm": 1.0}) + "\n" for step in steps)


@pytest.mark.parametrize("unread", [5, 120])
def test_lines_of_an_unread_version_do_not_hold_up_the_lines_after_them(tmp_path, unread):
    """120 lines are more than one batch of the reader's 50."""
    folder = tmp_path / "records"
    folder.mkdir()
    records = folder / "r.rank0.jsonl"
    records.write_text(lines(3, range(unread)))
    with Server(tmp_path, "--flush-seconds", 0.2, "--watchdog-seconds", 0.2, records=folder) as server:
        assert until(lambda: "r.rank0.jsonl" in server.said())
        assert server.stored("r") == []
        with records.open("a") as more:
            more.write(lines(1, range(unread, unread + 5)))
        until(lambda: server.stored("r"), 60)
        told = [line for line in server.said().splitlines() if "does not take its rows" in line]
        assert server.stored("r") == list(range(unread, unread + 5)), f"steps stored after 60 s; the server said: {told[:1]}"

        def counted():
            rank = ((server.status("r") or {}).get("ranks") or [{}])[0]
            return rank.get("lines_left_out", 0) + rank.get("dropped_rows", 0)

        assert until(lambda: counted() == unread), f"{counted()} of the {unread} lines are counted"
        assert not (server.store / "runs/r/rank=0/attempt=0").exists()
