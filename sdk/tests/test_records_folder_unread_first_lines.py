"""A records folder whose rank file begins with lines the server cannot store, and nothing beside it says whose they are: records of
a `schema_version` it does not read, and no beat file. Ingest refuses a batch of such lines alone, as no attempt is known to count
them under. The reader leaves such lines out, counted (`lines_left_out`), and reads on; those it sends with a line that is taken are
dropped and counted under that line's attempt (`dropped_rows`). Before Dec 22, 2026 it took the refusal for one that passes and tried
the first line again for ever, so the lines after them were never stored. With a beat file or an end marker that names their attempt
every one of them is dropped and counted under it, by its reason."""
import json

import pytest

from _row_stream import Server, needs_server, until
from _store_server import beat, end_marker

pytestmark = needs_server


def lines(version, steps, attempt=1):
    return "".join(json.dumps({"schema_version": version, "run_id": "r", "rank": 0, "attempt": attempt, "step": step, "ts": float(step),
                               "grad_norm": 1.0}) + "\n" for step in steps)


@pytest.mark.parametrize("unread, beside", [(1, "beat"), (120, "beat"), (1, "end"), (120, "end")])
def test_lines_of_an_unread_version_beside_a_file_of_their_attempt_are_dropped_and_counted_by_reason(tmp_path, unread, beside):
    """A newer SDK's folder, live with its beat file or finished with its end marker alone. 120 lines are more than one batch of the
    reader's 50."""
    folder = tmp_path / "records"
    folder.mkdir()
    records = folder / "r.rank0.jsonl"
    records.write_text(lines(3, range(unread)))
    if beside == "beat":
        beat(folder, "r")
    else:
        end_marker(folder, "r", records.stat().st_size)
    with Server(tmp_path, "--flush-seconds", 0.2, "--watchdog-seconds", 0.2, records=folder) as server:
        def rank():
            return ((server.status("r") or {}).get("ranks") or [{}])[0]

        until(lambda: rank().get("lines_left_out", 0) + rank().get("dropped_rows", 0) >= unread, 60)
        entry = rank()
        told = {key: entry.get(key) for key in ("dropped_rows", "dropped_row_keys", "lines_left_out")}
        assert told == {"dropped_rows": unread, "dropped_row_keys": {"unsupported_schema_version": unread}, "lines_left_out": None}
        assert "of a schema_version this server does not read" in server.said()
        # A beat is its process's claim to the rank. An end marker beside lines of which none is stored says whose they
        # are and no more: their attempt gets no place in the rank's order, and the rank is not ended by it.
        assert (server.store / "runs/r/rank=0/attempts.json").exists() == (beside == "beat")
        if beside == "end":
            assert (entry["attempt"], entry["state"], entry.get("ended"), server.stored("r")) == (0, "active", None, [])


@pytest.mark.parametrize("unread, beside", [(5, None), (120, None), (5, 2)])
def test_lines_of_an_unread_version_do_not_hold_up_the_lines_after_them(tmp_path, unread, beside):
    """`beside`: the attempt of the beat file, a later session's than the first line's, which says nothing of whose the first are."""
    folder = tmp_path / "records"
    folder.mkdir()
    records = folder / "r.rank0.jsonl"
    records.write_text(lines(3, range(unread)))
    if beside:
        beat(folder, "r", attempt=beside)
    with Server(tmp_path, "--flush-seconds", 0.2, "--watchdog-seconds", 0.2, records=folder) as server:
        assert until(lambda: "r.rank0.jsonl" in server.said())
        assert server.stored("r") == []
        with records.open("a") as more:
            more.write(lines(1, range(unread, unread + 5), beside or 1))
        until(lambda: server.stored("r"), 60)
        told = [line for line in server.said().splitlines() if "does not take its rows" in line]
        assert server.stored("r") == list(range(unread, unread + 5)), f"steps stored after 60 s; the server said: {told[:1]}"

        def counted():
            rank = ((server.status("r") or {}).get("ranks") or [{}])[0]
            return rank.get("lines_left_out", 0) + rank.get("dropped_rows", 0)

        assert until(lambda: counted() == unread), f"{counted()} of the {unread} lines are counted"
        assert not (server.store / "runs/r/rank=0/attempt=0").exists()


def test_lines_of_an_unread_version_appended_while_the_server_was_stopped_are_counted_by_reason_too(tmp_path):
    """A server started again reads on from its saved offset, past the file's first line: the lines appended since, of the same
    attempt and beside its end marker written anew, are dropped and counted by reason as the ones before them were, each once."""
    folder = tmp_path / "records"
    folder.mkdir()
    records = folder / "r.rank0.jsonl"
    offset = tmp_path / "store/folder/r.rank0.jsonl.json"
    options = ("--flush-seconds", 0.2, "--watchdog-seconds", 0.2)

    def told(server):
        entry = ((server.status("r") or {}).get("ranks") or [{}])[0]
        return ({key: entry.get(key) for key in ("dropped_rows", "dropped_row_keys", "lines_left_out")},
                (entry.get("attempt"), entry.get("state"), entry.get("ended"), server.stored("r")),
                (server.store / "runs/r/rank=0/attempts.json").exists())

    def read_through():
        return offset.exists() and json.loads(offset.read_text()).get("offset") == records.stat().st_size

    def counted(count):
        return ({"dropped_rows": count, "dropped_row_keys": {"unsupported_schema_version": count}, "lines_left_out": None},
                (0, "active", None, []), False)

    records.write_text(lines(3, range(3), attempt=48))
    end_marker(folder, "r", records.stat().st_size, attempt=48)
    with Server(tmp_path, *options, records=folder) as server:
        assert until(read_through, 60)
        assert until(lambda: told(server) == counted(3)), told(server)
    with records.open("a") as more:
        more.write(lines(3, range(3, 123), attempt=48))
    end_marker(folder, "r", records.stat().st_size, attempt=48)
    with Server(tmp_path, *options, records=folder) as server:
        assert until(read_through, 60)
        assert until(lambda: told(server) == counted(123)), told(server)
