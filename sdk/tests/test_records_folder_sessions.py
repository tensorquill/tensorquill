"""What the real server makes of a records folder (`--records`) whose files change between its looks: a job whose other
ranks left no file, a session started again under its run ID, and a file cut or written again. Where a sender of the same
file says the same thing to the server, `send_file` and `python -m tensorquill send` are held to it as well."""
import json
import os
import signal
import subprocess
import sys

import pytest

from _store_server import Server, beat, end_marker, get, lines, needs_server, rank_of, status, stored, until

pytestmark = needs_server

FIRST, SECOND = 1797917000000, 1797916990000  # the second session started on a clock ten seconds behind the first's


def records(server):
    return get(server, "/v1/status")[1]["records"]


def order(store, run):
    return [entry["attempt"] for entry in json.loads((store / "runs" / run / "rank=0" / "attempts.json").read_text())["attempts"]]


def stop(server):
    """SIGTERM, and the exit waited for: what the server holds is stored."""
    server.process.send_signal(signal.SIGTERM)
    assert server.process.wait(30) == 0, server.said()


# --- The run's manifest -----------------------------------------------------------------------------------------------


def test_ranks_with_no_file_are_missing_from_a_folder_whose_manifest_names_more(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    (folder / "job4.run.json").write_text(json.dumps({"manifest_version": 1, "run_id": "job4", "project": "p", "world_size": 4}))
    for rank in (0, 1):
        path = folder / f"job4.rank{rank}.jsonl"
        path.write_text(lines("job4", range(50), rank=rank))
        beat(folder, "job4", rank=rank)
        end_marker(folder, "job4", path.stat().st_size, rank=rank)
    with Server(store, tmp_path / "state", "--silent-seconds", "3", records=folder):
        assert until(lambda: len(stored(store, "job4", 1)) == 50 and len(status(store, "job4")["ranks"]) == 2)
        until(lambda: status(store, "job4")["missing_ranks"], 20)
        found = status(store, "job4")
    assert (found["world_size"], found["missing_ranks"], found["summary"]) == (4, [2, 3], "degraded"), \
        f"world_size {found['world_size']}, missing_ranks {found['missing_ranks']}, summary {found['summary']}, " \
        f"run_state {found['run_state']}"
