"""What the real server reads in a records folder (`--records`) that no session of the SDK left as it is: a damaged file,
or one another tool wrote or a person changed. Where the SDK reads the same file (`sink`), the server is held to that."""
import hashlib
import json
import os

from _store_server import Server, get, lines, needs_server, stored, until

pytestmark = needs_server

MIB = 1 << 20


def records(server):
    return get(server, "/v1/status")[1]["records"]


# --- A line too long --------------------------------------------------------------------------------------------------


def peak_mib(tmp_path, run, before):
    """The server's peak resident memory while it reads a file with a hole of 128 MiB (a line of NUL bytes) after `before`."""
    folder, store, highest = tmp_path / run / "rec", tmp_path / run / "store", 0
    folder.mkdir(parents=True)
    with (folder / f"{run}.rank0.jsonl").open("wb") as out:
        out.write(before.encode())
        out.seek(128 * MIB, os.SEEK_CUR)
        out.write(b"\n" + lines(run, range(1, 6)).encode())

    def read():
        nonlocal highest
        highest = max(highest, server.rss_kib())
        return stored(store, run)[-1:] == [5]

    with Server(store, tmp_path / run / "state", records=folder) as server:
        assert until(read, 120, 0.01)
        assert until(lambda: records(server)["lines_left_out"] == 1)
    ledger = json.loads(next((store / "runs" / run / "rank=0" / "attempt=1" / "ledger").glob("*.json")).read_text())
    assert list(ledger["receipts"]) == [hashlib.sha256(before.encode() or bytes(128 * MIB) + b"\n").hexdigest()]
    return highest // 1024


def test_a_first_line_past_the_cap_is_not_held_in_memory(tmp_path):
    second, first = peak_mib(tmp_path, "second", lines("second", [0])), peak_mib(tmp_path, "first", "")
    assert first < second + 64, f"peak {first} MiB with the line of 128 MiB first, {second} MiB with it second"
