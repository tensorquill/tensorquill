"""What the real server reads in a records folder (`--records`) that no session of the SDK left as it is: a damaged file,
or one another tool wrote or a person changed. Where the SDK reads the same file (`sink`), the server is held to that."""
import hashlib
import json
import os
import struct

import pytest

from _store_server import Server, end_marker, get, lines, needs_server, rank_of, status, stored, until
from tensorquill import sink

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


# --- The end marker and the stop notice -------------------------------------------------------------------------------


def notice(size, **fields):
    return {"marker": "tensorquill_capture_stopped", "version": 1, "run_id": "r", "rank": 0, "attempt": 1, "records_bytes": size,
            "reason": "sink_error", **fields}


def test_an_end_is_read_as_the_sdk_reads_it(tmp_path):
    """Python's `json` reads `NaN`, a number past every float and half of a surrogate pair, in a key no reader has a use for
    or in the exception's name; it is refused what is no JSON, no UTF-8 or nested more than 100 deep."""
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    odd = {"plain": "", "nan": ', "x": NaN', "infinity": ', "x": [-Infinity]', "past_every_float": ', "x": 1e400',
           "half_a_pair": ', "x": "\\ud800"', "half_a_pair_in_the_name": ', "exception": "\\ud800"', "not_json": ', "x": nan',
           "no_utf8": ', "x": "\udcff"', "too_deep": ', "x": ' + "[" * 100 + "]" * 100}
    for kind in ("end", "stop"):
        for name, more in odd.items():
            path = folder / f"{kind}_{name}.rank0.jsonl"
            path.write_text(lines(f"{kind}_{name}", range(3)))
            size = path.stat().st_size
            said = notice(size, step=2) if kind == "stop" else {
                "marker": "tensorquill_run_end", "version": 1, "attempt": 1, "closed_at": 1.0, "records_bytes": size, "outcome": "raised"}
            text = json.dumps(said)[:-1] + more + "}"
            path.with_name(f"{kind}_{name}.rank0.{kind}.json").write_bytes(text.encode("utf-8", "surrogateescape"))
    runs = [f"{kind}_{name}" for kind in ("end", "stop") for name in odd]
    word = {"closed": "finished", "capture_stopped": "capture_stopped"}
    sdk = {run: word.get(sink.read_end_marker(folder / f"{run}.rank0.jsonl")["state"], "active") for run in runs}
    assert list(sdk.values()) == ["finished"] * 6 + ["active"] * 3 + ["capture_stopped"] * 6 + ["active"] * 3

    def server():
        return {run: rank_of(store, run)["state"] for run in runs}

    with Server(store, tmp_path / "state", records=folder):
        assert until(lambda: all(len(stored(store, run)) == 3 for run in runs) and server())
        until(lambda: server() == sdk, 30)
        found = server()
    differ = {run: (sdk[run], found[run]) for run in runs if sdk[run] != found[run]}
    assert not differ, f"the SDK's word and the server's: {differ}"


def test_a_stop_notice_with_no_step_to_read_is_not_said_to_be_before_any_step(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    steps = {"none_committed": {"step": None}, "missing": {}, "text": {"step": "2"}, "fraction": {"step": 2.5}, "below_zero": {"step": -1}}
    for run, fields in steps.items():
        path = folder / f"{run}.rank0.jsonl"
        path.write_text(lines(run, range(3)))
        path.with_name(f"{run}.rank0.stop.json").write_text(json.dumps(notice(path.stat().st_size, **fields)))
    with Server(store, tmp_path / "state", records=folder):
        assert until(lambda: all(rank_of(store, run)["state"] == "capture_stopped" for run in steps))
        for run in steps:
            rank = rank_of(store, run)
            read = "step" in sink.read_end_marker(folder / f"{run}.rank0.jsonl")
            assert ("step" in rank["capture_stopped"], "step" in rank["ended"]) == (read, read), f"{run}: {rank}"
            why = next(reason["detail"] for reason in status(store, run)["run_state"]["reasons"] if reason["code"] == "capture_stopped")
            assert ("before committing any step" in why) == read == (run == "none_committed"), f"{run}: {why}"


# --- A file it may not open -------------------------------------------------------------------------------------------


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root opens any file")
def test_a_records_file_that_cannot_be_opened_is_shown_with_why(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    for run in ("never_opened", "read_before", "taken_away"):
        path = folder / f"{run}.rank0.jsonl"
        path.write_text(lines(run, range(3)))
        end_marker(folder, run, path.stat().st_size)
    (folder / "never_opened.rank0.jsonl").chmod(0)

    def behind():
        return {entry["run_id"]: entry["problem"] for entry in records(server)["behind"]}

    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: records(server)["caught_up"] == 2)
        (folder / "read_before.rank0.jsonl").chmod(0)
        (folder / "taken_away.rank0.jsonl").unlink()
        assert until(lambda: server.said().count("cannot be read (") == 3)
        until(lambda: len(behind()) == 2, 20)
        found = behind()
        assert set(found) == {"never_opened", "read_before"} and all(why and "Permission denied" in why for why in found.values()), \
            f"behind {found}, listed {records(server)['listed_first']}"
        for run in found:
            (folder / f"{run}.rank0.jsonl").chmod(0o644)
        until(lambda: not behind() and stored(store, "never_opened"), 30)
        assert (behind(), stored(store, "never_opened")) == ({}, [0, 1, 2])


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root opens any file")
def test_a_file_that_cannot_be_opened_when_the_server_starts_again_goes_on_from_its_saved_offset(tmp_path):
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    path = folder / "r.rank0.jsonl"
    path.write_text(lines("r", range(3)))
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: records(server)["bytes_stored"] == path.stat().st_size)
    path.chmod(0)
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: "cannot be read (" in server.said())
        path.chmod(0o644)
        with path.open("a") as out:
            out.write(lines("r", [3]))
        assert until(lambda: records(server)["bytes_stored"] == path.stat().st_size and stored(store, "r")[-1] == 3, 30)
        rank = rank_of(store, "r")
    assert stored(store, "r") == [0, 1, 2, 3]
    assert "rows_not_newer" not in rank, f"the lines stored before were sent again: {rank}"


# --- The gzip form ----------------------------------------------------------------------------------------------------


def test_a_gzip_header_s_extra_field_is_passed_over_as_the_sdk_passes_over_it(tmp_path):
    """What an extra field holds says nothing of where the member's data starts, and only in the sink's own header does it
    say the member's length."""
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    length = struct.pack("<I", 20)
    extras = {"the_field_s_length_one_more": b"TQ\x05\x00" + length, "another_field_past_the_end": b"AB\xff\x00" + length,
              "one_byte": b"T", "another_length_after_a_field": b"AB\x00\x00TQ\x04\x00" + length}
    for run, extra in extras.items():
        first = sink.gzip_member(lines(run, range(3)).encode())
        first = first[:10] + struct.pack("<H", len(extra)) + extra + first[20:]
        path = folder / f"{run}.rank0.jsonl.gz"
        path.write_bytes(first + sink.gzip_member(lines(run, range(3, 5)).encode()))
        assert sink.read_records(path) == (lines(run, range(5)).encode(), 0)
    with Server(store, tmp_path / "state", records=folder) as server:
        assert until(lambda: records(server)["caught_up"] == len(extras))
        until(lambda: all(len(stored(store, run)) == 5 for run in extras), 30)
        found = {run: (stored(store, run), rank_of(store, run).get("lines_skipped", 0)) for run in extras}
    assert found == {run: ([0, 1, 2, 3, 4], 0) for run in extras}
