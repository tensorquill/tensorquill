"""A server can have setup history that the current machine has never seen."""

import json
from datetime import datetime

import pytest

from tensorquill import manifest
from test_run_manifest import real_server, streamed


def test_two_rank_zero_starts_from_separate_folders_keep_the_first_setup(toy_moe, tmp_path, monkeypatch):
    # As a build without the start identity writes its folders: the server counts each start by the time its
    # settings were read, and keeps the newest such reading it has counted.
    monkeypatch.setattr(manifest, "_mark_start", lambda earlier, document: None)
    store = tmp_path / "store"
    saved = store / "runs/move/run.json"
    server = real_server(store)
    starts = []
    try:
        for day, device in ((1, "first"), (2, "second")):
            class Clock(datetime):
                @classmethod
                def now(cls, tz):
                    return cls(2026, 1, day, tzinfo=tz)

            monkeypatch.setattr(manifest, "datetime", Clock)
            monkeypatch.setattr(manifest, "hardware_block", lambda *a, **k: {"accelerator": {"value": device}})
            monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", str(day))
            folder = tmp_path / device
            streamed(toy_moe, folder, monkeypatch, server.endpoint, "move", start_step=(day - 1) * 10,
                     name=device, config={"seed": 22063635845461458547828473732655931989 + day})
            raw = (folder / "local/move.run.json").read_bytes()
            assert len(raw) <= 60_000
            current = json.loads(raw)
            assert "earlier_attempts" not in current and "earlier_starts" not in current["numerical_settings"]
            starts.append(current)
            if day == 1:
                assert json.loads(saved.read_bytes()) == {**current, "unidentified_read_at_utc": "2026-01-01T00:00:00Z"}
    finally:
        assert server.terminate() == 0

    first, second = starts
    result = json.loads(saved.read_bytes())
    assert result.pop("unidentified_read_at_utc") == "2026-01-02T00:00:00Z"
    assert result["name"] == "second" and result["hardware"] == second["hardware"]
    assert result["config"] == {"seed": 22063635845461458547828473732655931991}
    settings = result["numerical_settings"]
    assert settings["settings"] == second["numerical_settings"]["settings"]
    assert (result["created_at"], settings.get("earlier_starts"), result.get("earlier_attempts")) == (
        "2026-01-01T00:00:00Z",
        [{key: first["numerical_settings"][key] for key in ("read_at_utc", "starts", "settings")}],
        [{key: first[key] for key in ("sdk_version", "torch_version", "python_version", "world_size",
                                      "pinned_flush", "hardware")}],
    )
    # A local writer that saw both starts must agree with the store.
    together = tmp_path / "together/move.run.json"
    for start in starts:
        assert manifest.write_manifest(together, start)
    assert json.dumps(result, sort_keys=True) == json.dumps(json.loads(together.read_bytes()), sort_keys=True)


def test_two_starts_of_one_folder_are_two_when_the_first_manifest_cannot_be_read_back(toy_moe, tmp_path, monkeypatch):
    """Two starts of one run folder against the server. At the first, the manifest file cannot be read
    again once it is written. The sender still gets the document that was written, with the folder's token,
    so the store counts the folder by its number: two starts, and no reading counted."""
    store = tmp_path / "store"
    saved = store / "runs/twice/run.json"
    server = real_server(store)
    try:
        real = manifest.read_manifest
        with monkeypatch.context() as patch:
            patch.setattr(manifest, "read_manifest", lambda path: None if path.exists() else real(path))
            streamed(toy_moe, tmp_path, monkeypatch, server.endpoint, "twice")
        local = json.loads((tmp_path / "local/twice.run.json").read_bytes())
        assert local["numerical_settings"]["origin_start"] == 1
        assert json.loads(saved.read_bytes()) == local
        streamed(toy_moe, tmp_path, monkeypatch, server.endpoint, "twice", start_step=10)
        local = json.loads((tmp_path / "local/twice.run.json").read_bytes())
        assert local["numerical_settings"]["origin_start"] == 2
    finally:
        assert server.terminate() == 0
    document = json.loads(saved.read_bytes())
    block = document["numerical_settings"]
    assert sum(group["starts"] for group in [*block.get("earlier_starts", []), block]) == 2
    assert "unidentified_read_at_utc" not in document


def _server(store):
    """The binary alone on `store`, each row written as it arrives."""
    pytest.importorskip("pyarrow.flight")
    import test_flight_e2e as e2e

    if e2e.BINARY is None:
        pytest.skip("tensorquill-server is not built")
    return e2e.Server(store, 0, "--flush-steps", "1")


def _folder_manifest(folder, run_id, starts, keys, identified=False):
    """A folder's manifest after `starts`, (value, second) each, as the local writer keeps it under its
    byte budget. `keys` settings of about 400 bytes make a group; a value of 9 makes a small one. The copy
    returned is the one to send: without the start identity, so that the server counts it by the time its
    settings were read, unless `identified`."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run_id}.run.json"
    for value, second in starts:
        when = f"2026-01-01T00:00:{second:02d}Z"
        settings = {f"mode.{i}": {"value": str(value) * 190, "warning": "w" * 190} for i in range(keys)}
        if value == 9:
            settings = {"mode.0": {"value": "9"}}
        assert manifest.write_manifest(path, {"run_id": run_id, "created_at": when, "numerical_settings": {
            "read_at_utc": when, "read_at": "init", "starts": 1, "settings": settings}})
    document = json.loads(path.read_bytes())
    assert manifest.manifest_to_send(document) == (document, None)
    assert len(json.dumps(document["numerical_settings"], separators=(",", ":")).encode()) <= 16_384
    block = document["numerical_settings"]
    assert len(block["origin"]) == 32 and block["origin_start"] >= len(starts)
    if not identified:
        del block["origin"], block["origin_start"]
    return document


def _groups(document):
    """Each shown group as (first character of the value, second of its reading, starts), then the omissions."""
    block = document["numerical_settings"]
    shown = [*block.get("earlier_starts", []), block]
    return ([(group["settings"]["mode.0"]["value"][0], int(group["read_at_utc"][17:19]), group["starts"])
             for group in shown], block.get("earlier_starts_left_out", 0))


def _deliver(server, store, folder, run_id, attempt, document, replay=False, absent=False):
    """One live sender's row with its manifest. Returns what identifies the stored file and its bytes; with
    `absent`, the row is stored and the store holds no manifest of the run."""
    from tensorquill.flight import FlightSender

    folder.mkdir(parents=True)
    rows = folder / f"{run_id}.rank0.jsonl"
    rows.write_text(json.dumps({"schema_version": 1, "run_id": run_id, "rank": 0, "attempt": attempt, "step": 0,
                                "ts": 10.0, "grad_norm": 1.0}) + "\n")
    sender = FlightSender(rows, server.endpoint, run_id, 0, manifest=document, world_size=1, await_attempt=True,
                          sends_end=True)
    sender.attempt = attempt
    assert sender.close(20), sender.last_error
    assert sender.acked_offset == rows.stat().st_size
    assert sender.verdicts["replayed" if replay else "stored"] == 1
    saved = store / "runs" / run_id / "run.json"
    if absent:
        assert not saved.exists()
        return None
    return saved.stat().st_ino, saved.stat().st_mtime_ns, saved.read_bytes()


def test_an_identified_folder_is_counted_once_over_starts_the_server_never_saw(tmp_path):
    """A folder marks each start it records. The server counts the starts it has not counted of that folder,
    whoever delivers the document, and the store of one folder stays that folder's own document."""
    store, run_id, folder = tmp_path / "store", "alone", tmp_path / "folder"
    saved = store / "runs" / run_id / "run.json"
    server = _server(store)
    try:
        first = _folder_manifest(folder, run_id, [("X", 1)], keys=1, identified=True)
        assert _deliver(server, store, tmp_path / "rows-0", run_id, 910, first)[2] == (folder / f"{run_id}.run.json").read_bytes()
        # Two starts never reach the server. The fourth start's document brings all three.
        fourth = _folder_manifest(folder, run_id, [("X", 2), ("Y", 3), ("Y", 4)], keys=1, identified=True)
        assert fourth["numerical_settings"]["origin_start"] == 4
        stored = _deliver(server, store, tmp_path / "rows-1", run_id, 132, fourth)
        assert _groups(json.loads(stored[2])) == ([("X", 1, 2), ("Y", 3, 2)], 0)
        assert stored[2] == (folder / f"{run_id}.run.json").read_bytes() and b"origin_starts" not in stored[2]
        # The first start's document from a new sender is no news: not a byte of the store changes.
        assert _deliver(server, store, tmp_path / "rows-2", run_id, 577, first) == stored
        assert _deliver(server, store, tmp_path / "rows-3", run_id, 577, fourth, replay=True) == stored
        # The same document from another new sender is the same four starts.
        assert _deliver(server, store, tmp_path / "rows-4", run_id, 244, fourth) == stored
    finally:
        assert server.terminate() == 0
    server = _server(store)
    try:
        assert _deliver(server, store, tmp_path / "rows-5", run_id, 244, fourth, replay=True) == stored
        assert _deliver(server, store, tmp_path / "rows-6", run_id, 803, first) == stored
        fifth = _folder_manifest(folder, run_id, [("X", 5)], keys=1, identified=True)
        stored = _deliver(server, store, tmp_path / "rows-7", run_id, 361, fifth)
        assert _groups(json.loads(stored[2])) == ([("X", 1, 2), ("Y", 3, 2), ("X", 5, 1)], 0)
        assert saved.read_bytes() == (folder / f"{run_id}.run.json").read_bytes()
        # Only the server writes the table of counted starts: one that arrives is dropped, at the first
        # manifest of a run and at a later one, and a number it claims counts for nothing.
        claimed = [{"origin": fifth["numerical_settings"]["origin"], "origin_start": 99, "history": "0123456789abcdef"}]
        forged = _folder_manifest(tmp_path / "forged", "forged", [("X", 1)], keys=1, identified=True)
        assert manifest.manifest_to_send({**forged, "origin_starts": claimed})[0]["origin_starts"] == claimed
        first = _deliver(server, store, tmp_path / "rows-8", "forged", 910, {**forged, "origin_starts": claimed})
        assert json.loads(first[2]) == forged
        forged = _folder_manifest(tmp_path / "forged", "forged", [("X", 2)], keys=1, identified=True)
        claimed[0]["origin"] = forged["numerical_settings"]["origin"]
        second = _deliver(server, store, tmp_path / "rows-9", "forged", 132, {**forged, "origin_starts": claimed})
        assert json.loads(second[2]) == forged and _groups(forged) == ([("X", 1, 2)], 0)
    finally:
        assert server.terminate() == 0


def test_two_identified_folders_show_exactly_the_starts_that_happened(tmp_path):
    """Two folders take turns, with starts the server never saw and a server restart before any one
    delivery. After every delivery the store shows each start it was told of once, and at the end every
    start that happened."""
    # Each start: its folder, its settings and whether it is sent.
    history = (("b", "Y", True), ("b", "X", True), ("a", "Y", False), ("b", "X", True), ("a", "X", True),
               ("a", "X", False), ("b", "X", True), ("a", "Z", True))
    attempts = (910, 132, 577, 244, 803, 361, 695, 428)
    for restart_at in (None, *(index for index, start in enumerate(history) if start[2] and index)):
        root, run_id = tmp_path / f"restart-{restart_at}", f"turns-{restart_at}"
        store = root / "store"
        told, pending = {}, {"a": [], "b": []}
        server = _server(store)
        try:
            for index, (folder, value, sent) in enumerate(history):
                document = _folder_manifest(root / folder, run_id, [(value, index + 1)], keys=1, identified=True)
                pending[folder].append(value)
                if not sent:
                    continue
                if index == restart_at:
                    assert server.terminate() == 0
                    server = _server(store)
                for seen in pending[folder]:
                    told[seen] = told.get(seen, 0) + 1
                pending[folder].clear()
                stored = _deliver(server, store, root / f"rows-{index}", run_id, attempts[index], document)
                groups, left_out = _groups(json.loads(stored[2]))
                shown = {}
                for seen, _, starts in groups:
                    shown[seen] = shown.get(seen, 0) + starts
                assert (shown, left_out) == (told, 0), (restart_at, index, groups)
            assert groups == [("Y", 1, 1), ("X", 2, 2), ("Y", 3, 1), ("X", 5, 3), ("Z", 8, 1)], restart_at
            assert told == {"Y": 2, "X": 5, "Z": 1}
            counted = json.loads(stored[2])["origin_starts"]
            assert [row["origin_start"] for row in counted] == [4, 4] and len({row["origin"] for row in counted}) == 2
            assert "origin" not in json.loads(stored[2])["numerical_settings"]
            assert _deliver(server, store, root / "rows-warm", run_id, attempts[-1], document, replay=True) == stored
        finally:
            assert server.terminate() == 0
        server = _server(store)
        try:
            assert _deliver(server, store, root / "rows-cold", run_id, attempts[-1], document, replay=True) == stored
        finally:
            assert server.terminate() == 0


def test_a_folder_the_server_reads_itself_is_counted_as_the_folder_it_is(tmp_path):
    """The server's own reading of a folder carries the start identity as the folder has it, so the same
    starts on a stream afterwards are a repeat and not three more."""
    import signal
    import subprocess
    import time

    store, run_id, folder = tmp_path / "store", "read", tmp_path / "folder"
    saved = store / "runs" / run_id / "run.json"
    _server(store).terminate()
    import test_flight_e2e as e2e

    document = _folder_manifest(folder, run_id, [("X", 1), ("X", 2), ("Y", 3)], keys=1, identified=True)
    (folder / f"{run_id}.rank0.jsonl").write_text(json.dumps({
        "schema_version": 1, "run_id": run_id, "rank": 0, "attempt": 910, "step": 0, "ts": 10.0, "grad_norm": 1.0}) + "\n")
    reader = subprocess.Popen([str(e2e.BINARY), "--records", str(folder), "--store", str(store), "--flush-steps", "1",
                               "--flush-seconds", "0.2"], stdout=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 30
        while not saved.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        reader.send_signal(signal.SIGTERM)
        assert reader.wait(20) == 0
    held = json.loads(saved.read_bytes())
    assert held == document and held["numerical_settings"]["origin_start"] == 3
    before = (saved.stat().st_ino, saved.stat().st_mtime_ns, saved.read_bytes())
    server = _server(store)
    try:
        assert _deliver(server, store, tmp_path / "rows", run_id, 132, document) == before
        assert _groups(json.loads(saved.read_bytes())) == ([("X", 1, 2), ("Y", 3, 1)], 0)
    finally:
        assert server.terminate() == 0


def test_identified_folders_that_left_groups_out_are_counted_once(tmp_path):
    """A folder under its byte budget shows fewer groups than it recorded. Its start number still says how
    many of its starts are new, and a start in a group it left out adds to the count of groups left out."""
    store = tmp_path / "store"
    server = _server(store)
    try:
        # One folder leaves a group out between two it shows, and the store holds another folder's
        # start of the later settings.
        sent = []
        for folder, value, second, live in (("p", 9, 1, True), ("q", 2, 2, True), ("r", 4, 3, True),
                                            ("q", 3, 4, False), ("q", 4, 5, False), ("q", 5, 6, True)):
            document = _folder_manifest(tmp_path / folder, "omitted", [(value, second)], keys=10, identified=True)
            if live:
                sent.append(document)
        assert _groups(sent[-1]) == ([("2", 2, 1), ("4", 5, 1), ("5", 6, 1)], 1)
        for index, attempt in enumerate((910, 132, 715, 401)):
            stored = _deliver(server, store, tmp_path / f"rows-{index}", "omitted", attempt, sent[index])
        # The group after the one it left out is its own visit to those settings, not the other folder's.
        # Five groups of this size do not fit the store's budget for the block: it leaves one more out.
        assert _groups(json.loads(stored[2])) == ([("9", 1, 1), ("4", 3, 1), ("4", 5, 1), ("5", 6, 1)], 2)
        assert _deliver(server, store, tmp_path / "rows-4", "omitted", 401, sent[-1], replay=True) == stored
        # A folder that shows its current group and a count alone, then an equal start of its own.
        held = _folder_manifest(tmp_path / "bare", "bare", [(3, 1), (7, 2)], keys=20, identified=True)
        assert _groups(held) == ([("7", 2, 1)], 1)
        first = _deliver(server, store, tmp_path / "rows-5", "bare", 910, held)
        assert _groups(json.loads(first[2])) == ([("7", 2, 1)], 1)
        again = _folder_manifest(tmp_path / "bare", "bare", [(7, 3)], keys=20, identified=True)
        own = _deliver(server, store, tmp_path / "rows-6", "bare", 132, again)
        assert _groups(json.loads(own[2])) == ([("7", 2, 2)], 1) and json.loads(own[2]) == again
        # Another folder's equal start joins the group as well, and is counted once.
        other = _folder_manifest(tmp_path / "other", "bare", [(7, 4)], keys=20, identified=True)
        joined = _deliver(server, store, tmp_path / "rows-7", "bare", 577, other)
        assert _groups(json.loads(joined[2])) == ([("7", 2, 3)], 1)
        assert _deliver(server, store, tmp_path / "rows-8", "bare", 244, again) == joined
    finally:
        assert server.terminate() == 0
    server = _server(store)
    try:
        assert _deliver(server, store, tmp_path / "rows-9", "omitted", 401, sent[-1], replay=True) == stored
        assert _deliver(server, store, tmp_path / "rows-10", "bare", 577, other, replay=True) == joined
    finally:
        assert server.terminate() == 0


def test_one_folder_that_left_a_group_out_is_shown_as_the_folder_shows_itself(tmp_path):
    """One folder whose first two groups do not fit together under the byte budget shows the second alone
    behind a count, then as its only earlier group beside that count. That is one group left out, on
    whichever side of the group shown, so the store is the folder's own history after every start,
    across a server restart, and a repeat changes no byte."""
    store, run_id, folder = tmp_path / "store", "one-folder", tmp_path / "folder"
    # Each start: its settings, how many of them, and whether the server restarts first.
    history = (("1", 21, False), ("2", 19, False), (9, 1, False), ("4", 1, False), ("4", 1, True))
    attempts = (910, 132, 577, 244, 803)
    shown = []
    server = _server(store)
    try:
        for index, (value, keys, cold) in enumerate(history):
            document = _folder_manifest(folder, run_id, [(value, index + 1)], keys, identified=True)
            if cold:
                assert server.terminate() == 0
                server = _server(store)
            stored = _deliver(server, store, tmp_path / f"rows-{index}", run_id, attempts[index], document)
            shown.append(_groups(document))
            assert _groups(json.loads(stored[2])) == shown[-1]
        assert shown[1:] == [([("2", 2, 1)], 1), ([("2", 2, 1), ("9", 3, 1)], 1),
                             ([("2", 2, 1), ("9", 3, 1), ("4", 4, 1)], 1),
                             ([("2", 2, 1), ("9", 3, 1), ("4", 4, 2)], 1)]
        assert _deliver(server, store, tmp_path / "rows-warm", run_id, attempts[-1], document, replay=True) == stored
    finally:
        assert server.terminate() == 0
    server = _server(store)
    try:
        assert _deliver(server, store, tmp_path / "rows-cold", run_id, attempts[-1], document, replay=True) == stored
    finally:
        assert server.terminate() == 0


def test_a_token_younger_than_the_history_beside_it_counts_no_start_twice(tmp_path):
    """A folder that showed two starts without the start identity and then recorded ten under a token
    sends a number that does not cover the history beside it. Such a number cannot say which starts are
    new: the manifest changes no byte of `run.json`, and no start of that token is recorded."""
    store, run_id, folder = tmp_path / "store", "late-token", tmp_path / "folder"
    server = _server(store)
    try:
        first = _folder_manifest(folder, run_id, [("X", 1), ("X", 2)], keys=1)
        stored = _deliver(server, store, tmp_path / "rows-0", run_id, 910, first)
        later = _folder_manifest(folder, run_id, [("YZ"[second % 2], second) for second in range(3, 13)], keys=1,
                                 identified=True)
        # As a build wrote it that made the token at the folder's third start: ten starts counted.
        assert later["numerical_settings"]["origin_start"] == 12
        later["numerical_settings"]["origin_start"] = 10
        assert _groups(later) == ([("X", 1, 2), *(("YZ"[second % 2], second, 1) for second in range(5, 13))], 2)
        assert _deliver(server, store, tmp_path / "rows-1", run_id, 132, later) == stored
        document = json.loads(stored[2])
        assert _groups(document) == ([("X", 1, 2)], 0) and "origin_starts" not in document
        assert _deliver(server, store, tmp_path / "rows-warm", run_id, 132, later, replay=True) == stored
    finally:
        assert server.terminate() == 0


def test_a_folder_first_counted_below_its_own_account_is_never_counted_twice(tmp_path):
    """Manifests written by hand: a token whose number is below the starts its block shows. The run's first
    manifest is stored with what it shows and its folder is counted that far. Later numbers below their own
    account change no byte, whatever their reading, and the first number that covers its block adds only
    what lies above the starts already shown. At no step does the store show more starts than that
    number, also after a server restart."""
    store, run_id, token = tmp_path / "store", "by-hand", "ab" * 16

    def written(number, current, earlier=(), left_out=0):
        def group(value, second, starts):
            return {"read_at_utc": f"2026-01-01T00:00:{second:02d}Z", "starts": starts,
                    "settings": {"mode.0": {"value": value}}}
        block = {**group(*current), "read_at": "init", "origin": token, "origin_start": number}
        if earlier:
            block["earlier_starts"] = [group(*entry) for entry in earlier]
        if left_out:
            block["earlier_starts_left_out"] = left_out
        return {"run_id": run_id, "created_at": "2026-01-01T00:00:00Z", "numerical_settings": block}

    def total(document):
        groups, left_out = _groups(document)
        return sum(starts for _, _, starts in groups) + left_out

    short = [written(2, ("X", 1, 2), [("W", 0, 1)]), written(3, ("X", 1, 3), [("W", 0, 1)]),
             written(4, ("Y", 2, 1), [("W", 0, 1), ("X", 1, 3)]), written(6, ("Y", 2, 3), [("W", 0, 1), ("X", 1, 3)])]
    server = _server(store)
    try:
        stored = _deliver(server, store, tmp_path / "rows-0", run_id, 100, written(1, ("X", 1, 1), [("W", 0, 1)]))
        document = json.loads(stored[2])
        assert _groups(document) == ([("W", 0, 1), ("X", 1, 1)], 0)
        assert [(row["origin"], row["origin_start"]) for row in document["origin_starts"]] == [(token, 2)]
        assert "unidentified_read_at_utc" not in document and "origin" not in document["numerical_settings"]
        for index, manifest_ in enumerate(short[:2]):
            assert _deliver(server, store, tmp_path / f"rows-a{index}", run_id, 110 + index, manifest_) == stored
    finally:
        assert server.terminate() == 0
    server = _server(store)
    try:
        for index, manifest_ in enumerate(short[2:]):
            assert _deliver(server, store, tmp_path / f"rows-b{index}", run_id, 120 + index, manifest_) == stored
        covering = written(7, ("Y", 2, 4), left_out=2)
        stored = _deliver(server, store, tmp_path / "rows-7", run_id, 130, covering)
        document = json.loads(stored[2])
        assert total(document) == 7, _groups(document)
        assert [row["origin_start"] for row in document["origin_starts"]] == [7]
        assert _deliver(server, store, tmp_path / "rows-8", run_id, 131, short[3]) == stored
        assert _deliver(server, store, tmp_path / "rows-9", run_id, 132, covering) == stored
    finally:
        assert server.terminate() == 0


def test_a_repeat_of_one_folders_last_manifest_after_another_folders_newer_one_changes_no_byte(tmp_path):
    """Folder A's last manifest arrives again after folder B's newer one, from a sender the server has not
    seen and after a server restart. A sender builds a start's manifest once, so the repeat brings no newer
    fact: the store keeps B's name and config, nothing is added to `earlier_attempts`, and `run.json` is not
    written again."""
    store, run_id = tmp_path / "store", "repeat"
    facts = {"a": {"name": "a", "config": {"lr": 0.1}, "world_size": 1, "python_version": "3.11.1"},
             "b": {"name": "b", "config": {"lr": 0.2}, "world_size": 2, "python_version": "3.12.3"}}
    server = _server(store)
    try:
        a = {**_folder_manifest(tmp_path / "a", run_id, [("X", 1)], keys=1, identified=True), **facts["a"]}
        b = {**_folder_manifest(tmp_path / "b", run_id, [("Y", 2)], keys=1, identified=True), **facts["b"]}
        assert manifest.manifest_to_send(a)[0] == a and manifest.manifest_to_send(b)[0] == b
        _deliver(server, store, tmp_path / "rows-0", run_id, 910, a)
        stored = _deliver(server, store, tmp_path / "rows-1", run_id, 132, b)
        document = json.loads(stored[2])
        assert _groups(document) == ([("X", 1, 1), ("Y", 2, 1)], 0)
        assert (document["name"], document["config"]) == ("b", {"lr": 0.2})
        assert document["earlier_attempts"] == [{"world_size": 1, "python_version": "3.11.1"}]
        assert _deliver(server, store, tmp_path / "rows-2", run_id, 577, a) == stored
        assert _deliver(server, store, tmp_path / "rows-3", run_id, 577, a, replay=True) == stored
    finally:
        assert server.terminate() == 0
    server = _server(store)
    try:
        assert _deliver(server, store, tmp_path / "rows-4", run_id, 244, a) == stored
        assert _deliver(server, store, tmp_path / "rows-5", run_id, 803, b) == stored
    finally:
        assert server.terminate() == 0


@pytest.mark.parametrize("pair", [False, True])
def test_a_first_manifest_with_no_room_for_what_the_server_adds_is_not_stored(tmp_path, monkeypatch, pair):
    """A manifest written by hand of exactly 65,536 bytes, the server's limit (this SDK sends at most
    60,000): settings without the pair, to which the server adds the reading it counts, or with a pair below
    the block's own account, to which it adds the folder's row. The stored form would pass the limit, so the
    manifest is refused as one over the limit is: its row is stored and no `run.json` is written. A smaller
    manifest of the run that comes later is stored as the run's first, and the next start is counted."""
    from tensorquill import flight_sender

    def size(document):
        return len(json.dumps(document, separators=(",", ":"), ensure_ascii=False).encode())

    def sized(document, wanted):
        document = {**document, "config": {"pad": ""}}
        document["config"] = {"pad": "p" * (wanted - size(document))}
        assert size(document) == wanted
        return document

    def start(second, value, **more):
        return {"run_id": "full", "created_at": "2026-01-01T00:00:00Z", "numerical_settings": {
            "read_at": "init", "read_at_utc": f"2026-01-01T00:00:{second:02d}Z", "starts": 1,
            "settings": {"mode.0": {"value": value}}, **more}}

    monkeypatch.setattr(flight_sender, "manifest_to_send", lambda document: (document, None))
    first = start(1, "X", **({"starts": 2, "origin": "ab" * 16, "origin_start": 1} if pair else {}))
    store = tmp_path / "store"
    server = _server(store)
    try:
        _deliver(server, store, tmp_path / "rows-0", "full", 100, sized(first, 65_536), absent=True)
        stored = _deliver(server, store, tmp_path / "rows-1", "full", 101, sized(first, 65_536 - 200))
        document = json.loads(stored[2])
        assert size(document) <= 65_536 and _groups(document) == ([("X", 1, 2 if pair else 1)], 0)
        assert ("origin_starts" in document, "unidentified_read_at_utc" in document) == (pair, not pair)
        later = json.loads(_deliver(server, store, tmp_path / "rows-2", "full", 102, start(9, "Y"))[2])
        assert _groups(later) == ([("X", 1, 2 if pair else 1), ("Y", 9, 1)], 0)
    finally:
        assert server.terminate() == 0


def test_starts_that_keep_no_run_folder_are_counted_once_by_the_time_their_settings_were_read(tmp_path):
    """Three starts of a run that keeps no records file: each sends a fresh settings block with its own
    reading and no start identity. The server adds one start for each reading later than the newest it has
    counted, which it keeps in `unidentified_read_at_utc`. The same manifest again, from its sender, from a
    sender the server has not seen and after a server restart, and the manifest of an older start arriving
    late, change no byte of `run.json`."""
    store, run_id = tmp_path / "store", "streamed"
    starts = [_folder_manifest(tmp_path / f"start-{second}", run_id, [(value, second)], keys=1)
              for second, value in ((1, "X"), (2, "X"), (3, "Y"), (4, "Y"))]
    assert all(_groups(start)[0][0][2] == 1 and "origin" not in start["numerical_settings"] for start in starts)
    shown = []
    server = _server(store)
    try:
        for index, attempt in enumerate((910, 132, 577)):
            stored = _deliver(server, store, tmp_path / f"rows-{index}", run_id, attempt, starts[index])
            document = json.loads(stored[2])
            shown.append((_groups(document), document["unidentified_read_at_utc"][17:19]))
        assert shown == [(([("X", 1, 1)], 0), "01"), (([("X", 1, 2)], 0), "02"),
                         (([("X", 1, 2), ("Y", 3, 1)], 0), "03")]
        assert _deliver(server, store, tmp_path / "rows-3", run_id, 577, starts[2], replay=True) == stored
        assert _deliver(server, store, tmp_path / "rows-4", run_id, 244, starts[2]) == stored
        assert _deliver(server, store, tmp_path / "rows-5", run_id, 803, starts[1]) == stored
    finally:
        assert server.terminate() == 0
    server = _server(store)
    try:
        assert _deliver(server, store, tmp_path / "rows-6", run_id, 803, starts[1], replay=True) == stored
        assert _deliver(server, store, tmp_path / "rows-7", run_id, 361, starts[2]) == stored
        assert _deliver(server, store, tmp_path / "rows-8", run_id, 695, starts[0]) == stored
        after = json.loads(_deliver(server, store, tmp_path / "rows-9", run_id, 428, starts[3])[2])
        assert _groups(after) == ([("X", 1, 2), ("Y", 3, 2)], 0)
        assert after["unidentified_read_at_utc"] == "2026-01-01T00:00:04Z"
    finally:
        assert server.terminate() == 0
