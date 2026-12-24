"""A server can have setup history that the current machine has never seen."""

import json
from datetime import datetime

import pytest

from tensorquill import manifest
from test_run_manifest import real_server, streamed


def test_two_rank_zero_starts_from_separate_folders_keep_the_first_setup(toy_moe, tmp_path, monkeypatch):
    # As a build without the start identity writes its folders: the server merges by settings and readings.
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
                assert saved.read_bytes() == raw
    finally:
        assert server.terminate() == 0

    first, second = starts
    result = json.loads(saved.read_bytes())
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
    returned is the one to send: as a build without the start identity writes it, so that the server merges
    by settings and readings, unless `identified`."""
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


def _deliver(server, store, folder, run_id, attempt, document, replay=False):
    """One live sender's row with its manifest. Returns what identifies the stored file and its bytes."""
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
    return saved.stat().st_ino, saved.stat().st_mtime_ns, saved.read_bytes()


def test_a_start_after_a_bare_omission_count_joins_the_current_group(tmp_path):
    """A folder under its byte budget can keep its current settings group and a count of what it left out,
    with no earlier group shown. An equal start after that is one more start of the same group."""
    store = tmp_path / "store"
    # The next delivery: its folder and that folder's starts.
    cases = {"same-instant": ("other", [(7, 2)]), "same-folder": ("first", [(7, 3)]),
             "later-instant": ("other", [(7, 3)])}
    sent, stored = {}, {}
    server = _server(store)
    try:
        for run_id, (folder, more) in cases.items():
            held = _folder_manifest(tmp_path / run_id / "first", run_id, [(3, 1), (7, 2)], keys=20)
            assert _groups(held) == ([("7", 2, 1)], 1) and "earlier_starts" not in held["numerical_settings"]
            sent[run_id] = _folder_manifest(tmp_path / run_id / folder, run_id, more, keys=20)
            first = _deliver(server, store, tmp_path / run_id / "rows-0", run_id, 910, held)
            assert _groups(json.loads(first[2])) == ([("7", 2, 1)], 1)
            stored[run_id] = _deliver(server, store, tmp_path / run_id / "rows-1", run_id, 132, sent[run_id])
            document = json.loads(stored[run_id][2])
            assert _groups(document) == ([("7", 2, 2)], 1), run_id
            assert "earlier_starts" not in document["numerical_settings"], run_id
            again = _deliver(server, store, tmp_path / run_id / "rows-2", run_id, 132, sent[run_id], replay=True)
            assert again == stored[run_id], run_id
    finally:
        assert server.terminate() == 0
    server = _server(store)
    try:
        for run_id in cases:
            again = _deliver(server, store, tmp_path / run_id / "rows-3", run_id, 132, sent[run_id], replay=True)
            assert again == stored[run_id], run_id
    finally:
        assert server.terminate() == 0


def test_a_group_the_sender_left_out_is_counted_once_on_every_delivery(tmp_path):
    """A folder that left one settings group out between two it still shows sends that history to a store
    which holds another folder's start of the later settings. The omitted group is not that start."""
    store, run_id = tmp_path / "store", "omitted"
    events = []
    for folder, value, second, live in (("p", 9, 1, True), ("q", 2, 2, True), ("r", 4, 3, True),
                                        ("q", 3, 4, False), ("q", 4, 5, False), ("q", 5, 6, True)):
        document = _folder_manifest(tmp_path / folder, run_id, [(value, second)], keys=10)
        if live:
            events.append(document)
    assert _groups(events[-1]) == ([("2", 2, 1), ("4", 5, 1), ("5", 6, 1)], 1)
    server = _server(store)
    try:
        for index, attempt in enumerate((910, 132, 715)):
            held = _deliver(server, store, tmp_path / f"rows-{index}", run_id, attempt, events[index])
        assert _groups(json.loads(held[2])) == ([("9", 1, 1), ("2", 2, 1), ("4", 3, 1)], 0)
        stored = _deliver(server, store, tmp_path / "rows-3", run_id, 401, events[3])
        groups, omitted = _groups(json.loads(stored[2]))
        assert omitted == 1, groups
        assert (groups[0][0], groups[-1][0]) == ("9", "5"), groups
        assert [starts for value, _, starts in groups if value == "2"] == [1], groups
        assert sum(starts for value, _, starts in groups if value == "4") == 2, groups
        assert _deliver(server, store, tmp_path / "rows-4", run_id, 401, events[3], replay=True) == stored
    finally:
        assert server.terminate() == 0
    server = _server(store)
    try:
        assert _deliver(server, store, tmp_path / "rows-5", run_id, 401, events[3], replay=True) == stored
    finally:
        assert server.terminate() == 0


def test_a_group_the_store_shows_is_matched_whichever_folder_sent_last(tmp_path):
    """Two folders take turns and leave nothing out. What the server remembers of the last sender is the
    reading of an earlier group, so it proves no start of the current one, and the next sender's groups are
    the ones the store already shows."""
    store, run_id = tmp_path / "store", "turns"
    # Each start: its folder, its settings, whether it is sent, and whether the server restarts first.
    history = (("b", "Y", True, False), ("b", "X", True, False), ("a", "Y", False, False),
               ("b", "X", True, False), ("a", "X", True, False), ("a", "X", False, False),
               ("b", "X", True, True), ("a", "Z", True, False))
    attempts = (910, 132, 577, 244, 803, 361, 695, 428)
    shown = []
    server = _server(store)
    try:
        for index, (folder, value, live, cold) in enumerate(history):
            document = _folder_manifest(tmp_path / folder, run_id, [(value, index + 1)], keys=1)
            if cold:
                assert server.terminate() == 0
                server = _server(store)
            if live:
                stored = _deliver(server, store, tmp_path / f"rows-{index}", run_id, attempts[index], document)
                shown.append(_groups(json.loads(stored[2])))
        assert shown[-2] == ([("Y", 1, 1), ("X", 2, 2), ("Y", 3, 1), ("X", 5, 1)], 0)
        assert shown[-1] == ([("Y", 1, 1), ("X", 2, 2), ("Y", 3, 1), ("X", 5, 2), ("Z", 8, 1)], 0)
        assert _deliver(server, store, tmp_path / "rows-warm", run_id, attempts[-1], document, replay=True) == stored
    finally:
        assert server.terminate() == 0
    server = _server(store)
    try:
        assert _deliver(server, store, tmp_path / "rows-cold", run_id, attempts[-1], document, replay=True) == stored
    finally:
        assert server.terminate() == 0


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


@pytest.mark.parametrize("identified", [False, True])
def test_one_folder_that_left_a_group_out_is_shown_as_the_folder_shows_itself(tmp_path, identified):
    """One folder whose first two groups do not fit together under the byte budget shows the second alone
    behind a count, then as its only earlier group beside that count. That is one group left out, on
    whichever side of the group shown, so the store is the folder's own history after every start, with
    the start identity and without it, across a server restart, and a repeat changes no byte."""
    store, run_id, folder = tmp_path / "store", "one-folder", tmp_path / "folder"
    # Each start: its settings, how many of them, and whether the server restarts first.
    history = (("1", 21, False), ("2", 19, False), (9, 1, False), ("4", 1, False), ("4", 1, True))
    attempts = (910, 132, 577, 244, 803)
    shown = []
    server = _server(store)
    try:
        for index, (value, keys, cold) in enumerate(history):
            document = _folder_manifest(folder, run_id, [(value, index + 1)], keys, identified)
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


def test_a_start_that_joined_the_current_group_stays_counted_beside_the_next_senders_own(tmp_path):
    """Two folders take turns on one running server and leave nothing out. The last sender's start joined
    the store's current group, so the two starts of that group in the next sender's document are beside
    it, and every start that happened is shown."""
    store, run_id = tmp_path / "store", "joined"
    # Each start: its folder, its settings, and whether it is sent.
    history = (("b", "Y", True), ("b", "X", True), ("a", "Y", False), ("b", "X", True), ("a", "X", True),
               ("b", "X", True), ("a", "X", False), ("a", "Z", True))
    attempts = (910, 132, 577, 244, 803, 361, 695, 428)
    shown = []
    server = _server(store)
    try:
        for index, (folder, value, live) in enumerate(history):
            document = _folder_manifest(tmp_path / folder, run_id, [(value, index + 1)], keys=1)
            if live:
                stored = _deliver(server, store, tmp_path / f"rows-{index}", run_id, attempts[index], document)
                shown.append(_groups(json.loads(stored[2])))
        assert shown[-2] == ([("Y", 1, 1), ("X", 2, 2), ("Y", 3, 1), ("X", 5, 2)], 0)
        assert shown[-1] == ([("Y", 1, 1), ("X", 2, 2), ("Y", 3, 1), ("X", 5, 3), ("Z", 8, 1)], 0)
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
    sends a number that does not cover the history beside it. The server merges that manifest by its
    settings: the group it already shows keeps its two starts, the two groups the folder left out are
    counted once, and no start of that token is recorded."""
    store, run_id, folder = tmp_path / "store", "late-token", tmp_path / "folder"
    server = _server(store)
    try:
        first = _folder_manifest(folder, run_id, [("X", 1), ("X", 2)], keys=1)
        _deliver(server, store, tmp_path / "rows-0", run_id, 910, first)
        later = _folder_manifest(folder, run_id, [("YZ"[second % 2], second) for second in range(3, 13)], keys=1,
                                 identified=True)
        # As a build wrote it that made the token at the folder's third start: ten starts counted.
        assert later["numerical_settings"]["origin_start"] == 12
        later["numerical_settings"]["origin_start"] = 10
        shown = _groups(later)
        assert shown == ([("X", 1, 2), *(("YZ"[second % 2], second, 1) for second in range(5, 13))], 2)
        stored = _deliver(server, store, tmp_path / "rows-1", run_id, 132, later)
        document = json.loads(stored[2])
        assert _groups(document) == shown
        assert "origin_starts" not in document and "origin" not in document["numerical_settings"]
        assert _deliver(server, store, tmp_path / "rows-warm", run_id, 132, later, replay=True) == stored
    finally:
        assert server.terminate() == 0


@pytest.mark.parametrize("repeat", ["none", "same-bytes", "another-fact", "after-restart",
                                    "another-fact-after-restart"])
def test_a_repeat_of_a_counted_start_from_a_new_sender_proves_nothing_about_the_next_start(tmp_path, repeat):
    """One folder's manifest, already counted, arrives again from a sender the server has not seen. It adds
    no start, and it is no news of who is sending: the next manifest without the start identity is merged as
    if the repeat had not come. Before, the repeat's sender and reading replaced what the server remembered
    of the last publication, and the other folder's second start was counted as two."""
    store, run_id = tmp_path / "store", f"repeat-{repeat}"
    server = _server(store)
    try:
        first = _folder_manifest(tmp_path / "one", run_id, [("Y", 1)], keys=1, identified=True)
        _deliver(server, store, tmp_path / "rows-0", run_id, 100, first)
        second = _folder_manifest(tmp_path / "two", run_id, [("X", 2)], keys=1)
        stored = _deliver(server, store, tmp_path / "rows-1", run_id, 200, second)
        assert _groups(json.loads(stored[2])) == ([("Y", 1, 1), ("X", 2, 1)], 0)
        if "after-restart" in repeat:
            assert server.terminate() == 0
            server = _server(store)
        if "another-fact" in repeat:
            again = _deliver(server, store, tmp_path / "rows-2", run_id, 300, {**first, "name": "renamed"})
            assert _groups(json.loads(again[2])) == ([("Y", 1, 1), ("X", 2, 1)], 0)
            assert json.loads(again[2])["name"] == "renamed"
        elif repeat != "none":
            assert _deliver(server, store, tmp_path / "rows-2", run_id, 300, first) == stored
        third = _folder_manifest(tmp_path / "two", run_id, [("X", 3)], keys=1)
        after = _deliver(server, store, tmp_path / "rows-3", run_id, 400, third)
        assert _groups(json.loads(after[2])) == ([("Y", 1, 1), ("X", 2, 2)], 0)
    finally:
        assert server.terminate() == 0
