"""A server can have setup history that the current machine has never seen."""

import json
from datetime import datetime

import pytest

from tensorquill import manifest
from test_run_manifest import real_server, streamed


def test_two_rank_zero_starts_from_separate_folders_keep_the_first_setup(toy_moe, tmp_path, monkeypatch):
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


def _folder_manifest(folder, run_id, starts, keys):
    """A folder's manifest after `starts`, (value, second) each, as the local writer keeps it under its
    byte budget. `keys` settings of about 400 bytes make a group; a value of 9 makes a small one."""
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
