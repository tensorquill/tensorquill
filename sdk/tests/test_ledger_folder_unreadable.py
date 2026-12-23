"""A rank whose ledger folder the server could not read when it took the rank up, on the real server."""
import os

import pytest

import _store_server
from _store_server import Server, needs_server, put, stored, until
from conftest import ProofSource

pytestmark = [
    needs_server,
    pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="requires Unix permissions as a non-root user"),
]


@pytest.mark.parametrize("mode, goes_on", [(0o000, True), (0o311, True), (0o644, False)], ids=["000", "311", "644"])
def test_a_rank_goes_on_once_its_ledger_folder_can_be_listed(tmp_path, monkeypatch, mode, goes_on):
    """A folder that cannot be listed (000, 311) is asked for again at the next batch. One that lists but whose entries cannot be read
    (644) is taken as empty, and the rank is stopped until the server is started again. Nothing is acknowledged meanwhile, and the
    batch sent again is acknowledged once, its row stored once."""
    import pyarrow as pa

    source, store = ProofSource("r", 0), tmp_path / "store"

    def send(server, step):
        """The verdicts of the batch of `step`, at the same bytes of the one source however often it is sent."""
        source.end = 100 * step
        monkeypatch.setitem(_store_server._sources, (server.endpoint, "r", 0), source)
        return put(server.endpoint, "r", 0, [step])[0]["verdicts"]

    with Server(store, tmp_path / "state") as server:
        assert send(server, 0)["stored"] == 1
    folder = store / "runs" / "r" / "rank=0" / "attempt=1" / "ledger"
    whole = folder.stat().st_mode & 0o777
    folder.chmod(mode)
    try:
        with Server(store, tmp_path / "state") as server:
            with pytest.raises(pa.ArrowException):
                send(server, 1)
            folder.chmod(whole)
            if goes_on:
                assert send(server, 1)["stored"] == 1
            else:
                with pytest.raises(pa.ArrowException, match="another server writes the ledger"):
                    send(server, 1)
    finally:
        folder.chmod(whole)
    with Server(store, tmp_path / "state") as server:
        assert send(server, 1)["replayed"] == 1
        assert until(lambda: stored(store, "r") == [0, 1])
