"""A configured loopback reader never gets replaced by the nearby file with the same run ID."""

import json

from _real_server_readers import BINARY, _sent, needs_binary, needs_pyarrow
from _store_server import Server
from tensorquill import mcp_reader
from tensorquill.mcp_source import Source
from test_mcp_access_dispatch import ask
from test_mcp_attempt_series import _row, _scalar, _write
from test_mcp_server import tree


@needs_pyarrow
@needs_binary
def test_live_measurements_calculations_and_status_use_only_the_configured_reader(tmp_path, monkeypatch):
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    rows = [dict(_row(5, i, i / 2), step_skipped=i == 1) for i in range(3)]
    rows.append(_scalar(5, 1, 0.739, seq=3, name="loss"))
    run = _sent(tmp_path, _write(tmp_path / "remote.jsonl", rows), "r", 2, attempt=5)
    local = _write(tmp_path / "r.jsonl", [_row(5, 1, 97.0)])
    original = tree(run)
    with Server(run.parent.parent, tmp_path / "state", "--ui") as server:
        source = Source(local, live=(int(server.http.rsplit(":", 1)[1]), "r"))
        with mcp_reader.session(source):
            listing = ask(source, "list_measurements", {"rank": 0, "q": "loss"})
            late, loss = sorted(listing["items"], key=lambda d: d["payload"]["count"])
            selection = dict(id=loss["id"], generation=listing["generation"], rank=0)
            args = dict(selection, mode="rows", limit=1)
            page = ask(source, "get_measurement", args)
            assert page["provenance"]["reader"] == "live"
            assert page["items"][0]["payload"]["value"] == 0
            follow = page["pagination"]["next_call"]["arguments"]
            second = ask(source, "get_measurement", follow)
            assert second["items"][0]["payload"]["value"] == 0.5
            assert ask(source, "get_measurement", follow, request_id=99) == second
            latest = ask(source, "get_measurement", dict(selection, mode="point", step=1, resolution="latest_scalar"))
            assert latest["provenance"]["descriptor"]["id"] == late["id"]
            winner, = latest["items"]
            assert winner["occurrence"]["attempt"] == "5" and winner["occurrence"]["seq"] == "3"
            assert winner["payload"]["value"] == 0.739
            catalog = ask(source, "list_outputs", {"calculations": True, "q": "optimizer"})
            [updates] = [d for d in catalog["items"] if d["payload"]["name"] == "optimizer"]
            values = ask(source, "get_output", dict(id=updates["id"], generation=catalog["generation"], rank=0))
            assert values["provenance"]["reader"] == "live"
            assert [item["payload"]["value"]["application"] for item in values["items"]] == ["applied", "skipped", "applied"]
            status = ask(source, "list_outputs", {"rank": 0, "q": "progress"})
            [progress] = status["items"]
            newest = ask(source, "get_output", dict(id=progress["id"], generation=status["generation"], rank=0))
            assert newest["items"][0]["payload"]["last_step"] == 2
            watchdog = json.loads((run / "watchdog.json").read_text())
            observed = newest["items"][0]["payload"]["watchdog"]
            assert observed["stream"] == watchdog["ranks"][0]["stream"]
            assert newest["provenance"]["watchdog"]["server_running"] is watchdog["server_running"]
            assert newest["freshness"]["status_written_ms"] == str(watchdog["written_at_ms"])
            server.kill()
            for name, selectors in (("list_measurements", {}), ("list_outputs", {}), ("get_measurement", args)):
                assert ask(source, name, selectors, error=True).startswith("unavailable:")
    assert tree(run) == original
