"""A server can have setup history that the current machine has never seen."""

import json
from datetime import datetime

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
