"""Exact readers cross the public tool boundary without generic summary fitting."""

import json

import pytest

from tensorquill import mcp_server
from test_mcp_run_summary import saved_evidence


def ask(source, name, arguments, *, request_id=1, margin=512, error=False):
    response = mcp_server.call_tool(source, request_id, {"name": name, "arguments": arguments}, margin)
    assert response["id"] == request_id
    assert len(json.dumps(response, separators=(",", ":"), allow_nan=False).encode("ascii")) + 1 + margin <= 50_000
    result = response["result"]
    assert result["isError"] is error, result
    text = result["content"][0]["text"]
    return text if error else json.loads(text)


def test_discover_then_read_progress_from_compact_evidence_without_records(tmp_path):
    path = saved_evidence(tmp_path, compact=True)
    source = mcp_server.Source(path)
    expected = ask(source, "get_run_summary", {})["progress"]
    assert expected["run_state"]
    listing = ask(source, "list_outputs", {"q": "progress"})
    [descriptor] = listing["items"]
    assert descriptor["payload"]["name"] == "progress"
    selectors = {"id": descriptor["id"], "generation": listing["generation"]}
    result = ask(source, "get_output", selectors)
    assert result["source"] == listing["source"]
    assert result["generation"] == listing["generation"]
    [item] = result["items"]
    assert item["id"] == descriptor["id"]
    assert item["payload"]["progress"] == expected
    assert str(path) not in json.dumps([listing, result])


@pytest.mark.parametrize("margin", [256, 512])
def test_exact_dispatch_filters_before_sizing_and_never_trims(tmp_path, monkeypatch, margin):
    source = mcp_server.Source(tmp_path / "observations.jsonl")
    sample = {"value": 'μ"\\' * 300, "label": str(source.path), "count": 2**60 + 1}
    observed = []

    def read(configured, arguments, fits, clean):
        answer = clean(sample)
        observed.append(fits(answer))
        return answer

    monkeypatch.setitem(mcp_server._HANDLERS, "get_output", read)
    answer = ask(source, "get_output", {}, margin=margin)
    assert observed == [True]
    assert answer["value"] == sample["value"] and answer["count"] == sample["count"]
    assert str(source.path) not in answer["label"]
    refusal = ask(source, "get_output", {}, request_id="a" * 48_000, margin=margin, error=True)
    assert observed == [True, False]
    assert "reply_too_large" in refusal and "truncated" not in refusal


@pytest.mark.parametrize("name", ["list_measurements", "get_measurement", "list_outputs", "get_output"])
def test_exact_readers_cannot_echo_private_paths_in_failures(tmp_path, monkeypatch, name):
    source = mcp_server.Source(tmp_path / "sensitive.jsonl")

    def fail(configured, arguments, fits, clean):
        raise mcp_server.ToolError(f"unavailable: {configured.path}")

    monkeypatch.setitem(mcp_server._HANDLERS, name, fail)
    refusal = ask(source, name, {}, error=True)
    assert "unavailable" in refusal and str(source.path) not in refusal


def test_missing_source_reports_unavailability_without_exposing_its_location(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for path in ("experiments/private-team/evidence.json", "/other-root/private-team/evidence.json"):
        source = mcp_server.Source(path)
        for name in ("list_outputs", "get_output"):
            refusal = ask(source, name, {}, error=True)
            assert "private-team" not in refusal
            assert refusal.startswith("unavailable:")
        assert "private-team" not in capsys.readouterr().err
    assert ask(source, "list_outputs", {"rank": -1}, error=True).startswith("invalid_selection:")
    assert ask(source, "list_outputs", {"cursor": "unknown"}, error=True).startswith("stale_continuation:")


@pytest.mark.parametrize("name", ["list_outputs", "list_measurements"])
def test_unrecognized_cursor_is_rejected_before_reading_the_source(tmp_path, monkeypatch, name):
    from threading import RLock
    from types import SimpleNamespace

    from tensorquill import mcp_measurements, mcp_outputs

    source = mcp_server.Source(tmp_path)
    source.reader = SimpleNamespace(lock=RLock())
    reads = []

    def observe(configured, *args):
        reads.append(configured)
        raise mcp_server.ToolError("unavailable: no records")

    monkeypatch.setattr(mcp_outputs, "_report", observe)
    monkeypatch.setattr(mcp_measurements, "_refresh", observe)
    assert ask(source, name, {}, error=True).startswith("unavailable:")
    assert reads == [source]
    reads.clear()
    assert ask(source, name, {"cursor": "unknown"}, error=True).startswith("stale_continuation:")
    assert not reads
