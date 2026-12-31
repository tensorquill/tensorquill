"""Offline export trust comes from the operator, independently of the file being inspected."""

import json

import pytest

from tensorquill import mcp_server
from test_mcp_server import needs_mcp, start  # noqa: F401
from test_offline import _export, _occurrence, _report


def test_only_the_startup_selection_can_identify_a_saved_export(tmp_path, start):  # noqa: F811  imported fixture
    report = _report(tmp_path)
    export = tmp_path / "export.json"
    export.write_bytes(_export(report))
    occurrence = _occurrence(report)
    selected = {**occurrence._asdict(), "ranks": [rank._asdict() for rank in occurrence.ranks]}
    path = tmp_path / "selection.json"

    def launch():
        path.write_text(json.dumps({"family": "summary", "selected": selected}))
        return start(export, "--selection", str(path))

    client = launch()
    selected["run_id"] = "another"
    wrong = launch()
    listing = client.call("list_outputs", q="summary")
    descriptor, = listing["items"]
    assert descriptor["payload"]["name"] == "summary_export"
    request = {"id": descriptor["id"], "generation": listing["generation"]}
    item, = client.call("get_output", **request)["items"]
    result = item["payload"]["export"]
    assert result["match"] == "exact" and result["provenance"] == "user_supplied"
    finding, = result["payload"]["findings"]
    assert (finding["kind"], finding["rank"], finding["step"]) == ("non_finite", 0, "7")
    assert wrong.error("list_outputs", q="summary").startswith("invalid_selection:")
    assert "selection" in wrong.error("get_output", **request, selection=str(path))
    assert client.close() == wrong.close() == 0


def test_invalid_selection_stops_before_serving_without_showing_private_input(tmp_path, capsys, monkeypatch):
    needs_mcp()
    selection = tmp_path / "private-team.json"
    selection.write_text('{"family":"summary","selected":"confidential"}')
    monkeypatch.setattr(mcp_server, "serve", lambda source: pytest.fail("served an invalid selection"))
    with pytest.raises(SystemExit) as stopped:
        mcp_server.main(["export.json", "--selection", str(selection)])
    assert stopped.value.code == 2
    error = capsys.readouterr().err
    assert "invalid_selection" in error and "private-team" not in error and "confidential" not in error
