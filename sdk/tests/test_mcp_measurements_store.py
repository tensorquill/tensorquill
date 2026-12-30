"""Read a completed store through the guarded MCP dispatcher with the dashboard stopped."""

import json

from _mcp_access import read_call
from _real_server_readers import BINARY, _sent, _write, needs_binary, needs_pyarrow
from test_mcp_attempt_series import FIRST, LATER, _row, _scalar
from test_mcp_server import tree
from tensorquill import mcp_reader, mcp_server


@needs_pyarrow
@needs_binary
def test_the_saved_reader_preserves_repeated_points_across_an_attempt_rollback(tmp_path, monkeypatch):
    rows = [_row(FIRST, 12485, 1.0), _scalar(FIRST, 12485, 0.11), _scalar(FIRST, 12485, 0.12, seq=2),
            _row(LATER, 12480, 2.0), _scalar(LATER, 12485, 0.22)]
    run = _sent(tmp_path, _write(tmp_path / "r.rank0.jsonl", rows), "r", 1)
    before = tree(run)
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    source = mcp_server.Source(run / "rank=0")

    def call(tool, arguments):
        reply = mcp_server.call_tool(source, 1, {"name": tool, "arguments": arguments}, margin=512)
        assert reply["result"]["isError"] is False, reply
        return json.loads(reply["result"]["content"][0]["text"])

    with mcp_reader.session(source):
        listed = call("list_measurements", {"q": "eval_loss", "attempt": FIRST})
        descriptor, = listed["items"]
        assert descriptor["payload"]["count"] == 2
        assert descriptor["payload"]["attempt"] == str(FIRST)
        assert descriptor["payload"]["rank"] == 0
        selection = dict(rank=0, mode="point", step=12485)

        def get(**selectors):
            return call(**read_call(listed, "get_measurement", descriptor["id"], **selection, **selectors))

        ambiguous = get(attempt=FIRST)
        assert ambiguous["provenance"]["status"] == "ambiguous" and ambiguous["items"] == []
        assert ambiguous["coverage"]["status"] == "missing"
        assert ambiguous["coverage"]["omissions"] == [{"reason": "omitted", "count": None}]
        for seq, expected in ((1, 0.11), (2, 0.12)):
            answer = get(seq=seq, attempt=FIRST)
            assert answer["provenance"]["history"] == "historical"
            item, = answer["items"]
            assert item["occurrence"]["seq"] == str(seq) and item["payload"]["value"] == expected
            assert item["precision"] == "float64" and item["payload"]["displaced"] is True
        latest = get(resolution="latest_scalar")
        assert latest["provenance"]["history"] == "resolved"
        assert latest["provenance"]["descriptor"]["attempt"] == str(LATER)
        winner, = latest["items"]
        assert winner["occurrence"]["attempt"] == str(LATER)
        assert winner["payload"]["value"] == 0.22 and winner["payload"]["displaced"] is False
    assert tree(run) == before
