"""`get_series` and the whole-series reply are measured as they are sent, cleaned (`mcp_protocol._private`), as every
other tool's reply is. A name the cleaner shows longer (a legacy file's layer named `/tmp` is shown as
`<redacted:private_path>`, in `name` and in each call the reply gives) can make a reply that fits as recorded too long
as sent; measured as recorded, the general cut then shortened one list alone (a column of `values`, a rank's
`by_rank`). Measured as sent, the series halves its points as it does for any reply too long, and every list keeps one
value per step shown.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from tensorquill import mcp_protocol, mcp_series
from tensorquill.mcp_protocol import MAX_ANSWER_BYTES, _line, _own_paths, _private, _safe, _strict, _text, _tool_reply
from tensorquill.mcp_source import Source

COLUMNS = ("mean", "std", "abs_max", "zero_frac")


def _capture(folder: Path, layer: str, steps: int = 1000) -> Source:
    """One rank's records of one layer over `steps` steps, with values of many digits."""
    chance = random.Random(7)
    records = [{"schema_version": 1, "run_id": "s", "rank": 0, "attempt": 1, "step": step, "ts": 1e9 + step,
                "grad_norms": {"w": 0.5},
                "layers": {layer: {column: chance.uniform(-3, 3) * 1e-5 for column in COLUMNS}}} for step in range(steps)]
    path = folder / "s.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return Source(path)


def _sizes(source: Source, arguments: dict) -> tuple[int, int]:
    """The reply line of `arguments` with all its points, with its newline: as recorded and as sent."""
    answer = mcp_series.get_series(source, arguments, shown_as=lambda text: _safe(text, _own_paths(source)))
    raw = _strict(answer)
    return (len(_line(_tool_reply(1, _text(raw), False))) + 1,
            len(_line(_tool_reply(1, _text(_private(raw, _own_paths(source))), False))) + 1)


def _at_the_edge(source: Source, asked: dict) -> int:
    """The most points whose reply to `asked` fits as recorded."""
    low, high = 1, 1000
    while low < high:
        middle = (low + high + 1) // 2
        fits = _sizes(source, {**asked, "max_points": middle})[0] <= MAX_ANSWER_BYTES
        low, high = (middle, high) if fits else (low, middle - 1)
    return low


def _reply(source: Source, arguments: dict, request_id=1) -> tuple[bytes, dict]:
    reply = mcp_protocol.call_tool(source, request_id, {"name": "get_series", "arguments": arguments})
    assert reply["result"]["isError"] is False, reply
    return _line(reply), json.loads(reply["result"]["content"][0]["text"])


def test_a_name_the_cleaner_lengthens_keeps_every_column_as_long_as_the_steps(tmp_path):
    source = _capture(tmp_path, "/tmp")
    edge = _at_the_edge(source, {"name": "/tmp", "kind": "layer"})
    raw, sent = _sizes(source, {"name": "/tmp", "kind": "layer", "max_points": edge})
    assert raw <= MAX_ANSWER_BYTES < sent, (edge, raw, sent)
    line, body = _reply(source, {"name": "/tmp", "kind": "layer", "max_points": edge})
    assert len(line) + 1 <= MAX_ANSWER_BYTES
    assert body["name"] == "<redacted:private_path>" and "truncated" not in body, body.get("truncated")
    points = body["points"]
    assert 0 < points < edge and len(body["steps"]) == points, (points, edge)
    assert {column: len(values) for column, values in body["values"].items()} == dict.fromkeys(COLUMNS, points)
    assert body["thinning"]["returned_points"] == points and body["thinning"]["max_points"] == edge
    assert body["note"].startswith(f"{points} of the 1000 recorded points in the range are shown"), body["note"]


def _sharded(folder: Path, parameter: str, steps: int = 1000) -> Source:
    """A folder of four ranks' records files, the four sharding `parameter` in one group, over `steps` steps."""
    chance = random.Random(11)
    folder.mkdir()
    for rank in range(4):
        rows = []
        for step in range(steps):
            norm = chance.uniform(0.5, 3)
            row = {"schema_version": 1, "run_id": "r", "rank": rank, "attempt": 1_797_000_000_000 + rank, "step": step,
                   "grad_norms": {parameter: norm}, "grad_norm": norm}
            if not rows:
                row["slices"] = {"v": 1, "launch": "a" * 32,
                                 "params": {parameter: {"local": 4, "whole": 16, "ranks": [0, 1, 2, 3]}}}
            rows.append(row)
        (folder / f"r.rank{rank}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return Source(folder)


def test_a_whole_series_of_a_name_the_cleaner_lengthens_keeps_its_groups_aligned(tmp_path):
    source = _sharded(tmp_path / "run", "/tmp")
    edge = _at_the_edge(source, {"name": "/tmp", "whole": True})
    raw, sent = _sizes(source, {"name": "/tmp", "whole": True, "max_points": edge})
    assert raw <= MAX_ANSWER_BYTES < sent, (edge, raw, sent)
    line, body = _reply(source, {"name": "/tmp", "whole": True, "max_points": edge})
    assert len(line) + 1 <= MAX_ANSWER_BYTES and "truncated" not in body, body.get("truncated")
    [group] = body["groups"]
    points = group["points"]
    assert 0 < points < edge and len(group["steps"]) == points, (points, edge)
    assert {column: len(values) for column, values in group["values"].items()} == dict.fromkeys(group["values"], points)
    assert {rank: len(values) for rank, values in group["by_rank"].items()} == dict.fromkeys("0123", points)
    assert group["thinning"]["returned_points"] == points and group["thinning"]["max_points"] == edge


def _measured_as_recorded(monkeypatch, request_id=1):
    """`get_series` handed the measure of a reply as recorded, the way it was measured before it was measured as sent."""
    real = mcp_series.get_series

    def as_recorded(source, arguments, fits=None, shown_as=lambda text: text):
        return real(source, arguments, lambda answer: len(_line(_tool_reply(request_id, _text(_strict(answer)), False)))
                    + 1 <= MAX_ANSWER_BYTES, shown_as)

    monkeypatch.setattr(mcp_protocol, "get_series", as_recorded)
    monkeypatch.setitem(mcp_protocol._HANDLERS, "get_series", as_recorded)


def test_a_series_whose_names_the_cleaner_keeps_answers_as_measured_as_recorded(tmp_path, monkeypatch):
    source = _capture(tmp_path, "blocks.0")
    edge = _at_the_edge(source, {"name": "blocks.0", "kind": "layer"})
    asked = [{}, {"max_points": edge}, {"max_points": min(edge + 1, 1000)}, {"max_points": 1000}, {"max_points": 1},
             {"max_points": 5, "stat": "abs_max"}, {"start": 100, "end": 400}, {"start": 990},
             {"start": 10, "end": 900, "max_points": 900}, {"stat": "zero_frac", "max_points": 1000}]
    asked = [(source, {"name": "blocks.0", "kind": "layer", **arguments}) for arguments in asked]
    sharded = _sharded(tmp_path / "run", "w")
    edge = _at_the_edge(sharded, {"name": "w", "whole": True})
    asked += [(sharded, {"name": "w", "whole": True, **arguments}) for arguments in ({}, {"max_points": edge},
                                                                                     {"max_points": min(edge + 1, 1000)})]
    sent = [_reply(*call)[0] for call in asked]
    _measured_as_recorded(monkeypatch)
    assert [_reply(*call)[0] for call in asked] == sent
