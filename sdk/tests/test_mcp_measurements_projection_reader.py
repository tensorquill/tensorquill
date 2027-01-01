"""Dashboard bucket and band projections through the public offline tools."""

import pytest

from _mcp_access import check_replay, read_call
from _real_server_readers import BINARY, needs_binary
from tensorquill import mcp_reader
from tensorquill.mcp_source import Source
from test_mcp_access_dispatch import ask
from test_mcp_attempt_series import FIRST, LATER, _first, _later, _write
from test_mcp_measurements_capture_reader import all_parts


def parts(source, tool, arguments):
    for i in range(128):
        page = ask(source, tool, arguments, request_id=i)
        assert not page["fragment"]
        if i == 1:
            check_replay(page, ask(source, tool, arguments, request_id=1000))
        yield page
        following = page["pagination"]["next_call"]
        if following is None:
            return
        assert following["tool"] == tool
        arguments = following["arguments"]
    pytest.fail("projection pagination did not terminate")


def select(source, name, mode, *, selected=None, **arguments):
    args = {"q": name, "rank": 0}
    if "attempt" in arguments:
        args["attempt"] = arguments["attempt"]
    listing, descriptor = next((page, d) for page in parts(source, "list_measurements", args)
                               for d in page["items"] if d["payload"]["name"] == name
                               and (selected is None or d["payload"]["attempt"] == str(selected)))
    assert mode in descriptor["payload"]["modes"]
    return read_call(listing, "get_measurement", descriptor["id"], mode=mode, rank=0, **arguments)


@needs_binary
def test_historical_extrema_drill_to_all_displaced_occurrences_and_resolved_duplicates(tmp_path, monkeypatch):
    source = Source(_write(tmp_path / "r.jsonl", _first() + _later()))
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    with mcp_reader.session(source):
        for attempt, expected in ((FIRST, [1.0]), (None, [2.0, 2.5])):
            args = {"attempt": attempt} if attempt else {}
            start = select(source, "loss", "overview", selected=attempt or LATER, buckets=1,
                           from_step=12485, to_step=12486, **args)
            item, = all_parts(source, **start)
            bucket = item["payload"]
            assert item["kind"] == "derived" and bucket["count"] == len(expected)
            assert bucket["min"]["value"] == min(expected) and bucket["max"]["value"] == max(expected)
            assert bucket["max"]["displaced"] is bool(attempt)
            rows = all_parts(source, **bucket["drill_down"])
            assert [row["payload"]["value"] for row in rows] == expected
            assert all(row["kind"] == "recorded" for row in rows)


@needs_binary
def test_overview_scan_pages_have_no_partial_extrema_and_keep_sparse_nonfinite_support(tmp_path, monkeypatch):
    rows = [{"step": n, "scalars": {"metric": n}} for n in range(2049)]
    rows.extend([{"step": 2049, "scalars": {"metric": "inf"}}, {"step": 999999, "scalars": {"metric": -1}}])
    source = Source(_write(tmp_path / "r.jsonl", rows))
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    with mcp_reader.session(source):
        query = select(source, "metric", "overview", buckets=100, from_step=0, to_step=1000000)
        scan, done = parts(source, **query)
        assert scan["items"] == [] and scan["coverage"]["status"] == "scanning"
        assert done["coverage"]["status"] == "complete"
        first, last = (item["payload"] for item in done["items"])
        assert (first["count"], first["max"]["value"], first["posinf"]) == (2050, 2048, 1)
        assert first["actual"] == {"from_step": "0", "to_step": "2050"}
        assert last["range"] == {"from_step": "990000", "to_step": "1000000"}
        exact, = all_parts(source, **last["drill_down"])
        assert exact["payload"]["value"] == -1


@needs_binary
def test_129_experts_by_257_steps_keep_every_value_through_both_page_axes(tmp_path, monkeypatch):
    rows = [{"step": step, "moe": {"gate": [step * 1000 + i for i in range(129)]}} for step in range(257)]
    source = Source(_write(tmp_path / "r.jsonl", rows))
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    with mcp_reader.session(source):
        query = select(source, "counts", "tile")
        seen = {}
        positions = {}
        for page in parts(source, **query):
            header = page["provenance"]
            a, b = header["expert_from"], header["expert_to"]
            assert header["total_experts"] == 129 and header["descriptor"]["axes"] == ["expert"]
            positions[page["pagination"]["page"]] = (a, b)
            for item in page["items"]:
                key = (a, int(item["occurrence"]["step"]))
                assert key not in seen
                seen[key] = item["payload"]["value"]
        assert list(positions.values()) == [(0, 128), (0, 128), (128, 129), (128, 129)]
        assert page["coverage"]["status"] == "complete"
        assert [seen[0, i] + seen[128, i] for i in range(257)] == [row["moe"]["gate"] for row in rows]


@needs_binary
def test_routing_matrix_tiles_keep_fields_and_masks_together_and_reject_other_matrices(tmp_path, monkeypatch):
    values = [0] * 256 + [None, 7]
    entry = dict(name="assignments/7", source="routing", version=1, kind="matrix", dtype="number",
                 axes=["expert", "field"], population="assignments", shape=[129, 2],
                 mask=[v is not None for v in values], value=values, metadata={"observed_step": 10, "call": 0, "eligible": 2},
                 dimensions=dict(router_id=7, config_id=2, expert_set=3, mask_id=1, experts=129, top_k=1,
                                 stage=0, scoring=0, has_exclusions=1))
    entries = [entry, entry | {"name": "other", "source": "plain"}]
    row = {"step": 11, "measurements": dict(version=1, entries=entries, omissions=[], overflow=0)}
    source = Source(_write(tmp_path / "r.jsonl", [row]))
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    with mcp_reader.session(source):
        query = select(source, "assignments/7", "tile", from_step=11, to_step=12)
        first, last = parts(source, **query)
        a, b = (page["items"][0]["payload"] for page in (first, last))
        assert first["provenance"]["descriptor"]["shape"] == [129, 2]
        assert a["metadata"] == b["metadata"] == entry["metadata"]
        assert a["value"] + b["value"] == values and b["mask"] == [False, True]
        full, = all_parts(source, **b["drill_down"])
        assert full["payload"]["value"] == values and full["payload"]["mask"] == entry["mask"]
        other = select(source, "other", "rows")
        assert ask(source, "get_measurement", other["arguments"] | {"mode": "tile"},
                   error=True).startswith("invalid_selection:")


@needs_binary
def test_overview_field_exposes_baseline_separately_from_an_observed_zero(tmp_path, monkeypatch):
    rows = []
    for step, value in enumerate([{"reason": "baseline", "observed_ns": 2}, {"busy_fraction": 0.0, "observed_ns": 5}]):
        entry = dict(name="host_cpu", source="host", version=1, kind="sample", value=value)
        rows.append({"step": step, "measurements": dict(version=1, entries=[entry], omissions=[], overflow=0)})
    source = Source(_write(tmp_path / "r.jsonl", rows))
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    with mcp_reader.session(source):
        query = select(source, "host_cpu", "overview", field="busy_fraction")
        page, = parts(source, **query)
        assert page["coverage"]["status"] == "partial"
        assert "baseline" in page["coverage"]["reasons"]
        gap = page["provenance"]["support_gap"]
        assert (gap["observed_ns"], gap["step"], gap["status"]) == ("2", "0", "unavailable")
        bucket = page["items"][0]["payload"]
        assert bucket["count"] == 1 and bucket["min"]["value"] == 0
        assert bucket["min"]["observed_ns"] == "5"
        assert bucket["drill_down"]["arguments"]["field"] == "busy_fraction"
        row, = all_parts(source, **bucket["drill_down"])
        assert row["payload"]["value"] == 0 and row["occurrence"]["step"] == "1"
