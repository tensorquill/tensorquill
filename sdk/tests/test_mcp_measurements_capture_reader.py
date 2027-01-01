"""The saved capture helper reads the validated stream without creating a store."""

import json

import pytest

from _mcp_access import read_call
from _real_server_readers import BINARY, needs_binary, needs_pyarrow
from tensorquill import mcp_reader
from tensorquill.mcp_source import Source
from test_mcp_access_dispatch import ask
from test_mcp_attempt_series import FIRST, LATER, _first, _later, _row, _scalar, _write
from test_mcp_server import tree


def all_parts(source, tool, arguments):
    items = []
    for _ in range(64):
        page = ask(source, tool, arguments)
        assert not page["fragment"] and page["coverage"]["status"] in ("complete", "scanning"), page["coverage"]
        items.extend(page["items"])
        following = page["pagination"]["next_call"]
        if not following:
            return items
        assert following["tool"] == tool
        arguments = following["arguments"]
    pytest.fail("measurement pagination did not terminate")


@needs_binary
@pytest.mark.parametrize("variant", ["raw", "gzip", "beside", "explicit"])
def test_capture_points_and_rows_keep_repetitions_history_and_scalar_sequences(tmp_path, monkeypatch, variant):
    packed = variant in ("gzip", "beside")
    path = tmp_path / ("r.jsonl.gz" if packed else "r.jsonl")
    rows = _first() + [_scalar(FIRST, 12485, 0.112, seq=1)] + _later()
    _write(path, rows, packed)
    source = Source(path)
    if variant in ("beside", "explicit"):
        report = tmp_path / ("r.evidence.json" if variant == "beside" else "chosen.json")
        report.write_text(json.dumps({"run_id": "r", "rank": 0, "incidents": []}))
        source = Source(report, records=path if variant == "explicit" else None)
    before = tree(tmp_path)
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    with mcp_reader.session(source):
        def read(name, attempt=None, **selectors):
            args = {"q": name, "rank": 0}
            if attempt is not None:
                args["attempt"] = attempt
                selectors["attempt"] = attempt
            listing = ask(source, "list_measurements", args)
            assert listing["provenance"]["reader"] == "capture"
            selected = next(item for item in listing["items"]
                            if item["payload"]["name"] == name and item["payload"]["attempt"] == str(attempt or LATER))
            return read_call(listing, "get_measurement", selected["id"], rank=0, **selectors)

        for attempt, expected in ((None, 2.0), (FIRST, 1.0), (LATER, 2.0)):
            item, = all_parts(source, **read("loss", attempt, mode="point", step=12480))
            assert item["payload"]["value"] == expected
            assert item["payload"]["displaced"] is (attempt == FIRST)
        repeated = read("loss", mode="rows", from_step=12485, to_step=12486, limit=1)
        first = ask(source, repeated["tool"], repeated["arguments"])
        assert first["items"][0]["payload"]["value"] == 2.0 and len(first["items"]) == 1
        item, = all_parts(source, **first["pagination"]["next_call"])
        assert item["payload"]["value"] == 2.5 and item["occurrence"]["step"] == "12485"
        chosen = read("loss", mode="point", step=12485)
        assert ask(source, chosen["tool"], chosen["arguments"])["provenance"]["status"] == "ambiguous"
        for attempt, expected in ((FIRST, [0.11, 0.112]), (LATER, [0.22])):
            items = all_parts(source, **read("eval_loss", attempt, mode="rows", limit=1))
            assert [(item["occurrence"]["seq"], item["payload"]["value"]) for item in items] == [
                ("1", value) for value in expected]
    assert tree(tmp_path) == before


@needs_binary
def test_a_capture_exposes_unknown_lines_and_preserves_wide_integers_and_nonfinite_values(tmp_path, monkeypatch):
    path = _write(tmp_path / "r.jsonl", [_row(FIRST, n, 1.0) | {"scalars": {"loss": value}} for n, value in enumerate([0, 2**60 + 1, "nan"])])
    path.write_bytes(path.read_bytes() + b'{"step":')
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    source = Source(path)
    with mcp_reader.session(source):
        listing = ask(source, "list_measurements", {"q": "loss"})
        descriptor, = listing["items"]
        query = read_call(listing, "get_measurement", descriptor["id"], mode="rows", rank=0)
        answer = ask(source, query["tool"], query["arguments"])
        assert answer["coverage"]["status"] == "partial"
        assert answer["coverage"]["omissions"] == [{"reason": "lines_left_out", "count": 1}]
        assert [item["payload"]["value"] for item in answer["items"]] == [0, str(2**60 + 1), "nan"]


@needs_binary
def test_inclusive_series_uses_half_open_capture_rows_only_where_equivalent(tmp_path, monkeypatch):
    from tensorquill import mcp_series

    last = 2**63 - 1
    records = [_row(9, n, value) for n, value in [(9, 2.0), (10, 5.0), (10, 8.0), (11, 1.0), (last, 4.0)]]
    path = _write(tmp_path / "r.jsonl", records)
    source = Source(path)
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    windows = [
        ({"start": 9, "end": 10, "max_points": 1}, {"from_step": 9, "to_step": 11}),
        ({"start": 10, "end": 10, "attempt": 9}, {"from_step": 10, "to_step": 11, "attempt": 9}),
        ({"start": last, "end": last}, {"from_step": last}),
        ({"end": 11}, {"to_step": 12}),
        ({}, {}),
    ]
    expected = [ask(source, "get_series", {"name": "loss", **args}) for args, _ in windows]
    source = Source(path)
    with mcp_reader.session(source):
        calls = []
        request = source.reader.request

        def track(op, selectors):
            if op == "get_measurement":
                calls.append(selectors)
            return request(op, selectors)

        monkeypatch.setattr(source.reader, "request", track)

        def unsupported(*_):
            pytest.fail("A compatible scalar was extracted by the fallback.")

        with monkeypatch.context() as scope:
            scope.setattr(mcp_series, "_rows", unsupported)
            for (arguments, bounds), before in zip(windows, expected, strict=True):
                answer = ask(source, "get_series", {"name": "loss", **arguments})
                assert json.dumps(answer) == json.dumps(before)
                query, = calls
                assert query["mode"] == "rows" and query["rank"] == 0
                assert {k: query[k] for k in ("from_step", "to_step", "attempt") if k in query} == bounds
                calls.clear()
        _write(path, records + [_scalar(9, 10, 99.0, name="loss")])
        merged = ask(source, "get_series", {"name": "loss", "start": 10, "end": 10})
        assert merged["values"]["value"] == [99.0] and calls == []


@needs_binary
def test_a_resolved_window_counts_only_training_observations_kept_after_rollback(tmp_path, monkeypatch):
    from tensorquill import mcp_series

    rows = [_row(FIRST, 0, 5.0), _row(FIRST, 10, 1.0), _row(FIRST, 99, 1.0),
            _row(LATER, 5, 3.0), _row(LATER, 8, 5.0)]
    source = Source(_write(tmp_path / "r.jsonl", rows))
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    with mcp_reader.session(source):
        monkeypatch.setattr(mcp_series, "_rows", lambda *_: pytest.fail("resolved scalar took the fallback"))
        answer = ask(source, "get_series", {"name": "loss", "start": 5, "end": 5})
        assert answer["steps"] == [5] and answer["values"]["value"] == [3.0]
        assert answer["recorded"] == {"first_step": 0, "last_step": 8, "steps": 3}


@needs_binary
def test_legacy_training_seq_keeps_attempt_order_and_thinning_at_both_ends(tmp_path, monkeypatch):
    last = 2**63 - 1
    rows = [_row(9, s, x) | extra for s in (10, 11, last) for x, extra in
            [(2.0, {"seq": 999}), (2.5, {}), (3.0, {"seq": 0}), (4.0, {"seq": None})]]
    path = _write(tmp_path / "r.jsonl", rows)
    args = [{"name": "loss", "attempt": 9, **window} for window in (
        {"start": 10, "end": 10}, {"start": 10, "end": 11, "max_points": 3},
        {"start": last, "end": last}, {"end": last, "max_points": 2})]
    expected = [ask(Source(path), "get_series", a) for a in args]
    assert expected[0]["values"]["value"] == expected[2]["values"]["value"] == [2.5, 4.0, 2.0, 3.0]
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    source = Source(path)
    with mcp_reader.session(source):
        assert source.reader
        for query, before in zip(args, expected, strict=True):
            assert ask(source, "get_series", query) == before


@needs_binary
def test_private_scalar_labels_keep_distinct_available_points_and_rows(tmp_path, monkeypatch):
    names = ["accessKey", "api_key"]
    rows = [_scalar(9, 10, x, seq=i, name=name) for i, (name, x) in enumerate(zip(names, (2.5, 2.0)))]
    rows[1]["measurements"] = dict(version=1, overflow=0, omissions=[], entries=[
        dict(kind="scalar", source="plain", version=1, name=names[1], value=2.0)])
    source = Source(_write(tmp_path / "r.jsonl", rows + [_scalar(9, 10, 1.0, seq=2, name="loss")]))
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    with mcp_reader.session(source):
        listing = ask(source, "list_measurements", {"rank": 0})
        private = [d for d in listing["items"] if d["payload"]["label_omitted"]]
        assert len(private) == 2 and len({d["id"] for d in private}) == 2
        assert any(d["payload"]["name"] == "loss" for d in listing["items"])
        for d in private:
            assert d["payload"]["name"] is None and d["payload"]["status"] == "available"
            seq = int(d["payload"]["first"]["seq"])
            for selectors in ({"mode": "point", "step": 10}, {"mode": "rows"}):
                get = read_call(listing, "get_measurement", d["id"], rank=0, **selectors)
                answer = ask(source, get["tool"], get["arguments"])
                row, = answer["items"]
                assert row["payload"]["value"] == [2.5, 2.0][seq]
                assert row["occurrence"]["seq"] == str(seq)
                assert not any(name in json.dumps([listing, answer]) for name in names)


@needs_pyarrow
@needs_binary
def test_private_measurement_labels_match_stored_discovery_points_and_rows(tmp_path, monkeypatch):
    import pyarrow as pa

    from tensorquill.flight import records_to_batch
    from test_mcp_measurements_store import saved_part

    hidden = "workerToken"
    row = {
        "schema_version": 1, "run_id": "r", "rank": 0, "attempt": 9, "step": 10, "ts": 100.0,
        "grad_norms": {hidden: 2.5, "accessKey": 7.0, "mask_token_ids": 1.0},
        "weight_norms": {hidden: 5.0}, "update_rms": {hidden: 1.5}, "layers": {hidden: {"mean": 3.0}},
        "moe_source": {hidden: {"form": "counts", "point": "dispatched", "extra": "accessKey"}},
        "moe": {hidden: [2, 3]}, "moe_top_k": {hidden: 2}, "moe_left_out": {hidden: [1, 0]},
        "moe_unassigned": {hidden: 1}, "moe_stats": {hidden: {"diversity": 0.5, "called": True}},
        "token_entropy": {hidden: {"mean": 0.125, "tokens": 7, "scoring": "sigmoid"}},
        "replica_spread": {hidden: [1.5, 2.0]},
        "replica": {"v": 1, "group": [0], "launch": None,
                    "params": {hidden: {"shape": [1], "dtype": "float32", "fp": [0.0, 1.0]}}},
        "probe": {
            "attention": {hidden: {"rows": 1, "entropy": [0.25], "entropy_share": [0.5], "map": [[1.0, 0.0]]}},
            "head": {"module": hidden, "norm": 0.5},
            "histograms": {hidden: {"lo": -1.0, "hi": 1.0, "counts": [1, 2, 1], "nonfinite": 0}},
        },
        "training_loss": {"name": hidden, "value": 1.5, "contributions": 2},
    }
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))

    def project(path):
        source = Source(path)

        def read(tool, arguments):
            answer = ask(source, tool, arguments)
            assert not any(key in json.dumps(answer) for key in (hidden, "accessKey"))
            assert not answer["pagination"]["next_call"]
            return answer

        with mcp_reader.session(source):
            listing = read("list_measurements", {"rank": 0, "limit": 100})
            output = []
            provenance, = [d["payload"] for d in listing["items"] if d["payload"]["name"] == "moe_source"]
            assert (provenance["routing_form"], provenance["routing_point"]) == ("counts", "dispatched")
            assert len({d["id"] for d in listing["items"]}) == 22
            for item in listing["items"]:
                descriptor = dict(item["payload"])
                identity = descriptor.pop("id")
                assert descriptor["status"] == "available"
                if descriptor["entity"] != "mask_token_ids" and descriptor["name"] != "probe":
                    assert descriptor["label_omitted"] and descriptor["entity"] is None
                samples = []
                for selection in ({"mode": "point", "step": 10}, {"mode": "rows"}):
                    answer = read(**read_call(listing, "get_measurement", identity, rank=0, **selection))
                    sample, = answer["items"]
                    payload = dict(sample["payload"])
                    if descriptor["name"] == "moe_source":
                        assert payload["value"] == {"form": "counts", "point": "dispatched"}
                    if descriptor["name"] == "map":
                        precision = "float32" if path.is_dir() else "json"
                        assert sample["precision"] == payload.pop("precision") == precision
                        assert payload.pop("dtype", None) == ("float32" if path.is_dir() else None)
                        assert payload["value"] == [[1.0, 0.0]]
                    else:
                        assert sample["precision"] == payload.get("precision")
                    samples.append((answer["coverage"], sample["occurrence"], payload))
                output.append(json.dumps((descriptor, samples), sort_keys=True))
            return sorted(output)

    table = pa.Table.from_batches([records_to_batch([row])])
    expected = project(saved_part(tmp_path, "part-00000010-00000010.parquet", table))
    assert project(_write(tmp_path / "r.jsonl", [row])) == expected
    assert project(_write(tmp_path / "r.jsonl.gz", [row], packed=True)) == expected


@needs_binary
def test_restore_requires_explicit_ownership_and_intact_history(tmp_path, monkeypatch):
    from tensorquill.evidence_continuity import read_continuity
    from test_resume_inputs import _matched_pair, _observed, _session

    session, checkpoints, sink = _session()
    with session:
        _matched_pair(session, checkpoints)
        checkpoints.observe(5, "next_step", _observed(value=0))
        checkpoints.observe(6, "next_step", {"loaded": True})
        checkpoints.observe(6, "next_step", _observed(value=0), post_load=True)
        session.step()
    row, = sink.records
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))

    def replay(record, tail=b""):
        path = _write(tmp_path / "resume.jsonl", [dict(record, scalars={"loss": 2.5})])
        if tail:
            path.write_bytes(path.read_bytes() + tail)
        source = Source(path)
        with mcp_reader.session(source):
            listing = ask(source, "list_outputs", {"calculations": True, "q": "recovery"})
            item, = listing["items"]
            result = ask(source, "get_output", {"id": item["id"], "generation": listing["generation"]})
            assert ask(source, "get_series", {"name": "loss"})["values"]["value"] == [2.5]
            return [i["payload"] for i in result["items"] if i["payload"]["type"] == "recovery_component"]

    _, load = replay(row)
    assert load["value"]["result"] == read_continuity([row]).events[-1].components[0].result == "verified"
    for key in ("rank", "attempt", "run_id"):
        legacy = row.copy()
        del legacy[key]
        assert not read_continuity([legacy]).events
        assert not replay(legacy)
    _, load = replay(row, b'{"step":')
    assert load["value"]["result"] == "unverified" and load["reason"] == "incomplete_history"
