"""Read a completed store through the guarded MCP dispatcher with the dashboard stopped."""

import json
import shutil

import pytest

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


def saved_part(tmp_path, filename, table):
    import pyarrow.parquet as parquet

    run = tmp_path / "runs" / "r"
    rank = run / "rank=0"
    folder = rank / "attempt=9"
    folder.mkdir(parents=True)
    parquet.write_table(table, folder / filename, compression="zstd")
    (rank / "attempts.json").write_text(json.dumps({
        "schema_version": 1, "run_id": "r", "rank": 0, "attempts": [{"attempt": 9, "by": "claim", "first_seen_ms": 0}],
    }))
    return run


@needs_pyarrow
@needs_binary
def test_same_step_rows_keep_their_saved_order_through_rust_and_mcp_pages(tmp_path, monkeypatch):
    import pyarrow as pa

    from tensorquill.flight import records_to_batch
    from test_mcp_access_dispatch import ask

    rows = [_scalar(9, 33, seq + 0.125, seq=seq) for seq in reversed(range(257))]
    rows.append(_scalar(9, 34, -1.0, seq=257))
    run = saved_part(tmp_path, "scalars-00000000-00000257.parquet", pa.Table.from_batches([records_to_batch(rows)]))
    before = tree(run)
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    source = mcp_server.Source(run)
    with mcp_reader.session(source):
        listed = ask(source, "list_measurements", {"q": "eval_loss", "rank": 0})
        descriptor, = listed["items"]
        assert descriptor["payload"]["count"] == 258
        request = read_call(listed, "get_measurement", descriptor["id"], mode="rows", rank=0, limit=256,
                            from_step=33, to_step=34)
        received = []
        positions = []
        for i in range(16):
            part = ask(source, request["tool"], request["arguments"], request_id=i)
            if i == 1:
                retry = ask(source, request["tool"], request["arguments"], request_id=2)
                assert retry == part
            assert part["fragment"] is None and part["items"]
            received.extend((item["occurrence"]["step"], item["occurrence"]["seq"], item["payload"]["value"])
                            for item in part["items"])
            positions.append((part["pagination"]["page"], part["pagination"]["part"]))
            request = part["pagination"]["next_call"]
            if request is None:
                break
        assert request is None and positions[1] == (0, 1) and positions[-1] == (1, 0)
        assert received == [("33", str(i), i + 0.125) for i in reversed(range(257))]
        assert part["coverage"]["status"] == "complete"
    assert tree(run) == before


@needs_pyarrow
@needs_binary
def test_a_projection_larger_than_two_mib_is_reassembled_with_its_redactions(tmp_path, monkeypatch):
    import pyarrow as pa

    from test_mcp_access_dispatch import ask

    names = [f"layer{i}." + "界" * 140 for i in range(5100)]
    table = pa.table({"run_id": ["r"], "rank": [0], "attempt": [9], "step": [12],
                      "weights_unchanged": [names + ["secret"]]})
    run = saved_part(tmp_path, "part-00000012-00000012.parquet", table)
    before = tree(run)
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    source = mcp_server.Source(run)
    with mcp_reader.session(source):
        listing = ask(source, "list_measurements", {"q": "weights_unchanged"})
        descriptor, = listing["items"]
        request = read_call(listing, "get_measurement", descriptor["id"], mode="rows", rank=0)
        recovered = bytearray()
        omissions = []
        for _ in range(160):
            part = ask(source, request["tool"], request["arguments"])
            fragment = part["fragment"]
            assert part["coverage"]["status"] == "partial"
            omissions.extend(part["coverage"]["omissions"])
            assert not part["items"] and fragment["target"] == "item" and fragment["id"] == descriptor["id"]
            assert part["pagination"]["offset"] == len(recovered)
            recovered.extend(fragment["chunk"].encode())
            request = part["pagination"]["next_call"]
            if request is None:
                break
        assert request is None and fragment["total"] == len(recovered) > 2 * 1024 * 1024
        assert omissions == [{"reason": "projection_omitted", "count": 1}]
        item = json.loads(recovered)
        assert item["payload"]["value"] == names + [None]
        assert item["occurrence"]["step"] == "12" and item["precision"] == "json"
    assert tree(run) == before


@needs_pyarrow
@needs_binary
@pytest.mark.parametrize("scope", ["run", "rank"])
def test_replacing_the_saved_folder_invalidates_a_replay_and_its_unread_successor(tmp_path, monkeypatch, scope):
    import pyarrow as pa

    from tensorquill.flight import records_to_batch
    from test_mcp_access_dispatch import ask

    records = [_scalar(9, 33, i + 0.5, seq=i) for i in range(256)]
    run = saved_part(tmp_path, "scalars-00000000-00000255.parquet", pa.Table.from_batches([records_to_batch(records)]))
    folder = run if scope == "run" else run / "rank=0"
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    source = mcp_server.Source(folder)
    with mcp_reader.session(source):
        selectors = {"q": "eval_loss", "rank": 0}
        listing = ask(source, "list_measurements", selectors)
        descriptor, = listing["items"]
        get = read_call(listing, "get_measurement", descriptor["id"], mode="rows", rank=0, limit=256)
        first = ask(source, get["tool"], get["arguments"])
        replay = first["pagination"]["next_call"]
        second = ask(source, replay["tool"], replay["arguments"])
        unread = second["pagination"]["next_call"]
        assert first["items"] and second["items"] and unread
        assert second["pagination"]["item"] == len(first["items"])
        assert len(first["items"]) + len(second["items"]) < 256
        assert ask(source, replay["tool"], replay["arguments"], request_id=2) == second

        one = ask(source, get["tool"], get["arguments"] | {"limit": 1})
        retry = one["pagination"]["next_call"]
        moved = folder.rename(tmp_path / "original")
        assert ask(source, retry["tool"], retry["arguments"], error=True).startswith("unavailable:")
        moved.rename(folder)
        restored = ask(source, retry["tool"], retry["arguments"])
        assert [item["occurrence"]["seq"] for item in restored["items"]] == ["1"]
        assert ask(source, replay["tool"], replay["arguments"]) == second

        folder.rename(moved)
        shutil.copytree(moved, folder)
        assert ask(source, "list_measurements", selectors, error=True).startswith("stale_selection:")
        for request in (replay, unread):
            assert ask(source, request["tool"], request["arguments"], error=True).startswith("stale_continuation:")


@needs_pyarrow
@needs_binary
def test_exact_diagnostics_are_readable_from_capture_and_store_without_disclosing_unknown_fields(tmp_path, monkeypatch):
    from tensorquill import evaluation
    from test_evaluation_delivery import _score
    from test_mcp_access_dispatch import ask

    passes = {"block": "shared", "expected": 2, "same_population": True, "bypasses": {}, "forwards": [2],
              "targets": [{"name": "shared", "kind": "activation", "calls": [
                  dict(forward=1, ordinal=p, elements=1, mean=x, std=0, amax=x, zero_fraction=0, l2=x)
                  for p, x in enumerate([2.0, 6.0], 1)]}], "not_checked": []}
    parameters = {"v": 1, "scope": "rank", "parameters": {"stack": {
        "source": "explicit", "layout": "stacked", "n_experts": 2, "expert_ids": [0, 1], "elements": 1,
        "grad_l2": [0.0, 6.0], "weight_l2": [2.0, 1.0], "update_rms": [0.0, 0.125], "missing": {}}}, "omitted": 0}
    parameters["parameters"]["stack"]["grad_l2"] = [None, None]
    parameters["parameters"]["stack"]["missing"] = {"grad_l2": "unsupported"}
    saved = dict(attempt=2**53 + 9, rank=0, event_id=2, ordinal=2, after_step=1)
    score = evaluation.envelope(_score("observed", 77), step=1, checkpoint=saved,
                                baseline=dict(saved, event_id=1, ordinal=1, after_step=0))
    common = dict(run_id="r", rank=0, attempt=9, step=1, ts=2.0)
    rows = [dict(common, schema_version=1, passes=passes, expert_parameters=parameters),
            dict(common, schema_version=2, record="scalars", seq=0, scalars={}, evaluation=score),
            dict(common, schema_version=1, passes={**passes, "prompt": "private-value"}) | {"step": 2},
            dict(common, schema_version=1, passes={}) | {"step": 3},
            dict(common, schema_version=1, passes={**passes, "block": "prompt.secret"}) | {"step": 4}]
    short = {**parameters["parameters"]["stack"], "grad_l2": [None]}
    frozen = {**parameters["parameters"]["stack"], "missing": {"grad_l2": "frozen"}}
    bypass = dict(passes["targets"][0], calls=[dict(forward=1, ordinal=1, reason="bypassed")])
    rows.append(dict(rows[0], step=6, passes=dict(passes, targets=[bypass]),
                     expert_parameters=dict(parameters, parameters={"stack": frozen})))
    base = parameters["parameters"]["stack"]
    skipped = dict(parameters, parameters={"stack": dict(base, update_rms=[None, None],
                   missing={**base["missing"], "update_rms": "skipped"})})
    rows.extend([dict(common, schema_version=1, step_skipped=True, expert_parameters=item) | {"step": step}
                 for step, item in [(7, skipped), (8, parameters)]])
    for step, change in enumerate(({"l2": 1e-50}, {"mean": 4e38}), 9):
        target = passes["targets"][0]
        first, second = target["calls"]
        invalid = dict(passes, targets=[dict(target, calls=[{**first, **change}, second])])
        rows.append(dict(common, schema_version=1, passes=invalid) | {"step": step})
    incomplete = {**score, "score": {**score["score"], "count": None}}
    rows.extend([dict(rows[0], step=5, passes=dict(passes, forwards=[1]),
                      expert_parameters=dict(parameters, parameters={"stack": short})),
                 dict(rows[1], step=5, seq=1, evaluation=incomplete)])
    path = _write(tmp_path / "r.rank0.jsonl", sorted(rows, key=lambda r: r["step"]))
    run = _sent(tmp_path, path, "r", 3)
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    for origin in (run / "rank=0", path):
        source = mcp_server.Source(origin)
        with mcp_reader.session(source):
            listing = ask(source, "list_measurements", {"q": "diagnostic"})
            found = {d["payload"]["name"]: d["id"] for d in listing["items"] if d["payload"]["status"] == "available"}
            assert set(found) == {"passes", "expert_parameters", "evaluation"}, listing
            for name, expected in (("expert_parameters", parameters), ("passes", passes), ("evaluation", score)):
                args = read_call(listing, "get_measurement", found[name], rank=0, mode="point", step=1)
                item, = ask(source, args["tool"], args["arguments"])["items"]
                assert item["payload"]["value"] == expected
                args = read_call(listing, "get_measurement", found[name], rank=0, mode="rows")
                result = ask(source, args["tool"], args["arguments"])
                values = [expected, skipped] if name == "expert_parameters" else [expected]
                assert [part["payload"].get("value") for part in result["items"]] == values, (origin, name, result)
            args = read_call(listing, "get_measurement", found["expert_parameters"], rank=0, mode="point", step=7)
            item, = ask(source, args["tool"], args["arguments"])["items"]
            assert item["payload"]["value"] == skipped
            args = read_call(listing, "get_measurement", found["passes"], rank=0, mode="rows")
            visible = ask(source, args["tool"], args["arguments"])
            assert [item["payload"]["value"] for item in visible["items"]] == [passes]
            assert "private-value" not in json.dumps(visible) and "prompt.secret" not in json.dumps(visible)


@needs_pyarrow
@needs_binary
def test_diagnostic_inputs_preserve_optimizer_coordinates_and_only_public_aggregates(tmp_path, monkeypatch):
    from tensorquill import build_evidence
    from test_diagnostic_readers import _capture
    from test_mcp_access_dispatch import ask

    rows = _capture()
    harmed = dict(rows[-1], step=6,
                  integrity=dict(rows[-1]["integrity"], padding_positions=[1]),
                  numerical_context=dict(rows[-1]["numerical_context"], dtypes={"prompt.secret": "float16"}))
    malformed = []
    original = rows[-1]["integrity"]
    for key, patch in (("padding", {"visible": 3}), ("sequence", {"over": 1}),
                       ("schedule", {"mismatch": True}), ("adam", {"rounded": True})):
        value = dict(original, **{key: [{**original[key][0], **patch}]})
        malformed.append(dict(rows[-1], step=7 + len(malformed), integrity=value, numerical_context={}))
    for key in ("schedule", "adam"):
        value = dict(original, not_checked={key: "skipped"})
        malformed.append(dict(rows[-1], step=7 + len(malformed), integrity=value, numerical_context={}))
    path = _write(tmp_path / "diagnostics.rank0.jsonl", [*rows, harmed, *malformed])
    run = _sent(tmp_path, path, "diagnostics", 2)
    stored = run / "rank=0"
    local = build_evidence(path)
    replay = build_evidence(stored)
    assert local["integrity"] == replay["integrity"]
    assert local["numerical_health"] == replay["numerical_health"]
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    for origin in (path, stored):
        source = mcp_server.Source(origin)
        with mcp_reader.session(source):
            listing = ask(source, "list_measurements", {"q": "diagnostic", "rank": 0})
            public = {d["payload"]["name"]: d["id"] for d in listing["items"] if d["payload"]["status"] == "available"}
            assert {"integrity", "numerical_context"} <= public.keys()
            for key in ("integrity", "numerical_context"):
                call = read_call(listing, "get_measurement", public[key], rank=0, mode="rows")
                result = ask(source, call["tool"], call["arguments"])
                assert [item["payload"]["value"] for item in result["items"]] == [r[key] for r in rows]
                assert "prompt.secret" not in json.dumps(result)
