"""Judgments, supporting observations and recovery remain separate through paging."""

import json

import pytest

from tensorquill import mcp_summary
from _real_server_readers import needs_pyarrow
from test_mcp_attempt_series import FIRST, LATER, _first, _later, _store
from tensorquill.mcp_source import Source, ToolError
from test_mcp_outputs import listed, read, selection
from test_mcp_access_dispatch import ask
from test_mcp_run_summary import records_file, saved_evidence, status_store


def _run(tmp_path):
    path = tmp_path / "training.rank0.jsonl"
    rows = [{"attempt": 9, "step": 1, "grad_norm": 1.0,
             "checkpoint": {"save": {"folder": "private-checkpoint", "after_step": 0}}},
            {"attempt": 9, "step": 2, "grad_norm": 2.25},
            {"attempt": 9, "step": 2, "grad_norm": 3.75},
            {"attempt": 2, "step": 2, "grad_norm": 4.5, "checkpoint": {"load": {"saved_after_step": 0}}},
            {"attempt": 2, "step": 3, "grad_norm": float("nan")}]
    path.write_text("".join(json.dumps(dict(row, rank=0, run_id="training", schema_version=1)) + "\n"
                            for row in rows))
    return Source(path)


def _items(source, args):
    answer = ask(source, "get_output", args)
    items = list(answer["items"])
    while following := answer["pagination"]["next_call"]:
        assert not answer["fragment"]
        answer = ask(source, **{"name": following["tool"], "arguments": following["arguments"]})
        items.extend(answer["items"])
    assert not answer["fragment"]
    return items


def test_detectors_keep_warming_and_unconfigured_checks_even_without_incidents(tmp_path):
    source = Source(records_file(tmp_path, steps=3))
    listing = listed(source)
    verdict = read(source, selection(listing, "detectors"))
    item, = verdict["items"]
    assert item["kind"] == "judgment"
    checks = item["payload"]["kind_checks"]
    assert checks == source.open(None)["evidence"]["kind_checks"]
    assert checks["grad_spike"]["enough_history"] is False
    assert checks["moe_imbalance"]["value"] == "not_configured"
    assert "warming_up_or_pending" in verdict["coverage"]["reasons"]
    incidents = read(source, selection(listing, "incidents"))
    assert not incidents["items"]
    assert incidents["coverage"]["status"] == "partial"


def test_exact_history_never_substitutes_another_attempt_for_an_absent_observation(tmp_path):
    source = _run(tmp_path)
    listing = listed(source)
    args = selection(listing, "history", attempt=9, from_step=2, to_step=3, limit=1)
    items = _items(source, args)
    assert [i["occurrence"] for i in items] == [
        {"rank": 0, "attempt": 9, "step": 2, "ordinal": 0},
        {"rank": 0, "attempt": 9, "step": 2, "ordinal": 1}]
    assert [i["payload"]["metrics"]["grad_norm"] for i in items] == [2.25, 3.75]
    assert all(i["kind"] == "recorded" and i["payload"]["superseded"] for i in items)
    current, = _items(source, dict(args, attempt=2))
    assert current["payload"]["metrics"]["grad_norm"] == 4.5
    assert not current["payload"]["superseded"]
    missing = read(source, dict(args, from_step=3, to_step=4))
    assert not missing["items"] and missing["coverage"]["status"] == "missing"
    assert "no_observations" in missing["coverage"]["reasons"]
    with pytest.raises(ToolError, match="invalid_selection"):
        read(source, dict(args, attempt=3))


def test_links_from_findings_keep_the_rank_attempt_step_and_guidance(tmp_path):
    source = _run(tmp_path)
    report = mcp_summary._sealed(source, None)
    listing = listed(source, rank=0)
    incidents = _items(source, selection(listing, "incidents", rank=0))
    incident, = [i for i in incidents if i["payload"]["incident"]["kind"] == "non_finite"]
    assert incident["occurrence"] == {"rank": 0, "attempt": 2, "step": 3}
    assert incident["kind"] == "judgment" and "guidance" not in incident["payload"]["incident"]
    ref = incident["payload"]["history_call"]
    assert ref["tool"] == "get_output"
    row, = _items(source, ref["arguments"])
    assert row["payload"]["metrics"]["grad_norm"] == "nan"
    assert (row["occurrence"]["rank"], row["occurrence"]["attempt"], row["occurrence"]["step"]) == (0, 2, 3)
    guidance = _items(source, selection(listing, "guidance", rank=0))
    index = incident["payload"]["incident"]["index"]
    guide, = [g for g in guidance if g["payload"]["index"] == index]
    assert guide["kind"] == "derived"
    assert guide["payload"]["guidance"] == report["incidents"][index - 1]["guidance"]
    assert guide["payload"]["guidance"]["supporting_measurements"]
    assert guide["payload"]["next_checks"] == [c for c in report["next_checks"] if c["incident"] == index]
    last = 2**63 - 1
    row = {"run_id": "training", "rank": 0, "attempt": 2, "step": last, "grad_norm": float("nan")}
    source.path.write_text(json.dumps(row) + "\n")
    incident = _items(source, selection(listed(source), "incidents"))[0]
    exact = incident["payload"]["history_call"]["arguments"]
    assert exact["from_step"] == last and "to_step" not in exact
    assert _items(source, exact)[0]["occurrence"]["step"] == last


def test_resume_and_checkpoint_facts_keep_their_original_positions(tmp_path):
    source = _run(tmp_path)
    listing = listed(source)
    expected = mcp_summary._sealed(source, None)
    attempts = _items(source, selection(listing, "attempts"))
    assert [a["payload"]["attempt"] for a in attempts] == expected["attempts"]
    assert [a["occurrence"]["attempt"] for a in attempts] == [9, 2]
    resolved, = _items(source, selection(listing, "clipping_summary", from_step=2, to_step=3))
    assert resolved["payload"]["attempted"]["updates"] == 1 and resolved["payload"]["excluded"] == 0
    displaced, = _items(source, selection(listing, "clipping_summary", attempt=9))
    assert displaced["payload"]["attempted"]["updates"] == 2 and displaced["payload"]["excluded"] == 1
    assert attempts[0]["payload"]["attempt"]["superseded_rows"] == 2
    assert attempts[1]["payload"]["attempt"]["resumed_from_saved_after_step"] == 0
    checkpoints = read(source, selection(listing, "checkpoints"))
    assert "private-checkpoint" not in json.dumps(checkpoints)
    facts = checkpoints["items"][0]["payload"]["checkpoints"]
    assert facts == expected["provenance"]["checkpoints"]
    assert [(f["event"], f["attempt"], f["step"]) for f in facts["value"]] == [("save", 9, 1), ("load", 2, 2)]


def test_compact_evidence_does_not_fill_missing_attempts_from_a_neighbor(tmp_path):
    source = Source(saved_evidence(tmp_path, compact=True))
    records_file(source.path.parent, "sumrun", steps=80)
    listing = listed(source)
    finding, = read(source, selection(listing, "incidents"))["items"]
    assert finding["kind"] == "recorded"
    assert finding["payload"]["incident"]["class"] == "observation"
    assert "history_call" not in finding["payload"]
    support, = read(source, selection(listing, "support"))["items"]
    assert support["payload"]["compact"] == json.loads(source.path.read_text())["compact"]
    for name in ("history", "attempts"):
        result = read(source, selection(listing, name))
        assert result["coverage"]["status"] == "missing" and not result["items"]
        assert "not_in_saved_evidence" in result["coverage"]["reasons"]


def test_missing_or_unreadable_rank_never_inherits_other_verdicts_or_order(tmp_path):
    path = status_store(tmp_path)
    (path / "rank=1" / "incidents.json").unlink()
    source = Source(path)
    missing = listed(source, rank=1)
    detectors = read(source, selection(missing, "detectors", rank=1))
    assert detectors["coverage"]["status"] == "missing" and not detectors["items"]
    whole = read(source, selection(listed(source), "detectors"))
    assert whole["items"] and whole["coverage"]["status"] == "partial"
    assert whole["provenance"]["scope"]["ranks_covered"] == [0]
    (path / "rank=0" / "attempts.json").write_text("broken")
    listing = listed(source, rank=0)
    for name in ("history", "attempts", "checkpoints", "clipping_summary"):
        descriptor, = [i["payload"] for i in listing["items"] if i["payload"]["name"] == name]
        assert not descriptor["available"] and descriptor["reason"] == "attempt_order_unreadable"
    history = read(source, selection(listing, "history", rank=0))
    assert not history["items"]
    assert "attempt_order_unreadable" in history["coverage"]["reasons"]
    assert history["coverage"]["status"] == "missing"
    whole = read(source, selection(listed(source), "history"))
    assert {"check": "history", "rank": 0, "reason": "attempt_order_unreadable"} in whole["coverage"]["not_checked"]


@needs_pyarrow
def test_store_recovery_uses_the_recorded_order_load_and_rolled_back_probes(tmp_path):
    earlier, later = _first(), _later(again=False)
    earlier[9]["checkpoint"] = {"save": {"folder": "private-checkpoint", "after_step": 12479}}
    later[0]["checkpoint"] = {"load": {"saved_after_step": 12479}}
    source = Source(_store(tmp_path, earlier + later, [FIRST, LATER]))
    listing = listed(source, rank=0)
    rows = _items(source, selection(listing, "history", rank=0, from_step=12480, to_step=12481))
    assert [r["occurrence"] for r in rows] == [{"rank": 0, "attempt": a, "step": 12480, "ordinal": 0}
                                               for a in (FIRST, LATER)]
    assert [r["payload"]["superseded"] for r in rows] == [True, False]
    metrics = [r["payload"]["metrics"] for r in rows]
    assert [m["scalars"]["loss"] for m in metrics] == [1, 2]
    assert [m["probe"]["head"]["norm"] for m in metrics] == [1, 2]
    assert [m["moe"]["moe.0"] for m in metrics] == [[9, 1], [5, 5]]
    assert rows[1]["payload"]["load"]["saved_after_step"] == 12479
    old, new = _items(source, selection(listing, "attempts", rank=0, limit=1))
    assert old["payload"]["attempt"]["superseded_rows"] == 11
    assert new["payload"]["attempt"]["resumed_from_saved_after_step"] == 12479
    facts, = _items(source, selection(listing, "checkpoints", rank=0))
    assert "private-checkpoint" not in json.dumps(facts)
    assert [(e["event"], e["attempt"], e["step"]) for e in facts["payload"]["checkpoints"]["value"]] == [
        ("save", FIRST, 12479), ("load", LATER, 12480)]
    next(source.path.rglob("*.parquet")).write_bytes(b"broken")
    listing = listed(source, rank=0)
    for name in ("history", "checkpoints", "attempts"):
        result = read(source, selection(listing, name, rank=0))
        assert "records_unreadable" in result["coverage"]["reasons"]
        assert result["coverage"]["status"] == "missing" and not result["items"]
        assert str(tmp_path) not in json.dumps(result)


@needs_pyarrow
def test_all_ranks_findings_open_only_the_named_rank_even_when_attempt_numbers_coincide(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tensorquill.flight import records_to_batch
    from test_stored_judgment_report import rows

    source = Source(status_store(tmp_path))
    for rank in (0, 1):
        records = rows("sumstore", rank, 1, 0, 60, nan_at=20 * (rank + 1), every=1)
        part = next((source.path / f"rank={rank}").rglob("*.parquet"))
        pq.write_table(pa.Table.from_batches([records_to_batch(records)]), part)
    listing = listed(source)
    incidents = _items(source, selection(listing, "incidents"))
    assert [row["occurrence"].get("rank") for row in incidents] == [0, 1, None]
    assert "history_call" not in incidents[2]["payload"]
    for rank in (0, 1):
        call = incidents[rank]["payload"]["history_call"]
        item, = _items(source, call["arguments"])
        assert item["occurrence"] == {"rank": rank, "attempt": 1, "step": 20 * (rank + 1), "ordinal": 0}
        assert item["payload"]["metrics"]["grad_norm"] == "nan"


@needs_pyarrow
def test_paging_stops_on_transient_rank_loss_even_after_the_rank_recovers(tmp_path, monkeypatch):
    from tensorquill import evidence_records

    source = Source(_store(tmp_path, _first() + _later(False), [FIRST, LATER]))
    read_parts = evidence_records._ordered_records
    following = read(source, selection(listed(source), "history", limit=1))["pagination"]["next_call"]

    def broken(*args, **kwargs):
        raise OSError(5, "Input/output error", "private-folder/part.parquet")

    monkeypatch.setattr(evidence_records, "_ordered_records", broken)
    with pytest.raises(ToolError, match="stale_continuation"):
        read(source, following["arguments"])
    monkeypatch.setattr(evidence_records, "_ordered_records", read_parts)
    with pytest.raises(ToolError, match="stale_continuation"):
        read(source, following["arguments"])


def test_saved_all_ranks_does_not_offer_links_to_assumed_history_or_unstated_verdicts(tmp_path):
    from test_mcp_bounded_replies import all_ranks

    source = Source(all_ranks(tmp_path, incidents=1, ranks=2, layers=1))
    listing = listed(source)
    assert not next(i["payload"] for i in listing["items"] if i["payload"]["name"] == "detectors")["available"]
    item, = _items(source, selection(listing, "incidents"))
    assert item["occurrence"] == {"rank": 0, "step": 100}
    assert "history_call" not in item["payload"]
    assert item["payload"]["history_unavailable"] == "not_in_saved_evidence"
    detectors = read(source, selection(listing, "detectors"))
    assert not detectors["items"] and "kind_checks_not_stated" in detectors["coverage"]["reasons"]
    assert detectors["coverage"]["not_checked"] == listing["coverage"]["not_checked"]


def test_missing_parts_leave_the_original_finding_but_no_observation_or_history_link(tmp_path, monkeypatch):
    from tensorquill import evidence_records

    def unreadable(*args, **kwargs):
        raise OSError(5, "input/output error", "private-folder/part.parquet")

    monkeypatch.setattr(evidence_records, "_ordered_records", unreadable)
    source = Source(status_store(tmp_path))
    listing = listed(source, rank=1)
    result = read(source, selection(listing, "incidents", rank=1))
    finding = result["items"][0]
    assert finding["occurrence"] == {"rank": 1, "attempt": 1, "step": 40}
    assert "history_call" not in finding["payload"]
    assert finding["payload"]["history_unavailable"] == "records_unreadable"
    assert "records_unreadable" in result["coverage"]["reasons"]
    assert "private-folder" not in json.dumps(result)
    assert result["coverage"]["status"] == "partial"
    assert result["coverage"]["not_checked"][-1] == {"check": "history", "rank": 1, "reason": "records_unreadable"}


def test_compacted_samples_report_unrecoverable_omissions(tmp_path):
    from tensorquill import compact, evidence_rank

    capture = _first()
    evidence = evidence_rank._build_evidence(capture, None)
    document = compact.compact_evidence(evidence, window=0)
    path = tmp_path / "short.evidence.json"
    path.write_text(json.dumps(document))
    source = Source(path)
    result = read(source, selection(listed(source), "support"))
    marker = document["compact"]
    assert marker["steps"]["omitted"] and marker["samples"]["omitted"]
    assert result["coverage"]["omissions"] == [
        {"reason": "compact", "field": field, "count": marker[field]["omitted"]} for field in ("steps", "samples")]
    assert result["items"][0]["payload"]["samples"] == document["samples"]


@needs_pyarrow
def test_foreign_owner_cannot_supply_history_or_resume_details(tmp_path):
    wrong = [dict(row, run_id="another") for row in _first() + _later(False)]
    source = Source(_store(tmp_path, wrong, [FIRST, LATER]))
    listing = listed(source)
    for name in ("history", "attempts", "checkpoints", "clipping_summary"):
        answer = read(source, selection(listing, name))
        assert not answer["items"]
        assert answer["coverage"]["status"] == "missing"
        assert "history_owner_mismatch" in answer["coverage"]["reasons"]
        assert "another" not in json.dumps(answer)


def test_scalar_led_order_is_shared_with_rollback_without_attaching_a_scalar_as_training(tmp_path):
    from tensorquill.evidence_records import resolve_attempts
    from test_mcp_attempt_series import _row, _scalar, _write

    records = [_scalar(9, 1, .5), _row(2, 10, 2), _row(9, 10, 9), _scalar(5, 10, 7)]
    source = Source(_write(tmp_path / "r.jsonl", records))
    listing = listed(source)
    attempts = _items(source, selection(listing, "attempts"))
    assert [i["occurrence"]["attempt"] for i in attempts] == [9, 2, 5]
    assert read(source, selection(listing, "clipping_summary", attempt=5))["coverage"]["status"] == "missing"
    assert attempts[0]["payload"]["attempt"]["superseded_rows"] == 1
    assert attempts[-1]["payload"]["attempt"]["status"] == "scalar_only"
    history = _items(source, selection(listing, "history", limit=1))
    assert [(i["occurrence"]["attempt"], i["payload"]["superseded"]) for i in history] == [(2, False), (9, True)]
    assert [i["payload"]["metrics"]["scalars"]["loss"] for i in history if not i["payload"]["superseded"]] == [
        r["scalars"]["loss"] for r in resolve_attempts(records) if r["schema_version"] == 1] == [2]
    missing = read(source, selection(listing, "history", attempt=5))
    assert missing["coverage"]["status"] == "missing" and not missing["items"]


def test_nested_history_secrets_and_withheld_numeric_labels_stay_private_through_reassembly(tmp_path):
    from test_mcp_attempt_series import _row, _scalar, _write

    scalars = {"accessKey": 2.5, "api_key": 2., "rawSampleId_45299": 7., "layer.5.PID.loss": 4.,
               "workerToKen": 8., "mask_token_ids": 6., "loss.train": 3.}
    probe = {"head": {"norm": 1., "password": "private-head"}, "api_key": "private-marker",
             "attention": [{"webhookURL": {"value": "private-address"}}],
             "histograms": {"blocks.0": {"counts": list(range(14000))}}}
    row = dict(_row(9, 10, 1), scalars=scalars, probe=probe)
    row["layers"]["blocks.0"]["credentials"] = 715414751
    logged = dict(_scalar(9, 10, .5), scalars=scalars)
    source = Source(_write(tmp_path / "r.jsonl", [row, logged]))
    listing = listed(source)
    answer = ask(source, "get_output", selection(listing, "history"))
    chunks = bytearray()
    while True:
        assert answer["fragment"]["target"] == "item"
        assert len(chunks) == answer["pagination"]["offset"]
        chunks.extend(answer["fragment"]["chunk"].encode())
        call = answer["pagination"]["next_call"]
        if not call:
            break
        answer = ask(source, "get_output", call["arguments"])
        assert answer == ask(source, "get_output", call["arguments"])
    metrics = json.loads(chunks)["payload"]["metrics"]
    evaluation, = _items(source, selection(listing, "evaluations"))
    support, = _items(source, selection(listing, "support"))
    output = json.dumps([metrics, evaluation, support], ensure_ascii=False)
    for hidden in (*list(scalars)[:5], "password", "webhookURL", "credentials", "private-", "715414751"):
        assert hidden not in output
    assert metrics["probe"]["head"]["norm"] == 1.
    assert metrics["probe"]["histograms"] == probe["histograms"]
    assert all(type(value) in (float, int) for value in metrics["scalars"].values())
    assert sorted(metrics["scalars"].values()) == sorted(scalars.values())
    assert all(metrics["scalars"][key] == scalars[key] for key in ("mask_token_ids", "loss.train"))
    assert evaluation["payload"]["scalars"] == metrics["scalars"]
    assert set(evaluation["payload"]["names"]) == set(metrics["scalars"])


def test_withheld_gradient_names_remain_opaque_in_findings_and_guidance(tmp_path):
    from test_mcp_attempt_series import _row, _write

    gradients = {"rawSampleId_45299": float("nan"), "workerToken": float("inf"), "valid.weight": 3.5}
    source = Source(_write(tmp_path / "r.jsonl", [dict(_row(9, 10, 9), grad_norms=gradients)]))
    listing = listed(source)
    row, = _items(source, selection(listing, "history"))
    names = row["payload"]["metrics"]["grad_norms"]
    assert names["valid.weight"] == 3.5
    hidden = {name for name, value in names.items() if value in ("nan", "inf")}
    assert len(hidden) == 2
    for output in ("incidents", "guidance"):
        text = json.dumps(_items(source, selection(listing, output)))
        assert all(label not in text for label in ("rawSampleId_45299", "workerToken"))
        assert all(label in text for label in hidden)


def test_capture_and_history_agree_on_private_maps_and_rejected_metadata():
    from tensorquill.mcp_observations import observations

    row = {"grad_norms": {"workerToken": 1.5, "api_key": "nan", "w": 0},
           "layers": {"workerToken": {"mean": 1.5, "secret": 17}},
           "probe": {"head": {"module": "workerToken", "norm": 9}, "api_key": "private-marker"},
           "moe": {"workerToken": [2, 3]}, "moe_top_k": {"workerToken": 2},
           "checkpoint": {"grad_norms": {"api_key": 77891}, "params": {"workerToken": {"positions": 77892}}},
           "replica": {"params": {"workerToken": {"shape": [5], "fp": [2., 3.], "dtype": "float32"}}},
           "replica_spread": {"workerToken": [1.0, 2.0, 3.0]},
           "token_entropy_refused": {"workerToken": 17},
           "token_entropy": {"workerToken": {"mean": 1., "scoring": "sigmoid", "text": "private-text"}},
           "moe_stats": {"workerToken": {"called": False, "held": True}},
           "scalars": {"accessKey": "private-scalar", "mask_token_ids": 8, "~0": 5}}
    for capture in (True, False):
        value = observations(row, capture=capture)
        alias, = [key for key, number in value["grad_norms"].items() if number == 1.5]
        assert alias.startswith("~") == capture
        assert len(value["grad_norms"]) == 3 and "nan" in value["grad_norms"].values()
        assert value["grad_norms"]["w"] == 0
        assert value["moe"][alias] == [2, 3] and value["moe_top_k"][alias] == 2
        assert value["moe_stats"][alias] == {"called": False, "held": True}
        assert value["replica_spread"][alias] == [1., 2., 3.]
        assert value["replica"]["params"][alias] == row["replica"]["params"]["workerToken"]
        assert all(item is None for group in value["checkpoint"].values() for item in group.values())
        assert value["token_entropy"][alias]["scoring"] == "sigmoid"
        assert alias in value["token_entropy_refused"]
        assert "private-text" not in json.dumps(value)
        assert value["probe"]["head"]["module"] == alias
        assert value["layers"][alias]["mean"] == 1.5
        assert value["scalars"]["mask_token_ids"] == 8 and None in value["scalars"].values()
        assert all(k not in json.dumps(value) for k in
                   ("workerToken", "accessKey", "api_key", "private-marker", "private-scalar", '"secret"'))


def test_hidden_stalled_weights_share_history_aliases_in_every_report_projection(tmp_path):
    from test_mcp_attempt_series import _write
    from test_stalled_precision import records_of

    def rename(value):
        if isinstance(value, list):
            return [rename(item) for item in value]
        if isinstance(value, dict):
            return {rename(key): rename(item) for key, item in value.items()}
        if isinstance(value, str):
            return {"w": "rawSampleId_45299", "n": "workerToken"}.get(value, value)
        return value

    records = rename(records_of("bf16_then_fp32_later_onset"))
    records[0]["grad_norms"].update({"rawSampleId_45299": 1.2, "workerToken": 1.1})
    source = Source(_write(tmp_path / "r.jsonl", records))
    listing = listed(source)
    first, = _items(source, selection(listing, "history", to_step=1))
    parameters = first["payload"]["metrics"]["grad_norms"]
    stall, = [k for k, v in parameters.items() if v == 1.2]
    precise, = [k for k, v in parameters.items() if v == 1.1]
    assert stall != precise
    for descriptor in listing["items"]:
        name = descriptor["payload"]["name"]
        if name == "history":
            continue
        result = read(source, selection(listing, name))
        text = json.dumps(result)
        assert "rawSampleId_45299" not in text and "workerToken" not in text, name
        if name in ("detectors", "provenance", "guidance"):
            assert precise in text, name
        if name in ("incidents", "support", "guidance"):
            assert stall in text, name
        if name == "detectors":
            checks = result["items"][0]["payload"]["kind_checks"]
            assert "packed_first_token_supervised" in checks
            assert checks["stalled_weights"]["below_precision"]["parameters"] == [precise]


def test_packed_checks_are_schema_fields_even_when_the_same_words_are_private_scalar_labels(tmp_path):
    from tensorquill.mcp_observations import observations
    from test_packed_targets import note, record

    row = record(tmp_path, note(), note(labels=[7, 8, 9, 10, 2]))
    checks = row["data"]["packed"]
    assert checks[0]["first_token"]["violations"] == 0
    assert checks[1]["first_token"]["violations"] > 0
    values = {"first_token": 7, "last_token": 18, "token_entropy_refused": 4}
    entry = {"data": row["data"], "scalars": values, "checkpoint": {"token": "private-marker"}}
    protected = observations(entry, capture=True)
    assert protected["data"]["packed"] == checks
    assert not values.keys() & protected["scalars"].keys()
    assert sorted(protected["scalars"].values()) == [4, 7, 18]
    assert "private-marker" not in json.dumps(protected)


def test_routing_measurements_keep_assignments_and_experts_per_token(tmp_path):
    import _guidance_model_cases as cases
    from test_mcp_attempt_series import _write

    source = Source(_write(tmp_path / "router.jsonl", cases.imbalance_records(top_k=2)))
    listing = listed(source)
    report = mcp_summary._sealed(source, None)
    entry, = [i for i in report["incidents"] if i["kind"] == "moe_imbalance"]
    guide, = [i["payload"]["guidance"] for i in _items(source, selection(listing, "guidance"))
              if i["payload"]["index"] == entry["index"]]
    samples = [m["value"] for m in guide["supporting_measurements"]
               if isinstance(m["value"], dict) and "assignments" in m["value"]]
    assert samples[0]["assignments"] == 1560 and samples[0]["experts_per_token"] == 2
    assert guide == entry["guidance"]


def test_private_scalar_named_for_the_objective_cannot_change_a_declared_loss_or_its_guidance(tmp_path):
    from test_loss_weighting import _row
    from test_mcp_attempt_series import _write

    rows = [_row(1.85), _row(1.25, step=1)]
    rows[0]["scalars"] = {"token_mean": 0., "workerToken": 1.}
    rows[1]["scalars"] = {"token_mean": 5., "workerToken": 2.5}
    source = Source(_write(tmp_path / "loss.jsonl", rows))
    listing = listed(source)
    expected, = mcp_summary._sealed(source, None)["incidents"]
    finding, = _items(source, selection(listing, "incidents"))
    entry = finding["payload"]["incident"]
    assert entry["record"]["objective"] == "token_mean"
    assert entry["sentence"] == expected["sentence"]
    guide, = _items(source, selection(listing, "guidance"))
    assert guide["payload"]["guidance"] == expected["guidance"]
    context = entry["record"]["scalars"]
    assert context.keys().isdisjoint(rows[1]["scalars"])
    last = _items(source, selection(listing, "history"))[-1]["payload"]["metrics"]["scalars"]
    assert {k: v["value"] for k, v in context.items()} == last and len(last) == 2
    assert sorted((v["value"], v["median_before"]) for v in context.values()) == [(2.5, 1.), (5., 0.)]
    support, = _items(source, selection(listing, "support"))
    assert support["payload"]["data_and_batch"]["carried"]["loss_weighting"]["last"]["objective"] == "token_mean"


def test_incident_scalar_context_stays_numeric_and_matches_the_guidance_reference(tmp_path):
    from test_mcp_attempt_series import _row, _write

    rows = [dict(_row(9, 1, 3.), scalars={"workerToken": 1.}),
            dict(_row(9, 2, 1.), scalars={"workerToken": 2.5}, grad_norm=float("nan"))]
    source = Source(_write(tmp_path / "r.jsonl", rows))
    listing = listed(source)
    finding, = _items(source, selection(listing, "incidents"))
    context = finding["payload"]["incident"]["record"]["scalars"]
    label, = context
    assert label != "workerToken" and context[label] == {"value": 2.5, "median_before": 1.}
    guidance, = _items(source, selection(listing, "guidance"))
    measures = guidance["payload"]["guidance"]["supporting_measurements"]
    scalar, = [m for m in measures if m["name"].startswith("scalars.")]
    assert scalar["name"] == "scalars." + label and scalar["value"] == context[label]
    assert "workerToken" not in json.dumps([guidance, finding])


def test_parameter_name_only_redacts_prose_about_its_own_incident(tmp_path):
    from test_loss_weighting import _row
    from test_mcp_attempt_series import _write

    rows = [dict(_row(1.85), grad_norms={"token_mean": float("nan")}), _row(1.25, step=1)]
    source = Source(_write(tmp_path / "loss.jsonl", rows))
    listing = listed(source)
    first, loss = _items(source, selection(listing, "incidents"))
    assert "token_mean" not in json.dumps(first)
    expected = mcp_summary._sealed(source, None)["incidents"][1]
    assert loss["payload"]["incident"]["sentence"] == expected["sentence"]
    one, two = _items(source, selection(listing, "guidance"))
    assert "token_mean" not in json.dumps(one)
    assert two["payload"]["guidance"] == expected["guidance"]


def test_extra_private_metadata_in_saved_observations_is_never_a_measurement(tmp_path):
    path = saved_evidence(tmp_path)
    saved = json.loads(path.read_text())
    incident = saved["incidents"][0]
    incident["api_key"] = "private-incident"
    saved["incidents"].append({"kind": "unrecognized", "class": "observation", "step": 3,
                               "accessKey": "private-extra", "diagnostic": 42})
    incident["scalars"] = {"workerToken": {"value": 3., "median_before": 1., "password": "private-reading"}}
    saved["kind_checks"]["grad_spike"]["api_key"] = "private-verdict"
    saved["samples"] = [{"router": "known", "step": 1, "secret": "private-sample"}]
    path.write_text(json.dumps(saved))
    source = Source(path)
    listing = listed(source)
    for name in ("incidents", "guidance", "support", "detectors"):
        output = read(source, selection(listing, name))
        assert output["items"]
        assert all(hidden not in json.dumps(output) for hidden in
                   ("workerToken", "api_key", "accessKey", "private-extra", "private-incident",
                    "private-reading", "private-verdict", "private-sample"))
    facts = _items(source, selection(listing, "guidance"))[-1]["payload"]["guidance"]["observed"]["facts"]
    assert any(f["source_field"] == "diagnostic" and f["value"] == 42 for f in facts)


@pytest.mark.parametrize("family", ["router", "loss", "optimizer", "frozen", "trend"])
def test_private_entity_references_keep_typed_evidence_across_model_families(tmp_path, family):
    import _guidance_model_cases as cases
    from test_loss_weighting import _row
    from test_mcp_attempt_series import _write

    if family == "router":
        original, rows = cases.ROUTER, cases.imbalance_records(top_k=2)
    elif family == "loss":
        original, rows = "nll", [_row(1.85), _row(1.25, step=1)]
    elif family == "optimizer":
        original, rows = cases.STALLED, cases.stalled_records()
    elif family == "frozen":
        original, rows = cases.FROZEN, cases.frozen_records()
    else:
        original = "weight.test"
        rows = [dict(step=i, rank=0, weight_norms={original: 2.5+i}, update_rms={original: float(i+1)},
                     grad_norms={original: i*.1}, lr=[.1]) for i in range(128)]
    rows = json.loads(json.dumps(rows).replace(original, "workerToken"))
    source = Source(_write(tmp_path / "r.jsonl", rows))
    listing = listed(source)
    items = {}
    for name in ("incidents", "guidance", "detectors", "support"):
        items[name] = _items(source, selection(listing, name))
        assert "workerToken" not in json.dumps(items[name]), name
    carried = items["support"][0]["payload"]["learning_and_numerics"]["carried"]
    if family == "router":
        label, = carried["expert_load"]["routers"]
        assert label == items["incidents"][0]["payload"]["incident"]["record"]["router"]
    elif family == "loss":
        assert carried["training_loss"]["last"]["name"] == items["incidents"][0]["payload"]["incident"]["record"]["name"]
    elif family == "optimizer":
        record = items["incidents"][0]["payload"]["incident"]["record"]
        assert record["optimizer"]["not_held"] == record["parameters"] and record["optimizer"]["not_held_count"] == 1
    elif family == "frozen":
        record = items["incidents"][0]["payload"]["incident"]["record"]
        label, = record["parameters"]
        assert record["evidence"][label]["positions_changed"] == 3
        facts = items["guidance"][0]["payload"]["guidance"]["observed"]["facts"]
        assert next(f["value"] for f in facts if f["source_field"] == "evidence") == record["evidence"]
        from tensorquill import evidence

        saved = evidence.build_evidence(rows)
        saved["incidents"][0]["evidence"]["workerToken"]["api_key"] = "private-marker"
        path = tmp_path / "frozen.evidence.json"
        path.write_text(json.dumps(saved))
        saved_source = Source(path)
        saved_guide, = _items(saved_source, selection(listed(saved_source), "guidance"))
        assert "private-marker" not in json.dumps(saved_guide)
        facts = saved_guide["payload"]["guidance"]["observed"]["facts"]
        assert next(f["value"] for f in facts if f["source_field"] == "evidence") == record["evidence"]
    else:
        assert carried["weight_jumps"]["largest"][0]["name"] == carried["update_trends"]["lowest"][0]["name"]
