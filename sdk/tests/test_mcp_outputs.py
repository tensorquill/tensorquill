"""Discover exact report projections and compare them with the original readers."""

import json
import shutil

import pytest

from tensorquill import compare, mcp_other_runs, mcp_outputs, mcp_summary
from tensorquill.mcp_source import Source, ToolError
from _mcp_access import check_result, read_call
from test_mcp_run_summary import (PRIVATE, SECRET_WORD, SIGNED, cleaning, fitting, no_secret, records_file,
                                  saved_evidence, status_store)


def listed(source, **arguments):
    return mcp_outputs.list_outputs(source, arguments, fitting(512), cleaning(source))


def selection(listing, name, **selectors):
    item, = [i for i in listing["items"] if i["payload"]["name"] == name]
    return read_call(listing, "get_output", item["id"], **selectors)["arguments"]


def read(source, arguments, fits=None):
    return mcp_outputs.get_output(source, arguments, fits or fitting(512), cleaning(source))


@pytest.mark.parametrize("compact", [False, True])
def test_saved_report_without_records_preserves_unknowns(tmp_path, compact):
    source = Source(saved_evidence(tmp_path, compact))
    report = mcp_summary._sealed(source, None)
    listing = listed(source)
    assert [row["payload"]["name"] for row in listing["items"]] == [
        "progress", "setup", "provenance", "config", "evaluations", "comparison", "comparison_setup_config",
        "detectors", "incidents", "guidance", "support", "attempts", "history", "checkpoints", "clipping_summary"]
    assert listing["freshness"]["current"] is None
    assert listing["provenance"]["scope"] == report["scope"]
    assert listing["pagination"]["next_call"] is None
    args = selection(listing, "progress")
    answer = read(source, args)
    assert answer["freshness"] == report["progress"]["freshness"]
    assert answer["provenance"]["source_limitations"] == report["source_limitations"]
    assert answer["coverage"]["status"] == "partial"
    item, = answer["items"]
    assert item["kind"] == "judgment"
    assert item["payload"]["progress"] == report["progress"]
    assert item["payload"]["coverage"] == report["coverage"]
    assert item["payload"]["progress"]["run_state"]["state"] == "healthy"
    for name, reason in (("clipping_summary", "not_in_saved_evidence"), ("evaluations", "not_in_saved_evidence"), ("config", "manifest_missing"),
                         ("comparison", "insufficient_runs")):
        result = read(source, selection(listing, name))
        assert not result["items"]
        assert result["coverage"]["status"] == "missing"
        assert reason in result["coverage"]["reasons"]
    provenance, = read(source, selection(listing, "provenance"))["items"]
    assert provenance["payload"]["provenance"]["datasets"]["reason_code"] == "not_in_saved_evidence"
    assert provenance["payload"]["provenance"]["hardware"] == report["provenance"]["hardware"]


def _user_config(loss):
    return {"record": {"scalars": {"loss": loss}}, "guidance": {"record": {"scalars": {"score": loss + 0.375}}},
            "facts": {"source_field": "module", "value": "token_mean"}, "modules": ["first_token"],
            "trial": "config-only-marker"}


def test_config_and_recorded_setup_are_independent_and_private(tmp_path):
    path = records_file(tmp_path, "train", 5)
    manifest = tmp_path / "train.run.json"
    manifest.write_text(json.dumps({
        "schema_version": 1, "run_id": "train", "project": "p", "world_size": 1,
        "config": {**_user_config(0.25), "lr": 0.012345, "note": f"password={SECRET_WORD}", "url": SIGNED,
                   "weights": PRIVATE, "git": {"branch": "opted-in-branch"}},
        "hardware": {"cpu_count": {"value": 313}}, "capture": {"mode": "diagnostic"},
    }))
    source = Source(path)
    report = mcp_summary._sealed(source, None)
    listing = listed(source)
    assert "opted-in-branch" not in json.dumps(listing)
    setup, = read(source, selection(listing, "setup"))["items"]
    assert setup["payload"]["capture"]["mode"]["value"] == "diagnostic"
    assert setup["payload"]["capture"]["mode"]["state"] == "declared"
    assert "batch_plan" not in setup["payload"]["capture"]
    assert setup["payload"]["hardware"]["cpu_count"]["value"] == 313
    assert setup["payload"]["hardware"]["cpu_count"]["observed_at"] == "init"
    assert setup["payload"]["setup_provenance"] == report["provenance"]["setup_provenance"]
    facts = read(source, selection(listing, "provenance"))
    assert "config" not in facts["items"][0]["payload"]["provenance"]
    for value in (listing, setup, facts, read(source, selection(listing, "progress"))):
        no_secret(json.dumps(value))
        assert "opted-in-branch" not in json.dumps(value)
        assert "0.012345" not in json.dumps(value)
    answer = read(source, selection(listing, "config"))
    no_secret(json.dumps(answer))
    fact = answer["items"][0]["payload"]["config"]
    assert fact == cleaning(source)(report["provenance"]["config"])
    assert fact["state"] == "declared" and fact["value"]["lr"] == 0.012345
    assert fact["value"]["git"]["branch"] == "opted-in-branch"
    assert _user_config(0.25).items() <= fact["value"].items()
    assert "hardware" not in answer["items"][0]["payload"]
    manifest.write_text(manifest.read_text().replace("0.012345", "0.012346"))
    with pytest.raises(ToolError, match="stale_selection"):
        read(source, selection(listing, "config"))


def _history(tmp_path):
    path = tmp_path / "eval.rank0.jsonl"
    rows = [{"step": 3, "lr": 0.1}, {"step": 5, "seq": 1, "scalars": {"score": 0.25}},
            {"attempt": 2, "step": 4, "lr": 0.1}, {"attempt": 2, "step": 5, "seq": 1, "scalars": {"score": 0.5}},
            {"attempt": 2, "step": 5, "seq": 1, "scalars": {"score": 0.75}},
            {"attempt": 2, "step": 6, "seq": 1, "scalars": {"score": 0.875}}]
    for row in rows:
        if "seq" in row:
            row.update(schema_version=2, record="scalars")
    path.write_text("".join(json.dumps({"schema_version": 1, "run_id": "eval", "rank": 0,
                                       "attempt": 8, **r}) + "\n" for r in rows))
    return Source(path)


def test_evaluations_preserve_written_order_coordinates_and_association(tmp_path):
    source = _history(tmp_path)
    listing = listed(source, rank=0, q="EVAL")
    assert len(listing["items"]) == 1
    report = mcp_summary._sealed(source, 0)
    args = selection(listing, "evaluations", rank=0, from_step=5, to_step=6)
    answer = read(source, args)
    values = [0.25, 0.5, 0.75]
    expected = [{"id": args["id"], "kind": "recorded", "precision": None, "selectors": [],
                 "occurrence": {"rank": 0, "attempt": attempt, "step": 5, "seq": 1, "ordinal": i},
                 "payload": {**report["checkpoints_and_evaluations"]["evaluations"][i],
                             "scalars": {"score": values[i]}}}
                for i, attempt in enumerate([8, 2, 2])]
    check_result(answer, source=listing["source"], generation=listing["generation"], selectors=args,
                 items=expected, status="partial", reasons=["not_checked"],
                 not_checked=report["coverage"]["degraded_required_checks"])
    assert answer["coverage"]["not_checked"][0]["check"] == "resume_lr"
    assert [r["payload"]["superseded"] for r in answer["items"]] == [True, False, False]
    assert answer["freshness"]["judged_to_step"] == 4
    assert all(r["payload"]["association"] == "unassociated_no_verified_checkpoint_match" for r in answer["items"])
    assert read(source, dict(args, attempt=8))["items"] == expected[:1]
    with pytest.raises(ToolError, match="invalid_selection"):
        read(source, dict(args, attempt=42))
    with pytest.raises(ToolError, match="invalid_selection"):
        read(source, dict(args, to_step=3))
    first = read(source, dict(args, limit=2))
    assert first["items"] == expected[:2]
    more = first["pagination"]["next_call"]
    second = read(source, more["arguments"])
    assert second["items"] == expected[2:] and second["pagination"]["next_call"] is None
    assert read(source, more["arguments"]) == second


def test_scoped_ids_and_reader_generation_prevent_retargeting(tmp_path):
    source = _history(tmp_path)
    listing = listed(source)
    args = selection(listing, "progress")
    assert listed(Source(source.path))["generation"] == listing["generation"]
    other = Source(tmp_path / "second.rank0.jsonl")
    shutil.copyfile(source.path, other.path)
    second = listed(other)
    assert second["source"] != listing["source"]
    with pytest.raises(ToolError, match="stale_selection"):
        read(other, args)
    with pytest.raises(ToolError, match="invalid_selection"):
        read(other, dict(args, generation=second["generation"]))
    for changes in ({"id": "arbitrary"}, {"from_step": 1}, {"attempt": 2}, {"rank": False}):
        with pytest.raises(ToolError, match="invalid_selection"):
            read(source, dict(args, **changes))
    source.path.write_text(source.path.read_text().replace("0.25", "0.26"))
    with pytest.raises(ToolError, match="stale_selection"):
        read(source, args)


@pytest.mark.parametrize("margin", [256, 512])
def test_unsupported_cursor_and_short_budget_refuse_without_read_or_cut(tmp_path, margin):
    source = _history(tmp_path)
    args = selection(listed(source), "progress")
    for handler, selected in ((mcp_outputs.list_outputs, {}), (mcp_outputs.get_output, args)):
        with pytest.raises(ToolError, match="stale_continuation"):
            handler(Source(tmp_path / "missing"), dict(selected, cursor="measurement-page"), fitting(margin),
                    cleaning(source))
        with pytest.raises(ToolError, match="reply_too_large"):
            handler(source, selected, fitting(margin, "x" * 49900), cleaning(source))
    first = listed(source, limit=1)
    assert first["items"] == listed(source)["items"][:1]
    assert first["pagination"]["next_call"]["arguments"]["limit"] == 1
    with pytest.raises(ToolError, match="invalid_selection"):
        listed(source, q=SIGNED)


def test_store_missing_report_retains_judgment_scope_and_rank_gaps(tmp_path, monkeypatch):
    import time

    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    path = status_store(tmp_path)
    (path / "rank=1" / "incidents.json").unlink()
    source = Source(path)
    listing = listed(source)
    expected = mcp_summary._sealed(source, None)
    progress = read(source, selection(listing, "progress"))
    assert progress["provenance"]["scope"] == expected["scope"]
    assert progress["items"][0]["payload"]["progress"] == expected["progress"]
    assert progress["freshness"]["current"] is False
    assert progress["coverage"]["status"] == "partial"
    assert progress["provenance"]["scope"]["ranks_stale_or_unjudged"] == [1]
    assert "not_in_stored_reports" in read(source, selection(listing, "evaluations"))["coverage"]["reasons"]
    single = listed(source, rank=0)
    selected = selection(single, "progress", rank=0)
    rank = read(source, selected)
    assert rank["provenance"]["scope"]["rank"] == 0
    assert rank["freshness"]["current"] is True
    assert rank["items"][0]["payload"]["progress"]["run_state"]["state"] == "unhealthy"
    with pytest.raises(ToolError, match="stale_selection"):
        read(source, dict(selected, rank=1))


def test_comparison_uses_configured_runs_and_detects_peer_changes(tmp_path):
    path = records_file(tmp_path, "old", 36)
    other = records_file(tmp_path, "new", 36, spike=(32, "blocks.2.weight", 100.0))
    for run, loss in (("old", 0.25), ("new", 0.5)):
        (tmp_path / f"{run}.run.json").write_text(json.dumps({
            "schema_version": 1, "run_id": run, "world_size": 1,
            "config": {**_user_config(loss), "note": f"password={SECRET_WORD}", "url": SIGNED, "weights": PRIVATE},
        }))
    source = Source(path, runs=tmp_path)
    listing = listed(source, rank=0)
    expected = compare.compare_runs("old", "new", rank=0, source=tmp_path, paths=False, read_parts=False)
    selection_args = selection(listing, "comparison", rank=0)
    answer = read(source, selection_args)
    item, = answer["items"]
    assert item["kind"] == "derived"
    assert "setup" not in item["payload"] and "summary" not in item["payload"]
    for key in ("checked", "incidents", "divergence"):
        assert item["payload"][key] == cleaning(source)(expected[key])
    assert item["payload"]["checked"]["ranks_read"] == {"A": 0, "B": 0}
    assert item["payload"]["incidents"]["counts"] == {"A": 0, "B": 1}
    assert str(tmp_path) not in json.dumps(answer)
    setup = read(source, selection(listing, "comparison_setup_config", rank=0))
    compared = setup["items"][0]["payload"]["setup"]
    assert compared == cleaning(source)(expected["setup"])
    for side, loss in (("A", 0.25), ("B", 0.5)):
        assert _user_config(loss).items() <= compared["provenance"][side]["config"]["value"].items()
    for result in (listing, answer, setup):
        no_secret(json.dumps(result))
    assert all("config-only-marker" not in json.dumps(result) for result in (listing, answer))
    assert setup["coverage"]["status"] == "partial"
    other.write_text(other.read_text().replace("100.0", "110.0"))
    with pytest.raises(ToolError, match="stale_selection"):
        read(source, selection_args)
    records_file(tmp_path, "third", 4)
    missing = read(source, selection(listed(source), "comparison"))
    assert not missing["items"]
    assert "choose_runs_with_compare_runs" in missing["coverage"]["reasons"]


def test_comparison_cannot_mix_peer_generations(tmp_path, monkeypatch):
    source = Source(records_file(tmp_path, "a", 3), runs=tmp_path)
    peer = records_file(tmp_path, "b", 3)
    original = compare.compare_runs
    calls = []

    def change(*args, **kwargs):
        assert kwargs["paths"] is False and kwargs["read_parts"] is False
        result = original(*args, **kwargs)
        calls.append(True)
        peer.write_text(peer.read_text() + "\n")
        return result

    monkeypatch.setattr(compare, "compare_runs", change)
    with pytest.raises(ToolError, match="stale_selection"):
        read(source, selection(listed(source), "comparison"))
    assert calls == [True]


def test_saved_all_ranks_is_whole_and_not_checked_remains_visible(tmp_path):
    from test_mcp_bounded_replies import all_ranks

    source = Source(all_ranks(tmp_path, incidents=1, ranks=2, layers=1))
    report = mcp_summary._sealed(source, None)
    listing = listed(source)
    assert listing["provenance"]["scope"]["ranks_covered"] == [0, 1]
    expected = report["coverage"]["degraded_required_checks"]
    assert expected and expected[0]["check"] == "replica_drift"
    assert listing["coverage"]["not_checked"] == cleaning(source)(expected)
    with pytest.raises(ToolError):
        listed(source, rank=1)


def test_non_evidence_and_unknown_rank_cannot_acquire_a_report(tmp_path):
    path = tmp_path / "input.json"
    path.write_text('{"run_id":"r","hardware":{}}')
    with pytest.raises(ToolError):
        listed(Source(path))
    path.write_text('{"run_id":"r","incidents":[]}')
    with pytest.raises(ToolError):
        listed(Source(path), rank=7)


def test_stable_store_inputs_survive_a_report_clock_change(tmp_path, monkeypatch):
    import time

    source = Source(status_store(tmp_path))
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    first = listed(source)
    now += 60
    assert listed(source)["generation"] == first["generation"]
    read(source, selection(first, "progress"))
    path = source.path / "rank=0" / "incidents.json"
    path.unlink()
    with pytest.raises(ToolError, match="stale_selection"):
        read(source, selection(first, "progress"))


def test_attempt_discovery_and_unavailable_selection(tmp_path):
    source = _history(tmp_path)
    listing = listed(source, rank=0, attempt=8, q="eval")
    descriptor, = listing["items"]
    assert descriptor["payload"]["name"] == "evaluations"
    args = selection(listing, "evaluations", rank=0, attempt=8)
    item, = read(source, args)["items"]
    assert item["payload"]["scalars"] == {"score": 0.25}
    with pytest.raises(ToolError, match="invalid_selection"):
        listed(source, attempt=76)
    with pytest.raises(ToolError, match="invalid_selection"):
        read(source, dict(args, attempt=2))
    saved = Source(saved_evidence(tmp_path))
    with pytest.raises(ToolError, match="invalid_selection"):
        read(saved, dict(selection(listed(saved), "evaluations"), from_step=10))


def test_capture_cannot_mix_an_evaluation_with_a_rewritten_value(tmp_path, monkeypatch):
    source = _history(tmp_path)
    args = selection(listed(source), "evaluations")
    original = source.capture

    def replace(path):
        path.write_text(path.read_text().replace("0.25", "0.75"))
        return original(path)

    monkeypatch.setattr(source, "capture", replace)
    with pytest.raises(ToolError, match="stale_selection"):
        read(source, args)


def test_gzip_capture_isolates_evaluations_from_the_other_rank(tmp_path):
    import gzip

    path = tmp_path / "run.rank0.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as file:
        for rank in (0, 1):
            row = {"run_id": "run", "step": 0, "rank": rank}
            file.write(json.dumps(row) + "\n")
            file.write(json.dumps(dict(row, schema_version=2, record="scalars", seq=7,
                                       scalars={"measure": 0.3 + rank, SIGNED: float("inf")})) + "\n")
    source = Source(path)
    with pytest.raises(ToolError):
        listed(source)
    args = selection(listed(source, rank=1), "evaluations", rank=1)
    answer = read(source, args)
    no_secret(json.dumps(answer, allow_nan=False))
    item, = answer["items"]
    assert item["occurrence"]["rank"] == 1
    assert item["payload"]["scalars"]["measure"] == 1.3
    assert "inf" in item["payload"]["scalars"].values()


def test_comparison_without_step_history_does_not_imply_agreement(tmp_path):
    source = Source(records_file(tmp_path, "a", 3))
    records_file(tmp_path, "b", 3)
    args = selection(listed(source), "comparison")
    answer = read(source, args)
    assert answer["items"][0]["payload"]["divergence"]["state"] == "no_answer"
    assert answer["coverage"]["status"] == "partial"
    assert "no_answer" in answer["coverage"]["reasons"]
    assert answer["freshness"]["comparison_written_at_ms"] == answer["items"][0]["payload"]["written_at_ms"]


def _comparison_store(root, run, rank, counts=0):
    from test_stored_judgment_report import finished, rank_folder, rows, run_folder, stored_report

    statuses = [finished(n, 1, 4, dropped_rows=1 + n, refused_batches=2 + n, rows_not_newer=3 + n)
                for n in range(counts)]
    folder = run_folder(root, run, statuses or [finished(rank, 1, 4)], world_size=counts or rank + 1)
    report = stored_report(rows(run, rank, 1, 0, 4), attempt=1, last_step=4)
    rank_folder(folder, rank, [(1, 0, 4)], report, order=[1])
    return folder


def test_exact_comparison_keeps_all_65_ranks_or_refuses_the_wire_budget(tmp_path):
    folder = _comparison_store(tmp_path, "primary", 0)
    _comparison_store(tmp_path, "peer", 0, counts=65)
    source = Source(folder)
    args = selection(listed(source), "comparison")
    expected = compare.compare_runs("primary", "peer", source=folder.parent, paths=False, read_parts=False)
    legacy = mcp_other_runs.compare_runs(source, {"runs": ["primary", "peer"]})
    answer = read(source, args)
    for key in ("dropped_rows", "refused_batches", "rows_not_newer"):
        full = expected["runs"][1][key]
        assert len(full["ranks"]) == 65 and full["ranks"][-1]["rank"] == 64
        assert legacy["runs"][1][key]["ranks_omitted"] == 1
        assert answer["items"][0]["payload"]["runs"][1][key] == full
        assert answer["provenance"]["comparison"]["runs"][1][key] == full
    split = read(source, args, fits=fitting(512, "x" * 44000))
    assert split["fragment"] and split["pagination"]["next_call"]
    chunks = {"header": bytearray(), "item": bytearray()}
    while True:
        fragment = split["fragment"]
        key = fragment["target"]
        assert split["pagination"]["offset"] == len(chunks[key])
        chunks[key].extend(fragment["chunk"].encode())
        if not (following := split["pagination"]["next_call"]):
            break
        split = read(source, following["arguments"], fits=fitting(512, "x" * 44000))
        assert split == read(source, following["arguments"], fits=fitting(512, "x" * 44000))
    assert json.loads(chunks["header"])["provenance"]["comparison"]["runs"] == answer["provenance"]["comparison"]["runs"]
    assert json.loads(chunks["item"])["payload"]["runs"] == answer["items"][0]["payload"]["runs"]
    with pytest.raises(ToolError, match="reply_too_large"):
        read(source, args, fits=fitting(512, "x" * 49900))


@pytest.mark.parametrize("relative", [True, False])
def test_comparison_summary_keeps_both_runs_without_local_paths(tmp_path, monkeypatch, relative):
    from pathlib import Path
    from test_mcp_attempt_series import _write
    from test_stalled_precision import records_of
    from _guidance_model_cases import FIRST, replica_records

    monkeypatch.chdir(tmp_path)
    folder = Path("private-folder") if relative else tmp_path / "private-folder"
    folder.mkdir()
    train = json.loads(json.dumps(replica_records()).replace(FIRST, "rawSampleId_71826"))
    for rank in (0, 1):
        _write(folder / f"train.rank{rank}.jsonl", [dict(r, run_id="train") for r in train if r["rank"] == rank])
    path = folder / "train.rank0.jsonl"
    rows = records_of("bf16_then_fp32_later_onset")
    for row in rows:
        row["run_id"] = "candidate"
    records = json.dumps(rows).replace('"n"', '"workerToken"').replace('"w"', '"rawSampleId_45299"')
    _write(folder / "candidate.rank0.jsonl", json.loads(records))
    (folder / "candidate.run.json").write_text(json.dumps({
        "schema_version": 1, "run_id": "candidate", "world_size": 1, "config": _user_config(0.25)}))
    source = Source(path, runs=folder)
    listing = listed(source)
    for name in ("comparison", "comparison_setup_config"):
        answer = read(source, selection(listing, name))
        assert [r["run_id"] for r in answer["provenance"]["comparison"]["runs"]] == ["train", "candidate"]
        assert "private-folder" not in json.dumps(answer)
        assert ".jsonl" not in json.dumps(answer)
        assert "workerToken" not in json.dumps(answer)
        assert "rawSampleId_45299" not in json.dumps(answer)
        assert "rawSampleId_71826" not in json.dumps(answer)
        if name == "comparison":
            entries = answer["items"][0]["payload"]["incidents"]["entries"]
            where = {e["kind"]: e["where"] for e in entries}
            parameter, = where["stalled_weights"]["B"]["parameters"]
            replica = where["replica_activation_mismatch"]["A"]
            block, = replica["blocks"]
            assert block != parameter
            assert replica["group"] == [0, 1]
        else:
            candidate = answer["items"][0]["payload"]["setup"]["provenance"]["B"]
            assert candidate["config"]["value"] == _user_config(0.25)
            assert len(candidate["below_precision"]["value"]["parameters"]) == 1
            summary = answer["items"][0]["payload"]["summary"]
            assert "run ID train" in summary and "run ID candidate" in summary
            assert parameter in summary and block in summary


def test_unfinished_peer_files_keep_the_gap_without_revealing_locations(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    folder = Path("private-folder")
    source = Source(records_file(folder, "train", 3))
    for rank in (0, 1):
        path = records_file(folder, "candidate", 3, ranks=(rank,))
        with path.open("a") as file:
            file.write('{"torn":')
    answer = read(source, selection(listed(source), "comparison"))
    peer = answer["items"][0]["payload"]["runs"][1]["read_from"]
    assert peer["unfinished_lines_left_out"]
    assert len(peer["unfinished_in"]) == 2
    assert "incomplete_records" in answer["coverage"]["reasons"]
    assert "private-folder" not in json.dumps(answer)
    assert ".jsonl" not in json.dumps(answer)


@pytest.mark.parametrize("kind", ["capture", "store", "rank_folder"])
@pytest.mark.parametrize("name", ["comparison", "comparison_setup_config"])
def test_comparison_never_substitutes_the_peers_only_rank(tmp_path, kind, name):
    if kind == "capture":
        path = records_file(tmp_path, "train", 3, ranks=(1,))
        records_file(tmp_path, "peer", 3)
    else:
        path = _comparison_store(tmp_path, "train", 1)
        _comparison_store(tmp_path, "peer", 0)
    source = Source(path / "rank=1" if kind == "rank_folder" else path)
    args = {} if kind == "rank_folder" else {"rank": 1}
    expected = compare.compare_runs("train", "peer", source=path.parent, rank=1, paths=False, read_parts=False)
    assert [r["read_from"]["rank"] for r in expected["runs"]] == [1, 0]
    answer = read(source, selection(listed(source, **args), name, **args))
    assert answer["coverage"]["status"] == "missing"
    assert "comparison_rank_unavailable" in answer["coverage"]["reasons"]
    assert not answer["items"]
    assert not answer["provenance"]["comparison"]


def test_unavailable_peer_report_never_reopens_parts_or_exposes_the_failure(tmp_path):
    folder = _comparison_store(tmp_path, "primary", 0)
    peer = _comparison_store(tmp_path, "peer", 0)
    (peer / "rank=0" / "incidents.json").unlink()
    source = Source(folder)
    listing = listed(source, rank=0)
    for name in ("comparison", "comparison_setup_config"):
        answer = read(source, selection(listing, name, rank=0))
        assert answer["coverage"]["status"] == "missing"
        assert "comparison_unavailable" in answer["coverage"]["reasons"]
        assert not answer["items"] and not answer["provenance"]["comparison"]
        assert str(peer) not in json.dumps(answer)


def test_implicit_whole_run_comparison_retains_distinct_ranks(tmp_path):
    source = Source(records_file(tmp_path, "train", 3, ranks=(1,)))
    records_file(tmp_path, "peer", 3)
    answer = read(source, selection(listed(source), "comparison"))
    assert answer["items"][0]["payload"]["checked"]["ranks_read"] == {"A": 1, "B": 0}
    assert "ranks_differ" in answer["coverage"]["reasons"]


def test_rank_zero_is_required_on_both_sides_of_a_separate_runs_folder(tmp_path):
    folder = tmp_path / "comparisons"
    records_file(folder, "a", 3, ranks=(1,))
    records_file(folder, "b", 3)
    source = Source(records_file(tmp_path, "primary", 3), runs=folder)
    listing = listed(source, rank=0)
    for name in ("comparison", "comparison_setup_config"):
        answer = read(source, selection(listing, name, rank=0))
        assert answer["coverage"]["status"] == "missing"
        assert "comparison_rank_unavailable" in answer["coverage"]["reasons"]
        assert not answer["items"] and not answer["provenance"]["comparison"]


@pytest.mark.parametrize("failure", ["read", "selection", "rank", "unknown"])
@pytest.mark.parametrize("name", ["comparison", "comparison_setup_config"])
def test_reader_diagnostics_never_publish_file_names(tmp_path, monkeypatch, name, failure):
    from pathlib import Path
    from tensorquill import evidence_records

    monkeypatch.chdir(tmp_path)
    folder = Path("private-folder")
    source = Source(records_file(folder, "train", 36))
    peer = records_file(folder, "peer", 36)
    if failure in ("rank", "unknown"):
        records_file(folder, "train", 36, ranks=(1,))
        peer = records_file(folder, "peer", 36, ranks=(1,))
    listing = listed(source)
    args = selection(listing, name)
    operation = "_read_local" if failure == "unknown" else "_step_records"
    original = getattr(compare, operation)
    failures = []

    def interrupted(path, *args, **kwargs):
        if str(path) == str(peer):
            failures.append(str(path))
            if failure == "selection":
                raise evidence_records._SelectionChanged(f"untrusted diagnostic at {path}")
            raise OSError(5, "untrusted diagnostic", str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(compare, operation, interrupted)
    answer = read(source, args)
    assert failures == [str(peer)]
    rendered = json.dumps(answer)
    assert "private-folder" not in rendered and peer.name not in rendered and "untrusted diagnostic" not in rendered
    assert answer["coverage"]["status"] == "partial"
    expected = {"read": "no_records", "selection": "no_answer", "rank": "incomplete_records", "unknown": "unknown_ranks"}
    assert expected[failure] in answer["coverage"]["reasons"]
    runs = answer["provenance"]["comparison"]["runs"]
    assert [r["run_id"] for r in runs] == ["train", "peer"]
    if failure == "rank":
        gaps = answer["provenance"]["comparison"]["divergence"]
        assert gaps["ranks_not_read"] == {"1": "records_unreadable"}
        assert gaps["ranks_compared"] == [0]
    if failure == "unknown":
        assert runs[1]["read_from"]["unknown_ranks"] == [1]
        assert runs[1]["read_from"]["unknown_why"] == {"1": "rank_not_judged"}
    payload = answer["items"][0]["payload"]
    if name == "comparison":
        divergence = payload["divergence"]
        if failure == "rank":
            assert divergence["ranks_not_read"] == {"1": "records_unreadable"}
            assert divergence["ranks_compared"] == [0]
            assert divergence["common_steps"]["count"] == 36
        elif failure != "unknown":
            assert divergence["state"] == expected[failure]
    else:
        assert "run ID train" in payload["summary"] and "run ID peer" in payload["summary"]


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("name", ["comparison", "comparison_setup_config"])
def test_conflicting_history_preserves_order_and_withholds_files(tmp_path, multi, name):
    from test_lane_w3_detector_rules import ACROSS_RUN, _case

    source = Source(records_file(tmp_path, "train", 36))
    for filename, rows in _case("disagree")["files"].items():
        (tmp_path / filename).write_text("".join(json.dumps(row) + "\n" for row in rows))
    if multi:
        records_file(tmp_path, "train", 36, ranks=(1,))
        records_file(tmp_path, ACROSS_RUN, 36, ranks=(1,))
    listing = listed(source)
    answer = read(source, selection(listing, name))
    peer = answer["provenance"]["comparison"]["runs"][1]
    assert peer["run_id"] == ACROSS_RUN
    reading = peer["read_from"]
    order = reading["attempt_orders"]["0"] if multi else reading
    assert order["attempt_order"] == "numeric"
    assert "one.jsonl" not in json.dumps(answer) and "two.jsonl" not in json.dumps(answer)
    assert order["attempt_order_reason"] == "conflicting_attempt_order"
    assert answer["coverage"]["status"] == "partial"
    assert "conflicting_attempt_order" in answer["coverage"]["reasons"]


def _two_handles(source, **selectors):
    cached = listed(source, limit=1, **selectors)["pagination"]["next_call"]["arguments"]
    pending = listed(source, **cached)["pagination"]["next_call"]["arguments"]
    return cached, pending


def _expired(source, handles):
    for handle in handles:
        with pytest.raises(ToolError, match="stale_continuation"):
            listed(source, **handle)


def test_changed_target_expires_all_output_views_and_never_revives_a_returned_target(tmp_path):
    first = records_file(tmp_path / "one", "first", steps=4, ranks=(0, 1))
    second = records_file(tmp_path / "two", "second", steps=4, ranks=(0, 1))
    path = tmp_path / "current.rank0.jsonl"
    path.symlink_to(first)
    source = Source(path)
    zero = _two_handles(source, rank=0)
    one = _two_handles(source, rank=1)
    _expired(source, (dict(zero[0], rank=1),))
    assert listed(source, **zero[0])["pagination"]["next_call"]["arguments"] == zero[1]
    assert listed(source, **one[0])["pagination"]["next_call"]["arguments"] == one[1]
    path.unlink()
    path.symlink_to(second)
    _expired(source, zero)
    path.unlink()
    path.symlink_to(first)
    _expired(source, one + zero)


def test_a_changed_peer_observed_on_one_rank_expires_comparison_snapshots_on_other_ranks(tmp_path):
    primary = records_file(tmp_path, "first", steps=6, ranks=(0, 1))
    original = records_file(tmp_path / "old", "second", steps=4, ranks=(0, 1))
    fresh = records_file(tmp_path / "new", "second", steps=5, ranks=(0, 1))
    peer = tmp_path / original.name
    peer.symlink_to(original)
    source = Source(primary)
    zero = _two_handles(source, rank=0)
    one = _two_handles(source, rank=1)
    peer.unlink()
    peer.symlink_to(fresh)
    _expired(source, zero)
    peer.unlink()
    peer.symlink_to(original)
    _expired(source, one)


def test_store_rank_switch_keeps_other_views_and_replacement_leaves_measurement_cursors_alone(tmp_path):
    from tensorquill.mcp_paging import for_source
    from test_mcp_paging import ROWS, _page, _read

    path = status_store(tmp_path)
    source = Source(path)
    pager = for_source(source)
    measurement = _read(pager, ROWS, lambda *_: _page(token="later"))["pagination"]["next_call"]
    zero = _two_handles(source, rank=0)
    one = _two_handles(source, rank=1)
    for cached, pending in (zero, one):
        assert listed(source, **cached)["pagination"]["next_call"]["arguments"] == pending
    (path / "rank=0" / "incidents.json").unlink()
    listed(source, rank=0)
    _expired(source, one + zero)
    assert _read(pager, measurement, lambda *_: _page())["pagination"]["next_call"] is None


def test_an_unresolvable_source_is_withheld_and_cannot_revive_a_returned_target(tmp_path):
    original = records_file(tmp_path / "real", steps=3)
    path = tmp_path / "private-loop.rank0.jsonl"
    path.symlink_to(original)
    source = Source(path)
    handles = _two_handles(source)
    path.unlink()
    path.symlink_to(path)
    _expired(source, handles)
    with pytest.raises(ToolError, match="^unavailable:") as error:
        listed(source)
    assert path.name not in str(error.value)
    path.unlink()
    path.symlink_to(original)
    _expired(source, handles)


def test_peer_swap_during_fetch_invalidates_every_rank_including_earlier_cached_replies(tmp_path, monkeypatch):
    source = Source(records_file(tmp_path, "first", steps=6, ranks=(0, 1)))
    original = records_file(tmp_path / "old", "second", steps=4, ranks=(0, 1))
    fresh = records_file(tmp_path / "new", "second", steps=5, ranks=(0, 1))
    peer = tmp_path / original.name
    peer.symlink_to(original)
    zero = _two_handles(source, rank=0)
    one = _two_handles(source, rank=1)
    query = selection(listed(source, rank=0), "comparison", rank=0)
    with pytest.raises(ToolError, match="stale_selection"):
        read(source, dict(query, generation="incorrect"))
    assert listed(source, **one[0])["pagination"]["next_call"]["arguments"] == one[1]
    original_reader = compare.compare_runs

    def changed(*args, **kwargs):
        result = original_reader(*args, **kwargs)
        peer.unlink()
        peer.symlink_to(fresh)
        return result

    monkeypatch.setattr(compare, "compare_runs", changed)
    with pytest.raises(ToolError, match="stale_selection"):
        read(source, query)
    assert peer.resolve() == fresh.resolve()
    peer.unlink()
    peer.symlink_to(original)
    _expired(source, one + zero)
