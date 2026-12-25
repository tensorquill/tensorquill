"""Numerical incidents describe the affected update and only its authorized batch facts."""

import copy
import json

import pytest

import tensorquill as tq
from tensorquill import evidence as ev
from tensorquill import mcp_server as mcp


def row(step, *, rank=0, attempt=101, sample=None, **fields):
    sample = step if sample is None else sample
    return {"schema_version": 1, "run_id": "batch", "step": step, "rank": rank, "attempt": attempt,
            "ts": float(step), "microbatches": 1, "grad_norm": 1., "step_skipped": False,
            "data": {"batches": 1, "train_batches": 1, "batch_hash": tq.batch_hash([sample]),
                     "microbatches": [{"mb": 0, "ref": {"indices": [sample]}}]}, **fields}


BAD = {"training_loss": {"name": "objective", "value": "nan", "contributions": 1}}


def hit(evidence, kind="non_finite"):
    [found] = [i for i in evidence["incidents"] if i["kind"] == kind]
    return found


def batch_of(record):
    return hit(tq.build_evidence([{**record, **BAD}]))["batch"]


def test_affected_update_owns_the_batch():
    rows = [row(i) for i in range(13)]
    assert not tq.build_evidence(rows)["incidents"]
    rows[10].update(BAD, layers={"one": {"abs_max": "inf"}}, grad_norm="inf")
    rows[11].update(BAD)
    [incident] = tq.build_evidence(rows)["incidents"]
    assert (incident["kind"], incident["class"], incident["step"]) == ("non_finite", "invariant", 10)
    assert incident["batch"] == {
        "rank": 0, "attempt": 101, "step": 10, "step_skipped": False, "microbatches": 1, "train_batches": 1,
        "batch_hash": "v2:3a7a1b66b1ea160a", "references": [{"mb": 0, "ref": {"indices": [10]}}],
        "incomplete": [],
    }


@pytest.mark.parametrize("kind,step", [("grad_spike", 10), ("activation_spike", 10), ("update_spike", 101)])
def test_a_spike_keeps_its_first_affected_update(kind, step):
    rows = [row(i) for i in range(step + 3)]
    if kind == "grad_spike":
        rows[10]["grad_norm"] = rows[11]["grad_norm"] = 6.
    elif kind == "activation_spike":
        for r in rows:
            r["layers"] = {"a": {"std": 1., "abs_max": 12. if r["step"] == 10 else 2., "zero_frac": 0.}}
    else:
        for r in rows:
            r["update_rms"] = {"w": 22. if r["step"] == 101 else 1.}
    [incident] = tq.build_evidence(rows)["incidents"]
    assert (incident["kind"], incident["step"]) == (kind, step)
    assert incident["class"] == ("observation" if kind == "grad_spike" else "anomaly")
    assert incident["batch"]["batch_hash"] == ("v2:46791bb05b4ed648" if step == 101 else "v2:3a7a1b66b1ea160a")
    assert incident["batch"]["references"] == [{"mb": 0, "ref": {"indices": [step]}}]
    if kind == "grad_spike":
        assert (incident["spike_steps"], incident["spike_count"]) == ([10, 11], 2)
    if kind == "update_spike":
        assert (incident["change"], incident["threshold"]) == (21., 20.)
        rows[101]["step_skipped"] = True
        assert not tq.build_evidence(rows)["incidents"]


def excursion(gap=0):
    return [row(i, grad_norms={"p": .01 if i < 10 else .08}, step_skipped=10 < i <= 10 + gap)
            for i in range(13 + gap)]


def test_delayed_gradient_keeps_the_start_batch():
    for gap in (0, 75):
        rows = excursion(gap)
        judge = ev.RankJudge()
        assert judge.feed(rows[:-1]) == "ok"
        assert not any(i["kind"] == "grad_spike" for i in judge.evidence()["incidents"])
        rows[10]["data"]["microbatches"][0]["ref"]["indices"].clear()
        assert judge.feed(rows[-1:]) == "ok"
        incident = hit(judge.evidence(), "grad_spike")
        assert (incident["step"], incident["trigger"], incident["sustained"]) == (10, "parameter", 3)
        assert (incident["spike_count"], incident["spike_steps"]) == (0, [])
        assert incident["batch"]["batch_hash"] == "v2:3a7a1b66b1ea160a"
        assert incident["batch"]["references"][0]["ref"]["indices"] == [10]
        incident["batch"]["references"].clear()
        assert hit(judge.evidence(), "grad_spike")["batch"]["references"]

    rows = excursion()
    rows[-1]["grad_norm"] = 6.
    winner = hit(tq.build_evidence(rows), "grad_spike")
    assert (winner["step"], winner["batch"]["batch_hash"]) == (12, "v2:4982d20c56f8702e")
    rows[11]["grad_norms"] = {"p": .01}
    rows[12]["grad_norm"] = 1.
    assert not tq.build_evidence(rows)["incidents"]


def four():
    return row(10, microbatches=4, data={
        "batch_hash": tq.batch_hash([40], [41], [42], [43]), "batches": 4, "train_batches": 4,
        "microbatches": [{"mb": i, "ref": {"indices": [40 + i]}} for i in (2, 0)],
    })


def test_batch_coverage_says_what_is_missing():
    partial = batch_of(four())
    assert partial["incomplete"] == ["references_partial"]
    assert partial["batch_hash"] == "v2:f68fa927b529f60f"
    assert partial["references"] == [{"mb": i, "ref": {"indices": [40 + i]}} for i in (0, 2)]
    missing = ["hash_unavailable", "references_unavailable"]
    legacy = batch_of({"step": 2})
    assert legacy == {"rank": 0, "attempt": 0, "step": 2, "step_skipped": None, "microbatches": None,
                      "train_batches": None, "batch_hash": None, "references": [],
                      "incomplete": ["microbatches_unknown", "no_batch_notes", *missing]}
    unreferenced = four()
    del unreferenced["data"]["microbatches"]
    assert batch_of(unreferenced)["incomplete"] == ["references_unavailable"]
    unhashed = row(9)
    del unhashed["data"]["batch_hash"]
    batch = batch_of(unhashed)
    assert batch["incomplete"] == ["hash_unavailable"] and batch["references"][0]["ref"]["indices"] == [9]
    assert batch_of(row(1, data={"batches": 0}))["incomplete"] == ["no_batch_notes", "count_mismatch", *missing]


def test_an_evaluations_notes_cannot_identify_a_training_batch():
    missing = ["hash_unavailable", "references_unavailable"]
    for trained, reasons in [(None, ["phase_unknown"]), (0, ["non_training_notes", "count_mismatch"]),
                             (3, ["non_training_notes", "count_mismatch"]), (5, ["invalid_evidence"])]:
        r = four()
        if trained is None:
            del r["data"]["train_batches"]
        else:
            r["data"]["train_batches"] = trained
        batch = batch_of(r)
        assert batch["batch_hash"] is None and batch["references"] == []
        assert batch["incomplete"] == [*reasons, *missing]
    mixed = four()
    mixed["data"]["batches"] = 5
    assert batch_of(mixed)["incomplete"] == ["non_training_notes", *missing]
    assert batch_of(row(1, phase="eval"))["incomplete"] == ["non_training_notes", *missing]
    old = row(9, microbatches=4, microbatches_noted=1)
    del old["data"]["train_batches"]
    subset = batch_of(old)
    assert subset["train_batches"] == 1 and subset["batch_hash"] == "v2:6e558a3c5f8bbef7"
    assert subset["incomplete"] == ["count_mismatch", "references_partial"]
    assert "Hash of noted subset only" in ev.incident_summary(tq.build_evidence([dict(old, **BAD)]))
    old["data"]["train_batches"] = 0
    assert batch_of(old)["incomplete"] == ["invalid_evidence", *missing]


def test_unreadable_batch_columns_leave_the_incident_intact():
    from tensorquill.flight import record_to_row, row_to_record

    for key in ("data_json", "extra_json"):
        rec = row_to_record({**record_to_row(row(10)), key: "{"})
        rec["grad_norm"] = "inf"
        batch = hit(tq.build_evidence([rec]))["batch"]
        assert "unreadable_evidence" in batch["incomplete"]
        assert batch["batch_hash"] is None and batch["references"] == []
    assert not batch_of(row(10, columns_not_read={"data_json": "forged"}))["incomplete"]
    skipped = row(10, step_skipped=True, layers={"one": {"abs_max": "inf"}},
                  microbatches=4, microbatches_noted=1)
    for column, count in (("extra_json", None), ("data_json", 4)):
        rec = row_to_record({**record_to_row(skipped), column: "{"})
        batch = hit(tq.build_evidence([rec]))["batch"]
        assert batch["step_skipped"] is True
        assert (batch["microbatches"], batch["train_batches"]) == (count, 1)
        reason = "count_mismatch" if count else "microbatches_unknown"
        assert batch["incomplete"] == ["unreadable_evidence", reason, "hash_unavailable", "references_unavailable"]


def test_only_authorized_sample_references_are_exposed():
    note = four()
    note["data"].update(shard="private", offset=7, dataset={"text": "private"})
    ref = {"ids": ["<img src=x onerror=alert(1)>", 42], "batch_index": 6,
           "shard": "shard-A", "offset": 9, "dataset_revision": "r3"}
    note["data"]["microbatches"] = [
        {"mb": 0, "input_ids": [999], "ref": {**ref, "text": "private", "labels": [999], "dataset": note["data"]["dataset"]}},
        {"mb": 1, "indices": [999], "ids": ["private"], "text": "private"},
        {"mb": 2, "ref": {"batch_index": 2}},
        {"mb": 3, "ref": {"input_ids": [999]}},
    ]
    batch = batch_of(note)
    assert batch["references"] == [{"mb": 0, "ref": ref}]
    assert batch["incomplete"] == ["references_partial"]
    assert "private" not in json.dumps(batch) and "999" not in json.dumps(batch)
    note["data"]["microbatches"].append({"mb": 0, "ref": {"indices": [999]}})
    assert batch_of(note)["incomplete"] == ["invalid_evidence", "references_unavailable"]


def test_bad_references_cannot_displace_valid_siblings():
    for bad in ({"indices": [False]}, {"indices": [1], "ids": ["other"]}, {"ids": [[]]}, {"ids": ["\ud800"]},
                {"ids": ["x" * 129]}, {"ids": [1], "ids_truncated": 0}, "raw", {"indices": [1.25]}):
        r = four()
        r["data"]["microbatches"][0]["ref"] = bad
        batch = batch_of(r)
        assert batch["references"] == [{"mb": 0, "ref": {"indices": [40]}}]
        assert batch["incomplete"] == ["invalid_evidence", "references_partial"]
    for bad in (None, 10, [False], [{"mb": -1}], [{"mb": True}], [{"mb": 4}], [{"mb": []}]):
        r = four()
        r["data"]["microbatches"] = bad
        assert batch_of(r)["incomplete"] == ["invalid_evidence", "references_unavailable"]


def test_bounded_references_show_their_original_scope():
    import torch

    sink = tq.MemorySink()
    model = torch.nn.Linear(1, 1)
    session = tq.init(model, sink=sink, quiet=True, auto_step=False)
    try:
        for n in (17, 1):
            for i in range(n):
                session.data([i] if n == 17 else list(range(129)), batch_ref=True)
            session.step()
    finally:
        session.close()
    first, second = map(batch_of, sink.records)
    assert [r["mb"] for r in first["references"]] == list(range(16))
    assert first["incomplete"] == ["references_partial", "references_limited"]
    assert second["references"] == [{"mb": 0, "ref": {"indices": list(range(128)), "indices_truncated": 129}}]
    assert second["incomplete"] == ["references_limited"]


def test_rollback_replaces_the_batch_at_the_same_step():
    first = [row(i) for i in range(800)]
    first[500].update(BAD)
    resumed = [row(500, attempt=77, sample=600, **BAD), row(501, attempt=77, sample=601)]
    all_rows = first + resumed
    assert len(tq.load_records(all_rows, all_attempts=True)) == 802
    assert len(tq.load_records(all_rows)) == 502
    old = hit(tq.build_evidence(first + resumed[1:]))["batch"]
    assert (old["attempt"], old["batch_hash"]) == (101, "v2:2d352473ccc5fe9f")
    for rows in (all_rows, all_rows + [first[500]]):
        new = hit(tq.build_evidence(rows))["batch"]
        assert (new["attempt"], new["step"], new["batch_hash"]) == (77, 500, "v2:f8008d256b9399cb")
        assert new["references"] == [{"mb": 0, "ref": {"indices": [600]}}]
    clean = tq.build_evidence(first + [row(500, attempt=77), first[500]])
    assert "non_finite" not in {i["kind"] for i in clean["incidents"]}
    duplicate = hit(tq.build_evidence([row(10), row(10, sample=110, **BAD)]))
    assert duplicate["batch"]["batch_hash"] == "v2:c62c1084b8395d32"


def test_batch_survives_prefixes_and_partitioned_replay(tmp_path):
    rows = excursion()
    rows[11]["attempt"] = rows[12]["attempt"] = 77
    scalar = dict(row(900, sample=42, **BAD), schema_version=2, seq=2, record="scalars")
    rows += [scalar, dict(scalar, step=10, seq=1), row(10, attempt=33, sample=210, **BAD), rows[11]]
    judge = ev.RankJudge()
    for end, record in enumerate(rows, 1):
        if judge.feed([record]) == "start_over":
            judge = ev.RankJudge()
            assert judge.feed(rows[:end]) == "ok"
        expected = tq.build_evidence(rows[:end])
        assert judge.evidence() == expected
        for size in (1, 4, 9):
            replay = ev.RankJudge()
            assert replay.feed_all(lambda: (rows[i:min(i + size, end)] for i in range(0, end, size))) == "ok"
            assert replay.evidence() == expected
        if 13 <= end <= 15:
            assert hit(expected, "grad_spike")["batch"]["attempt"] == 101
            assert judge.max_step == 12 and judge.count == 13
    assert hit(expected)["batch"]["batch_hash"] == "v2:b722a2212cf918e7"
    path = tmp_path / "batch.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    seen = []
    ev.watch(path, tmp_path / "seen.json", polls=1, on_update=lambda result, _: seen.append(result))
    assert seen[0]["incidents"] == expected["incidents"] == tq.build_evidence(path)["incidents"]


def test_accumulation_and_a_skipped_boundary_do_not_shift_the_batch(tmp_path):
    import torch

    path = tmp_path / "batch.rank0.jsonl"
    model = torch.nn.Linear(1, 1)
    session = tq.init(model, run_id="batch", auto_step=False, sink=tq.JsonlSink(path), quiet=True)
    try:
        for step, group in enumerate((range(4), range(4, 8), range(8, 10))):
            for i in group:
                session.data([i], batch_ref=i in (4, 6))
                if i == 5:
                    session.flush()
                session.record_training_loss(float("inf") if i == 6 else 1.)
            session.step(microbatches=len(group), skipped=step == 1)
    finally:
        session.close()
    rows = tq.load_records(path)
    assert [r["data"]["batch_hash"] for r in rows] == [
        "v2:ce0b376ec0dbb667", "v2:70abe06b01fe3141", "v2:2275559e2f0f5473"]
    assert [r["data"]["train_batches"] for r in rows] == [4, 4, 2]
    batch = hit(tq.build_evidence(path))["batch"]
    assert batch["step"] == 1 and batch["step_skipped"] is True
    assert batch["batch_hash"] == "v2:70abe06b01fe3141" and batch["incomplete"] == ["references_partial"]
    assert batch["references"] == [{"mb": 0, "ref": {"indices": [4]}}, {"mb": 2, "ref": {"indices": [6]}}]


def paired(folder=None):
    if folder:
        folder.mkdir()
        for rank in (0, 1):
            r = row(10, rank=rank, attempt=101 * (rank + 1), sample=10 + 100 * rank, **BAD)
            (folder / f"batch.rank{rank}.jsonl").write_text(json.dumps(r) + "\n")
        return ev.all_ranks_evidence(folder)
    return ev.combine_rank_evidence({
        rank: tq.build_evidence([row(10, rank=rank, attempt=101 * (rank + 1), sample=10 + 100 * rank, **BAD)])
        for rank in (0, 1)
    })


def test_batch_is_local_to_each_rank():
    [group] = paired()["incident_groups"]
    assert group["ranks"] == [0, 1] and group["numbers_differ"] is False
    assert group["incident_rank"] == 0
    own, peer = group["batches_by_rank"]
    assert own == group["incident"]["batch"]
    assert [(b["rank"], b["attempt"], b["step"], b["batch_hash"]) for b in (own, peer)] == [
        (0, 101, 10, "v2:3a7a1b66b1ea160a"), (1, 202, 10, "v2:c62c1084b8395d32")]
    assert peer["references"] == [{"mb": 0, "ref": {"indices": [110]}}]


def test_batch_readers_agree(tmp_path, monkeypatch, capsys):
    from test_capture_stopped_every_reader import _command
    from tensorquill.compact import compact_evidence

    path = tmp_path / "batch.rank0.jsonl"
    r = dict(four(), **BAD)
    r["data"]["microbatches"][1]["ref"] = {"ids": ["<b>unsafe</b>\n\x1b[31m"]}
    path.write_text(json.dumps(r) + "\n")
    expected = batch_of(r)
    out = tmp_path / "one.evidence.json"
    text = _command(monkeypatch, capsys, str(path), "-o", str(out))
    assert "rank 0, attempt 101, step 10" in text and expected["batch_hash"] in text
    assert "2 of 4" in text and "references_partial" in text
    assert "<b>unsafe</b>" in text and "\x1b" not in text
    evidence = json.loads(out.read_text())
    assert hit(evidence)["batch"] == hit(compact_evidence(evidence))["batch"] == expected
    for where in (path, out):
        source = mcp.Source(where)
        [item] = mcp.list_incidents(source, {})["incidents"]
        assert item["batch"] == expected
        assert mcp.get_incident(source, {"id": item["id"]})["incident"]["batch"] == expected

    view = paired(tmp_path / "paired")
    folder = ev.write_evidence(view, tmp_path / "group.evidence.json")
    text = ev.incident_summary(view)
    assert "v2:c62c1084b8395d32" in text and "v2:3a7a1b66b1ea160a" in text
    source = mcp.Source(folder)
    for rank, batch in enumerate(view["incident_groups"][0]["batches_by_rank"]):
        [item] = mcp.list_incidents(source, {"rank": rank})["incidents"]
        assert item["batch"] == batch
        for key in (item["id"], f"batch/rank{rank}/non_finite@10"):
            detail = mcp.get_incident(source, {"id": key, "rank": rank})
            assert detail["incident"]["batch"] == batch
            assert detail["ranks"]["numbers_are_from_rank"] == 0
    assert "batch" not in mcp.get_incident(source, {"rank": 2, "id": item["id"]})["incident"]
    assert mcp.get_incident(source, {"id": item["id"]})["incident"]["batch"]["rank"] == 0

    # The measured numbers still belong to the representative, even for a peer's batch.
    group = view["incident_groups"][0]
    group["incident"]["step_skipped"] = group["incident"]["batch"]["step_skipped"] = True
    group["numbers_differ"] = True
    source = mcp.Source(ev.write_evidence(view, tmp_path / "skipped.evidence.json"))
    for tool in (mcp.list_incidents, mcp.get_all_ranks_status):
        [peer] = tool(source, {"rank": 1})["incidents"]
        assert peer["step_skipped"] and peer["batch"]["step_skipped"] is False
        assert "rank 0" in peer["note"] and "rank 1" in peer["note"]


def test_a_legacy_report_never_borrows_the_group_representatives_batch(tmp_path):
    view = paired(tmp_path / "paired")
    group = view["incident_groups"][0]
    del group["batches_by_rank"]
    source = mcp.Source(ev.write_evidence(view, tmp_path / "old.evidence.json"))
    answer = mcp.get_incident(source, {"id": "non_finite@10", "rank": 1})
    assert "batch" not in answer["incident"]
    assert "Batch attribution unavailable" in answer["note"]
    del group["incident"]["batch"]
    assert "Batch attribution unavailable" in ev.incident_summary(view)


def test_stop_coverage_accompanies_the_saved_batch(tmp_path):
    from tensorquill import sink

    path = tmp_path / "batch.rank0.jsonl"
    path.write_text("".join(json.dumps(row(i, **(BAD if i == 5 else {}))) + "\n" for i in range(8)))
    assert sink.write_stop_notice(path, run_id="batch", rank=0, attempt=101, reason="sink_error", step=7)
    for source in (mcp.Source(path), mcp.Source(ev.write_evidence(ev.all_ranks_evidence(tmp_path),
                                                                  tmp_path / "stopped.evidence.json"))):
        answer = mcp.get_incident(source, {"id": "non_finite@5"})
        assert answer["incident"]["batch"]["batch_hash"] == "v2:5f999cf97573c9e0"
        assert "capture stopped" in answer["note"] and "step 7" in answer["note"]
        assert any(r["code"] == "capture_stopped" for r in mcp.list_incidents(source, {})["run_state"]["reasons"])


def without_guidance(report):
    """The report as it stands once its guidance has gone, which goes before any reference, batch or incident."""
    return {**report, "incidents": [{k: v for k, v in i.items() if k != "guidance"} for i in report["incidents"]]}

def test_large_references_leave_explicit_coverage_on_the_wire(tmp_path):
    from tensorquill import evidence_guidance_common as _guide_common
    from tensorquill import judge, mcp_protocol

    r = four()
    r["data"]["microbatches"] = [{"mb": i, "ref": {"ids": ["a" * 120] * 128}} for i in range(4)]
    evidence = tq.build_evidence([{**r, **BAD}])
    path = ev.write_evidence(evidence, tmp_path / "large.evidence.json")
    for name, args in (("list_incidents", {}), ("get_incident", {"id": "non_finite@10"})):
        reply = mcp_protocol.call_tool(mcp.Source(path), 1, {"name": name, "arguments": args})
        result = json.loads(reply["result"]["content"][0]["text"])
        b = (result["incident"] if args else result["incidents"][0])["batch"]
        assert "references_limited" in b["incomplete"] and result["truncated"]
        # The incident's guidance names the update's batch where it was found, as the report does, with each
        # reference bounded as the guidance bounds every value it shows; nothing else carries one.
        shown = result.pop("guidance", {}).get("location", {}).get("microbatch", {}).get("references", [])
        assert len(shown) == (4 if args else 0)
        assert all(len(ref["ref"]["ids"]) == _guide_common._LIST_LIMIT for ref in shown)
        assert "a" * 40 not in json.dumps(result)
        assert any(".batch.references" in note for note in result["truncated"])
        assert b["batch_hash"] == "v2:f68fa927b529f60f"
    report = without_guidance(judge.report_from_evidence(evidence, attempt=101, last_step=10, steps=1))
    bare = copy.deepcopy(report)
    del bare["incidents"][0]["batch"]
    size = len(judge.report_body(bare))
    for cap in (size, size + 600):
        kept, body, omitted = judge._bounded_report(report, cap)
        assert not omitted and len(body) <= cap
        [incident] = kept["incidents"]
        if cap > size:
            assert incident["batch"]["incomplete"] == ["references_unavailable", "references_limited"]
        else:
            assert incident == bare["incidents"][0]
    assert len(hit(report)["batch"]["references"]) == 4


def test_a_later_writing_can_continue_the_previous_steps_gradient_excursion():
    rows = excursion()
    # The first writing of 11 lacks p. Its second writing still follows p's step 10.
    rows.insert(11, row(11, sample=45))
    expected = tq.build_evidence(rows)
    assert [(i["kind"], i["step"]) for i in expected["incidents"]] == [
        ("grad_spike", 10), ("repeated_steps", 11)]
    assert hit(expected, "grad_spike")["batch"]["batch_hash"] == "v2:3a7a1b66b1ea160a"
    judge = ev.RankJudge()
    assert judge.feed_all(lambda: (rows[:12], [], rows[12:])) == "ok"
    assert judge.evidence() == expected


def test_incident_detail_limits_stop_coverage_to_the_selected_rank(tmp_path):
    from tensorquill import sink

    for rank, end in enumerate((7, 9)):
        path = tmp_path / f"batch.rank{rank}.jsonl"
        path.write_text("".join(json.dumps(row(i, rank=rank, **(BAD if i == 5 else {}))) + "\n"
                                for i in range(end + 1)))
        assert sink.write_stop_notice(path, run_id="batch", rank=rank, attempt=101,
                                      reason=f"error-{rank}", step=end)
    source = mcp.Source(ev.write_evidence(ev.all_ranks_evidence(tmp_path), tmp_path / "both.evidence.json"))
    for rank, end in enumerate((7, 9)):
        answer = mcp.get_incident(source, {"rank": rank, "id": "non_finite@5"})
        assert answer["incident"]["batch"]["rank"] == rank
        note = answer["note"]
        assert f"error-{rank}" in note and f"step {end}" in note
        assert f"error-{1-rank}" not in note


def test_large_references_in_a_lagging_report_are_omitted_whole(tmp_path):
    from tensorquill import mcp_protocol

    r = four()
    r["data"]["microbatches"] = [{"mb": i, "ref": {"ids": ["a" * 120] * 128}} for i in range(4)]
    incident = hit(tq.build_evidence([{**r, **BAD}]))
    view = paired(tmp_path / "ranks")
    rank = view["ranks"][0]
    rank["detection"].update(state="behind", judged=False)
    rank["last_report"] = {"attempt": 101, "last_step": 10, "steps": 1, "incidents": [incident]}
    path = ev.write_evidence(view, tmp_path / "earlier.evidence.json")
    args = {"name": "get_all_ranks_status", "arguments": {"rank": 0}}
    reply = mcp_protocol.call_tool(mcp.Source(path), 1, args)
    result = json.loads(reply["result"]["content"][0]["text"])
    old = hit(result["rank"]["last_report"])["batch"]
    assert old["incomplete"] == ["references_unavailable", "references_limited"]
    assert old["references"] == []
    assert any("rank.last_report.incidents[0].batch.references" in note for note in result["truncated"])


def send_report_with_limit(tmp_path, monkeypatch, report, limit):
    from types import SimpleNamespace
    from tensorquill import judge

    sent = []
    worker = judge.Judge(tmp_path, "127.0.0.1:1", "unused", statuses=False)

    def put(path, body):
        sent.append(json.loads(body))
        return (413 if len(body) > limit else 204), "", ""

    monkeypatch.setattr(worker, "report", lambda folder, state: report)
    monkeypatch.setattr(worker, "put", put)
    state = SimpleNamespace(pending=True)
    worker._report("batch", 0, tmp_path, state)
    assert not state.pending
    return sent


def test_a_413_sheds_attribution_before_any_original_incident(tmp_path, monkeypatch):
    from tensorquill import judge

    report = without_guidance(
        judge.report_from_evidence(tq.build_evidence([row(10, **BAD)]), attempt=101, last_step=10, steps=1))
    bare = copy.deepcopy(report)
    del hit(bare)["batch"]
    limit = len(judge.report_body(bare))
    assert len(judge.report_body(report)) > limit
    sent = send_report_with_limit(tmp_path, monkeypatch, report, limit)
    assert "batch" in hit(sent[0])
    assert sent[-1] == json.loads(judge.report_body(bare))


def test_saved_batches_need_the_affected_rank_step_and_complete_shape(tmp_path):
    expected = batch_of(row(10, sample=987654))
    for index, bad in enumerate((dict(expected, rank=1), dict(expected, step=11),
                                 dict(expected, rank=False), dict(expected, attempt=None),
                                 dict(expected, incomplete=["non_training_notes"]),
                                 dict(expected, incomplete=["unreadable_evidence"]),
                                 dict(expected, incomplete=["phase_unknown"]),
                                 dict(expected, microbatches=0, incomplete=["count_mismatch"]),
                                 dict(expected, incomplete=["references_unavailable"]),
                                 dict(expected, incomplete=["hash_unavailable"]),
                                 {"rank": 0, "step": 10}, dict(expected, incomplete=[None]),
                                 dict(expected, references=[{"mb": 0, "ref": {"text": "987654"}}]))):
        evidence = tq.build_evidence([row(10, **BAD)])
        hit(evidence)["batch"] = bad
        source = mcp.Source(ev.write_evidence(evidence, tmp_path / f"bad{index}.evidence.json"))
        [listed] = mcp.list_incidents(source, {})["incidents"]
        answer = mcp.get_incident(source, {"id": listed["id"]})
        for item in (listed, answer["incident"]):
            assert "batch" not in item
            assert item["kind"] == "non_finite" and item["step"] == 10
        for text in (ev.incident_summary(evidence), listed["note"], answer["note"]):
            assert "Batch attribution unavailable" in text and "987654" not in text
        assert "987654" not in json.dumps(answer)
        group = ev.combine_rank_evidence({0: evidence, 1: tq.build_evidence([row(10, rank=1, **BAD)])})
        [shared] = group["incident_groups"]
        assert "batch" not in shared["incident"]
        assert [b["rank"] for b in shared["batches_by_rank"]] == [1]

    # A stored report that falls behind is still visible in rank detail.
    from test_capture_stopped_every_reader import _run

    folder = _run(tmp_path / "store", "batch", "X")
    rank = folder / "rank=1"
    path = rank / "incidents.json"
    report = json.loads(path.read_text())
    hit(report)["batch"] = batch_of(row(5, rank=0, sample=987654))
    path.write_text(json.dumps(report))
    assert "batch" not in hit(ev.read_server_report(rank)["report"])
    (rank / "attempt=1" / "part-8-9.parquet").write_bytes(b"")
    status = mcp.get_all_ranks_status(mcp.Source(folder), {"rank": 1})
    assert "987654" not in json.dumps(status)

    # A saved all-ranks document bypasses the server's report reader.
    saved = ev.all_ranks_evidence(folder)
    earlier = next(r for r in saved["ranks"] if r["rank"] == 1)["last_report"]
    hit(earlier)["batch"] = hit(report)["batch"]
    source = mcp.Source(ev.write_evidence(saved, tmp_path / "earlier.evidence.json"))
    answer = mcp.get_all_ranks_status(source, {"rank": 1})
    assert "batch" not in hit(answer["rank"]["last_report"])

    unassigned = tq.build_evidence([row(10, **BAD)])
    del unassigned["rank"]
    summary = ev.incident_summary(unassigned)
    assert "Batch attribution unavailable" in summary and "Rank 0." not in summary


def test_a_malformed_phase_cannot_suppress_the_incident_or_authorize_a_batch():
    class Ambiguous:
        def __ne__(self, other):
            raise ValueError("ambiguous truth value")

    for phase in (Ambiguous(), None, 1, ["train", "eval"]):
        [incident] = tq.build_evidence([row(10, phase=phase, **BAD)])["incidents"]
        assert (incident["kind"], incident["step"], incident["class"]) == ("non_finite", 10, "invariant")
        batch = incident["batch"]
        assert batch["batch_hash"] is None and batch["references"] == []
        assert batch["incomplete"] == ["invalid_evidence", "hash_unavailable", "references_unavailable"]


@pytest.mark.parametrize("plant", ["total", "parameter", "activation", "update"])
def test_direct_spike_calls_never_take_identity_from_scalar_records(plant):
    step = 101 if plant == "update" else 10
    records = [row(i) for i in range(step + 1)]
    detect = tq.detect_grad_spikes
    if plant == "total":
        records[step]["grad_norm"] = 6.
    elif plant == "parameter":
        records = excursion()
    elif plant == "activation":
        for r in records:
            r["layers"] = {"a": {"std": 1., "abs_max": 12. if r["step"] == step else 2., "zero_frac": 0.}}
        detect = tq.detect_activation_anomalies
    else:
        for r in records:
            r["update_rms"] = {"w": 22. if r["step"] == step else 1.}
        detect = tq.detect_update_spikes

    def finding():
        result = detect(records)
        return result[0] if plant == "activation" else result

    original = finding()
    assert original.pop("batch")["step"] == step
    records[step].update(schema_version=2, record="scalars", seq=4)
    # Direct calls historically accept arbitrary observations. Preserve the original numbers.
    assert finding() == original
    assert not tq.build_evidence(records)["incidents"]
    if plant == "parameter":
        records[step].update(schema_version=1)
        records[-1].update(schema_version=2, record="scalars", seq=8)
        assert finding()["batch"]["batch_hash"] == "v2:3a7a1b66b1ea160a"


def test_truncation_markers_must_match_the_retained_identity_and_note_total():
    for bad in ({"ids": ["a"], "indices_truncated": 2}, {"indices": [1], "ids_truncated": 2},
                {"ids": ["a"], "ids_truncated": 2, "indices_truncated": 2}, {"ids_truncated": 2}):
        r = four()
        r["data"]["microbatches"][0]["ref"] = bad
        batch = batch_of(r)
        assert batch["incomplete"] == ["invalid_evidence", "references_partial"]
        assert batch["references"] == [{"mb": 0, "ref": {"indices": [40]}}]
    for total in (False, None, "4", 0, 2, 4, 17, -1):
        r = four()
        r["data"]["microbatches_truncated"] = total
        batch = batch_of(r)
        assert "invalid_evidence" in batch["incomplete"]
        assert batch["batch_hash"] == "v2:f68fa927b529f60f" and len(batch["references"]) == 2


def test_mcp_preserves_an_unreadable_stop_and_the_last_stored_step(tmp_path):
    from tensorquill import sink

    path = tmp_path / "batch.rank1.jsonl"
    path.write_text("".join(json.dumps(row(i, rank=1, **(BAD if i == 5 else {}))) + "\n" for i in range(8)))
    assert sink.write_stop_notice(path, run_id="batch", rank=1, attempt=101, reason="sink_error", step=7)
    notice = sink.stop_notice_path(path)
    notice.write_text(json.dumps({**json.loads(notice.read_text()), "step": -3}))
    single = ev.write_evidence(tq.build_evidence(path), tmp_path / "single.evidence.json")
    grouped = ev.write_evidence(ev.all_ranks_evidence(tmp_path), tmp_path / "group.evidence.json")
    for where in (path, single, grouped):
        source = mcp.Source(where)
        detail = mcp.get_incident(source, {"id": "non_finite@5", "rank": 1})
        assert "its step not readable from the stop notice" in detail["note"]
        assert "the file's last stored step is 7" in detail["note"]
        assert detail["incident"]["batch"]["rank"] == 1


def test_a_413_keeps_the_hash_and_counts_when_only_references_exceed_the_limit(tmp_path, monkeypatch):
    from tensorquill import judge

    r = four()
    r["data"]["microbatches"] = [{"mb": i, "ref": {"ids": ["a" * 120] * 128}} for i in range(4)]
    report = without_guidance(
        judge.report_from_evidence(tq.build_evidence([dict(r, **BAD)]), attempt=101, last_step=10, steps=1))
    limited = copy.deepcopy(report)
    hit(limited)["batch"].update(references=[], incomplete=["references_unavailable", "references_limited"])
    limit = len(judge.report_body(limited))
    sent = send_report_with_limit(tmp_path, monkeypatch, report, limit)
    assert len(sent) == 2
    assert sent[1] == json.loads(judge.report_body(limited))
    assert len(hit(report)["batch"]["references"]) == 4


def test_conflicting_saved_batches_withhold_only_the_ambiguous_rank(tmp_path):
    view = paired(tmp_path / "ranks")
    [group] = view["incident_groups"]
    own, peer = group["batches_by_rank"]
    for n, conflict in enumerate((dict(peer, attempt=77), dict(peer, batch_hash=own["batch_hash"]))):
        for order, candidates in enumerate(([peer, conflict], [conflict, peer])):
            group["batches_by_rank"] = [own, *candidates]
            path = ev.write_evidence(view, tmp_path / f"ambiguous{n}{order}.evidence.json")
            source = mcp.Source(path)
            [listed] = mcp.list_incidents(source, {"rank": 1})["incidents"]
            answer = mcp.get_incident(source, {"rank": 1, "id": listed["id"]})
            assert "batch" not in listed and "batch" not in answer["incident"]
            assert "Batch attribution unavailable" in answer["note"]
            assert peer["batch_hash"] not in ev.incident_summary(view)
            assert mcp.get_incident(source, {"rank": 0, "id": listed["id"]})["incident"]["batch"] == own
