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
