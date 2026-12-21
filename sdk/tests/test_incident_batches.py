"""The batch behind a numerical incident: the key `batch` of `non_finite`, `grad_spike`, `activation_spike` and
`update_spike`, taken from the record the rule fired on.

The hashes written out here were worked out with `hashlib` alone from the sample indices (`_ids`), not with the
SDK. A per-parameter gradient spike is the delayed finding: it names the step the parameter rose at and is known two
steps later, so a batch taken from the newest record is another step's.
"""

import copy
import json
import time

import pytest

import tensorquill as tq
from tensorquill import evidence as ev
from tensorquill.flight_rows import COLUMNS_NOT_READ, ColumnsNotRead

KINDS = {"non_finite", "grad_spike", "activation_spike", "update_spike"}
HASHES = {
    (1, 0, 14): "v2:270fd797b23d86ed", (1, 0, 18): "v2:15979c4e082f66a9", (1, 0, 20): "v2:7982cfbfe7139433",
    (1, 0, 22): "v2:4a2262517f2c2156", (1, 0, 25): "v2:add248d7a17ee97f", (1, 1, 18): "v2:d1951c31aad1fb50",
    (2, 0, 18): "v2:9653cf77ebbfe5b3",
}
NONE = "no batch was recorded for this update"
UNREAD = "the stored batch record could not be read"
INVALID = "invalid batch record"
OUTSIDE = "batches from outside training share this record"
NO_HASH = "no batch hash: at least one batch was noted without sample ids"
NO_REFS = "no sample references were recorded"
OLDER = "the report predates batch identity"


def _ids(attempt, rank, step, mb):
    base = 100000 * attempt + 10000 * rank + 10 * step + 2 * mb
    return [base, base + 1]


def _row(step, rank=0, attempt=1, refs=(0, 1, 2, 3)):
    data = {"batches": 4, "batch_hash": tq.batch_hash(*(_ids(attempt, rank, step, mb) for mb in range(4)))}
    if refs:
        data["microbatches"] = [{"mb": mb, "ref": {"indices": _ids(attempt, rank, step, mb)}} for mb in refs]
    return {"schema_version": 1, "run_id": "batches", "rank": rank, "attempt": attempt, "step": step,
            "ts": 1000.0 + step, "grad_norm": 1.0, "grad_norms": {"big": 1.0, "small": 0.001},
            "update_rms": {"big": 0.010 + 0.001 * (step % 2), "small": 0.002},
            "layers": {"mlp": {"mean": 0.0, "std": 1.0, "abs_max": 3.0, "zero_frac": 0.1, "nonfinite": 0}},
            "microbatches": 4, "data": data}


def _planted(steps=30, **kw):
    return [_plant(_row(step, **kw)) for step in range(steps)]


def _plant(row):
    if row["step"] == 14:
        row["layers"]["mlp"].update(std=500.0, abs_max=9000.0)
    if row["step"] in (18, 19, 20):
        row["grad_norms"]["small"] = 0.05
    if row["step"] == 22:
        row["update_rms"]["big"], row["grad_norm"] = 0.080, 4.0
    if row["step"] == 25:
        row["layers"]["mlp"].update(nonfinite=3, mean="nan")
    return row


def _built(rows, **options):
    return tq.build_evidence(copy.deepcopy(rows), update_window=4, **options)


def _batches(result):
    return {i["kind"]: i["batch"] for i in result["incidents"] if i["kind"] in KINDS}


def _bad(data, **fields):
    """The block of a single record whose gradient is not finite."""
    row = {"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": 3, "grad_norm": "inf", **fields}
    if data is not None:
        row["data"] = data
    [incident] = [i for i in tq.build_evidence([row])["incidents"] if i["kind"] in KINDS]
    return incident["batch"]


def test_each_kind_names_the_batch_of_the_update_it_names():
    result = _built(_planted())
    assert {i["kind"]: i["step"] for i in result["incidents"]} == {
        "activation_spike": 14, "grad_spike": 18, "update_spike": 22, "non_finite": 25}
    for kind, step in (("activation_spike", 14), ("grad_spike", 18), ("update_spike", 22), ("non_finite", 25)):
        assert _batches(result)[kind] == {
            "rank": 0, "attempt": 1, "step": step, "hash": HASHES[1, 0, step], "microbatches": 4, "noted": 4,
            "with_references": 4, "references": [{"mb": mb, "indices": _ids(1, 0, step, mb)} for mb in range(4)],
            "incomplete": []}


def test_a_finding_made_later_than_its_step_keeps_the_batch_of_its_step():
    rows = _planted()
    assert not [i for i in _built(rows[:20])["incidents"] if i["kind"] == "grad_spike"]
    for stop in (21, 24, 30):
        [found] = [i for i in _built(rows[:stop])["incidents"] if i["kind"] == "grad_spike"]
        assert (found["step"], found["trigger"]) == (18, "parameter")
        assert found["batch"]["hash"] == HASHES[1, 0, 18] != HASHES[1, 0, 20]
        assert found["batch"]["references"][0]["indices"] == [100180, 100181]


def test_a_total_that_spikes_keeps_its_first_steps_batch():
    rows = [_row(step) for step in range(20)]
    for step in (15, 17):
        rows[step]["grad_norm"] = 100.0
    found = _batches(tq.build_evidence(rows))["grad_spike"]
    assert (found["step"], found["hash"]) == (15, rows[15]["data"]["batch_hash"])


def test_a_reused_step_number_is_another_update():
    assert _batches(_built(_planted(rank=1), rank=1))["grad_spike"]["hash"] == HASHES[1, 1, 18]
    first = _planted(21)
    replaced = _batches(_built(first + [_plant(_row(step, attempt=2)) for step in range(18, 26)]))["grad_spike"]
    assert (replaced["attempt"], replaced["hash"]) == (2, HASHES[2, 0, 18])
    spans = _batches(_built(first + [_plant(_row(step, attempt=2)) for step in range(19, 26)]))["grad_spike"]
    assert (spans["attempt"], spans["step"], spans["hash"]) == (1, 18, HASHES[1, 0, 18])


def test_scalar_rows_and_late_rows_never_supply_a_batch():
    rows = _planted()
    wanted = _built(rows)
    stray = {"schema_version": 2, "record": "scalars", "run_id": "batches", "rank": 0, "attempt": 1,
             "scalars": {"loss": 1.0}, "data": {"batches": 1, "batch_hash": "v2:" + "f" * 16}}
    mixed = [{**stray, "step": 18, "seq": 0}]
    for at, row in enumerate(rows):
        mixed += [row, {**stray, "step": (at * 7) % 30, "seq": at + 1}]
    assert _batches(_built(mixed)) == _batches(wanted)
    rolled = rows[:21] + [_plant(_row(step, attempt=2)) for step in range(18, 26)]
    judge = ev.RankJudge(update_window=4)
    assert judge.feed(rolled) == "ok"
    assert judge.feed([_row(19)]) == "start_over"
    assert _batches(_built(rolled + [_row(19)])) == _batches(_built(rolled))


def test_every_way_of_feeding_the_judge_gives_the_same_batch():
    rows = _planted()
    whole = ev.RankJudge(update_window=4)
    assert whole.feed_all(lambda: iter([rows[:7], rows[7:19], rows[19:]])) == "ok"
    one = ev.RankJudge(update_window=4)
    for stop, row in enumerate(rows, 1):
        assert one.feed([row]) == "ok"
        assert one.evidence() == _built(rows[:stop])
    watcher = ev._Incremental()
    for stop in (5, 19, 21, 30):
        seen = watcher.judge(copy.deepcopy(rows[:stop]), {"update_window": 4})
    assert whole.evidence() == one.evidence() == _built(rows)
    assert _batches(seen.evidence()) == _batches(_built(rows))


def test_an_excursion_that_ended_keeps_no_batch():
    from tensorquill.evidence_gradients import _GradSpikes

    rows = [_row(step) for step in range(20)]
    rows[15]["grad_norms"]["small"] = 0.05
    rule = _GradSpikes("grad_norm")
    rule.feed(rows[:16])
    assert rule.baselines["small"].start["batch"]["step"] == 15
    rule.feed(rows[16:])
    assert rule.baselines["small"].start is None


REF = {"indices": [1, 2]}
OTHER = {"indices": [3, 4]}


@pytest.mark.parametrize("data, fields, wanted", [
    (None, {}, (None, None, None, [], [NONE])),
    ({"batches": 0}, {"microbatches": 2}, (None, 0, 0, [], [NONE])),
    (None, {COLUMNS_NOT_READ: ColumnsNotRead(data_json="bad json")}, (None, None, None, [], [UNREAD])),
    ("text", {}, (None, None, None, [], [INVALID])),
    ({"batches": True}, {"microbatches": 4}, (None, None, None, [], [INVALID])),
    ({"batches": 4, "batch_hash": ["x"]}, {"microbatches": 4}, (None, 4, 0, [], [INVALID, NO_REFS])),
    ({"batches": 4, "batch_hash": "v2:aa", "microbatches": [{"mb": 0, "ref": REF}, {"mb": 2, "ref": OTHER}]},
     {"microbatches": 4}, ("v2:aa", 4, 2, [0, 2], ["2 of 4 microbatches have references"])),
    ({"batches": 4, "batch_hash": "v2:aa"}, {"microbatches": 4}, ("v2:aa", 4, 0, [], [NO_REFS])),
    ({"batches": 1, "microbatches": [{"mb": 0, "ref": REF}]}, {"microbatches": 1}, (None, 1, 1, [0], [NO_HASH])),
    ({"batches": 1, "batch_hash": "v2:aa", "microbatches": [{"mb": 0, "ref": REF}]},
     {"microbatches": 4, "microbatches_noted": 1},
     ("v2:aa", 1, 1, [0], ["the update states 4 microbatches and 1 batches were noted"])),
    ({"batches": 40, "batch_hash": "v2:aa", "microbatches_truncated": 40,
      "microbatches": [{"mb": mb, "ref": REF} for mb in range(16)]},
     {"microbatches": 40}, ("v2:aa", 40, 16, list(range(16)),
                            ["microbatch entries were kept for only 16 of 40 microbatches"])),
], ids=["no data", "no batch", "unread column", "not an object", "a count that is no number", "a hash that is no text",
        "two of four", "no references", "no hash", "fewer noted", "cut"])
def test_what_is_missing_is_said_with_its_reason(data, fields, wanted):
    block = _bad(data, **fields)
    assert list(block) == ["rank", "attempt", "step", "hash", "microbatches", "noted", "with_references",
                           "references", "incomplete"]
    assert (block["hash"], block["noted"], block["with_references"], [r["mb"] for r in block["references"]],
            block["incomplete"]) == wanted
    assert block["microbatches"] == fields.get("microbatches")


@pytest.mark.parametrize("data, fields, noted", [
    ({"batches": 2, "train_batches": 0}, {"microbatches": 2}, 0),
    ({"batches": 4, "train_batches": 2}, {"microbatches": 2}, 2),
    ({"batches": 4}, {"microbatches": 2}, 2),
    ({"batches": 4}, {"microbatches": 3, "microbatches_noted": 2}, 2),
    ({"batches": 1}, {}, 0),
], ids=["evaluation alone", "both", "both, older record", "both, stated, older record", "none counted as training"])
def test_a_record_that_shares_an_evaluations_batches_attaches_none(data, fields, noted):
    block = _bad({**data, "batch_hash": "v2:aa", "microbatches": [{"mb": 0, "ref": REF}]}, **fields)
    assert (block["hash"], block["references"], block["with_references"], block["noted"]) == (None, [], None, noted)
    assert block["incomplete"][0] == OUTSIDE


def test_only_known_reference_fields_are_attached_and_within_the_bounds():
    ref = {"ids": ["a" * 500, 2**53, 7, *range(300)], "text": "a raw training example", "tokens": [1, 2],
           "batch_index": 3, "shard": "s-1", "offset": 12, "dataset_revision": "r1",
           "dataset": {"name": "corpus", "revision": "r1", "path": "/private/file"}}
    entries = [{"mb": mb, "loss_tokens": 5, "ref": ref} for mb in range(20)]
    block = _bad({"batches": 20, "batch_hash": "v2:aa", "microbatches": entries, "loss_tokens": 100, "epoch": 1},
                 microbatches=20)
    assert len(block["references"]) == 16
    first = block["references"][0]
    assert set(first) == {"mb", "ids", "ids_truncated", "batch_index", "shard", "offset", "dataset", "dataset_revision"}
    assert first["ids"][:3] == ["a" * 128, str(2**53), 7] and len(first["ids"]) == 128
    assert first["ids_truncated"] == 303
    assert first["dataset"] == {"name": "corpus", "revision": "r1"}
    assert "raw training" not in json.dumps(block)
    assert _bad({"batches": 1, "batch_hash": "v2:aa", "microbatches": [{"mb": 0, "ref": {"text": "raw"}}]},
                microbatches=1)["incomplete"] == [NO_REFS]


BACKSLASH = chr(92)
HOSTILE = chr(27) + "[31m" + chr(10) + "<img src=x onerror=alert(1)>" + chr(0x202E)


def test_the_summary_says_the_batch_and_prints_no_control_character():
    refs = [{"mb": 0, "ref": {"ids": [HOSTILE, *range(20)]}}, {"mb": 2, "ref": OTHER}]
    row = {"schema_version": 1, "run_id": "r", "rank": 3, "attempt": 2, "step": 3, "grad_norm": "inf",
           "microbatches": 4, "data": {"batches": 4, "batch_hash": "v2:15979c4e082f66a9", "microbatches": refs}}
    result = tq.build_evidence([row], rank=3)
    lines = ev.incident_summary(result).split("\n")
    assert ("  Batch drawn for this update (rank 3, attempt 2, step 3): v2:15979c4e082f66a9, 4 microbatches."
            " Incomplete: 2 of 4 microbatches have references.") in lines
    [samples] = [line for line in lines if line.startswith("  Samples")]
    assert samples.isprintable() and BACKSLASH + "u001b[31m" + BACKSLASH + "n<img" in samples
    assert "and 13 more" in samples and samples.endswith("microbatch 2: 3, 4")
    missing = ev.incident_summary(tq.build_evidence([{"step": 1, "grad_norm": "inf"}]))
    assert f"  Batch drawn for this update (rank 0, attempt 0, step 1): not identified. Incomplete: {NONE}." in missing

def _written(folder, *ranks):
    for rows in ranks:
        path = folder / f"batches.rank{rows[0]['rank']}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return folder


def _spike(result):
    return next(i for i in result["incidents"] if i["kind"] == "grad_spike")


def test_ranks_that_share_an_incident_differ_in_no_number_and_name_whose_batch_is_shown(tmp_path):
    from tensorquill import mcp_server

    folder = _written(tmp_path, _planted(24), _planted(24, rank=1))
    view = ev.all_ranks_evidence(folder)
    [group] = [g for g in view["incident_groups"] if g["kind"] == "grad_spike"]
    assert (group["ranks"], group["numbers_differ"], group["incident_rank"]) == ([0, 1], False, 0)
    assert (group["incident"]["batch"]["rank"], group["incident"]["batch"]["hash"]) == (0, HASHES[1, 0, 18])
    said = f"Batch drawn for this update (rank 0, attempt 1, step 18): {HASHES[1, 0, 18]}, 4 microbatches."
    assert said in ev.incident_summary(view)
    saved = tmp_path / "all.evidence.json"
    ev.write_evidence(view, saved)
    source = mcp_server.Source(saved)
    whole = mcp_server.get_incident(source, {"id": "grad_spike@18"})["incident"]["batch"]
    assert whole == group["incident"]["batch"] and whole["references"]
    [brief] = [i for i in mcp_server.list_incidents(source, {})["incidents"] if i["kind"] == "grad_spike"]
    assert brief["batch"] == {key: value for key, value in whole.items() if key != "references"}
    alone = mcp_server.list_incidents(mcp_server.Source(folder / "batches.rank1.jsonl"), {})["incidents"]
    assert [i["batch"]["hash"] for i in alone if i["kind"] == "grad_spike"] == [HASHES[1, 1, 18]]


def test_a_rank_whose_capture_stopped_keeps_the_batch_of_a_step_it_stored(tmp_path):
    from tensorquill.sink import write_stop_notice

    folder = _written(tmp_path, _planted(24), _planted(22, rank=1))
    write_stop_notice(folder / "batches.rank1.jsonl", reason="sink_error", step=21, run_id="batches", rank=1, attempt=1)
    alone = tq.build_evidence(folder / "batches.rank1.jsonl")
    assert alone["run_end"]["state"] == "capture_stopped"
    assert _spike(alone)["batch"]["hash"] == HASHES[1, 1, 18] and _spike(alone)["batch"]["incomplete"] == []
    view = ev.all_ranks_evidence(folder)
    assert view["capture_stopped_ranks"] == [1]
    assert [g["ranks"] for g in view["incident_groups"] if g["kind"] == "grad_spike"] == [[0, 1]]


def test_a_report_from_before_the_key_is_judged_again_and_a_saved_file_says_so(tmp_path):
    from tensorquill import judge, mcp_server

    rows = _planted(24)
    folder = tmp_path / "runs" / "batches" / "rank=0"
    (folder / "attempt=1").mkdir(parents=True)
    (folder / "attempt=1/part-00000000-00000023.parquet").touch()
    report = judge.report_from_evidence(tq.build_evidence(rows), attempt=1, last_step=23, steps=24)
    path = folder / "incidents.json"
    path.write_bytes(judge.report_body(report))
    look = ev.read_server_report(folder)
    assert look["state"] == "current"
    assert _spike(look["report"])["batch"] == _spike(tq.build_evidence(rows))["batch"]
    for incident in report["incidents"]:
        incident.pop("batch", None)
    path.write_bytes(judge.report_body(report))
    assert (ev.read_server_report(folder)["state"], ev.read_server_report(folder)["reason"]) == ("unusable", OLDER)
    old = tq.build_evidence(rows)
    for incident in old["incidents"]:
        incident.pop("batch", None)
    ev.write_evidence(old, tmp_path / "old.evidence.json")
    assert f"  Batch drawn for this update: not identified. Incomplete: {OLDER}." in ev.incident_summary(old)
    source = mcp_server.Source(tmp_path / "old.evidence.json")
    assert mcp_server.get_incident(source, {"id": "grad_spike@18"})["incident"]["batch"] == {"incomplete": [OLDER]}
    listed = mcp_server.list_incidents(source, {})
    assert {"incomplete": [OLDER]} in [i.get("batch") for i in listed["incidents"]]
    assert listed["run_state"]["state"] == old["run_state"]["state"] != "unknown"


def test_the_bounds_are_the_records():
    from tensorquill import data, evidence_batches

    assert (evidence_batches.MAX_ENTRIES, evidence_batches.MAX_IDS, evidence_batches.MAX_CHARS) == (
        data.MAX_MICROBATCHES_RECORDED, data.MAX_REF_IDS, data.MAX_REF_ID_CHARS)


def test_a_kind_without_a_batch_gets_none():
    rows = [_row(step) for step in range(130)]
    for row in rows[100:]:
        row["layers"]["mlp"].update(std=4.0, abs_max=12.0)
    found = {i["kind"]: i for i in tq.build_evidence(rows)["incidents"]}
    assert "activation_drift" in found and "batch" not in found["activation_drift"]
    assert ev.batch_lines(found["activation_drift"]) == []


def test_a_trigger_sends_the_batch_without_the_sample_references(tmp_path):
    from tensorquill.trigger import Trigger

    sent = tmp_path / "sent.json"
    trigger = Trigger(f"cat > '{sent}'", kinds=["grad_spike"], log=lambda text: None)
    evidence = tq.build_evidence(_planted(24))
    out = tmp_path / "e.evidence.json"
    ev.write_evidence(evidence, out)
    trigger.look(evidence, out, rank=0)
    trigger.close(wait=20)
    block = json.loads(sent.read_text())["incident"]["batch"]
    whole = _spike(evidence)["batch"]
    assert whole["references"] and block == {key: value for key, value in whole.items() if key != "references"}
    assert "100180" not in sent.read_text() and "100180" in out.read_text()


@pytest.mark.parametrize("watch_training", [False, True], ids=["evaluation watched alone", "both watched"])
def test_a_real_loop_says_how_many_batches_training_drew(watch_training):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(0)
    model, sink = torch.nn.Linear(2, 1), tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    data = TensorDataset(torch.randn(16, 2))
    with tq.init(model, sink=sink, auto_step=False, quiet=True) as session:
        train = DataLoader(data, batch_size=2)
        batches = iter(session.watch_loader(train, batch_refs=True) if watch_training else train)
        held_out = session.watch_loader(DataLoader(data, batch_size=2), batch_refs=True)
        for step in range(3):
            for _ in range(2):
                (model(next(batches)[0]).sum() * (float("inf") if step == 1 else 1.0)).backward()
            if step != 1:
                optimizer.step()
            session.step(microbatches=2)
            optimizer.zero_grad()
            if step == 0:
                with session.phase("eval"):
                    for at, _ in enumerate(held_out):
                        if at == 1:
                            break
    data = [row.get("data") or {} for row in sink.records]
    trained = 2 if watch_training else 0
    assert data[1]["batches"] == trained + 2 and data[1]["train_batches"] == trained
    assert "train_batches" not in data[0] and "train_batches" not in data[2]
    block = _batches(tq.build_evidence(sink.records))["non_finite"]
    assert (block["step"], block["microbatches"], block["noted"], block["hash"], block["references"]) == (1, 2, trained, None, [])
    assert block["incomplete"][0] == OUTSIDE


def test_the_store_the_judge_and_the_readers_agree(tmp_path):
    from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, judged
    from test_judge_worker import _rank_differences
    from tensorquill import mcp_server

    if not (HAS_BINARY and HAS_PYARROW):
        pytest.skip("needs the server binary and pyarrow")
    records = tmp_path / "records"
    records.mkdir()
    refs = [{"mb": 0, "ref": {"ids": [HOSTILE, 2**60, 5]}}, {"mb": 2, "ref": {"indices": [100184, 100185]}}]
    first = _planted(21)
    first[18]["data"]["microbatches"] = refs
    rolled = first + [_plant(_row(step, attempt=2)) for step in range(19, 28)]
    other = _planted(28, rank=1)
    scalar = {"schema_version": 2, "record": "scalars", "run_id": "batches", "rank": 0, "attempt": 1, "ts": 1.0,
              "scalars": {"late": 1.0}}
    mixed = [*rolled[:5], {**scalar, "step": 18, "seq": 0}, *rolled[5:], {**scalar, "step": 3, "seq": 1}]
    now = time.time()
    for row in (*mixed, *other):
        row["ts"] = now
    _written(records, mixed, other)
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "batches", {0: 27, 1: 27}), "both ranks judged")
        run = served.store / "runs" / "batches"
        want = {rank: tq.build_evidence(records / f"batches.rank{rank}.jsonl") for rank in (0, 1)}
        for rank in (0, 1):
            assert _rank_differences(served, "batches", rank, records / f"batches.rank{rank}.jsonl") == []
            stored = json.loads((run / f"rank={rank}" / "incidents.json").read_text())
            assert _batches(stored) == _batches(want[rank])
            group = mcp_server.get_incident(mcp_server.Source(run), {"id": "grad_spike@18", "rank": rank})
            assert group["ranks"]["numbers_are_from_rank"] == group["incident"]["batch"]["rank"] == 0
            assert group["incident"]["batch"] == _batches(want[0])["grad_spike"]
        code, answer = served.get("/v1/runs/batches/incidents")
        assert code == 200
        for rank in (0, 1):
            assert _batches({"incidents": [i for i in answer["incidents"] if i.get("rank") == rank]}) == _batches(want[rank])
        block = _batches(want[0])["grad_spike"]
        assert (block["attempt"], block["hash"], block["with_references"]) == (1, HASHES[1, 0, 18], 2)
        assert block["references"][0]["ids"] == [HOSTILE, str(2**60), 5]
        assert _batches(want[1])["grad_spike"]["hash"] == HASHES[1, 1, 18]
        text = ev.incident_summary(ev.all_ranks_evidence(run))
        assert HASHES[1, 0, 18] in text and all(line.isprintable() for line in text.split("\n"))
    finally:
        assert served.stop() == 0, served.said()


def _fault_trace(device, path, fault=True):
    """A real run of two attempts in one records file, four microbatches an update from a watched, shuffled loader.
    `thin`'s gradient is 20 times its own from step 14 on, too small to show in the total, so the finding is made at
    step 16. The second attempt starts again at step 17 and the second microbatch of its step 18 has an infinite loss.
    Returns the sample indices each update drew, read from the batches themselves."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    class Two(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wide, self.thin = torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)

        def forward(self, x, scale):
            return self.wide(x).sum() + scale * self.thin(x).sum()

    drawn = {}
    for attempt, first, last in ((1, 0, 20), (2, 17, 26)):
        torch.manual_seed(attempt)
        model = Two().to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        data = TensorDataset(torch.randn(256, 8), torch.arange(256))
        with tq.init(model, run_id="fault", sink=tq.JsonlSink(path), start_step=first, auto_step=False,
                     quiet=True) as session:
            batches = iter(session.watch_loader(DataLoader(data, batch_size=2, shuffle=True), batch_refs=True))
            for step in range(first, last):
                bad = fault and (attempt, step) == (2, 18)
                for mb in range(4):
                    x, indices = next(batches)
                    drawn.setdefault((attempt, step), []).append(indices.tolist())
                    loss = model(x.to(device), 0.2 if fault and attempt == 1 and step >= 14 else 0.01)
                    (loss * float("inf") if bad and mb == 1 else loss).backward()
                optimizer.step()
                session.step()
                optimizer.zero_grad()
    return drawn


def _check_the_fault(result, drawn, path):
    """An attempt nobody numbered is named by the time it started, so the numbers are read from the records."""
    attempts = sorted({json.loads(line)["attempt"] for line in path.read_text().splitlines()})
    assert len(attempts) == 2 and set(_batches(result)) == {"grad_spike", "non_finite"}
    for kind, attempt, step, first in (("grad_spike", 1, 14, 0), ("non_finite", 2, 18, 17)):
        assert next(i["step"] for i in result["incidents"] if i["kind"] == kind) == step
        assert _batches(result)[kind] == {
            "rank": 0, "attempt": attempts[attempt - 1], "step": step, "hash": tq.batch_hash(*drawn[attempt, step]),
            "microbatches": 4, "noted": 4, "with_references": 4, "incomplete": [],
            "references": [{"mb": mb, "indices": ids, "batch_index": 4 * (step - first) + mb}
                           for mb, ids in enumerate(drawn[attempt, step])]}
    assert drawn[1, 18] != drawn[2, 18]


@pytest.mark.parametrize("fault", [True, False], ids=["planted", "clean"])
def test_a_real_run_with_accumulation_and_a_restart(tmp_path, fault):
    path = tmp_path / "fault.rank0.jsonl"
    drawn = _fault_trace("cpu", path, fault)
    result = tq.build_evidence(path)
    if fault:
        _check_the_fault(result, drawn, path)
    else:
        assert _batches(result) == {}


def _manual_cuda(folder):
    """Manual single-GPU driver: the clean control and the planted run on CUDA, judged by the server's judge worker."""
    from pathlib import Path

    import torch
    from _judge_harness import Served, judged

    assert torch.cuda.is_available()
    print(json.dumps(_stored_fault("cuda:0", Path(folder), Served, judged), indent=1))


def _stored_fault(device, base, Served, judged):
    kept = {}
    for name, fault in (("clean", False), ("planted", True)):
        folder = base / name
        (folder / "records").mkdir(parents=True)
        path = folder / "records" / "fault.rank0.jsonl"
        drawn = _fault_trace(device, path, fault)
        served = Served(folder, folder / "records", folder / "store")
        try:
            served.wait_for(lambda: judged(served.store, "fault", {0: 25}), "the run judged")
            report = json.loads((served.store / "runs/fault/rank=0/incidents.json").read_text())
        finally:
            assert served.stop() == 0, served.said()
        kept[name] = _batches(report)
        assert kept[name] == _batches(tq.build_evidence(path))
        if fault:
            _check_the_fault(report, drawn, path)
        else:
            assert kept[name] == {}
    return kept


def test_the_manual_drivers_run_through_the_store(tmp_path):
    from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, judged

    if not (HAS_BINARY and HAS_PYARROW):
        pytest.skip("needs the server binary and pyarrow")
    kept = _stored_fault("cpu", tmp_path, Served, judged)
    assert set(kept["planted"]) == {"grad_spike", "non_finite"} and kept["clean"] == {}
