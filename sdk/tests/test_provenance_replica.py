"""Step-scoped numerical settings from the ranks' reports and selected training records."""

import json
from pathlib import Path
from types import SimpleNamespace

from tensorquill import compare, evidence, judge

from test_capture_stopped_every_reader import _run


_FLAG = "torch.are_deterministic_algorithms_enabled()"
_RANKS = (0, 1, 2)
_CASES = json.loads((Path(__file__).parent / "fixtures/replica/settings_cases.json").read_text())


def _records(case):
    return [dict(row, run_id=case, attempt=1, step=6 + row["step"] // 100, ts=float(row["step"]))
            for row in _CASES["cases"][case]["records"]]


def _store(source, records, through=9):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tensorquill.flight import records_to_batch

    run = records[0]["run_id"]
    folder = _run(source, run, "H", ranks=_RANKS)
    settings = {"settings": {_FLAG: {"value": False}}}
    (folder / "run.json").write_text(json.dumps({"schema_version": 1, "run_id": run, "world_size": 3,
                                                "numerical_settings": settings}))
    tol = _CASES["tolerance"]
    made_with = judge.Judge.made_with(SimpleNamespace(tolerance=tol))
    for rank in _RANKS:
        rows = [dict(schema_version=1, run_id=run, rank=rank, attempt=1, step=i, ts=float(i)) for i in range(10)]
        for row in records:
            if row["rank"] == rank:
                rows[row["step"]] = row
        part = next((folder / f"rank={rank}/attempt=1").glob("*.parquet"))
        pq.write_table(pa.Table.from_batches([records_to_batch(rows)]), part)
        report = part.parent.parent / "incidents.json"
        data = json.loads(report.read_text())
        data.update(training_parts=1, judge_revision=made_with["judge_revision"])
        data["thresholds"]["drift_tolerance"] = tol
        report.write_text(json.dumps(data))
    status = folder / "watchdog.json"
    watch = json.loads(status.read_text())
    said = evidence.compare_replicas([r for r in records if r["step"] <= through], tolerance=tol)
    watch["replica"] = dict(evidence._replica_object(said, tol), covers={str(n): [1, through] for n in _RANKS},
                            training_parts={str(n): 1 for n in _RANKS}, made_with=made_with)
    status.write_text(json.dumps(watch))
    return status


def _settings(run, source, *, read_parts=True):
    opened = compare.open_run(run, source=source, read_parts=read_parts)
    return opened["provenance"]["numerical_settings"]


def _unavailable(block):
    assert block["rank_settings_coverage"] == "rank_0_only"
    assert block["rank_divergence"]["reason_code"] == "streamed_rank_settings_unavailable"


def test_a_stored_comparison_must_cover_the_current_reports(tmp_path):
    run = "settings_kept_once_per_comparison"
    rows = _records(run)
    status = _store(tmp_path / "fresh", rows)
    _store(tmp_path / "stale", rows, through=8)
    fresh = _settings(run, tmp_path / "fresh", read_parts=False)
    assert [(s["step"], s["same"]) for s in fresh["rank_divergence"]["value"]] == [(6, True), (9, False)]
    assert "history_incomplete" not in fresh["rank_divergence"]
    _unavailable(_settings(run, tmp_path / "stale", read_parts=False))
    # Rank 1 changed its flag after the last stored comparison. The parts show it.
    current = _settings(run, tmp_path / "stale")
    assert current["rank_divergence"]["value"] == fresh["rank_divergence"]["value"]

    watch = json.loads(status.read_text())
    watch["replica"]["training_parts"]["1"] = 2
    status.write_text(json.dumps(watch))
    _unavailable(_settings(run, tmp_path / "fresh", read_parts=False))
    watch["replica"]["training_parts"]["1"] = 1
    watch["replica"]["covers"]["1"] = [2, 9]
    status.write_text(json.dumps(watch))
    _unavailable(_settings(run, tmp_path / "fresh", read_parts=False))

    watch["replica"]["covers"]["1"] = [1, 9]
    watch["ranks"][1].update(state="capture_stopped", capture_stopped={"reason": "sink_error", "seconds": 2, "step": 9})
    status.write_text(json.dumps(watch))
    for read in (True, False):
        _unavailable(_settings(run, tmp_path / "fresh", read_parts=read))

    # Nine distinct judged comparisons. Only the last one records a difference.
    changed = []
    for step in range(1, 10):
        for row in rows[:3]:
            flags = {"torch.get_num_threads()": {"value": step}, _FLAG: {"value": step == 9 and row["rank"] == 1}}
            changed.append(dict(row, step=step, replica=dict(row["replica"], settings=flags)))
    _store(tmp_path / "long", changed)
    history = _settings(run, tmp_path / "long", read_parts=False)["rank_divergence"]
    assert [item["step"] for item in history["value"]] == [1, 3, 4, 5, 6, 7, 8, 9]
    assert history["value"][-1]["differ"][_FLAG]["1"] == {"value": True}
    assert history["history_incomplete"] is True
    assert history["reason_code"] == "field_truncated_size_limit"


def test_agreement_requires_readings_from_the_whole_group_at_one_step(tmp_path):
    run = "settings_change_mid_run"
    rows = _records(run)
    first = rows[:3]
    _store(tmp_path / "healthy", first)
    _unavailable(_settings(run, tmp_path / "healthy", read_parts=False))
    block = _settings(run, tmp_path / "healthy")
    assert block["rank_settings_coverage"] == "replica"
    assert block["rank_divergence"]["observed_at"] == "step:6"
    agreed, = block["rank_divergence"]["value"]
    assert agreed["group"] == [0, 1, 2] and agreed["same"] is True
    assert agreed["values"][_FLAG] == {"value": False}

    _store(tmp_path / "partial", [*first[:2], rows[-1]])
    _unavailable(_settings(run, tmp_path / "partial"))
    _store(tmp_path / "changed", rows)
    local = tmp_path / "local"
    local.mkdir()
    for rank in _RANKS:
        path = local / f"{run}.rank{rank}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows if row["rank"] == rank))
    for source in (local, tmp_path / "changed"):
        compared = _settings(run, source)["rank_divergence"]["value"]
        assert [(s["step"], s["same"]) for s in compared] == [(6, True), (7, False)]

    # Healthy agreements only appear in the records. A restart reusing launch 2
    # cannot join the other ranks' observations, even after step 2 leaves the sample.
    for row in first:
        series = []
        for step in range(1, 11):
            restart = step == 10 and row["rank"] == 1
            launch = 2 if step == 10 else step
            replica = dict(row["replica"], launch=f"{launch:032x}", settings={_FLAG: {"value": step == 9}})
            series.append(dict(row, step=step, attempt=2 if restart else 1, replica=replica))
        path = local / f"{run}.rank{row['rank']}.jsonl"
        path.write_text("".join(json.dumps(item) + "\n" for item in series))
    history = _settings(run, local)["rank_divergence"]
    assert history["value"][0]["step"] == 1
    assert history["value"][-1]["step"] == 9
    assert history["value"][-1]["values"][_FLAG] == {"value": True}
    assert history["history_incomplete"] is True
    assert history["reason_code"] == "field_truncated_size_limit"

    # The last launch may resume below the steps it replaces. The judged
    # comparison also lists these readings, in numeric step order.
    for resumed in (800, 50):
        for row in first:
            series = []
            for launch, step in enumerate((*range(0, 800, 100), resumed), 1):
                replica = dict(row["replica"], launch=f"{launch:032x}", settings={_FLAG: {"value": row["rank"] == 1}})
                series.append(dict(row, step=step, ts=launch, attempt=2 if launch == 9 else 1, replica=replica))
            path = local / f"{run}.rank{row['rank']}.jsonl"
            path.write_text("".join(json.dumps(item) + "\n" for item in series))
        history = _settings(run, local)["rank_divergence"]
        assert [item["step"] for item in history["value"]] == [0, 200, 300, 400, 500, 600, 700, resumed]
        assert history["history_incomplete"] is True


def test_a_failed_flag_does_not_erase_an_observed_difference(tmp_path):
    run = "settings_change_mid_run"
    rows = _records(run)[3:]
    failed = "torch.backends.cudnn.benchmark"
    for row in rows:
        one = row["rank"] == 1
        values = {_FLAG: {"value": one}, failed: {"not_read": "read failed"} if one else {"value": False},
                  "https://unit.test/device?sig=PRIVATE": {"value": one},
                  "device_name": {"value": "/home/PRIVATE/file" if one else "cpu"}}
        row["replica"] = dict(row["replica"], settings=values)
    _store(tmp_path / "mixed", rows)
    for read in (True, False):
        block = _settings(run, tmp_path / "mixed", read_parts=read)
        assert block["rank_settings_coverage"] == "replica"
        change, = block["rank_divergence"]["value"]
        assert change["same"] is False and change["step"] == 7
        assert change["differ"] == {_FLAG: {"0": {"value": False}, "1": {"value": True}, "2": {"value": False}}}
        assert change["not_comparable"][failed] == {"1": "read_error"}
        assert "PRIVATE" not in json.dumps(block)

    for row in rows:
        del row["replica"]["settings"][_FLAG]
    _store(tmp_path / "unread", rows)
    for read in (True, False):
        _unavailable(_settings(run, tmp_path / "unread", read_parts=read))
