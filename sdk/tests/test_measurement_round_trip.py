"""The same observations through Flight and the records folder, down to the stored occurrence."""

import json

import pytest
import torch

import tensorquill as tq
from _store_server import TOKEN, Server, get, line, needs_server, until
from tensorquill import evidence, flight, judge
from tensorquill.evidence_clipping import clipping_update
from tensorquill.measurements import read_measurements
from test_measurements import histogram, vector
from test_system import _settle, activity as activity, cuda as cuda, nvml as nvml

pytestmark = [needs_server, pytest.mark.parametrize("route", ["flight", "folder"])]
RANK = "/v1/runs/r/ranks/0"


def serve(root, route):
    return Server(root / "store", root / "state", records=root / "records" if route == "folder" else None,
                  judge=True)


def deliver(server, path, *, replayed=0):
    if server.endpoint:
        sender = flight.FlightSender(path, server.endpoint, "r")
        assert sender.close(30), sender.last_error
        assert sender.verdicts["replayed"] == replayed
    else:
        assert until(lambda: get(server, "/v1/status")[1]["records"]["bytes_stored"] == path.stat().st_size)


def read(server, query):
    status, reply = get(server, f"{RANK}/{query}")
    assert status == 200, reply
    return reply


def stored_rows(server, root):
    path = root / "records/r.rank0.jsonl"
    deliver(server, path)
    source = evidence.load_records(path)
    stored = evidence.load_records(root / "store/runs/r")
    assert stored == source
    page = read(server, "rows?columns=record_version,system_json,extra_json,clip_grad_norm,step_skipped&page_size=10")
    for row, record in zip(page["rows"], source, strict=True):
        projected = flight.row_to_record(row)
        assert (projected["attempt"], projected["step"]) == (record["attempt"], record["step"])
        assert projected.get("system") == record.get("system")
        assert clipping_update(projected) == clipping_update(record)
        assert read_measurements(projected) == read_measurements(record)
    return stored


def test_clip_calls_and_structured_measurements_keep_their_shape_and_omissions(tmp_path, route):
    path = tmp_path / "records/r.rank0.jsonl"
    model = torch.nn.Linear(1, 1)
    with tq.init(model, sink=tq.JsonlSink(path), run_id="r", auto_step=False, clip_details=True,
                 layers=(), weights=False, grads=False, quiet=True) as session:
        for group, (p, norm) in enumerate(zip(model.parameters(), (2., .5), strict=True)):
            p.grad = torch.full_like(p, norm)
            returned = torch.nn.utils.clip_grad_norm_([p], 1.)
            session.record_clip_call(returned, optimizer=0, group=group, unscale="after",
                                     coefficient=p.grad.item() / norm)
        session.record_measurement("phase", dict(kind="span", value=dict(start_ns=2, end_ns=8)))
        session.record_measurement("phase", dict(kind="event", value=dict(at_ns=10)))
        session.record_measurement("probe", dict(kind="sample", value=dict(observed_ns=5, value=0)))
        session.record_measurement("ops", dict(kind="calls", value=[dict(ordinal=1), dict(ordinal=2)]))
        session.record_measurement("map", vector(4096))
        session.record_measurement("map", vector(4097))
        session.record_measurement("map", dict(kind="matrix", shape=[2, 2], axes=["x", "y"], dtype="float32",
                                                population="all", mask=[False, True, True, True],
                                                value=[None, float("nan"), float("inf"), -float("inf")]))
        session.record_measurement("grad", dict(kind="distribution", value=histogram(128)))
        session.step(10, skipped=True)
        session.flush()
        for _ in range(33):
            model.weight.grad.fill_(.5)
            returned = torch.nn.utils.clip_grad_norm_([model.weight], 1.)
            session.record_clip_call(returned, coefficient=model.weight.grad.item() / .5)
        session.step(11)
    with serve(tmp_path, route) as server:
        first, second = stored_rows(server, tmp_path)
        norms = read(server, "series?kind=clip_grad_norm")["points"]
    update, truncated = map(clipping_update, (first, second))
    assert [(c.ordinal, c.group, c.norm, c.threshold) for c in update.calls] == [
        (1, 0, 2., "above"), (2, 1, .5, "below")]
    assert update.clip_grad_norm == pytest.approx(4.25 ** .5)
    assert (update.result, update.application) == ("reduced", "skipped")
    assert (len(truncated.calls), truncated.omitted, truncated.result) == (32, 1, "unknown")
    assert all(call.factor == 1 for call in truncated.calls)
    assert norms == [[10, update.clip_grad_norm], [11, truncated.clip_grad_norm]]
    result = read_measurements(first)
    assert [item["kind"] for item in result.entries] == [
        "span", "event", "sample", "calls", "vector", "matrix", "distribution"]
    assert result.entries[-2]["value"] == [None, "nan", "inf", "-inf"]
    assert result.entries[-1]["value"] == histogram(128)
    assert result.omissions == (dict(name="map", source="plain", reason="array_limit"),)


def test_a_delayed_device_sample_never_patches_an_acknowledged_step(tmp_path, route, activity, nvml):
    """Simulated driver, real paired collector. The first part commits while the read is blocked."""
    start, clock = activity
    nvml.hang.add("activity")
    nvml.rates.gpu, nvml.rates.memory = 0, 87
    reader = start(run="r")
    assert nvml.entered.wait(5)
    path = tmp_path / "records/r.rank0.jsonl"
    path.parent.mkdir()
    path.write_text(line("r", 1, ts=1100., system=reader.write(reader.flush())))
    with serve(tmp_path, route) as server:
        pending, = stored_rows(server, tmp_path)
        assert pending["system"]["activity_version"] == 1
        assert "activity" not in pending["system"]["nvml"]
        nvml.release.set()
        _settle(reader)
        clock[0] += .25
        ready = reader.write(reader.flush())
        _settle(reader)
        clock[0] += 3
        nvml.fail["activity"] = nvml.NVMLError(4)
        later = reader.write(reader.flush())
        _settle(reader)
        with pytest.warns(RuntimeWarning, match="denied"):
            failed = reader.write(reader.flush())
        with path.open("a") as file:
            for step, system in enumerate((ready, later, failed), 2):
                file.write(line("r", step, ts=1100.25 if step == 2 else 1103.25, system=system))
        first, attached, stale, denied = stored_rows(server, tmp_path)
    assert first == pending
    sample = attached["system"]["nvml"]["activity"]
    assert (sample["sample_id"], sample["observed_at"], sample["scope"], sample["window"]) == (1, 1100, "shared", None)
    assert (sample["gpu_busy_pct"], sample["memory_activity_pct"]) == (0, 87)
    assert "activity" not in stale["system"]["nvml"]
    refusal = denied["system"]["nvml"]["activity"]
    assert refusal["unavailable"] == {"gpu_busy_pct": "denied", "memory_activity_pct": "denied"}
    assert "gpu_busy_pct" not in refusal and "memory_activity_pct" not in refusal


def test_only_a_new_training_part_invalidates_the_report_at_an_unchanged_tip(tmp_path, route):
    store = tmp_path / "store"
    rank = store / "runs/r/rank=0"
    path = tmp_path / "records/r.rank0.jsonl"
    path.parent.mkdir()
    path.write_text(line("r", 10, attempt=100, clip_grad_norm=3.))
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, run_id="r", auto_step=False, quiet=True) as session:
        session.step(30)
        session.log({"score": 3.}, step=99)
        session.record_measurement("score", dict(kind="scalar", source="eval", value=0.), step=99)
    training, ordinary, measured = sink.records
    tip = training["attempt"], 30

    def append(*records):
        with path.open("a") as out:
            for row in records:
                out.write(json.dumps(row) + "\n")
        deliver(server, path)

    with serve(tmp_path, route) as server:
        worker = judge.Judge(store, server.http, TOKEN, thresholds={"starve_window": 17})
        deliver(server, path)
        append(training)
        worker.look()
        report = read(server, "report")
        assert (report["training_parts"], report["last_step"]) == (2, 30)
        append(ordinary, measured)
        worker.look()
        unchanged = evidence.read_server_report(rank)
        assert (unchanged["state"], unchanged["stored"]) == ("current", tip)
        assert unchanged["report"]["training_parts"] == 2
        records = evidence.load_records(rank, scalars=True)
        assert records == evidence.load_records(path, scalars=True)
        assert [r["seq"] for r in records if "seq" in r] == [0, 1]
        assert read_measurements(records[-1]).entries[0]["source"] == "eval"
        assert read(server, "series?kind=scalar&name=score")["points"] == [[99, 0.]]
        append(json.loads(line("r", 20, attempt=100, grad_norm="nan")))
        waiting = evidence.read_server_report(rank)
        assert (waiting["state"], waiting["stored"]) == ("behind", tip)
        worker.look()
        rebuilt = read(server, "report")
        assert (rebuilt["training_parts"], rebuilt["steps"], rebuilt["last_step"]) == (3, 3, 30)
        assert rebuilt["thresholds"] == report["thresholds"]
        assert rebuilt["thresholds"]["starve_window"] == 17
        assert [i["step"] for i in rebuilt["incidents"] if i["kind"] == "non_finite"] == [20]
        assert evidence.read_server_report(rank)["state"] == "current"


def test_rollback_and_cross_route_retry_preserve_the_original_occurrences(tmp_path, route):
    """Keep the first line and all byte ranges fixed when changing one recognized value."""
    path = tmp_path / "records/r.rank0.jsonl"
    path.parent.mkdir()
    rank = tmp_path / "store/runs/r/rank=0"
    entry = dict(name="busy", kind="sample", source="plain", version=1, value=dict(observed_ns=7, value=0))
    data = dict(version=1, entries=[entry, {**entry, "version": 2}], omissions=[], overflow=0)
    prefix = line("r", 10, attempt=9, clip_grad_norm=4.) + line("r", 20, attempt=9, measurements={**data, "version": 2})

    def replacement():
        return line("r", 20, attempt=2, clipping=dict(version=2, calls=[], omitted=0), measurements=data)

    path.write_text(prefix + replacement())
    history = evidence.load_records(path, all_attempts=True)
    with serve(tmp_path, route) as server:
        deliver(server, path)
        assert evidence.load_records(rank, all_attempts=True) == history
        judge.Judge(tmp_path / "store", server.http, TOKEN).look()
        assert read(server, "report")["training_parts"] == 2
        assert evidence.load_records(rank) == evidence.load_records(path) == [history[0], history[2]]
        page = read(server, "rows?attempts=all&columns=record_version,clip_grad_norm,extra_json&page_size=3")
        old, superseded, current = map(flight.row_to_record, page["rows"])
        assert [(r["attempt"], r["step"]) for r in (old, superseded, current)] == [(9, 10), (9, 20), (2, 20)]
        assert read_measurements(old).state == "absent"
        assert (clipping_update(old).clip_grad_norm, clipping_update(old).result) == (4., "unknown")
        assert read_measurements(superseded).state == "unreadable"
        assert clipping_update(current).incomplete == "version"
        result = read_measurements(current)
        assert (result.state, result.entries, result.omissions) == ("partial", (entry,), ({"reason": "unreadable"},))

    def findings():
        return [item for file in rank.glob("attempt=*/ledger/*.json")
                for item in json.loads(file.read_text()).get("findings", [])]

    retry = "folder" if route == "flight" else "flight"
    with serve(tmp_path, retry) as server:
        deliver(server, path, replayed=3)
        assert not findings()
        assert evidence.read_server_report(rank)["state"] == "current"
        assert evidence.load_records(rank, all_attempts=True) == history
    entry["value"] = dict(observed_ns=7, value=1)
    path.write_text(prefix + replacement())
    with serve(tmp_path, retry) as server:
        if server.endpoint:
            sender = flight.FlightSender(path, server.endpoint, "r")
            assert not sender.close(30)
            assert (sender.verdicts["replayed"], sender.verdicts["conflict"]) == (2, 1)
        conflict, = until(findings)
        assert evidence.read_server_report(rank)["state"] == "current"
        assert (conflict["kind"], conflict["attempt"], conflict["step"]) == ("conflict", 2, 20)
        assert evidence.load_records(rank, all_attempts=True) == history
