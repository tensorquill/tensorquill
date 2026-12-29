"""Compare recorded observations with committed, projected and selected evidence."""

import json

import pytest
import torch

import tensorquill as tq
from _store_server import TOKEN, Server, catalog_ready, get, line, needs_server, status, until
from tensorquill import capture, evidence, flight, judge
from tensorquill.capture_continuity import CheckpointRecorder
from tensorquill.capture_host import HostMonitor, ProcessTicks
from tensorquill.capture_inputs import TrainingInputs
from tensorquill.capture_optimizer import OptimizerInputs
from tensorquill.capture_phases import PhaseRecorder
from tensorquill.capture_probes import ProbeInputs
from tensorquill.capture_routing import RouterInputs
from tensorquill.device_counters import inactive_split_share
from tensorquill.evidence_continuity import read_continuity
from tensorquill.evidence_host import read_host
from tensorquill.evidence_inputs import read_training_inputs
from tensorquill.evidence_optimizer import read_optimizer_inputs
from tensorquill.evidence_phases import read_phases
from tensorquill.evidence_probes import read_probe_inputs
from tensorquill.evidence_provenance import provenance_summary
from tensorquill.evidence_routing import read_router_inputs
from tensorquill.measurements import read_measurements
from test_capture_host import Output, source as source
from test_measurement_round_trip import read, serve
from test_optimizer_inputs import _facts as parameter
from test_probe_inputs import _facts as probe
from test_resume_inputs import _observed
from test_router_inputs import _facts as router
from test_setup_provenance import start
from test_system import GIB, _settle, _stats, activity as activity, cuda as cuda, nvml as nvml

pytestmark = needs_server
RUN = "/v1/runs/r"


def _host_records(source):
    def denied(path):
        raise PermissionError(path)

    source.filesystem = denied
    source.process = lambda: ProcessTicks(source.now, 123456, 4, 4, 700, 100, 32, hz=100)
    monitor = HostMonitor(("/private",), source=source)
    output = Output()
    try:
        with pytest.warns(RuntimeWarning, match="denied"):
            monitor.subscribe(output)
            assert output.take("filesystem").reason == "denied"
            assert output.take("process").cpu_reason == output.take("host_cpu").reason == "baseline"
            source.cpu = (11, 12, 13, 54, 15, 9, 10, 12)
            source.now = 10**9
            assert output.take("host_cpu", 1).busy_fraction == .4
            assert output.take("process", 1).cpu_percent == 0
    finally:
        monitor.close()
    return output.entries


def _record(session, host):
    record = session.record_measurement
    for name, item in host:
        record(name, item)
    phases = PhaseRecorder(record, rank=0, process=1)
    for op in (1, 2):
        phases.record("forward", operation=op, batch=3, observed_step=10, start_ns=12, end_ns=20 + op)
    phases.record("wait", operation=3, batch=4, start_ns=25)
    phases.loader("ready", operation=4, batch=4, origin_pass=7, process=2, at_ns=27)

    training = TrainingInputs(record)
    for group, supervised in ((1, 3), (2, 0)):
        training.microbatch(dict(consumed=True, group=group, observed_step=10, mb=0, rows=1,
                                 eligible=4, supervised=supervised, non_padding=6, unknown_source=0),
                            sources={group: 6})
        training.update(dict(observed_step=10, group=group, expected_contributions=group))
    session.record_training_loss(.75)
    session.record_training_loss(1.25)

    probes = ProbeInputs(record)
    values = torch.tensor([-3., -1., 0., 2., 4., torch.nan])
    for order in (0, 1):
        probes.sample("activation", probe(observed_step=10, order=order), values, edges=[-1, 0, 2])
        values.zero_()

    optimizer = OptimizerInputs(record)
    optimizer.parameter("plain", parameter(observed_step=10, state_step=3, first_rms=0., second_rms=1.,
                                          bias1=.25, bias2=.5, moment_dtype=32), aliases=[1])
    for owner in (3, 4):
        optimizer.parameter(f"p{owner}", parameter(observed_step=10, optimizer=owner, pre_l2=5), aliases=[2])

    routing = RouterInputs(record)
    for call, support in enumerate((2, 8)):
        routing.record(router(observed_step=10, call=call, eligible=5), [4, 3, 3],
                       losses=dict(router_id=2, loss_id=18, reduction=1, sums=[8, -2, None], support=[4, 1, None]),
                       auxiliary=dict(router_id=2, loss_id=17, reduction=1, sum=6, support=support))

    checkpoints = CheckpointRecorder(session)
    checkpoints.save(8, ordinal=1, group=3, after_step=10)
    checkpoints.save(2, ordinal=2, group=3, after_step=10)
    checkpoints.receipt(2, success=False)
    checkpoints.receipt(8, success=True)
    checkpoints.load(9, ordinal=3, group=3, after_step=12, saved_after_step=10, parent=(session.attempt, 0, 8))
    counter = _observed(name_id=1, unit_id=2, value=10)
    checkpoints.observe(8, "counter", counter)
    checkpoints.observe(9, "counter", dict(loaded=True))
    checkpoints.observe(9, "counter", counter, post_load=True)


def _check_observations(row):
    system = row["system"]
    assert inactive_split_share(system["cuda"]) == .25
    assert system["cuda"]["allocated"] == 2 * GIB
    nvml = system["nvml"]
    assert nvml["throttle"] == [] and nvml["sm_clock_mhz"] == 1410
    counters = nvml["activity"]["counters"]
    assert (counters["memory_clock_mhz"], counters["energy_mj"]) == (1215, 2**55 + 17)
    assert counters["throttle_ns"]["sync_boost"] == 0

    measurements = read_measurements(row)
    assert not measurements.omissions and not measurements.overflow
    entries = measurements.entries
    host = [read_host(e["name"], e) for e in entries if e["source"] == "host"]
    first, second = [s for s in host if s.name == "process"]
    assert (first.cpu_reason, first.rss_bytes) == ("baseline", 32768)
    assert (second.cpu_percent, second.elapsed_ns) == (0, 10**9)
    assert [s.reason for s in host if s.name == "filesystem"] == ["denied"]
    assert [s.busy_fraction for s in host if s.name == "host_cpu"] == [None, .4]
    phases = read_phases((row["attempt"], 0, e["name"], e) for e in entries if e["source"] == "phases")
    assert [(s.operation, s.end_ns) for s in phases.spans] == [(1, 21), (2, 22), (3, None)]
    assert phases.spans[-1].reason == "incomplete"
    batch, = phases.batches
    assert batch.reason == "incomplete" and batch.trained_group is None

    training = read_training_inputs(row)
    assert [(m["group"], m["supervised"], m["sources"]) for m in training.microbatches] == [
        (1, 3, {1: 6}), (2, 0, {2: 6})]
    assert [u["expected_contributions"] for u in training.updates] == [1, 2]
    first, second = read_probe_inputs(row).observations
    assert (first.step, first.order, second.order) == (10, 0, 1)
    assert first.summary["distribution"] == dict(edges=[-1, 0, 2], counts=[1, 2], finite=5,
                                                 underflow=1, overflow=1, nan=1, posinf=0, neginf=0)
    assert second.summary["zeros"] == 6
    optimizer = read_optimizer_inputs(row)
    plain, = optimizer.parameters
    assert (plain["first_rms"], plain["second_rms"], plain["state_step"]) == (0, 1, 3)
    assert "conflict" in optimizer.omissions
    segments = read_router_inputs(row).segments
    assert [(s["call"], s["auxiliary"]["support"]) for s in segments] == [(0, 2), (1, 8)]
    assert all(s["losses"]["support"] == [4, 1, None] for s in segments)
    earlier, later, load = read_continuity([row]).events
    assert (earlier.receipt, later.receipt) == ("completed", "failed")
    assert (load.parent, load.saved_after_step, load.link) == ((row["attempt"], 0, 8), 10, "confirmed")
    assert load.components[0].result == "verified"


@pytest.fixture
def recording(tmp_path, monkeypatch, activity, cuda, nvml, source):
    records = tmp_path / "records"
    path = records / "r.rank0.jsonl"
    with pytest.warns(RuntimeWarning, match="setup provenance"):
        start(records, {"dirty": False, "tokenizer": "/home/private-vocab"}, run="r")
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    cuda["stats"] = _stats(reserved=4 * GIB)
    cuda["stats"]["inactive_split_bytes"] = {"all": {"current": GIB}}
    nvml.reasons = 0
    reader = activity[0](run="r")
    _settle(reader)
    monkeypatch.setattr(capture, "SystemReadings", lambda device, *, run_id: reader)
    with tq.init(torch.nn.Linear(1, 1), run_id="r", sink=tq.JsonlSink(path), start_step=10, every=8,
                 auto_step=False, quiet=True, system=True,
                 provenance={"requested.batch_size": 8, "effective.batch_size": 2}) as session:
        _record(session, _host_records(source))
        session.step(10)
        session.step(12)
        session.flush()
        session.log({"score": 4.}, step=2**63 - 1)
        session.log({"score": 0.}, step=2**63 - 1)
    return path, session.manifest


@pytest.mark.parametrize("route", ["flight", "folder"])
def test_observations_survive_restart_and_cross_route_replay(tmp_path, route, recording):
    path, manifest = recording
    local = tq.load_records(path, scalars=True)
    legacy, observed, attached = tq.load_records(path)
    assert observed["training_loss"]["value"] == 2.
    assert not read_measurements(legacy).entries and not read_measurements(observed).entries
    _check_observations(attached)
    assert flight.row_to_record(flight.record_to_row(attached)) == attached
    for intake in (route, "folder" if route == "flight" else "flight"):
        with serve(tmp_path, intake) as server:
            if server.endpoint:
                sender = flight.FlightSender(path, server.endpoint, "r", manifest=manifest)
                assert sender.close(30), sender.last_error
                assert sender.verdicts["replayed"] == (0 if intake == route else len(local))
            else:
                assert until(lambda: get(server, "/v1/status")[1]["records"]["bytes_stored"] == path.stat().st_size)
            folder = tmp_path / "store/runs/r"
            stored = tq.load_records(folder, scalars=True)
            assert stored == local
            first = stored[0]
            assert "system" not in first and read_measurements(first).state == "absent"
            assert not read_training_inputs(first).updates and not read_optimizer_inputs(first).parameters
            assert not read_router_inputs(first).segments and not read_continuity([first]).events
            assert read_probe_inputs(first, expected=[(0, 0)]).omissions[0].reason == "missing"
            _check_recording(server, folder, legacy["attempt"], attached)


def _check_recording(server, folder, previous, attached):
    raw = (folder / "run.json").read_bytes()
    assert b"private-vocab" not in raw
    setup = provenance_summary(json.loads(raw))["setup_provenance"]
    assert setup["earlier"][0]["attempt"] == previous
    assert setup["current"]["attempt"] == attached["attempt"]
    fields = setup["current"]["fields"]
    prior = setup["earlier"][0]["fields"]
    assert prior["dirty"]["value"] is False and prior["tokenizer"]["state"] == "redacted"
    assert fields["dirty"]["state"] == "unavailable" and "value" not in fields["dirty"]
    assert [fields[k + ".batch_size"]["value"] for k in ("requested", "effective")] == [8, 2]
    page = read(server, "rows?from_step=12&to_step=13&columns=record_version,system_json,extra_json")
    item, = page["rows"]
    projected = flight.row_to_record(item)
    for key in ("run_id", "rank", "attempt", "step", "measurements", "system"):
        assert projected[key] == attached[key]
    _check_observations(projected)
    return _check_selected(server, attached)


def _catalog(server, rank=0, history=""):
    code, page = get(server, f"{RUN}/measurements?rank={rank}{history}")
    assert code == 200 and page["scan_complete"] and not page["next_page_token"], page
    return page


def _point(server, page, descriptor, step, suffix="", code=200):
    query = f"id={descriptor['id']}&rank={descriptor['rank']}&generation={page['generation']}"
    status_code, reply = get(server, f"{RUN}/measurements/read?{query}&mode=point&step={step}{suffix}")
    assert status_code == code, reply
    return reply


def _check_selected(server, row):
    page = _catalog(server)
    attempt = str(row["attempt"])
    descriptors = [d for d in page["items"] if d["attempt"] == attempt]
    backward, = [d for d in descriptors if d["family"] == "backward" and d["status"] == "available"]
    loss, = _point(server, page, backward, 10)["items"]
    assert (loss["value"], loss["contributions"]) == (2., 2)
    for ordinal, entry in enumerate(row["measurements"]["entries"]):
        matches = [d for d in descriptors if d["family"] == "measurement"
                   and all(d[k] == entry[k] for k in ("name", "kind", "source"))
                   and d["entity"] == entry.get("entity")]
        assert len(matches) == 1, (entry["source"], entry["name"], ordinal)
        descriptor, = matches
        selection = f"&ordinal={ordinal}"
        reply = _point(server, page, descriptor, 12, selection)
        assert reply["status"] == "available" and reply["complete"], reply
        item, = reply["items"]
        assert (item["attempt"], item["step"], item["ordinal"]) == (attempt, "12", str(ordinal))
        assert item["value"] == entry["value"]
        assert item["omitted"] == 0 and not item.get("projection_omitted")
        assert item["precision"] == entry.get("dtype", "json")
        metadata = dict(entry.get("metadata", {}))
        if metadata.get("mask_digest", 0) >= 2**53:
            metadata["mask_digest"] = str(metadata["mask_digest"])
        assert item.get("metadata", {}) == metadata
        for key in ("mask", "dtype"):
            assert item.get(key) == entry.get(key)
        for key in ("version", "units", "shape", "axes", "dimensions", "population", "reduction"):
            assert descriptor.get(key) == entry.get(key)
        if entry["name"] == "filesystem":
            denied = _point(server, page, descriptor, 12, selection + "&field=free_bytes")
            assert denied["status"] == "unavailable" and denied["items"][0]["reason"] == "denied"
        if entry["source"] == "routing":
            masked = _point(server, page, descriptor, 12, selection + "&index=8")
            assert masked["items"][0]["value"] is None and masked["items"][0]["mask"] is False
        if entry["source"] == "probe" and metadata["order"] == 0:
            assert _point(server, page, descriptor, 12)["status"] == "ambiguous"
            assert _point(server, page, descriptor, 10)["status"] == "no_sample"

    for name, units, value in [("sm_clock_mhz", "MHz", 1410), ("memory_clock_mhz", "MHz", 1215),
                               ("throttle", "flags", []), ("throttle_ns.sync_boost", "ns", 0),
                               ("energy_mj", "mJ", str(2**55 + 17)), ("inactive_split_bytes", "B", GIB),
                               ("allocated", "B", 2 * GIB), ("reserved", "B", 4 * GIB)]:
        descriptor, = [d for d in descriptors if d["family"] == "system" and d["name"] == name]
        item, = _point(server, page, descriptor, 12)["items"]
        assert (descriptor["units"], item["value"]) == (units, value)
        if name == "energy_mj":
            assert (item["precision"], item["observed_at"], item["window"]) == ("int", 1100, None)
    return page


def _check_marks(server, store, parts, catalog, *, changed=False):
    if catalog:
        assert catalog_ready(server)
    for path in (RUN, RUN + "/ranks"):
        code, page = get(server, path)
        assert code == 200
        reports = {r["rank"]: r["report"] for r in page["ranks"]}
        assert set(reports) == {0, 1}
        for rank, report in reports.items():
            assert report["last_step"] == 12
            assert report["training_parts"] == parts[str(rank)]
            assert bool(report.get("behind")) == (changed and rank == 0)
            assert not report.get("history_changed")  # Only disambiguates a report behind a newer tip.
    comparison = status(store, "r")["replica"]
    assert comparison["training_parts"] == parts
    return comparison["covers"]


@pytest.mark.parametrize("route", ["flight", "folder"])
@pytest.mark.parametrize("catalog", [True, False], ids=["catalog", "store"])
def test_rank_replays_and_rejudgment_keep_the_selected_occurrence(tmp_path, route, catalog, recording):
    path, manifest = recording
    records, store = tmp_path / "live", tmp_path / "store"
    records.mkdir()
    (records / "r.run.json").write_bytes(path.with_name("r.run.json").read_bytes())
    paths = [records / f"r.rank{rank}.jsonl" for rank in range(2)]
    order = (0, 1) if catalog else (1, 0)
    maximum = 2**63 - 1
    first, observed, attached = tq.load_records(path)
    scalars = [r for r in tq.load_records(path, scalars=True) if "seq" in r]
    previous = first["attempt"]
    entry = next(e for e in attached["measurements"]["entries"] if e["name"] == "update")
    update = dict(entry, value=[dict(observed_step=first["step"], group=3, expected_contributions=2)])
    mixed = dict(version=1, entries=[dict(update, version=2), update, dict(update, value=False)],
                 omissions=[], overflow=0)
    training = dict(first, measurements=mixed)

    def peer(group):
        other = dict(entry, value=[dict(observed_step=12, group=group, expected_contributions=2)])
        return line("r", 12, rank=1, attempt=2, measurements=dict(mixed, entries=[other]))

    def history_by_occurrence(source):
        return sorted(tq.load_records(source, scalars=True), key=lambda r: (r["attempt"], r["step"], r.get("seq", -1)))

    def deliver(server, changes=None, *, rejected=False):
        """Send both files from the beginning on restart, otherwise only the appended records."""
        if changes is not None:
            for rank, lines in changes.items():
                with paths[rank].open("a") as out:
                    out.write(lines)
        if server.endpoint:
            senders = [flight.FlightSender(paths[r], server.endpoint, "r", r, manifest=manifest if r == 0 else None)
                       for r in order if changes is None or r in changes]
            for sender in senders:
                assert sender.close(30) == (not rejected), sender.last_error
            if changes is None:
                for r, sender in zip(order, senders, strict=True):
                    assert sender.verdicts["replayed"] == len(paths[r].read_text().splitlines())
            if rejected:
                sender, = senders
                assert (sender.verdicts["late"], sender.verdicts["conflict"]) == (1, 1)
        else:
            size = sum(path.stat().st_size for path in paths if path.exists())
            assert until(lambda: get(server, "/v1/status")[1]["records"]["bytes_stored"] == size)

    flags = [] if catalog else ["--catalog", "off"]
    with Server(store, tmp_path / "state", *flags, records=records if route == "folder" else None, judge=True) as server:
        opening = {0: json.dumps(training) + "\n", 1: line("r", 10, rank=1, attempt=900)}
        for r in order:
            deliver(server, {r: opening[r]})
        deliver(server, {0: json.dumps(observed) + "\n" + json.dumps(attached) + "\n",
                         1: line("r", 12, rank=1, attempt=900)})
        deliver(server, {1: peer(8)})
        worker = judge.Judge(store, server.http, TOKEN)
        worker.look()
        folder = store / "runs/r"
        rank = folder / "rank=0"
        parts = {str(r): len(list((folder / f"rank={r}").glob("attempt=*/part-*.parquet"))) for r in order}
        covers = _check_marks(server, store, parts, catalog)
        assert covers == {"0": [attached["attempt"], 12], "1": [2, 12]}
        committed = tq.load_records(rank)[0]
        assert committed == training
        result = read_measurements(committed)
        assert result.state == "partial" and result.entries == (update,)
        assert result.omissions == ({"reason": "unreadable"}, {"reason": "unreadable"})
        assert [m["group"] for m in read_training_inputs(committed).updates] == [3]

        def refreshed(server):
            assert history_by_occurrence(rank) == history_by_occurrence(paths[0])
            page = _check_recording(server, folder, previous, attached)
            good, = [d for d in page["items"] if d["attempt"] == str(previous)
                     and d["source"] == "training" and d["status"] == "available"]
            assert _point(server, page, good, first["step"], "&ordinal=1")["items"][0]["value"] == update["value"]
            for reason, ordinal in (("unsupported_version", 0), ("invalid", 2)):
                bad, = [d for d in page["items"] if d["reason"] == reason and d["family"] == "measurement"]
                reply = _point(server, page, bad, first["step"], f"&ordinal={ordinal}")
                assert reply["status"] == "unreadable" and reply["items"][0]["reason"] == reason
                assert "value" not in reply["items"][0]
            return page

        page = refreshed(server)
        probe, = [d for d in page["items"] if d["source"] == "probe"]
        deliver(server, {0: "".join(json.dumps(s) + "\n" for s in scalars)})
        worker.look()
        assert _check_marks(server, store, parts, catalog) == covers
        assert _point(server, page, probe, 12, code=409)["error"]["code"] == "view_changed"
        page = refreshed(server)
        score, = [d for d in page["items"] if d["name"] == "score"]
        assert _point(server, page, score, maximum)["status"] == "ambiguous"
        assert _point(server, page, score, maximum, "&seq=0")["items"][0]["value"] == 4
        latest, = _point(server, page, score, maximum, "&resolution=latest_scalar")["items"]
        assert (latest["value"], latest["seq"]) == (0, "1")

        history = _catalog(server, 1, "&attempt=900")
        norm, = [d for d in history["items"] if d["name"] == "grad_norm"]
        assert _point(server, history, norm, 12)["status"] == "no_sample"
        old, = _point(server, history, norm, 12, "&attempt=900")["items"]
        assert (old["value"], old["displaced"]) == (1, True)
        assert _point(server, history, norm, 12, "&attempt=900&ordinal=1")["status"] == "no_sample"
        peer_rows = tq.load_records(folder, rank=1, all_attempts=True)
        assert [r["attempt"] for r in peer_rows] == [900, 900, 2]
        current = _catalog(server, 1)
        selected, = [d for d in current["items"] if d["source"] == "training"]
        assert _point(server, current, selected, 12)["items"][0]["value"][0]["group"] == 8
        assert _point(server, current, selected, 12, "&attempt=900", 400)["error"]["code"] == "bad_parameter"

        deliver(server, {0: line("r", 9, attempt=previous, grad_norm="nan")})
        assert evidence.read_server_report(rank)["state"] == "behind"
        assert _check_marks(server, store, parts, catalog, changed=True) == covers
        worker.look()
        parts["0"] += 1
        assert _check_marks(server, store, parts, catalog) == covers
        assert evidence.read_server_report(rank)["state"] == "current"
        report = read(server, "report")
        assert [i["step"] for i in report["incidents"] if i["kind"] == "non_finite"] == [9]
        assert _point(server, page, score, maximum, code=409)["error"]["code"] == "view_changed"
        refreshed(server)

    with Server(store, tmp_path / "restart", *flags, records=records if route == "flight" else None, judge=True) as server:
        deliver(server)
        assert _check_marks(server, store, parts, catalog) == covers
        assert tq.load_records(folder, rank=1, all_attempts=True) == peer_rows
        refreshed(server)
        deliver(server, {1: line("r", 11, rank=1, attempt=900) + peer(9)}, rejected=True)
        findings = [f for obj in (folder / "rank=1").glob("attempt=*/ledger/*.json")
                    for f in json.loads(obj.read_text()).get("findings", [])]
        assert sorted((f["kind"], f["step"]) for f in findings) == [("conflict", 12), ("late", 11)]
        judge.Judge(store, server.http, TOKEN).look()
        assert _check_marks(server, store, parts, catalog) == covers
        assert tq.load_records(folder, rank=1, all_attempts=True) == peer_rows
        assert read_training_inputs(tq.load_records(folder, rank=1)[-1]).updates[0]["group"] == 8
