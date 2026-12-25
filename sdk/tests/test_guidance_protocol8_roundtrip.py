"""Guidance in the judge's reports under protocol 8: each rank incident a judge reports carries the guidance the
command prints for it (`--guidance`), made from the evidence with the shared sanitizer; a reader of the evidence leaves
it out, so the evidence read back is the same with or without it; over a cap it goes before any batch or incident,
and the report keeps its revision mark; a report of an older revision is read as it is and made again once by an
active judge; an incident whose guidance cannot be made is reported without it; and no trigger hands it on.

The tests at the end run the server program (real Flight, the server's ingest, the judge's PUT and the HTTP reads, a
restart, a body over the intake's cap); the others use built records and a store written by hand."""

from __future__ import annotations

import copy
import json
import time

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import tensorquill
from tensorquill import evidence as ev
from tensorquill import evidence_guidance, manifest
from tensorquill import judge as jd
from tensorquill.trigger import Trigger

from _judge_harness import HAS_BINARY, HAS_PYARROW, JUDGE_REVISION, WITHOUT_BATCHES
from test_incident_batches import BAD, hit, row
from test_trigger import hook  # noqa: F401 the fixture
from test_whole_norms_judge import OBJECT, REPORTS, Store, without_guidance

PRIVATE = "/Users/alice/secret/objective"
SIGNED = "https://bucket.example.com/shard-3.bin?X-Amz-Signature=planted"
NINE = {"observed", "supporting_measurements", "location", "timing", "coverage_limits", "hypotheses", "next_check",
        "cannot_conclude", "incomplete_evidence_notes"}


def needs_server(test):
    return pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")(
        pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")(test))


def _record(step=10, name="objective", **fields):
    return dict(row(step, training_loss={"name": name, "value": "nan", "contributions": 1}, **fields), run_id="r")


def _report(records):
    evidence = tensorquill.build_evidence(records)
    return jd.report_from_evidence(evidence, attempt=records[-1]["attempt"], last_step=records[-1]["step"],
                                   steps=len(records))


def _two_kinds():
    """A non-finite loss at step 12 and, before it, a gradient spike at step 10 without its batch."""
    records = [dict(row(step, grad_norm=1.0 + step % 3 * 0.01), run_id="r") for step in range(12)]
    records[10]["grad_norm"] = 500.0
    del records[10]["data"]
    return [*records, _record(12)]


def test_each_rank_incident_of_a_report_carries_the_guidance_the_command_prints_for_it():
    records = [_record(name=f"{PRIVATE} {SIGNED}")]
    report = _report(records)
    (incident,) = report["incidents"]
    guidance = incident["guidance"]
    assert guidance["guidance_version"] == 1 and guidance["kind"] == "non_finite" and NINE <= set(guidance)
    assert guidance["location"]["step"] == 10 and guidance["location"]["rank"] == 0
    assert guidance["coverage_limits"]["report_freshness"] == "static_snapshot"
    printed = evidence_guidance._read_guidance(tensorquill.build_evidence(records), sanitize=manifest.sanitize_text)
    assert [guidance] == printed


def test_stored_guidance_holds_the_sanitizers_text_and_the_incident_its_own_fields():
    report = _report([_record(name=f"{PRIVATE} {SIGNED}")])
    (incident,) = report["incidents"]
    stored = json.dumps(incident["guidance"])
    assert "/Users/alice" not in stored and "X-Amz-Signature" not in stored and "planted" not in stored
    assert manifest.sanitize_text(PRIVATE) in stored
    assert incident["training_loss"]["name"] == f"{PRIVATE} {SIGNED}"


def _stored(tmp_path, report, name):
    folder = tmp_path / name / "runs" / "r" / "rank=0"
    (folder / f"attempt={report['attempt']}").mkdir(parents=True)
    (folder / f"attempt={report['attempt']}" / f"part-{0:08}-{report['last_step']:08}.parquet").write_bytes(b"")
    (folder / "attempts.json").write_text(json.dumps({"attempts": [{"attempt": report["attempt"]}]}), encoding="utf-8")
    (folder / "incidents.json").write_bytes(jd.report_body(report))
    look = ev.read_server_report(folder)
    assert look["state"] == "current"
    return json.dumps(look["report"]), json.dumps(ev._report_evidence(folder, look, None))


def test_a_report_with_or_without_guidance_reads_back_the_same_bytes_and_without_it(tmp_path):
    report = _report(_two_kinds())
    assert len(report["incidents"]) == 2 and all("guidance" in i for i in report["incidents"])
    with_it = _stored(tmp_path, report, "with")
    assert with_it == _stored(tmp_path, without_guidance(report), "without")
    assert "guidance" not in with_it[0] and "guidance" not in with_it[1]


_JSON = st.recursive(st.none() | st.booleans() | st.integers(-2**31, 2**31) | st.text(max_size=12),
                     lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=6), inner, max_size=3),
                     max_leaves=12)
@st.composite
def _records(draw):
    """A rank's records: a few steps, perhaps a gradient spike, perhaps a loss that is not finite under a drawn name."""
    steps = draw(st.integers(2, 14))
    spike = draw(st.one_of(st.none(), st.integers(1, steps - 1)))
    lost = draw(st.one_of(st.none(), st.integers(0, steps - 1)))
    name = draw(st.text(min_size=1, max_size=16))
    out = []
    for step in range(steps):
        fields = {"grad_norm": 500.0 if step == spike else 1.0 + step % 3 * 0.01}
        if step == lost:
            fields["training_loss"] = {"name": name, "value": "nan", "contributions": 1}
        out.append(dict(row(step, **fields), run_id="r"))
    return out


@settings(max_examples=40, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(records=_records(), how=st.sampled_from(["made", "none", "planted"]),
       planted=st.lists(st.one_of(st.none(), _JSON), max_size=3))
def test_generated_rank_reports_with_or_without_guidance_read_back_to_the_same_pure_evidence_and_none(
        tmp_path_factory, records, how, planted):
    """Over generated reports, each with the judge's guidance, none, or any value planted as an incident's guidance:
    the evidence read back from the stored report is byte for byte the one of the report without guidance, and
    carries none."""
    report = _report(records)
    base = without_guidance(report)
    given_ = copy.deepcopy(base if how == "none" else report)
    if how == "planted":
        for incident, value in zip(given_["incidents"], planted):
            incident["guidance"] = value
    tmp_path = tmp_path_factory.mktemp("g")
    back = _stored(tmp_path, given_, "given")
    assert back == _stored(tmp_path, base, "base")
    assert '"guidance"' not in back[1]


def test_over_the_cap_guidance_goes_before_any_reference_batch_or_incident_and_once_is_enough():
    report = _report([_record()])
    batch = hit(report)["batch"]
    cap = len(jd.report_body(without_guidance(report)))
    assert len(jd.report_body(report)) > cap
    made, body, omitted = jd._bounded_report(report, cap)
    assert omitted == 0 and len(body) <= cap
    assert hit(made)["batch"] == batch and "guidance" not in hit(made)
    assert made["not_checked"] == report["not_checked"] and "incidents_omitted" not in made
    assert made == without_guidance(report) and "guidance" in hit(report)
    assert jd._bounded_report(made, cap) == (made, body, 0)
    copies = [dict(i) for i in made["incidents"]]
    assert not jd._drop_guidance(copies) and copies == made["incidents"]


def _refusing(cap):
    return lambda name, body: (413, "", "") if name != OBJECT and len(body) > cap else None


def test_an_intake_with_a_lower_cap_takes_the_report_without_guidance_before_it_loses_its_batch(tmp_path, monkeypatch):
    store = Store(tmp_path, monkeypatch, [dict(row(10, **BAD), run_id="r")])
    store.restart()
    right = store.read(REPORTS[0])
    assert "guidance" in hit(right) and "batch" in hit(right)
    cap = len(jd.report_body(without_guidance(right)))
    store.write(REPORTS[0], {**right, "judge_revision": 1})
    assert store.restart(refuse=_refusing(cap)) == ([REPORTS[0], OBJECT], store.parts)
    made = store.read(REPORTS[0])
    assert made == without_guidance(right) and made["judge_revision"] == JUDGE_REVISION
    assert store.restart(refuse=_refusing(cap)) == ([], [])


@pytest.mark.parametrize("marker", [None, 1, 2, 3, 4], ids=["absent", "one", "two", "three", "four"])
def test_a_report_of_an_older_revision_is_read_as_it_is_and_made_again_once(tmp_path, monkeypatch, marker):
    store = Store(tmp_path, monkeypatch, [dict(row(10, **BAD), run_id="r")])
    store.restart()
    right = store.read(REPORTS[0])
    assert right["judge_revision"] == JUDGE_REVISION and "guidance" in hit(right)
    old = without_guidance({k: v for k, v in right.items() if k != "judge_revision"})
    if marker is not None:
        old["judge_revision"] = marker
    if marker in (2, 4):
        del hit(old)["batch"]
    store.write(REPORTS[0], old)
    assert ev.read_server_report(store.file(REPORTS[0]).parent)["state"] == "current"
    assert store.restart() == ([REPORTS[0], OBJECT], store.parts)
    assert store.read(REPORTS[0]) == right
    assert store.restart() == ([], [])


def test_the_reduced_mark_on_a_report_that_holds_its_batch_is_made_again_once(tmp_path, monkeypatch):
    store = Store(tmp_path, monkeypatch, [dict(row(10, **BAD), run_id="r")])
    store.restart()
    right = store.read(REPORTS[0])
    store.write(REPORTS[0], {**right, "judge_revision": WITHOUT_BATCHES})
    assert store.restart() == ([REPORTS[0], OBJECT], store.parts)
    assert store.read(REPORTS[0]) == right
    assert store.restart() == ([], [])


def test_a_report_sent_without_its_batch_keeps_the_reduced_mark_and_a_later_loss_is_found(tmp_path, monkeypatch):
    store = Store(tmp_path, monkeypatch, [dict(row(10, **BAD), run_id="r")])
    store.restart()
    right = store.read(REPORTS[0])
    smaller = without_guidance(right)
    del hit(smaller)["batch"]
    cap = len(jd.report_body(smaller))
    store.write(REPORTS[0], {**right, "judge_revision": 1})
    assert store.restart(refuse=_refusing(cap)) == ([REPORTS[0], OBJECT], store.parts)
    made = store.read(REPORTS[0])
    assert made["judge_revision"] == WITHOUT_BATCHES and "batch" not in hit(made) and "guidance" not in hit(made)
    assert store.restart(refuse=_refusing(cap)) == ([], [])
    store.write(REPORTS[0], {**made, "judge_revision": JUDGE_REVISION})
    assert store.restart() == ([REPORTS[0], OBJECT], store.parts)
    assert store.read(REPORTS[0]) == right


def test_an_incident_whose_guidance_cannot_be_made_is_reported_without_it_and_nothing_else_changes(monkeypatch):
    records = _two_kinds()
    whole = _report(records)
    real = evidence_guidance._incident_guidance

    def failing(incident, *args, **kwargs):
        if incident.get("kind") == "grad_spike":
            raise RuntimeError("planted")
        return real(incident, *args, **kwargs)

    monkeypatch.setattr(evidence_guidance, "_incident_guidance", failing)
    made = _report(records)
    assert [i["kind"] for i in made["incidents"]] == ["grad_spike", "non_finite"]
    assert "guidance" not in hit(made, "grad_spike")
    assert hit(made, "non_finite")["guidance"]["kind"] == "non_finite"
    assert without_guidance(made) == without_guidance(whole)

    def broken(evidence):
        raise RuntimeError("planted")

    monkeypatch.setattr(evidence_guidance._guide, "_repeated_by_rank", broken)
    assert _report(records) == without_guidance(whole)
    with pytest.raises(RuntimeError):
        evidence_guidance._read_guidance(tensorquill.build_evidence(records), sanitize=manifest.sanitize_text)


def test_a_trigger_hands_on_no_guidance_and_keeps_its_delivery_ids(tmp_path, hook):  # noqa: F811
    command, calls = hook
    incidents = without_guidance(_report([_record()]))["incidents"]
    plain = {"run_id": "r", "rank": 0, "incidents": incidents}
    carried = {"run_id": "r", "rank": 0, "incidents": [{**i, "guidance": {"guidance_version": 1}} for i in incidents]}
    for name, evidence in (("plain", plain), ("carried", carried)):
        trigger = Trigger(command(), state_path=tmp_path / f"{name}.fired.json")
        trigger.look(evidence, tmp_path / f"{name}.evidence.json", rank=0)
        trigger.close(wait=20)
    first, second = calls()
    assert "guidance" not in second["payload"]["incident"]
    assert first["payload"]["id"] == second["payload"]["id"]
    assert first["payload"]["incident"] == second["payload"]["incident"]


def _rank_folder(served, run="g"):
    return served.store / "runs" / run / "rank=0"


@needs_server
def test_guidance_through_flight_the_intake_and_the_http_reads(tmp_path):
    """One rank's records through Flight into the server, judged beside it, its report taken at the intake: the
    report the server serves and its incidents list carry each incident's guidance as the command makes it, the status
    reads, and the evidence read back from the store carries none and is `build_evidence`'s."""
    from _judge_harness import Served, judged
    from test_judge_worker import _last, _rank_differences, _write

    records = tmp_path / "records"
    records.mkdir()
    own = [{**r, "run_id": "g"} for r in _two_kinds()]
    own[-1]["training_loss"]["name"] = f"{PRIVATE} {SIGNED}"
    path = _write(records, "g", 0, own)
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "g", {0: _last(own)}), "the rank judged through its last step")
        stored = json.loads((_rank_folder(served) / "incidents.json").read_text(encoding="utf-8"))
        made = evidence_guidance._read_guidance(tensorquill.build_evidence(path), sanitize=manifest.sanitize_text)
        assert [i.get("guidance") for i in stored["incidents"]] == json.loads(json.dumps(made)) and None not in made
        code, report = served.get("/v1/runs/g/ranks/0/report")
        assert code == 200 and report == stored
        code, listed = served.get("/v1/runs/g/incidents")
        assert code == 200 and sorted(json.dumps(e["guidance"]) for e in listed["incidents"]) == sorted(
            json.dumps(i["guidance"]) for i in stored["incidents"])
        shown = json.dumps([e["guidance"] for e in listed["incidents"]])
        assert "/Users/alice" not in shown and "X-Amz-Signature" not in shown
        code, status = served.get("/v1/runs/g")
        assert code == 200 and "guidance" not in json.dumps(status)
        look = ev.read_server_report(_rank_folder(served))
        assert look["state"] == "current" and not any("guidance" in i for i in look["report"]["incidents"])
        assert _rank_differences(served, "g", 0, path) == []
    finally:
        assert served.stop() == 0, served.said()


@needs_server
@pytest.mark.parametrize("marker", [None, 2], ids=["absent", "two"])
def test_a_restarted_server_and_judge_make_an_older_report_again_once(tmp_path, marker):
    """A report another judge left (no guidance, an older mark, for 2 no batch either), handed to the server, which
    alone writes the store: the next start of the server and its judge reads the parts and makes the report again,
    with guidance and this judge's mark; the start after reads no part."""
    from _judge_harness import Served, judged
    from test_judge_cross_and_bad_parts import Server, _wait
    from test_judge_worker import _last, _write

    records = tmp_path / "records"
    records.mkdir()
    own = [{**dict(row(step, **(BAD if step == 10 else {}))), "run_id": "g"} for step in range(11)]
    _write(records, "g", 0, own)
    report_file = tmp_path / "store" / "runs" / "g" / "rank=0" / "incidents.json"
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "g", {0: _last(own)}), "the rank judged through its last step")
    finally:
        assert served.stop() == 0, served.said()
    right = json.loads(report_file.read_text(encoding="utf-8"))
    assert right["judge_revision"] == JUDGE_REVISION and "guidance" in hit(right) and "batch" in hit(right)
    old = without_guidance({k: v for k, v in right.items() if k != "judge_revision"})
    if marker is not None:
        old["judge_revision"] = marker
        del hit(old)["batch"]
    server = Server(tmp_path)
    server.start()
    try:
        _wait(lambda: server.judge().put("/v1/judge/runs/g/ranks/0/report", json.dumps(old).encode())[0] == 204,
              "the older report taken")
    finally:
        server.stop()
    assert json.loads(report_file.read_text(encoding="utf-8")) == old
    assert ev.read_server_report(report_file.parent)["state"] == "current"
    for start in range(2):
        served = Served(tmp_path, records, tmp_path / "store")
        try:
            served.wait_for(lambda: json.loads(report_file.read_text(encoding="utf-8")) == right,
                            "the report made again", timeout=30)
            time.sleep(1)  # three looks
            assert (len(served.part_reads()) > 0) == (start == 0), (start, served.part_reads())
        finally:
            assert served.stop() == 0, served.said()


@needs_server
def test_a_body_over_the_intakes_cap_is_refused_and_the_same_report_without_guidance_is_taken(tmp_path):
    """The server's intake refuses a body over its 64 MiB with 413 by its declared length, before reading it, and
    closes the connection: here a report the judge made, with guidance made larger than the cap on one incident. The
    judge, which sends a body whole before it reads the answer, is not given the report's place either. The judge's own
    reduction of the same report (`_bounded_report`) sheds the guidance first and the intake takes it, with every
    incident and its batch."""
    import http.client

    from test_judge_cross_and_bad_parts import Server, _wait
    from test_judge_worker import _write

    server = Server(tmp_path)
    _write(server.records, "g", 0, [{**dict(row(step, **(BAD if step == 10 else {}))), "run_id": "g"}
                                    for step in range(11)])
    server.start()
    try:
        judge = server.judge()
        report_file = server.store / "runs" / "g" / "rank=0" / "incidents.json"
        _wait(lambda: judge.look() is None and report_file.exists(), "the report taken")
        right = json.loads(report_file.read_text(encoding="utf-8"))
        over = copy.deepcopy(right)
        hit(over)["guidance"]["incomplete_evidence_notes"].append("x" * (jd.INTAKE_CAP + 1))
        body = jd.report_body(over)
        assert len(body) > 64 * 1024 * 1024
        host, port = server.address.rsplit(":", 1)
        connection = http.client.HTTPConnection(host, int(port), timeout=30)
        try:
            connection.putrequest("PUT", "/v1/judge/runs/g/ranks/0/report", skip_host=True, skip_accept_encoding=True)
            for name, value in (("Host", server.address), ("Authorization", f"Bearer {server.token}"),
                                ("Content-Type", "application/json"), ("Content-Length", str(len(body)))):
                connection.putheader(name, value)
            connection.endheaders()
            response = connection.getresponse()
            answer = (response.status, json.loads(response.read())["error"]["code"])
        finally:
            connection.close()
        started = time.perf_counter()
        status, code, why = judge.put("/v1/judge/runs/g/ranks/0/report", body)
        took = time.perf_counter() - started
        assert answer[0] == 413 and status != 204, (answer, status, code, why)
        assert json.loads(report_file.read_text(encoding="utf-8")) == right
        made, smaller, omitted = jd._bounded_report(over, jd.INTAKE_CAP)
        assert omitted == 0 and made == without_guidance(right)
        assert judge.put("/v1/judge/runs/g/ranks/0/report", smaller)[0] == 204
        stored = json.loads(report_file.read_text(encoding="utf-8"))
        assert stored == without_guidance(right) and "batch" in hit(stored)
        print(f"oversized body: {len(body)} bytes; its head answered {answer}; sent whole by the judge: {status} {code}"
              f" ({why}) after {took:.3f} s")
    finally:
        server.stop()
