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


#: A kind whose incident names no attempt of its own, a second one, and `non_finite`, which names its attempt through
#: its batch: the rows of a guidance case, the step of the incident and a step before it to resume at.
_FOUND = {"loss_scale_trouble": ("skip_streak_records", 21, 10), "loss_weighting_mismatch": ("weighting_records", 3, 2),
          "non_finite": ("rollback_records", 27, 22)}


def _spied(monkeypatch):
    """The guidance objects the command prints, as `evidence_guidance_text._read` gives them to it."""
    from tensorquill import evidence_guidance_text as guide_text

    seen, read = [], guide_text._read
    monkeypatch.setattr(guide_text, "_read", lambda *a, **k: seen.append(read(*a, **k)) or seen[-1])
    return seen


def _without_run_wording(guidance):
    """`guidance` less the note of a kind's check, which the all-ranks view words as the run's reading of it."""
    return {**guidance, "supporting_measurements": [{**m, "note": None} if m["name"].startswith("kind_checks.") else m
                                                    for m in guidance["supporting_measurements"]]}


@pytest.mark.parametrize("again", [False, True], ids=["one attempt", "found again by a later attempt"])
@pytest.mark.parametrize("kind", list(_FOUND))
def test_every_reader_of_a_store_gives_the_incident_the_guidance_its_judge_stored(tmp_path, monkeypatch, capsys,
                                                                                  kind, again):
    """The guidance the judge stores with an incident, which the server's page shows, is the guidance each reader of
    the same store gives for it: the command with `--guidance` on the run folder (every rank, and one rank as
    `--watch` reads it), `tensorquill report` and MCP `get_incident`; for a kind that names no attempt it is scoped
    to the attempt the judge found it in, also when a later attempt finds it again at the same step. The evidence the
    readers write and answer from still holds no attempt on such an incident. The all-ranks view words a kind's
    check as the run's reading (`kind_checks.*` notes); every other part is equal key for key."""
    import _guidance_cases as cases
    from tensorquill import evidence_guidance_common as common
    from tensorquill import evidence_report_store as report_store
    from tensorquill import evidence_watch
    from tensorquill import mcp_server as mcp

    make, step, resume = _FOUND[kind]
    rows = [{**r, "run_id": "r"} for r in getattr(cases, make)()]
    newest = max(r["attempt"] for r in rows)
    if again:
        rows += [{**r, "attempt": newest + 1} for r in rows if r["attempt"] == newest and r["step"] >= resume]
    store = Store(tmp_path, monkeypatch, rows)
    monkeypatch.setattr(jd, "_read_footer", lambda part: None)
    store.restart()
    [hit_] = [i for i in store.read(REPORTS[0])["incidents"] if i["kind"] == kind]
    stored = hit_["guidance"]
    attempt = newest + 1 if again else newest
    assert (hit_["step"], hit_["attempt"]) == (step, attempt)
    assert (stored["location"]["attempt"], stored["location"]["attempt_known"]) == (attempt, True)
    assert common._NO_ATTEMPT not in json.dumps(stored)

    seen = _spied(monkeypatch)
    monkeypatch.setattr("sys.argv", ["tensorquill", str(store.run), "--rank", "all", "--guidance",
                                     "-o", str(tmp_path / "all.json")])
    ev.main()
    every = [g for _, g in seen[-1] if g["kind"] == kind]
    printed = [capsys.readouterr().out]

    def stop(seconds):
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        patched.setattr(evidence_watch.time, "sleep", stop)
        patched.setattr("sys.argv", ["tensorquill", str(store.run / "rank=0"), "--watch", "--guidance",
                                     "-o", str(tmp_path / "one.json")])
        ev.main()
    one = [g for _, g in seen[-1] if g["kind"] == kind]
    printed.append(capsys.readouterr().out)
    document, _ = report_store._store_document(store.run, generated_at_utc="2026-12-26T09:00:00Z")
    reported = [e["guidance"] for e in document["incidents"] if e["kind"] == kind]
    source = mcp.Source(store.run)
    answers = [mcp.get_incident(source, {"id": item["id"]})
               for item in mcp.list_incidents(source, {})["incidents"] if item["kind"] == kind]

    def unlike(read, whole):
        if whole:
            return read != [stored]
        return ([_without_run_wording(g) for g in read] != [_without_run_wording(stored)]
                or [(g["location"], g["coverage_limits"]) for g in read] != [(stored["location"], stored["coverage_limits"])])

    readers = {"--guidance, every rank": (every, kind != "non_finite"), "--watch --guidance, one rank": (one, True),
               "tensorquill report": (reported, kind != "non_finite"),
               "get_incident": ([answer["guidance"] for answer in answers], kind != "non_finite")}
    assert [name for name, (read, whole) in readers.items() if unlike(read, whole)] == []
    assert [f"rank 0, attempt {attempt}, step {step}" in text for text in printed] == [True, True]
    written = [*json.loads((tmp_path / "all.json").read_text(encoding="utf-8"))["incident_groups"],
               *({"incident": i} for i in json.loads((tmp_path / "one.json").read_text(encoding="utf-8"))["incidents"])]
    assert [g["incident"].get("attempt", "none") for g in written if g["incident"]["kind"] == kind] == ["none", "none"]
    assert [answer["incident"].get("attempt", "none") for answer in answers] == ["none"]
    look = ev.read_server_report(store.run / "rank=0")
    assert [i.get("attempt", "none") for i in look["report"]["incidents"] if i["kind"] == kind] == ["none"]
    assert [[k, s, a] for k, s, a in look["found_by"] if k == kind] == [[kind, step, attempt]]


@pytest.mark.parametrize("folder", [False, True], ids=["records file", "folder of records files"])
def test_a_records_file_and_a_folder_of_them_say_the_incident_names_no_attempt(tmp_path, monkeypatch, capsys, folder):
    """No judge has read a records file, so the command's guidance of an incident whose kind names no attempt says
    that it names none, for the file and for every rank of a folder of such files."""
    import _guidance_cases as cases
    from tensorquill import evidence_guidance_common as common

    run = tmp_path / "run"
    run.mkdir()
    path = run / "r.rank0.jsonl"
    path.write_text("".join(json.dumps({**r, "run_id": "r"}) + "\n" for r in cases.skip_streak_records()),
                    encoding="utf-8")
    seen = _spied(monkeypatch)
    monkeypatch.setattr("sys.argv", ["tensorquill", *([str(run), "--rank", "all"] if folder else [str(path)]),
                                     "--guidance", "-o", str(tmp_path / "out.json")])
    ev.main()
    [guidance] = [g for _, g in seen[-1] if g["kind"] == "loss_scale_trouble"]
    assert (guidance["location"]["attempt"], guidance["location"]["attempt_known"]) == (None, False)
    assert common._NO_ATTEMPT in guidance["coverage_limits"]["scope_limit"]
    assert "rank 0, no attempt named, step 21" in capsys.readouterr().out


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

        incidents = []

        def catalog_has_incidents():
            nonlocal incidents
            code, listed = served.get("/v1/runs/g/incidents")
            assert code == 200 and listed["run_id"] == "g"
            incidents = listed["incidents"]
            assert isinstance(incidents, list)
            return bool(incidents)

        served.wait_for(catalog_has_incidents, "incidents in the catalog for run g")
        assert sorted(json.dumps(e["guidance"]) for e in incidents) == sorted(
            json.dumps(i["guidance"]) for i in stored["incidents"])
        shown = json.dumps([e["guidance"] for e in incidents])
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
    with guidance and this judge's mark; the start after reads no part of it. That start is also given the records
    of a run h, and its "no part" is read once a part of h has been read: the judge looks at runs in name order, so
    the look that reads h has looked at g first."""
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
        if start:
            _write(records, "h", 0, [{**dict(row(step)), "run_id": "h"} for step in range(3)])
        served = Served(tmp_path, records, tmp_path / "store")
        try:
            served.wait_for(lambda: json.loads(report_file.read_text(encoding="utf-8")) == right,
                            "the report made again", timeout=30)
            if start:
                served.wait_for(lambda reads=served.part_reads: any(read["run"] == "h" for read in reads()),
                                "a part of run h read", timeout=60)
            reads = [read for read in served.part_reads() if read["run"] == "g"]
            assert (len(reads) > 0) == (start == 0), (start, served.part_reads())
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


@needs_server
def test_the_commands_one_look_at_a_store_names_the_attempt_the_judge_found_the_incident_in(tmp_path, monkeypatch,
                                                                                           capsys):
    """The command's one look at a store the server wrote judges the parts itself: on the run folder, with
    `--rank N` and on the rank's own folder it gives an incident whose kind names no attempt the attempt the rank's
    stored report found it in, also when a later attempt is the store's newest, and its guidance is the guidance
    the judge stored, key for key. Both attempts end at the same step, so the test waits for the report of the later
    one: while the first attempt's rows alone are stored, a report of that attempt is current through that step too."""
    import _guidance_cases as cases
    from _judge_harness import Served, judged
    from test_judge_worker import _last, _write

    records = tmp_path / "records"
    records.mkdir()
    own = [{**r, "run_id": "g"} for r in cases.skip_streak_records()]
    newest = max(r["attempt"] for r in own)
    own += [{**r, "attempt": newest + 1} for r in own if r["step"] >= 25]
    _write(records, "g", 0, own)
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "g", {0: _last(own)})
                        and ev.read_server_report(_rank_folder(served))["report"].get("attempt") == newest + 1,
                        "the rank judged through the last step of its later attempt")
        report = json.loads((_rank_folder(served) / "incidents.json").read_text(encoding="utf-8"))
    finally:
        assert served.stop() == 0, served.said()
    [stored] = [i["guidance"] for i in report["incidents"] if i["kind"] == "loss_scale_trouble"]
    assert stored["location"]["attempt_known"] is True and report["attempt"] != stored["location"]["attempt"]
    run = _rank_folder(served).parent
    seen = _spied(monkeypatch)
    for n, look in enumerate(([str(run)], [str(run), "--rank", "0"], [str(run / "rank=0")])):
        monkeypatch.setattr("sys.argv", ["tensorquill", *look, "--guidance", "-o", str(tmp_path / f"look{n}.json")])
        ev.main()
        assert f"rank 0, attempt {stored['location']['attempt']}, step 21" in capsys.readouterr().out, look
        assert [g for _, g in seen[-1] if g["kind"] == "loss_scale_trouble"] == [stored], look
        written = json.loads((tmp_path / f"look{n}.json").read_text(encoding="utf-8"))["incidents"]
        assert [i.get("attempt", "none") for i in written if i["kind"] == "loss_scale_trouble"] == ["none"], look
    planted = {**report, "run_id": "other", "incidents": [{**i, "attempt": 7} for i in report["incidents"]]}
    (run / "rank=0" / "incidents.json").write_text(json.dumps(planted), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["tensorquill", str(run / "rank=0"), "--guidance", "-o", str(tmp_path / "other.json")])
    ev.main()
    assert "rank 0, no attempt named, step 21" in capsys.readouterr().out


def test_a_records_folder_read_after_a_store_on_the_same_thread_names_no_attempt(tmp_path, monkeypatch, capsys):
    """What the watcher hands its callback of a store is gone when the callback returns: a folder of records files
    read next on the same thread, which no judge has read, still says the incident names no attempt."""
    import _guidance_cases as cases

    rows = [{**r, "run_id": "r"} for r in cases.skip_streak_records()]
    store = Store(tmp_path / "store", monkeypatch, rows)
    monkeypatch.setattr(jd, "_read_footer", lambda part: None)
    store.restart()
    monkeypatch.setattr("sys.argv", ["tensorquill", str(store.run), "--rank", "all", "--guidance",
                                     "-o", str(tmp_path / "a.json")])
    ev.main()
    assert "rank 0, attempt " in capsys.readouterr().out
    run = tmp_path / "records"
    run.mkdir()
    (run / "r.rank0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["tensorquill", str(run), "--rank", "all", "--guidance",
                                     "-o", str(tmp_path / "b.json")])
    ev.main()
    assert "rank 0, no attempt named, step 21" in capsys.readouterr().out


@needs_server
def test_gradient_boundary_stays_on_its_rank_through_flight_guidance_and_mcp(tmp_path):
    from _gradient_boundary import case
    from _judge_harness import Served, judged
    from test_judge_worker import _write
    from tensorquill import mcp_server as mcp

    records = tmp_path / "records"
    records.mkdir()
    row, declaration = case()
    (records / "boundary.run.json").write_text(json.dumps(dict(declaration, schema_version=1, world_size=2)))
    other = copy.deepcopy(row)
    other["rank"] = 1
    del other["grad_norms"]["blocks.35.weight"]
    paths = [_write(records, "boundary", r["rank"], [r]) for r in (row, other)]
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        run = served.store / "runs" / "boundary"
        served.wait_for(lambda: judged(served.store, "boundary", {0: 42, 1: 42}), "both updates to be judged")
        source = mcp.Source(run)
        for rank, path in enumerate(paths):
            value = tensorquill.build_evidence(path)["gradient_boundary"]["value"]
            if rank == 0:
                assert value["boundary"] == [17, 18]
            else:
                assert value == {"status": "unavailable", "reason": "incomplete_coverage"}
            assert tensorquill.build_evidence(run, rank=rank)["gradient_boundary"]["value"] == value
            code, report = served.get(f"/v1/runs/boundary/ranks/{rank}/report")
            assert code == 200
            hit, = [i for i in report["incidents"] if i["kind"] == "non_finite"]
            answer = mcp.get_incident(source, {"rank": rank, "id": "non_finite@42"})
            for guidance in (hit["guidance"], answer["guidance"]):
                measured, = [m for m in guidance["supporting_measurements"] if m["name"] == "evidence.gradient_boundary"]
                assert measured["value"] == value and measured["step"] == 42
                assert (guidance["location"]["rank"], guidance["location"]["attempt"]) == (rank, 2)
    finally:
        assert served.stop() == 0, served.said()

    # A read-only viewer can outlive the declaration, with no judge to refresh its report.
    from _store_server import Server, get

    saved = run / "rank=0" / "incidents.json"
    snapshot = json.loads(saved.read_bytes())
    incident, = [item for item in snapshot["incidents"] if item["kind"] == "non_finite"]
    incident["guidance"]["padding"] = "x" * (256 * 1024)
    incident["kind"] = incident.pop("kind")  # guidance spans stream pieces and precedes its kind
    unrelated = {"kind": "grad_spike", "step": 41, "guidance": {"kind": "grad_spike"}}
    snapshot["incidents"].insert(0, unrelated)
    saved.write_text(json.dumps(snapshot, indent=2))
    layout = run / "run.json"
    original = layout.read_bytes()
    changed = json.loads(original)
    changed["config"]["tensorquill_gradient_layout"]["attempt"] = 3
    with Server(served.store, tmp_path / "viewer", viewer=True) as viewer:
        for raw in (original, json.dumps(changed).encode(), None, original):
            if raw is None:
                layout.unlink()
            else:
                layout.write_bytes(raw)
            code, report = get(viewer, "/v1/runs/boundary/ranks/0/report")
            assert code == 200
            code, listing = get(viewer, "/v1/runs/boundary/incidents")
            assert code == 200
            for document in (report, listing):
                item, = [i for i in document["incidents"] if i["kind"] == "non_finite" and i.get("rank", 0) == 0]
                assert item["step"] == 42 and item["gradients"]
                other, = [i for i in document["incidents"] if i["kind"] == "grad_spike"]
                assert other["guidance"] == unrelated["guidance"]
                if raw == original:
                    measurement = item["guidance"]["supporting_measurements"][0]
                    assert measurement["value"]["boundary"] == [17, 18]
                else:
                    assert item["guidance"] is None and document.get("gradient_boundary") is None

        # The listing keeps only the first incident per kind. Check ownership before that reduction.
        proof = snapshot["gradient_boundary"]
        partial = dict(proof, value={"status": "observed"})
        other_attempt = dict(incident, batch=dict(incident["batch"], attempt=3))
        another_name = dict(incident, gradients=[*incident["gradients"][:-1], "blocks.22.weight"])
        changed_lead = copy.deepcopy(incident)
        changed_lead["guidance"]["supporting_measurements"][0]["value"]["boundary"] = [16, 17]
        extra = copy.deepcopy(incident)
        extra["guidance"]["supporting_measurements"][0]["value"]["coverage"]["incomplete"] = True
        no_skip = {k: v for k, v in incident["batch"].items() if k != "step_skipped"}
        bad_skip = dict(incident["batch"], step_skipped=[True])
        for broken in (dict(snapshot, incidents=[dict(incident, batch=bad_skip)]),
                       dict(snapshot, incidents=[dict(incident, batch=no_skip)]),
                       dict(snapshot, incidents=[extra]),
                       dict(snapshot, gradient_boundary=partial),
                       dict(snapshot, incidents=[other_attempt]),
                       dict(snapshot, incidents=[another_name]),
                       dict(snapshot, incidents=[changed_lead]),
                       dict(snapshot, incidents=[*snapshot["incidents"], incident]),
                       {k: v for k, v in snapshot.items() if k not in ("gradient_boundary", "gradient_layout_digest")},
                       dict(snapshot, gradient_boundary=None), dict(snapshot, gradient_layout_digest=None)):
            saved.write_text(json.dumps(broken))
            for suffix in ("incidents", "ranks/0/report"):
                code, document = get(viewer, "/v1/runs/boundary/" + suffix)
                assert code == 200
                items = [i for i in document["incidents"] if i["kind"] == "non_finite" and i.get("rank", 0) == 0]
                assert items and all(i["step"] == 42 and i["guidance"] is None for i in items)
                assert document.get("gradient_boundary") is None
