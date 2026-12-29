"""Guidance on the findings of the judge's cross-rank object: each incident of its loss weighting and batch plan blocks
carries, as the worker sends it, the guidance the command gives for the same finding on the all-ranks view of the store
with that object; the readers leave it out; a finding the view does not list gets none and is sent as it is; over the
cap, and at a 413, the guidance goes first. `duplicate_batches`, `replica.replica_drift` and `replica.probe` carry
none. The tests marked so need the server program and pyarrow."""

from __future__ import annotations

import json

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tensorquill import judge as jd

from _judge_harness import HAS_BINARY, HAS_PYARROW

from test_batch_plan_ranks import hit, note, rank_rows, view

PRIVATE = "/Users/alice/secret/loader"
SIGNED = "https://bucket.example.com/shard-3.bin?X-Amz-Signature=planted"
needs_server = [pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed"),
                pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")]


def _plans():
    plans = [{"microbatches": 1, "rows": 8}, {"microbatches": 1, "rows": 9}, {"microbatches": 1, "rows": 8}]
    return [row for rank, plan in enumerate(plans) for row in rank_rows(rank, [note(plan["rows"])], plan=plan, world=3)]


def _object(rows):
    crosses = {}
    for rank in sorted({r["rank"] for r in rows}):
        crosses[rank] = jd.RankCross.whole(rank, [(str(i), [r]) for i, r in enumerate(x for x in rows if x["rank"] == rank)])
    return jd.cross_rank_object(crosses, .1)


def _guided_object(rows):
    """The judge's object of `rows` with the guidance of its findings on the all-ranks view of the same records."""
    return jd._with_view_guidance(_object(rows), view(rows))


def _commands(run, kind):
    """What the command gives, read its own way, for each `kind` incident of the all-ranks view of a store's run."""
    from tensorquill import evidence as ev
    from tensorquill import evidence_guidance_text

    return [g for incident, g in evidence_guidance_text._read(ev.all_ranks_evidence(run)) if incident.get("kind") == kind]


def _but_freshness(guidance):
    limits = {k: v for k, v in guidance["coverage_limits"].items() if k != "report_freshness"}
    return {**guidance, "coverage_limits": limits}


def _plans_store(server, put=None):
    """`_plans()` through Flight into the server's run, judged (through `put` when given) until the object holds the
    batch plan finding; returns the judge."""
    from test_judge_cross_and_bad_parts import RUN, _looks
    from test_judge_worker import _write

    rows = [dict(r, run_id=RUN) for r in _plans()]
    for rank in (0, 1, 2):
        _write(server.records, RUN, rank, [r for r in rows if r["rank"] == rank])
    server.start()
    judge = server.judge()
    if put is not None:
        judge.put = put(judge.put)

    def found():
        block = ((server.status().get("replica") or {}).get("batch_plan") or {})
        return any(i.get("kind") == "batch_plan_mismatch" for i in block.get("incidents") or ())

    _looks(judge, found, "the object with the batch plan finding", server=server)
    return judge


@needs_server[0]
@needs_server[1]
def test_a_stored_batch_plan_finding_carries_what_the_command_gives_for_it_on_the_stores_view(tmp_path):
    from tensorquill import evidence as ev
    from test_judge_cross_and_bad_parts import RUN, Server

    server = Server(tmp_path)
    try:
        _plans_store(server)
        run = server.store / "runs" / RUN
        stored = [i["guidance"] for i in server.status()["replica"]["batch_plan"]["incidents"]]
        commands = _commands(run, "batch_plan_mismatch")
        assert '"guidance"' not in json.dumps(ev.all_ranks_evidence(run))
    finally:
        server.stop()
    assert stored and len(stored) == len(commands) and stored[0]["kind"] == "batch_plan_mismatch"
    assert all(g["coverage_limits"]["report_freshness"] == "static_snapshot" for g in stored)
    assert [_but_freshness(g) for g in stored] == [_but_freshness(g) for g in commands]


@needs_server[0]
@needs_server[1]
def test_a_stored_loss_weighting_finding_carries_what_the_command_gives_for_it_on_the_stores_view(tmp_path):
    from tensorquill import evidence as ev

    run = _weighting_store(tmp_path)
    stored = [i["guidance"] for i in ev.read_watchdog(run / "watchdog.json")["replica"]["loss_weighting"]["incidents"]]
    commands = _commands(run, "loss_weighting_mismatch")
    assert stored and len(stored) == len(commands) and stored[0]["kind"] == "loss_weighting_mismatch"
    assert all(g["coverage_limits"]["report_freshness"] == "static_snapshot" for g in stored)
    assert [_but_freshness(g) for g in stored] == [_but_freshness(g) for g in commands]


def test_a_finding_the_view_does_not_list_gets_no_guidance_and_hostile_ones_are_sent_as_they_are():
    hostile = {"kind": "batch_plan_mismatch", "category": "plan_inconsistent", "class": "invariant", "step": 3,
               "ranks": [0, 99, -1, "x", None, 2**70], "attempt": 10**30, "keys": ["rows", PRIVATE],
               "plans": [{"ranks": [0, 99], "plan": {"rows": SIGNED}}, {"ranks": "not a list"}],
               "incident": {"kind": "batch_plan_mismatch", "step": 3}, "members": [{"kind": "nothing_here", "rank": 7}],
               "sentence": "planted", "proven": "cpu"}
    rows = _plans()
    made = _object(rows)
    block = made["replica"]["batch_plan"]
    made["replica"]["batch_plan"] = {**block, "incidents": [hostile, *block["incidents"]]}
    first, *rest = jd._with_view_guidance(made, view(rows))["replica"]["batch_plan"]["incidents"]
    assert first == hostile and rest and all("guidance" in i for i in rest)
    listed = {"view": "all_ranks", "run_incidents": [{k: v for k, v in hostile.items() if k not in ("sentence", "proven")}],
              "not_checked": [{"check": "batch_plan", "reason": PRIVATE, "kinds": ["batch_plan_mismatch"]}]}
    (incident,) = jd._with_view_guidance({"replica": {"batch_plan": {"incidents": [hostile]}}},
                                         listed)["replica"]["batch_plan"]["incidents"]
    assert {k: v for k, v in incident.items() if k != "guidance"} == hostile
    text = json.dumps(incident.get("guidance"))
    assert "/Users/alice" not in text and "X-Amz-Signature" not in text and "planted" not in text
    if "guidance" in incident:
        named = incident["guidance"]["location"].get("ranks") or []
        assert set(named) <= {0, 99, -1, 2**70} and 7 not in named, named


def test_over_the_cap_the_objects_guidance_goes_first_and_a_413_sends_it_without(monkeypatch):
    made = _guided_object(_plans())
    assert "guidance" in hit(made["replica"]["batch_plan"])
    shed = jd._without_guidance(made)
    assert "guidance" not in hit(shed["replica"]["batch_plan"]) and jd._without_guidance(shed) is shed
    monkeypatch.setattr(jd, "INTAKE_CAP", len(jd._object_body(shed)))
    kept, body, whole = jd._within_cap(made)
    assert whole and kept == shed and body == jd._object_body(shed)


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")
@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_the_objects_guidance_goes_through_the_real_intake_and_reads_and_no_status_incident_or_reader_keeps_it(
        tmp_path):
    """Records through Flight and the server's ingest, judged into an object with a duplicate batch and a drift; the
    same object with a batch plan block of the judge's, its guidance in, PUT through the intake: taken, served back
    with its guidance by the status read, none in anything else of the status (its incidents, `duplicate_batches`,
    `replica_drift`, `probe`), and none in the all-ranks evidence read from the store."""
    from _judge_harness import Served
    from tensorquill import evidence as ev
    from test_judge_cross_and_bad_parts import RUN, Server, _looks, _object_right, _written

    server = Server(tmp_path)
    try:
        _written(server, 61)
        judge = server.judge()
        _looks(judge, lambda: _object_right(server), "the object made", server=server)
        status = server.status()
        assert status["duplicate_batches"]["step"] == 40 and status["replica"]["replica_drift"]
        assert '"guidance"' not in json.dumps(status)
        plan = _guided_object(_plans())["replica"]["batch_plan"]
        made = {"duplicate_batches": status["duplicate_batches"], "ranks_compared": status["ranks_compared"],
                "replica": {**status["replica"], "batch_plan": plan}}
        assert "guidance" in hit(plan)
        answer = judge.put(f"/v1/judge/runs/{RUN}/cross-rank", jd._object_body(made))
        assert answer[0] == 204, answer
        code, read = Served.get(server, f"/v1/runs/{RUN}/status")
        assert code == 200 and read["replica"]["batch_plan"]["incidents"] == plan["incidents"]
        assert '"guidance"' not in json.dumps({k: v for k, v in read.items() if k != "replica"})
        assert '"guidance"' not in json.dumps({k: v for k, v in read["replica"].items() if k != "batch_plan"})
        assert read["duplicate_batches"]["step"] == 40
        view = ev.all_ranks_evidence(server.store / "runs" / RUN)
        assert '"guidance"' not in json.dumps(view)
        assert any(i["kind"] == "batch_plan_mismatch" for i in view["run_incidents"])
    finally:
        server.stop()


def _weighting_store(tmp_path):
    """Two ranks of a loss weighting mismatch through Flight into the server's store, judged beside it (both windows
    compared); returns the run folder once the server has stopped."""
    import tensorquill as tq
    from _judge_harness import Served, judged
    from tensorquill import evidence as ev
    from test_loss_weighting import _pair

    records = tmp_path / "pair"
    records.mkdir()
    for rank in (0, 1):
        sink = tq.JsonlSink(records / f"loss.rank{rank}.jsonl")
        sink.write([dict(row, schema_version=1) for row in (_pair()[rank], _pair(.1, 3.6, step=1, window="2")[rank])])
        sink.close()
    served = Served(tmp_path, records, tmp_path / "store")
    run = served.store / "runs" / "loss"
    try:
        served.wait_for(lambda: judged(served.store, "loss", {0: 1, 1: 1}) and (ev.read_watchdog(run / "watchdog.json")
                        or {}).get("replica", {}).get("loss_weighting", {}).get("compared") == 2, "both windows judged")
    finally:
        assert served.stop() == 0, served.said()
    return run


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")
@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_a_comparison_of_a_store_whose_rank_is_not_current_reads_no_stored_finding_of_the_judge(tmp_path):
    """The view the comparison reads of a judged store, with every rank current and then with rank 1's report gone,
    holds no guidance and none of the stored finding's report keys, and `compare_runs` gives none."""
    from tensorquill import compare
    from tensorquill import evidence as ev

    run = _weighting_store(tmp_path)
    status = ev.read_watchdog(run / "watchdog.json")
    assert all("guidance" in i for i in status["replica"]["loss_weighting"]["incidents"])
    folders = {n: run / f"rank={n}" for n in (0, 1)}
    opened = {"current": compare._open_store_all_ranks({"run_id": "loss", "manifest": None}, run, folders, True)}
    (run / "rank=1" / "incidents.json").unlink()
    opened["behind"] = compare._open_store_all_ranks({"run_id": "loss", "manifest": None}, run, folders, True)
    for name, found in opened.items():
        view = found["evidence"]
        assert '"guidance"' not in json.dumps(view), name
        assert "loss_weighting" not in (view.get("replica") or {}), name
    import tensorquill as tq
    from test_loss_weighting import _pair

    other = tmp_path / "other.jsonl"
    sink = tq.JsonlSink(other)
    sink.write([dict(_pair()[0], run_id="other", schema_version=1)])
    sink.close()
    result = compare.compare_runs(run, other)
    assert '"guidance"' not in json.dumps(result, default=str) and "guidance" not in result["summary"]


def test_over_the_cap_the_loss_weighting_findings_guidance_goes_first_too(monkeypatch):
    from test_loss_weighting import _combined, _pair

    rows = list(_pair())
    crosses = {}
    for rank in sorted({r["rank"] for r in rows}):
        crosses[rank] = jd.RankCross(rank)
        crosses[rank].feed(rows)
    made = jd._with_view_guidance(jd.cross_rank_object(crosses, .1), _combined(rows))
    assert all("guidance" in i for i in made["replica"]["loss_weighting"]["incidents"])
    shed = jd._without_guidance(made)
    assert '"guidance"' not in json.dumps(shed)
    monkeypatch.setattr(jd, "INTAKE_CAP", len(jd._object_body(shed)))
    kept, body, whole = jd._within_cap(made)
    assert whole and kept == shed and '"guidance"' not in body.decode()


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")
@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_a_receiver_that_refuses_the_objects_size_takes_it_without_guidance_and_keeps_the_comparison(tmp_path):
    """Three ranks of different plans through Flight into the server, judged; a receiver in front of the intake answers
    413 to an object that holds guidance: the worker sends the same object without its guidance, which is taken, and
    the comparison is not reported as not made."""
    from test_judge_cross_and_bad_parts import RUN, Server, _looks
    from test_judge_worker import _write

    server = Server(tmp_path)
    rows = [dict(r, run_id=RUN) for r in _plans()]
    for rank in (0, 1, 2):
        _write(server.records, RUN, rank, [r for r in rows if r["rank"] == rank])
    server.start()
    try:
        judge = server.judge()
        sent, put = [], judge.put

        def refusing(path, body):
            if path.endswith("/cross-rank"):
                sent.append(body)
                if b'"guidance"' in body:
                    return 413, "too_large", "over this receiver's limit"
            return put(path, body)

        judge.put = refusing

        def found():
            block = ((server.status().get("replica") or {}).get("batch_plan") or {})
            return any(i.get("kind") == "batch_plan_mismatch" for i in block.get("incidents") or ())

        _looks(judge, found, "the object without guidance", server=server)
        replica = server.status()["replica"]
        assert "not_made" not in replica and '"guidance"' not in json.dumps(replica)
        assert b'"guidance"' in sent[0] and b'"guidance"' not in sent[1]
        assert json.loads(sent[1]) == jd._without_guidance(json.loads(sent[0]))
    finally:
        server.stop()


_JSON = st.recursive(st.none() | st.booleans() | st.integers(-2**31, 2**31) | st.text(max_size=12),
                     lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=6), inner, max_size=3),
                     max_leaves=12)


@st.composite
def _cross_case(draw):
    """Records of ranks whose batch plans, or whose loss weighting, may differ; the judge's object of them; and the
    all-ranks view of the same records its findings' guidance is made from."""
    if draw(st.booleans()):
        world = draw(st.integers(2, 3))
        plans = [{"microbatches": 1, "rows": draw(st.integers(7, 9))} for _ in range(world)]
        rows = [r for rank, plan in enumerate(plans) for r in rank_rows(rank, [note(plan["rows"])], plan=plan, world=world)]
        return rows, _object(rows), view(rows)
    from test_loss_weighting import _combined, _pair

    rows = list(_pair(draw(st.floats(.05, 4.)), draw(st.floats(.05, 4.)), step=draw(st.integers(0, 2))))
    crosses = {}
    for rank in (0, 1):
        crosses[rank] = jd.RankCross(rank)
        crosses[rank].feed(rows)
    return rows, jd.cross_rank_object(crosses, .1), _combined(rows)


def _reconstructed(rows, made, current):
    """The all-ranks evidence made from each rank's records and a status that holds `made`, with no rank, the first
    rank or every rank current (every rank's mark then being what the object covers)."""
    import tensorquill as tq
    from tensorquill.evidence_all_ranks import combine_rank_evidence

    made = json.loads(json.dumps(made))
    ranks = sorted({r["rank"] for r in rows})
    per_rank = {rank: tq.build_evidence([r for r in rows if r["rank"] == rank]) for rank in ranks}
    marks = {}
    for rank in ranks if current == "all" else ranks[:1] if current == "one" else ():
        own = [r for r in rows if r["rank"] == rank]
        per_rank[rank]["detection"] = {"state": "current", "report_attempt": own[-1]["attempt"],
                                       "report_last_step": own[-1]["step"]}
        marks[str(rank)] = [own[-1]["attempt"], own[-1]["step"]]
    made["replica"]["covers"] = marks
    made["replica"]["made_with"] = {"loss_weighting": 1, "batch_plan": 1}
    status = {"replica": made["replica"], "duplicate_batches": made.get("duplicate_batches"),
              "ranks_compared": made.get("ranks_compared")}
    return json.dumps(combine_rank_evidence(per_rank, status=status, status_expected=True), sort_keys=True, default=str)


@settings(max_examples=30, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow])
@given(case=_cross_case(), how=st.sampled_from(["made", "none", "planted"]),
       planted=st.lists(st.one_of(st.none(), _JSON), max_size=3), current=st.sampled_from(["none", "one", "all"]))
def test_generated_cross_rank_objects_with_or_without_guidance_reconstruct_the_same_pure_evidence_and_none(
        case, how, planted, current):
    """Over generated objects, each with the guidance of its findings, none, or any value planted as a finding's
    guidance: the all-ranks evidence made from a status that holds the object, whether no rank, one or every rank is
    current, is byte for byte the one made from the object without guidance, and carries none."""
    rows, made, doc = case
    given_ = made if how == "none" else jd._with_view_guidance(made, doc)
    if how == "planted":
        given_ = json.loads(json.dumps(given_))
        found = [i for name in ("batch_plan", "loss_weighting")
                 for i in ((given_["replica"].get(name) or {}).get("incidents") or ())]
        for incident, value in zip(found, planted):
            incident["guidance"] = value
    back = _reconstructed(rows, given_, current)
    assert back == _reconstructed(rows, made, current)
    assert '"guidance"' not in back


def test_the_objects_guidance_reads_nothing_of_the_store(tmp_path, monkeypatch):
    """Over passes in which the object is sent, every read the judge makes of the store (listings, stats, opened files
    and parts) is the same with the guidance step as with it taken out: the view the guidance is made from is composed
    from what the judge holds. The parts are written as the server writes them (the SDK's flight extra)."""
    import builtins
    import io
    import os
    from collections import Counter

    from test_judge_listing_work import _part

    store = tmp_path / "store"
    rows = [dict(r, run_id="plans") for r in _plans()]
    for rank in (0, 1, 2):
        own = [r for r in rows if r["rank"] == rank]
        _part(store, "plans", rank, own[0]["attempt"], own)
    root, seen = str(store), Counter()

    def counting(name, original):
        def call(*args, **kwargs):
            try:
                where = os.fspath(args[0]) if args else ""
            except TypeError:
                where = ""
            if isinstance(where, str) and where.startswith(root):
                seen[name] += 1
            return original(*args, **kwargs)
        return call

    for module, name in ((os, "scandir"), (os, "listdir"), (os, "stat"), (io, "open")):
        monkeypatch.setattr(module, name, counting(name, getattr(module, name)))
    monkeypatch.setattr(builtins, "open", io.open)
    monkeypatch.setattr(jd, "_open_part", counting("part", jd._open_part))

    def passes():
        judge = jd.Judge(store, "127.0.0.1:1", "token", log=lambda line: None)
        bodies = []
        judge.put = lambda path, body: (bodies.append((path, body)), (204, "", ""))[1]
        seen.clear()
        judge.look()
        judge.look()
        return Counter(seen), [body for path, body in bodies if path.endswith("/cross-rank")]

    with_step, sent_with = passes()
    monkeypatch.setattr(jd, "_guided", lambda made, per_rank, status: made)
    without_step, sent_without = passes()
    assert with_step and with_step == without_step
    assert sent_with and b'"guidance"' in sent_with[-1]
    assert sent_without and b'"guidance"' not in sent_without[-1]


def test_a_run_let_go_holds_no_evidence_and_a_later_report_or_look_for_its_rank_is_answered(tmp_path):
    """Runs judged to their end one after another, each let go: then no rank state of any of them holds the evidence
    its reports were made from. A report asked for one of its ranks after that is None, as for any rank without a
    judge, and a look raises nothing and sends nothing. A part added later has the run judged again: the rank that came
    back is reported again and the object made again, whose batch plan finding then carries no guidance, since the
    judge holds no evidence of the ranks that did not come back. The parts are written as the server writes them."""
    from test_judge_listing_work import _finished, _part

    store = tmp_path / "store"
    rows = [dict(r, run_id="plans") for r in _plans()]
    judge = jd.Judge(store, "127.0.0.1:1", "token", log=lambda line: None)
    puts: list[tuple[str, bytes]] = []
    judge.put = lambda path, body: (puts.append((path, body)), (204, "", ""))[1]

    def finished_plans():
        ranks = []
        for rank in (0, 1, 2):
            own = [r for r in rows if r["rank"] == rank]
            _part(store, "plans", rank, own[0]["attempt"], own)
            ranks.append({"rank": rank, "attempt": own[0]["attempt"], "state": "finished",
                          "last_step": max(r["step"] for r in own)})
        (store / "runs" / "plans" / "watchdog.json").write_text(json.dumps({
            "schema_version": 1, "run_id": "plans", "summary": "finished", "missing_ranks": [], "ranks": ranks}),
            encoding="utf-8")

    for run, write in (("done-0", lambda: _finished(store, "done-0")), ("plans", finished_plans),
                       ("done-1", lambda: _finished(store, "done-1"))):
        write()
        for _ in range(3):
            judge.look()
        assert run not in judge.runs and any(path.startswith(f"/v1/judge/runs/{run}/ranks/") for path, _ in puts)
        let_go = [state for (named, _), state in judge.ranks.items() if named in ("done-0", "plans", "done-1")
                  and named not in judge.runs]
        assert let_go and all(state.judge is None and state.held is None for state in let_go)
    folder = store / "runs" / "plans" / "rank=0"
    assert judge.report(folder, judge.ranks[("plans", 0)]) is None
    del puts[:]
    judge.look()
    assert puts == []
    own = [r for r in rows if r["rank"] == 0]
    last = max(r["step"] for r in own)
    _part(store, "plans", 0, own[0]["attempt"], [dict(own[-1], step=step) for step in (last + 1, last + 2)])
    judge.look()
    sent = dict(puts)
    assert "/v1/judge/runs/plans/ranks/0/report" in sent
    made = json.loads(sent["/v1/judge/runs/plans/cross-rank"])
    found = made["replica"]["batch_plan"]["incidents"]
    assert found and all("guidance" not in incident for incident in found)


def test_a_rank_judged_again_whose_report_waits_a_look_has_the_object_sent_again_with_its_guidance(tmp_path, monkeypatch):
    """A rank judged again from its first part holds no evidence until its next report. When that report is not made in
    the look that judged the rank again (its evidence could not be built; tried at the next look), the object of that
    look goes with its batch plan finding and without guidance. The look in which that rank's report is taken makes the
    object again, and it is the object a judge that never failed sends for the same parts. The parts are written as the
    server writes them."""
    from tensorquill import evidence_rank as ev_rank
    from test_judge_listing_work import _part

    store = tmp_path / "store"
    rows = [dict(r, run_id="plans") for r in _plans()]
    for rank in (0, 1, 2):
        own = [r for r in rows if r["rank"] == rank]
        _part(store, "plans", rank, own[0]["attempt"], own)

    def judge_of(objects):
        judge = jd.Judge(store, "127.0.0.1:1", "token", log=lambda line: None, interval=3600.0)
        judge.put = lambda path, body: (objects.append(json.loads(body)) if path.endswith("/cross-rank") else None,
                                        (204, "", ""))[1]
        return judge

    def findings(made):
        return made["replica"]["batch_plan"]["incidents"]

    objects: list = []
    judge = judge_of(objects)
    judge.look()
    assert findings(objects[-1]) and all("guidance" in i for i in findings(objects[-1]))
    own = [r for r in rows if r["rank"] == 0]
    last = max(r["step"] for r in own)
    _part(store, "plans", 0, own[0]["attempt"], [dict(own[-1], step=step) for step in (last + 1, last + 2)])
    feed, report, called = ev_rank.RankJudge.feed, judge.report, []

    def start_over(self, records):
        called.append("start_over")
        monkeypatch.setattr(ev_rank.RankJudge, "feed", feed)
        return ev_rank.START_OVER

    def not_built(folder, state):
        called.append("not_built")
        judge.report = report
        raise RuntimeError("the evidence could not be built")

    monkeypatch.setattr(ev_rank.RankJudge, "feed", start_over)
    judge.report = not_built
    judge.look()
    state = judge.ranks[("plans", 0)]
    assert called == ["start_over", "not_built"] and state.rebuilds == 1 and state.pending and state.held is None
    assert findings(objects[-1]) and all("guidance" not in i for i in findings(objects[-1]))
    sent = len(objects)
    judge.look()
    assert not state.pending and state.held is not None and len(objects) == sent + 1
    fresh: list = []
    judge_of(fresh).look()
    assert fresh and objects[-1] == fresh[-1]
    assert findings(objects[-1]) and all("guidance" in i for i in findings(objects[-1]))


def test_guidance_waits_for_the_rank_report_to_be_accepted(tmp_path):
    from test_judge_listing_work import _part

    store = tmp_path / "store"
    rows = [dict(row, run_id="plans") for row in _plans()]
    for rank in (0, 1, 2):
        own = [row for row in rows if row["rank"] == rank]
        _part(store, "plans", rank, own[0]["attempt"], own)

    findings = []
    refuse = False

    def put(path, body):
        if refuse and path.endswith("/ranks/0/report"):
            return 503, "unavailable", "try later"
        if path.endswith("/cross-rank"):
            findings.append(json.loads(body)["replica"]["batch_plan"]["incidents"])
        return 204, "", ""

    judge = jd.Judge(store, "127.0.0.1:1", "token", log=lambda line: None, interval=3600.0)
    judge.put = put
    judge.look()
    assert findings[-1] and all("guidance" in item for item in findings[-1])
    last = [row for row in rows if row["rank"] == 0][-1]
    _part(store, "plans", 0, last["attempt"], [dict(last, step=last["step"] + 1)])
    refuse = True
    judge.look()
    assert findings[-1] and all("guidance" not in item for item in findings[-1])
    refuse = False
    judge.look()
    assert findings[-1] and all("guidance" in item for item in findings[-1])


@pytest.mark.parametrize("refusal", [503, 413])
def test_a_finished_run_can_complete_guidance_after_a_delayed_rank_report(tmp_path, refusal):
    from test_judge_listing_work import _part

    store = tmp_path / "store"
    ends = []
    for rank in (0, 1, 2):
        own = [dict(row, run_id="plans") for row in _plans() if row["rank"] == rank]
        _part(store, "plans", rank, own[0]["attempt"], own)
        ends.append({"rank": rank, "attempt": own[0]["attempt"], "last_step": own[-1]["step"], "state": "finished"})
    (store / "runs" / "plans" / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": "plans", "summary": "finished", "missing_ranks": [], "ranks": ends,
    }))
    sent = []

    def put(path, body):
        if path.endswith("/ranks/0/report") and poll < 4:
            return refusal, "busy", "not accepted"
        if path.endswith("/cross-rank"):
            findings = json.loads(body)["replica"]["batch_plan"]["incidents"]
            assert findings
            guided = all("guidance" in item for item in findings)
            sent.append((poll, guided))
            if guided and poll < 6:
                return 503, "busy", "try later"
        return 204, "", ""

    judge = jd.Judge(store, "127.0.0.1:1", "token", log=lambda line: None, interval=0)
    judge.put = put
    for poll in range(9):
        judge.look()
    assert sent == ([(0, False), (4, True), (5, True), (6, True)] if refusal == 503 else [(0, False)])
    assert "plans" not in judge.runs
    assert all(state.held is None and state.judge is None for state in judge.ranks.values())
