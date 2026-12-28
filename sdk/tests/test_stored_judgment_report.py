"""The report of a run kept in a server's store, read after the server stopped (`evidence_report_store`).

The stores of most tests are made here from the layout `server/README.md` gives ("The store"): `store.json` and
`last-start.json` at the root, `runs/<run>/run.json` and `watchdog.json`, and for each rank `rank=<N>/incidents.json`
(a report made by `judge.report_from_evidence` from a `RankJudge` fed the rank's records, as the judge makes it),
`attempts.json` and the parts' names under `attempt=<A>/`. The default path never opens a part, so those parts are
empty files; the tests of `--recompute` write real parts with pyarrow, and one test reads a store the real server
wrote. Every expected value is worked out from what a case planted."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tensorquill import evidence_report as rep
from tensorquill import evidence_report_store as store_report
from tensorquill import judge as judge_module
from tensorquill.evidence_rank import RankJudge

from _judge_harness import JUDGE_REVISION, WITHOUT_BATCHES
from _report_names import names, tied

A1, A2 = 1_766_600_000_000, 1_766_603_600_000
NOW = "2026-12-25T14:00:00Z"
DRIFT = 0.5  # a drift_tolerance other than the default, for a rank judged under other thresholds


def rows(run, rank, attempt, first, last, nan_at=None, every=20):
    return [{"schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": step, "ts": 1.0 + step,
             "grad_norm": math.nan if step == nan_at else 1.0} for step in range(first, last + 1, every)]


def stored_report(records, *, attempt, last_step, training_parts=None, **thresholds):
    judge = RankJudge(rank=records[0]["rank"], **thresholds)
    judge.feed(records)
    made = judge_module.report_from_evidence(judge.evidence(), attempt=attempt, last_step=last_step,
                                             steps=len(records), training_parts=training_parts)
    judge_module._with_attempts(made, judge._attempt_steps)
    return json.loads(judge_module.report_body(made))


def rank_folder(run_folder, rank, parts, report=None, order=None, order_text=None):
    folder = run_folder / f"rank={rank}"
    for attempt, first, last in parts:
        (folder / f"attempt={attempt}").mkdir(parents=True, exist_ok=True)
        (folder / f"attempt={attempt}" / f"part-{first}-{last}.parquet").write_bytes(b"")
    if order_text is not None:
        (folder / "attempts.json").write_text(order_text, encoding="utf-8")
    elif order is not None:
        (folder / "attempts.json").write_text(json.dumps({"attempts": [{"attempt": a} for a in order]}),
                                              encoding="utf-8")
    if report is not None:
        (folder / "incidents.json").write_text(json.dumps(report), encoding="utf-8")
    return folder


def run_folder(root, run, ranks_status, world_size=1):
    folder = root / "store" / "runs" / run
    folder.mkdir(parents=True, exist_ok=True)
    (root / "store" / "store.json").write_text(json.dumps({"store_id": "0" * 32}), encoding="utf-8")
    (root / "store" / "last-start.json").write_text("{}", encoding="utf-8")
    (folder / "run.json").write_text(json.dumps({"run_id": run, "world_size": world_size}), encoding="utf-8")
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "written_at_ms": 1_766_670_000_000, "world_size": world_size, "summary": "finished",
        "server_running": False, "refresh_seconds": 10, "ranks": ranks_status}), encoding="utf-8")
    return folder


def finished(rank, attempt, step, **more):
    return {"rank": rank, "state": "finished", "attempt": attempt, "last_step": step, **more}


def make_case(root: Path, case: str) -> Path:
    """One case as a run folder. The planted judged and stored places are in PLANTED."""
    run = f"run-{case}"
    if case == "current":
        records = rows(run, 0, A1, 12000, 12480) + rows(run, 0, A2, 12000, 12480, nan_at=12460)
        folder = run_folder(root, run, [finished(0, A2, 12480)])
        rank_folder(folder, 0, [(A1, 12000, 12480), (A2, 12000, 12480)],
                    stored_report(records, attempt=A2, last_step=12480, training_parts=2), order=(A1, A2))
    elif case in ("equal_step_two_attempts", "equal_step_status_without_attempt", "equal_step_without_status"):
        entry = finished(0, A2, 12480)
        if case == "equal_step_status_without_attempt":
            entry.pop("attempt")
        folder = run_folder(root, run, [entry])
        if case == "equal_step_without_status":
            (folder / "watchdog.json").unlink()
        rank_folder(folder, 0, [(A1, 12000, 12480), (A2, 12000, 12480)],
                    stored_report(rows(run, 0, A1, 12000, 12480, nan_at=12460), attempt=A1, last_step=12480),
                    order=(A1, A2))
    elif case == "earlier_attempt_by_status":
        folder = run_folder(root, run, [{"rank": 0, "state": "lost", "attempt": A2, "attempt_without_steps": True,
                                         "last_step": None}])
        rank_folder(folder, 0, [(A1, 12000, 12480)],
                    stored_report(rows(run, 0, A1, 12000, 12480), attempt=A1, last_step=12480), order=(A1,))
    elif case == "judged_behind":
        folder = run_folder(root, run, [finished(0, A2, 12480)])
        rank_folder(folder, 0, [(A2, 12000, 12460), (A2, 12461, 12480)],
                    stored_report(rows(run, 0, A2, 12000, 12460), attempt=A2, last_step=12460), order=(A2,))
    elif case == "thresholds_changed":
        folder = run_folder(root, run, [finished(0, A2, 12480), finished(1, A2, 12480)], world_size=2)
        rank_folder(folder, 0, [(A2, 12000, 12480)],
                    stored_report(rows(run, 0, A2, 12000, 12480, nan_at=12460), attempt=A2, last_step=12480),
                    order=(A2,))
        rank_folder(folder, 1, [(A2, 12000, 12480)],
                    stored_report(rows(run, 1, A2, 12000, 12480), attempt=A2, last_step=12480,
                                  drift_tolerance=DRIFT), order=(A2,))
    elif case == "stopped_rank":
        folder = run_folder(root, run, [{"rank": 0, "state": "lost", "attempt": A2, "last_step": 12480,
                                         "capture_stopped": {"reason": "sink_error", "step": 12480}}])
        rank_folder(folder, 0, [(A2, 12000, 12480)],
                    stored_report(rows(run, 0, A2, 12000, 12480), attempt=A2, last_step=12480), order=(A2,))
    elif case == "unreadable_order":
        folder = run_folder(root, run, [finished(0, A2, 12480)])
        rank_folder(folder, 0, [(A1, 12000, 12480), (A2, 12000, 12480)],
                    stored_report(rows(run, 0, A2, 12000, 12480), attempt=A2, last_step=12480),
                    order_text='{"attempts": [')
    elif case == "no_order_file":
        folder = run_folder(root, run, [finished(0, A2, 12480)])
        rank_folder(folder, 0, [(A1, 12000, 12480), (A2, 12000, 12480)],
                    stored_report(rows(run, 0, A2, 12000, 12480), attempt=A2, last_step=12480))
    elif case == "missing_report":
        folder = run_folder(root, run, [finished(0, A2, 12480)])
        rank_folder(folder, 0, [(A2, 12000, 12480)], None, order=(A2,))
    else:
        raise ValueError(case)
    return folder


# case: rank -> (current, why, judged place, stored place, unjudged_steps, order_unreadable)
PLANTED = {
    "current": {0: (True, None, (A2, 12480), (A2, 12480), 0, False)},
    "equal_step_two_attempts": {0: (False, "earlier_attempt", (A1, 12480), (A2, 12480), None, False)},
    "equal_step_status_without_attempt": {0: (False, "earlier_attempt", (A1, 12480), (A2, 12480), None, False)},
    "equal_step_without_status": {0: (False, "earlier_attempt", (A1, 12480), (A2, 12480), None, False)},
    "earlier_attempt_by_status": {0: (False, "earlier_attempt", (A1, 12480), (A1, 12480), None, False)},
    "judged_behind": {0: (False, "records_newer", (A2, 12460), (A2, 12480), 20, False)},
    "thresholds_changed": {0: (False, "thresholds_changed", (A2, 12480), (A2, 12480), None, False),
                           1: (False, "thresholds_changed", (A2, 12480), (A2, 12480), None, False)},
    "stopped_rank": {0: (True, None, (A2, 12480), (A2, 12480), 0, False)},
    "unreadable_order": {0: (False, "earlier_attempt", (A2, 12480), (A2, 12480), None, True)},
    "no_order_file": {0: (True, None, (A2, 12480), (A2, 12480), 0, False)},
    "missing_report": {0: (False, "nothing_judged", None, (A2, 12480), None, False)},
}
# The incidents each case's stored reports hold, (rank, kind, step, attempt), worked out from the rows planted.
STORED_INCIDENTS = {
    "current": {(0, "repeated_steps", 12000, A2), (0, "non_finite", 12460, A2)},
    "equal_step_two_attempts": {(0, "non_finite", 12460, A1)},
    "equal_step_status_without_attempt": {(0, "non_finite", 12460, A1)},
    "equal_step_without_status": {(0, "non_finite", 12460, A1)},
    "thresholds_changed": {(0, "non_finite", 12460, A2)},
}


def place(found):
    return None if found is None else (found["attempt"], found["step"])


@pytest.fixture
def no_pyarrow(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)


# --- the freshness of one rank, one pure function ------------------------------------------------------------------

@pytest.mark.parametrize("look,expected", [
    (("current", (A2, 12480), (A2, 12480), False, True), (True, None, 0)),
    (("capture_stopped", (A2, 12480), (A2, 12480), False, True), (True, None, 0)),
    (("behind", (A2, 12460), (A2, 12480), False, True), (False, "records_newer", 20)),
    (("behind", (A1, 12480), (A2, 12480), False, True), (False, "earlier_attempt", None)),
    (("behind", (A1, 12500), (A2, 12480), False, True), (False, "earlier_attempt", None)),
    (("earlier_attempt", (A1, 12480), (A1, 12480), False, True), (False, "earlier_attempt", None)),
    (("current", (A2, 12480), (A2, 12480), False, False), (False, "thresholds_changed", None)),
    (("current", (A2, 12480), (A2, 12480), True, True), (False, "earlier_attempt", None)),
    (("behind", (A2, 12460), (A2, 12480), True, True), (False, "earlier_attempt", None)),
    (("missing", None, (A2, 12480), False, True), (False, "nothing_judged", None)),
    (("unreadable", None, (A2, 12480), False, True), (False, "nothing_judged", None)),
    (("unusable", (A2, 12480), (A2, 12480), False, True), (False, "nothing_judged", None)),
    (("nothing_stored", None, None, False, True), (False, "nothing_judged", None)),
], ids=["current", "stopped_at_its_place", "records_newer", "equal_step_other_attempt", "other_attempt_ahead",
        "status_earlier_attempt", "thresholds", "order_unreadable", "order_unreadable_behind", "missing", "unreadable",
        "unusable", "nothing_stored"])
def test_the_freshness_of_one_rank(look, expected):
    state, judged, stored, unreadable, match = look
    got = store_report._rank_freshness(
        state, None if judged is None else {"attempt": judged[0], "step": judged[1]},
        None if stored is None else {"attempt": stored[0], "step": stored[1]},
        order_unreadable=unreadable, thresholds_match=match)
    assert (got["current"], got["why"], got["unjudged_steps"]) == expected
    assert got["thresholds_match"] is match
    assert ("order_unreadable" in got) is unreadable and got.get("order_unreadable", True) is True


def test_a_place_of_another_type_is_never_the_same_place():
    got = store_report._rank_freshness("current", {"attempt": True, "step": 12480.0}, {"attempt": 1, "step": 12480},
                                       order_unreadable=False, thresholds_match=True)
    assert got["current"] is False


# --- the report of a store, by the default path ---------------------------------------------------------------------

@pytest.mark.parametrize("case", list(PLANTED))
def test_a_store_case_reads_as_planted(tmp_path, no_pyarrow, case):
    folder = make_case(tmp_path, case)
    report, changed = store_report._store_document(folder, generated_at_utc=NOW)
    assert changed == [] and rep._verify(report) == []
    assert report["snapshot"]["source_kind"] == "server_store_reports"
    ranks = {entry["rank"]: entry for entry in report["progress"]["ranks"]}
    for rank, (current, why, judged, stored, unjudged, unreadable) in PLANTED[case].items():
        entry = ranks[rank]
        assert (entry["current"], entry["why"], entry["unjudged_steps"]) == (current, why, unjudged), entry
        assert (place(entry["judged_place"]), place(entry["stored_place"])) == (judged, stored)
        assert entry.get("order_unreadable", False) is unreadable
    stale = sorted(rank for rank, planted in PLANTED[case].items() if not planted[0])
    fresh = report["progress"]["freshness"]
    assert fresh["current"] is (not stale)
    assert report["scope"]["ranks_stale_or_unjudged"] == stale
    if stale:
        assert report["progress"]["run_state"]["state"] in ("unknown", "unhealthy")
        assert report["progress"]["run_state"]["state"] != "healthy"
    claimed = {(i["rank"], i["kind"], i["step"], i["attempt"]) for i in report["incidents"]}
    assert all(PLANTED[case][rank][0] for rank, *_ in claimed), claimed
    if not stale:
        assert claimed == STORED_INCIDENTS.get(case, set())
    for entry in report["progress"]["ranks"]:
        if entry["current"] or entry["judged_place"] is None:
            assert "last_known" not in entry
        else:
            known = entry["last_known"]
            assert (known["attempt"], known["through_step"]) == place(entry["judged_place"])
            assert known["report_written_at_utc"].endswith("Z")
            assert {(entry["rank"], i["kind"], i["step"], i["attempt"]) for i in known["incidents"]} == {
                x for x in STORED_INCIDENTS.get(case, set()) if x[0] == entry["rank"]}
    rows_of = [r for r in report["coverage"]["degraded_required_checks"] if r.get("source") == "rank_states"
               or str(r.get("check", "")).startswith("rank ") or r.get("check") == "stale_judge"]
    assert rows_of == []
    recovery = [c for c in report["next_checks"] if c["group"] == "coverage_recovery"
                and c["action"].startswith("Judge rank ")]
    assert [c["action"].split()[2] for c in recovery] == [f"{n}'s" for n in stale]
    assert all("--recompute" in c["action"] for c in recovery)
    assert report["progress"]["compute_at_risk"]["available"] is False


def test_the_equal_step_of_another_attempt_keeps_the_earlier_finding_as_that_attempt_s(tmp_path, no_pyarrow):
    report, _ = store_report._store_document(make_case(tmp_path, "equal_step_two_attempts"), generated_at_utc=NOW)
    assert report["incidents"] == []
    [entry] = report["progress"]["ranks"]
    assert entry["last_known"]["incidents"][0]["attempt"] == A1
    assert entry["stored_place"]["attempt"] == A2
    assert "unjudged" in report["incidents_note"]


def test_an_incident_keeps_the_attempt_its_stored_report_gave_it(tmp_path, no_pyarrow):
    report, _ = store_report._store_document(make_case(tmp_path, "current"), generated_at_utc=NOW)
    attempts = {(i["kind"], i["step"]): i["attempt"] for i in report["incidents"]}
    assert attempts == {("repeated_steps", 12000): A2, ("non_finite", 12460): A2}


def _lr_rows(run, attempt, steps, rate):
    return [{"schema_version": 1, "run_id": run, "rank": 0, "attempt": attempt, "step": step, "ts": 1.0 + step,
             "lr": [rate(step)]} for step in steps]


def test_a_repeated_step_and_a_resume_kind_keep_their_own_attempts_from_a_store(tmp_path, no_pyarrow):
    # Attempt 1 writes steps 0 to 59 and step 50 twice; attempt 2 resumes at step 40 with its warmup started again,
    # and from step 40 on the steps are attempt 2's. The step written again is attempt 1's, and the warmup that
    # started again is attempt 2's; neither is said by the attempt that holds its step now.
    run = "run-resume"
    decay = lambda step: 1e-3 * min(1.0, (step + 1) / 20) * (0.999 ** max(0, step - 20))  # noqa: E731
    records = (_lr_rows(run, A1, [*range(0, 51), 50, *range(51, 60)], decay)
               + _lr_rows(run, A2, range(40, 60), lambda step: decay(step - 40)))
    folder = run_folder(tmp_path, run, [finished(0, A2, 59)])
    stored = stored_report(records, attempt=A2, last_step=59)
    rank_folder(folder, 0, [(A1, 0, 59), (A2, 40, 59)], stored, order=(A1, A2))
    report, _ = store_report._store_document(folder, generated_at_utc=NOW)
    got = {(i["kind"], i["step"]): i["attempt"] for i in report["incidents"]}
    assert got[("repeated_steps", 50)] == A1 and got[("resume_lr_change", 40)] == A2
    assert got == {(i["kind"], i["step"]): i["attempt"] for i in stored["incidents"]}
    assert rep._markdown(report).count("**Attempt:** ") == len(got)


def test_a_store_report_is_sealed_once_and_its_provenance_is_a_store_s(tmp_path, monkeypatch, no_pyarrow):
    sealed = []
    seal = rep._seal
    monkeypatch.setattr(rep, "_seal", lambda report: sealed.append(1) or seal(report))
    report, _ = store_report._store_document(make_case(tmp_path, "judged_behind"), generated_at_utc=NOW)
    assert len(sealed) == 1 and rep._verify(report, rep._markdown(report)) == []
    assert report["provenance"]["datasets"]["detail"] == "stored parts not opened"
    assert "not_in_saved_evidence" not in json.dumps(report) and "saved evidence" not in rep._markdown(report)


def test_the_default_path_opens_no_part(tmp_path, no_pyarrow):
    folder = make_case(tmp_path, "judged_behind")
    for part in folder.rglob("part-*.parquet"):
        part.write_bytes(b"not a parquet file")
    report, _ = store_report._store_document(folder, generated_at_utc=NOW)
    assert report["progress"]["ranks"][0]["why"] == "records_newer"


def test_a_rank_folder_is_reported_as_that_rank_alone(tmp_path, no_pyarrow):
    folder = make_case(tmp_path, "thresholds_changed")
    report, _ = store_report._store_document(folder / "rank=1", generated_at_utc=NOW)
    assert [e["rank"] for e in report["progress"]["ranks"]] == [1]
    assert report["scope"]["rank"] == 1 and report["scope"]["single_rank_disclaimer"]
    assert report["incidents"] == []


def test_a_store_root_and_a_folder_of_no_store_are_refused(tmp_path):
    folder = make_case(tmp_path, "current")
    with pytest.raises(rep._Refused, match="runs/<run_id>"):
        store_report._store_document(tmp_path / "store", generated_at_utc=NOW)
    assert store_report._store_target(tmp_path) is None
    assert store_report._store_target(folder) == (folder, None)
    assert store_report._store_target(folder / "rank=0") == (folder, 0)


@pytest.mark.parametrize("older", ["absent", "one", "this"])
def test_a_report_of_an_older_judge_is_read_as_it_is_and_its_revision_said(tmp_path, no_pyarrow, older):
    folder = make_case(tmp_path, "current")
    path = folder / "rank=0" / "incidents.json"
    stored = json.loads(path.read_text())
    assert stored["judge_revision"] in (JUDGE_REVISION, WITHOUT_BATCHES)
    if older == "absent":
        stored.pop("judge_revision")
    elif older == "one":
        stored["judge_revision"] = 1
    path.write_text(json.dumps(stored))
    report, _ = store_report._store_document(folder, generated_at_utc=NOW)
    [entry] = report["progress"]["ranks"]
    said = stored.get("judge_revision")
    assert entry["current"] is True and entry["judge_revision"] == said


def test_a_report_an_older_server_wrote_is_not_judged(tmp_path, no_pyarrow):
    folder = make_case(tmp_path, "current")
    path = folder / "rank=0" / "incidents.json"
    stored = json.loads(path.read_text())
    stored["checked"] = stored["checked"][:1]
    path.write_text(json.dumps(stored))
    report, _ = store_report._store_document(folder, generated_at_utc=NOW)
    [entry] = report["progress"]["ranks"]
    assert (entry["current"], entry["why"], entry["report_state"]) == (False, "nothing_judged", "unusable")
    assert report["incidents"] == []


def test_the_limitations_of_stored_reports_are_named(tmp_path, no_pyarrow):
    report, _ = store_report._store_document(make_case(tmp_path, "current"), generated_at_utc=NOW)
    named = {x["field"] for x in report["source_limitations"] if x["reason"] == "not_in_stored_reports"}
    assert {"evaluations", "attempts.superseded_rows", "compute_at_risk", "last_probe"} <= named
    assert "--recompute" in report["progress"]["compute_at_risk"]["reason"]


# --- the stamped reading --------------------------------------------------------------------------------------------

def _rewriting(monkeypatch, change, times):
    real = store_report._one_reading
    done = []

    def reading(*args, **kwargs):
        if len(done) < times:
            change()
        done.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(store_report, "_one_reading", reading)
    return done


@pytest.mark.parametrize("what", ["report", "order", "status", "manifest", "part", "rank_folder"])
def test_a_store_changed_during_both_readings_is_said(tmp_path, monkeypatch, no_pyarrow, what):
    folder = make_case(tmp_path, "judged_behind")
    n = [0]

    def change():
        n[0] += 1
        if what == "report":
            path = folder / "rank=0" / "incidents.json"
            path.write_text(path.read_text() + " " * n[0])
        elif what == "order":
            (folder / "rank=0" / "attempts.json").write_text(json.dumps({"attempts": [{"attempt": A2}]}) + " " * n[0])
        elif what == "status":
            path = folder / "watchdog.json"
            path.write_text(path.read_text() + " " * n[0])
        elif what == "manifest":
            path = folder / "run.json"
            path.write_text(path.read_text() + " " * n[0])
        elif what == "part":
            (folder / "rank=0" / f"attempt={A2}" / f"part-{12480 + n[0]}-{12480 + n[0]}.parquet").write_bytes(b"")
        else:
            (folder / f"rank={n[0]}").mkdir()

    done = _rewriting(monkeypatch, change, 2)
    report, changed = store_report._store_document(folder, generated_at_utc=NOW)
    expected = {"report": ["rank=0/incidents.json"], "order": ["rank=0/attempts.json"], "status": ["watchdog.json"],
                "manifest": ["run.json"], "part": [f"rank=0/attempt={A2}/part-12482-12482.parquet"],
                "rank_folder": ["rank=2"]}[what]
    assert len(done) == 2 and changed == expected
    assert report["snapshot"]["concurrent_modification_detected"] is True
    assert report["snapshot"]["changed_sources"] == expected
    assert not any(str(tmp_path) in name for name in changed)


def test_a_store_changed_once_is_read_again_and_not_said(tmp_path, monkeypatch, no_pyarrow):
    folder = make_case(tmp_path, "judged_behind")
    path = folder / "rank=0" / "incidents.json"
    done = _rewriting(monkeypatch, lambda: path.write_text(path.read_text() + " "), 1)
    report, changed = store_report._store_document(folder, generated_at_utc=NOW)
    assert len(done) == 2 and changed == []
    assert report["snapshot"]["concurrent_modification_detected"] is False


# --- --recompute ----------------------------------------------------------------------------------------------------

def _write_parts(folder, records_by_attempt):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from tensorquill.flight import _row, flight_schema

    for attempt, records in records_by_attempt:
        where = folder / f"attempt={attempt}"
        where.mkdir(parents=True, exist_ok=True)
        for part in where.glob("part-*.parquet"):
            part.unlink()
        steps = [r["step"] for r in records]
        pq.write_table(pa.Table.from_pylist([_row(r) for r in records], schema=flight_schema()),
                       where / f"part-{min(steps)}-{max(steps)}.parquet")


def test_recompute_judges_every_rank_from_its_parts_and_compares_on_common_steps(tmp_path):
    pytest.importorskip("pyarrow")
    folder = make_case(tmp_path, "judged_behind")
    run = folder.name
    _write_parts(folder / "rank=0", [(A2, rows(run, 0, A2, 12000, 12480, nan_at=12480))])
    report, changed = store_report._store_document(folder, generated_at_utc=NOW, recompute=True)
    assert changed == [] and report["snapshot"]["source_kind"] == "server_store_recomputed"
    [entry] = report["progress"]["ranks"]
    assert entry["current"] is True and place(entry["judged_place"]) == (A2, 12480)
    assert {(i["kind"], i["step"]) for i in report["incidents"]} == {("non_finite", 12480)}
    [compared] = report["recompute"]
    assert compared["rank"] == 0 and place(compared["compared_through"]) == (A2, 12460)
    assert compared["same"] == [] and compared["only_stored"] == [] and compared["only_recomputed"] == []
    assert compared["thresholds_match"] is True
    assert report["progress"]["compute_at_risk"]["available"] is True


def test_recompute_says_a_stored_report_judged_under_other_thresholds(tmp_path):
    pytest.importorskip("pyarrow")
    folder = make_case(tmp_path, "thresholds_changed")
    run = folder.name
    _write_parts(folder / "rank=0", [(A2, rows(run, 0, A2, 12000, 12480, nan_at=12460))])
    _write_parts(folder / "rank=1", [(A2, rows(run, 1, A2, 12000, 12480))])
    report, _ = store_report._store_document(folder, generated_at_utc=NOW, recompute=True)
    compared = {c["rank"]: c for c in report["recompute"]}
    assert compared[0]["thresholds_match"] is True and compared[1]["thresholds_match"] is False
    assert compared[0]["same"] == [{"kind": "non_finite", "step": 12460, "attempt": A2}]


def _three_starts(tmp_path, numbers, planted=()):
    """One rank started three times, its attempts numbered `numbers` in the order they ran (`attempts.json` says
    that order). The first runs steps 0 to 59 with a learning rate of 1e-4 at step 0 and 1e-3 after; the second
    resumes at 40 with 1e-4, the first rate again, and stops after 49; the third resumes at 40 with 1e-4 too and
    runs to 59. Read as the judge reads them, every attempt's rows: the second attempt's rate at 40 differs from
    the first attempt's at 40, one `resume_lr_change` at step 40 named in the second attempt; the third's equals the
    second's at 40, nothing. The stored report is judged so through the third attempt's step 59, with the incidents
    `planted` added to it alone. Every attempt's rows are real parts."""
    first, second, third = numbers
    run = "three-starts"

    def lr_rows(attempt, start, last, lr):
        return [{"schema_version": 1, "run_id": run, "rank": 0, "attempt": attempt, "step": step, "ts": 1.0 + step,
                 "grad_norm": 1.0, "lr": [1e-4 if step == 0 else lr]} for step in range(start, last + 1)]

    by_attempt = [(first, lr_rows(first, 0, 59, 1e-3)), (second, lr_rows(second, 40, 49, 1e-4)),
                  (third, lr_rows(third, 40, 59, 1e-4))]
    report = stored_report([r for _, rs in by_attempt for r in rs], attempt=third, last_step=59)
    report["incidents"] += [dict(i) for i in planted]
    folder = run_folder(tmp_path, run, [finished(0, third, 59)])
    rank_folder(folder, 0, [(a, rs[0]["step"], rs[-1]["step"]) for a, rs in by_attempt], report, order=numbers)
    _write_parts(folder / "rank=0", by_attempt)
    return folder


@pytest.mark.parametrize("numbers", [(A1, A2, A2 + 3_600_000), (A2 + 3_600_000, A2, A1)],
                         ids=["numbered_in_order", "numbered_against_order"])
def test_recompute_names_an_incident_of_a_rank_started_three_times_in_the_attempt_the_judge_named(tmp_path, numbers):
    pytest.importorskip("pyarrow")
    first, second, third = numbers
    folder = _three_starts(tmp_path, numbers)
    stored = json.loads((folder / "rank=0" / "incidents.json").read_text(encoding="utf-8"))
    assert [(i["kind"], i["step"], i["attempt"]) for i in stored["incidents"]] == [("resume_lr_change", 40, second)]
    report, _ = store_report._store_document(folder, generated_at_utc=NOW, recompute=True)
    assert [(i["kind"], i["step"], i["attempt"]) for i in report["incidents"]] == [("resume_lr_change", 40, second)]
    assert report["recompute"] == [{"rank": 0, "compared_through": {"attempt": third, "step": 59},
                                    "same": [{"kind": "resume_lr_change", "step": 40, "attempt": second}],
                                    "only_stored": [], "only_recomputed": [], "thresholds_match": True}]
    assert [(a["attempt"], a["first_step"], a["last_step"], a["status"], a.get("superseded_from_step"),
             a.get("superseded_rows")) for a in report["attempts"]] == [
        (first, 0, 59, "superseded_from_step", 40, 20), (second, 40, 49, "superseded_from_step", 40, 10),
        (third, 40, 59, "active", None, None)]
    [entry] = report["progress"]["ranks"]
    assert place(entry["judged_place"]) == place(entry["stored_place"]) == (third, 59)
    assert entry["current"] is True and entry["unjudged_steps"] == 0
    text = rep._markdown(report)
    assert "only stored: none · only judged here: none" in text


def test_recompute_still_lists_an_incident_the_stored_report_holds_alone(tmp_path):
    pytest.importorskip("pyarrow")
    folder = _three_starts(tmp_path, (A1, A2, A2 + 3_600_000),
                           planted=[{"kind": "non_finite", "class": "corruption", "step": 45, "attempt": A2}])
    report, _ = store_report._store_document(folder, generated_at_utc=NOW, recompute=True)
    [compared] = report["recompute"]
    assert compared["same"] == [{"kind": "resume_lr_change", "step": 40, "attempt": A2}]
    assert compared["only_stored"] == [{"kind": "non_finite", "step": 45, "attempt": A2}]
    assert compared["only_recomputed"] == []


def test_recompute_without_pyarrow_is_refused_before_anything_is_read(tmp_path, monkeypatch, no_pyarrow):
    folder = make_case(tmp_path, "current")
    monkeypatch.setattr(store_report, "_one_reading", lambda *a, **k: pytest.fail("read"))
    with pytest.raises(rep._Refused, match="reading Parquet parts needs pyarrow: pip install pyarrow"):
        store_report._store_document(folder, generated_at_utc=NOW, recompute=True)


def settled(tmp_path, run, by_rank, status_ranks=None, real=True):
    """A store whose every rank's stored report is current: `by_rank` maps a rank to its records, judged into its
    stored report through its newest row and written as real parts of their attempts (empty ones unless `real`)."""
    world = len(status_ranks or by_rank)
    newest = {n: records[-1] for n, records in by_rank.items()}
    folder = run_folder(tmp_path, run, status_ranks or [finished(n, r["attempt"], r["step"]) for n, r in newest.items()],
                        world_size=world)
    for n, records in by_rank.items():
        attempts = list(dict.fromkeys(r["attempt"] for r in records))
        (folder / f"rank={n}").mkdir()
        spans = [(a, min(r["step"] for r in records if r["attempt"] == a),
                  max(r["step"] for r in records if r["attempt"] == a)) for a in attempts]
        rank_folder(folder, n, [] if real else spans,
                    stored_report(records, attempt=newest[n]["attempt"], last_step=newest[n]["step"]), order=attempts)
        if real:
            _write_parts(folder / f"rank={n}", [(a, [r for r in records if r["attempt"] == a]) for a in attempts])
    return folder


def codes(report):
    return [reason["code"] for reason in report["progress"]["run_state"]["reasons"]]


def test_recompute_says_no_step_is_unjudged_of_the_steps_it_judged(tmp_path):
    pytest.importorskip("pyarrow")
    run = "run-restart"
    folder = settled(tmp_path, run, {0: rows(run, 0, A1, 0, 59, every=1) + rows(run, 0, A2, 40, 79, every=1)})
    for where in (folder, folder / "rank=0"):
        stored, _ = store_report._store_document(where, generated_at_utc=NOW)
        again, _ = store_report._store_document(where, generated_at_utc=NOW, recompute=True)
        assert "no_steps" not in codes(again) and "no_steps" not in codes(stored)
        assert again["progress"]["run_state"] == stored["progress"]["run_state"]


def test_recompute_compares_every_incident_of_every_attempt_through_the_stored_place(tmp_path):
    pytest.importorskip("pyarrow")
    run = "run-two-incidents"
    decay = lambda step: 1e-3 * min(1.0, (step + 1) / 20) * (0.999 ** max(0, step - 20))  # noqa: E731
    records = ([{**r, "lr": [decay(r["step"])]} for r in rows(run, 0, A1, 0, 59, nan_at=25, every=1)]
               + [{**r, "lr": [decay(r["step"] - 40)]} for r in rows(run, 0, A2, 40, 79, every=1)])
    folder = settled(tmp_path, run, {0: records})
    both = [{"kind": "non_finite", "step": 25, "attempt": A1}, {"kind": "resume_lr_change", "step": 40, "attempt": A2}]
    report, _ = store_report._store_document(folder, generated_at_utc=NOW, recompute=True)
    [compared] = report["recompute"]
    assert sorted(compared["same"], key=lambda k: k["step"]) == both
    assert compared["only_stored"] == [] and compared["only_recomputed"] == []
    path = folder / "rank=0" / "incidents.json"
    stored = json.loads(path.read_text())
    stored["incidents"] = [i for i in stored["incidents"] if i.get("step") != 25]
    path.write_text(json.dumps(stored))
    report, _ = store_report._store_document(folder, generated_at_utc=NOW, recompute=True)
    [compared] = report["recompute"]
    assert compared["only_recomputed"] == both[:1] and both[1] in compared["same"]
    assert f"only judged here: `non_finite` at step `25` of attempt `{A1}`" in rep._markdown(report)


def test_a_rank_the_store_holds_is_not_missing_and_a_judgment_behind_is_not_no_step(tmp_path, no_pyarrow):
    report, _ = store_report._store_document(make_case(tmp_path, "judged_behind"), generated_at_utc=NOW)
    assert report["scope"]["ranks_missing"] == [] and report["scope"]["ranks_stale_or_unjudged"] == [0]
    assert "no_steps" not in codes(report) and report["progress"]["run_state"]["state"] == "unknown"
    [behind] = [r for r in report["progress"]["run_state"]["reasons"] if r["code"] == "report_not_current"]
    assert behind["detail"] == (f"the stored judgment is behind the records: rank 0's stored report reaches attempt {A2},"
                                f" step 12460, its stored records attempt {A2}, step 12480")
    report, _ = store_report._store_document(make_case(tmp_path / "none", "missing_report"), generated_at_utc=NOW)
    assert "no_steps" in codes(report) and report["scope"]["ranks_missing"] == []



def two_whys(root: Path) -> Path:
    """Rank 0 judged behind its records in one attempt; rank 1 judged at the same step of an earlier attempt."""
    run = "run-two-whys"
    folder = run_folder(root, run, [finished(0, A2, 12480), finished(1, A2, 12480)], world_size=2)
    rank_folder(folder, 0, [(A2, 12000, 12460), (A2, 12461, 12480)],
                stored_report(rows(run, 0, A2, 12000, 12460), attempt=A2, last_step=12460), order=(A2,))
    rank_folder(folder, 1, [(A1, 12000, 12480), (A2, 12000, 12480)],
                stored_report(rows(run, 1, A1, 12000, 12480), attempt=A1, last_step=12480), order=(A1, A2))
    return folder


@pytest.mark.parametrize("case, said", [
    ("judged_behind", [f"the stored judgment is behind the records: rank 0's stored report reaches attempt {A2}, step"
                       f" 12460, its stored records attempt {A2}, step 12480"]),
    ("unreadable_order", ["the stored judgment is not current (earlier_attempt; its order of attempts could not be"
                          f" read): rank 0's stored report reaches attempt {A2}, step 12480, its stored records attempt"
                          f" {A2}, step 12480"]),
    ("earlier_attempt_by_status", [f"the stored judgment is not current (earlier_attempt): rank 0's stored report"
                                   f" reaches attempt {A1}, step 12480, its stored records attempt {A1}, step 12480"]),
    ("thresholds_changed", [f"the stored judgment is not current (thresholds_changed): rank {n}'s stored report reaches"
                            f" attempt {A2}, step 12480, its stored records attempt {A2}, step 12480" for n in (0, 1)]),
    ("two_whys", [f"the stored judgment is behind the records: rank 0's stored report reaches attempt {A2}, step 12460,"
                  f" its stored records attempt {A2}, step 12480",
                  f"the stored judgment is not current (earlier_attempt): rank 1's stored report reaches attempt {A1},"
                  f" step 12480, its stored records attempt {A2}, step 12480"]),
], ids=["judged_behind", "unreadable_order", "earlier_attempt_by_status", "thresholds_changed", "two_whys"])
def test_a_judgment_not_current_is_said_behind_the_records_only_when_it_is(tmp_path, no_pyarrow, case, said):
    folder = two_whys(tmp_path) if case == "two_whys" else make_case(tmp_path, case)
    report, _ = store_report._store_document(folder, generated_at_utc=NOW)
    [reason] = [r for r in report["progress"]["run_state"]["reasons"] if r["code"] == "report_not_current"]
    assert reason["detail"] == "; ".join(said)
    whys = {r["rank"]: r["why"] for r in report["progress"]["ranks"]}
    assert ("behind the records" in reason["detail"]) is ("records_newer" in whys.values())


def _said(state):
    return [(r["code"], r["detail"]) for r in state["reasons"]]


def _fresh(block):
    return tuple(block[k] for k in ("current", "why", "judged_to_step", "records_to_step", "unjudged_steps"))


@pytest.mark.parametrize("case", ["judged_behind", "missing_report"])
def test_every_reader_of_a_store_says_how_far_its_stored_judgment_reaches_as_its_report_does(tmp_path, no_pyarrow,
                                                                                            case):
    from tensorquill import mcp_source, mcp_status
    from tensorquill.evidence import all_ranks_evidence, watch
    from tensorquill.evidence_status import run_state_line

    folder = make_case(tmp_path, case)
    report, _ = store_report._store_document(folder, generated_at_utc=NOW)
    # What `tensorquill <run> --rank all` prints and saves, the public look, the report of the saved evidence and
    # the MCP server's status of every rank.
    saved = json.loads(watch(folder, tmp_path / "all.json", interval=0.0, polls=1, rank="all").read_text())
    view = all_ranks_evidence(folder)
    of_saved = rep._summary(saved, generated_at_utc=NOW)
    status = mcp_status.get_all_ranks_status(mcp_source.Source(folder), {})
    said = _said(report["progress"]["run_state"])
    for state in (saved["run_state"], view["run_state"], of_saved["progress"]["run_state"], status["run_state"]):
        assert _said(state) == said
    fresh = _fresh(report["progress"]["freshness"])
    assert _fresh(of_saved["progress"]["freshness"]) == _fresh(status["freshness"]) == fresh
    told = [x for x in rep._markdown(of_saved).splitlines() if x.startswith(("- **Run state", "  - `", "- **Fresh"))]
    lines = [run_state_line(saved), run_state_line(view), "\n".join(told),
             json.dumps([status["run_state"], status["freshness"]])]
    words = ("no step has been judged yet", "nothing judged yet", "nothing_judged", "no step judged")
    if case == "judged_behind":
        assert [code for code, _ in said] == ["report_not_current", "ranks_unknown"]
        assert fresh == (False, "records_newer", 12460, 12480, 20)
        assert all(word not in line for word in words for line in lines)
        assert run_state_line(saved).endswith("; as of step 12460; records reach step 12480")
    else:
        assert [code for code, _ in said] == ["no_steps", "ranks_unknown"]
        assert fresh == (False, "nothing_judged", None, 12480, None)
        assert all(word in line for word in words[:2] for line in lines[:2])
        assert "no step judged" in lines[2] and "nothing_judged" in lines[3]


@pytest.mark.parametrize("case", [c for c in PLANTED if not all(rank[0] for rank in PLANTED[c].values())])
def test_the_report_of_saved_evidence_of_every_rank_says_the_store_s_freshness(tmp_path, no_pyarrow, case):
    from tensorquill.evidence import watch

    folder = make_case(tmp_path, case)
    report, _ = store_report._store_document(folder, generated_at_utc=NOW)
    saved = json.loads(watch(folder, tmp_path / "all.json", interval=0.0, polls=1, rank="all").read_text())
    stored, of_saved = report["progress"]["freshness"], rep._summary(saved, generated_at_utc=NOW)["progress"]["freshness"]
    assert (of_saved["current"], of_saved["why"]) == (stored["current"], stored["why"])
    if len(PLANTED[case]) == 1:
        assert (of_saved["records_to_step"], of_saved["unjudged_steps"]) == (stored["records_to_step"],
                                                                              stored["unjudged_steps"])


@pytest.mark.parametrize("case", ["equal_step_status_without_attempt", "equal_step_without_status"])
def test_an_equal_step_of_an_earlier_attempt_gives_no_finding_also_where_the_status_names_no_attempt(
        tmp_path, no_pyarrow, case):
    report, _ = store_report._store_document(make_case(tmp_path, case), generated_at_utc=NOW)
    assert report["incidents"] == [] and report["scope"]["ranks_covered"] == []
    assert report["progress"]["run_state"]["state"] == "unknown"

def test_a_rank_s_folder_reports_that_rank_alone_by_both_readings(tmp_path):
    pytest.importorskip("pyarrow")
    run = "run-two-ranks"
    folder = settled(tmp_path, run, {0: rows(run, 0, A2, 0, 59, every=1),
                                     1: rows(run, 1, A2, 0, 59, nan_at=25, every=1)})
    for rank in (0, 1):
        stored, _ = store_report._store_document(folder / f"rank={rank}", generated_at_utc=NOW)
        again, _ = store_report._store_document(folder / f"rank={rank}", generated_at_utc=NOW, recompute=True)
        for report in (stored, again):
            assert report["scope"]["ranks_covered"] == [rank] and report["scope"]["rank"] == rank
            assert {i["rank"] for i in report["incidents"]} <= {rank}
            assert ("incidents" in codes(report)) is (rank == 1)
        assert stored["scope"] == again["scope"]
        assert stored["progress"]["run_state"] == again["progress"]["run_state"]
        assert stored["progress"]["freshness"]["current"] is again["progress"]["freshness"]["current"] is True
        assert ([(i["kind"], i["step"], i["rank"], i["attempt"]) for i in stored["incidents"]]
                == [(i["kind"], i["step"], i["rank"], i["attempt"]) for i in again["incidents"]])



def test_a_rank_s_folder_keeps_the_status_s_reasons_about_another_rank(tmp_path, no_pyarrow):
    run = "run-other-rank"
    stopped = {"rank": 1, "state": "lost", "attempt": A2, "last_step": 12480,
               "capture_stopped": {"reason": "sink_error", "step": 12480}}
    folder = run_folder(tmp_path / "stopped", run, [finished(0, A2, 12480), stopped], world_size=2)
    for n in (0, 1):
        rank_folder(folder, n, [(A2, 12000, 12480)],
                    stored_report(rows(run, n, A2, 12000, 12480), attempt=A2, last_step=12480), order=(A2,))
    report, _ = store_report._store_document(folder / "rank=0", generated_at_utc=NOW)
    state = report["progress"]["run_state"]
    assert state["state"] == "unknown" and report["incidents"] == [] and report["progress"]["capture_stopped"] == []
    [stop] = [r for r in state["reasons"] if r["code"] == "capture_stopped"]
    assert "(rank 1: sink_error" in stop["detail"]
    assert report["scope"]["single_rank_disclaimer"] == (
        "This report covers rank 0 alone; the run has 2 ranks, and no other rank's evidence is in it.")
    assert report["scope"]["single_rank_disclaimer"] in rep._markdown(report)
    folder = run_folder(tmp_path / "incident", run, [finished(0, A2, 12480), finished(1, A2, 12480)], world_size=2)
    for n in (0, 1):
        rank_folder(folder, n, [(A2, 12000, 12480)], stored_report(
            rows(run, n, A2, 12000, 12480, nan_at=12460 if n else None), attempt=A2, last_step=12480), order=(A2,))
    report, _ = store_report._store_document(folder / "rank=0", generated_at_utc=NOW)
    assert report["progress"]["run_state"]["state"] == "healthy" and report["incidents"] == []
    report, _ = store_report._store_document(folder, generated_at_utc=NOW)
    assert report["progress"]["run_state"]["state"] == "unhealthy"


def test_a_rank_s_folder_lists_the_status_s_own_incident_about_another_rank_by_both_readings(tmp_path):
    # The server writes such an incident into its status while a rank is silent; the recomputed reading needs pyarrow.
    run = "run-status-incident"
    real = importlib.util.find_spec("pyarrow") is not None
    folder = settled(tmp_path, run, {n: rows(run, n, A2, 0, 59, every=1) for n in (0, 1)}, real=real)
    status = json.loads((folder / "watchdog.json").read_text())
    status["incidents"] = [{"kind": "rank_silent", "severity": "critical", "step": 4, "rank": 1, "silent_seconds": 950.0}]
    (folder / "watchdog.json").write_text(json.dumps(status), encoding="utf-8")
    for recompute in (False, True) if real else (False,):
        report, _ = store_report._store_document(folder / "rank=0", generated_at_utc=NOW, recompute=recompute)
        assert [(i["kind"], i["step"]) for i in report["incidents"]] == [("rank_silent", 4)]
        assert report["scope"]["ranks_covered"] == [0] and "observations" in codes(report)
        assert report["scope"]["single_rank_disclaimer"] in rep._markdown(report)


def test_a_rank_s_folder_reads_another_rank_s_folder_for_its_thresholds_alone(tmp_path, no_pyarrow):
    folder = make_case(tmp_path / "thresholds", "thresholds_changed")
    report, _ = store_report._store_document(folder / "rank=0", generated_at_utc=NOW)
    [place] = report["progress"]["ranks"]
    assert (place["rank"], place["current"], place["why"], place["thresholds_match"]) == (0, False, "thresholds_changed", False)
    assert report["scope"]["ranks_covered"] == [] and report["progress"]["freshness"]["why"] == "thresholds_changed"
    run = "run-other-behind"
    folder = run_folder(tmp_path / "behind", run, [finished(0, A2, 12480), finished(1, A2, 12480)], world_size=2)
    rank_folder(folder, 0, [(A2, 12000, 12480)], stored_report(rows(run, 0, A2, 12000, 12480), attempt=A2,
                                                                last_step=12480), order=(A2,))
    rank_folder(folder, 1, [(A2, 12000, 12460), (A2, 12461, 12480)], stored_report(
        rows(run, 1, A2, 12000, 12460, nan_at=12440), attempt=A2, last_step=12460), order=(A2,))
    report, _ = store_report._store_document(folder / "rank=0", generated_at_utc=NOW)
    assert report["progress"]["freshness"]["current"] is True and report["incidents"] == []
    assert not any("rank 1" in r["detail"] or "(1)" in r["detail"] for r in report["progress"]["run_state"]["reasons"])
    assert {"ranks_unknown", "report_not_current", "incidents"}.isdisjoint(codes(report))
    report, _ = store_report._store_document(folder, generated_at_utc=NOW)
    assert report["scope"]["ranks_stale_or_unjudged"] == [1] and "ranks_unknown" in codes(report)

def test_a_stored_text_other_than_the_one_the_reader_read_is_not_used(tmp_path, monkeypatch, no_pyarrow):
    # The report is rewritten in place after the reader's look, with its size and time kept, so that no stamp moves:
    # only the reading's check of the text against what the reader read can tell.
    folder = make_case(tmp_path, "current")
    path = folder / "rank=0" / "incidents.json"
    text = path.read_text()
    other = text.replace(str(A2), str(A2 + 1))
    assert len(other) == len(text) and other != text
    looked = store_report._ev_all_ranks._look_at_ranks

    def look_then_rewrite(*args, **kwargs):
        found = looked(*args, **kwargs)
        stamp = os.stat(path)
        with open(path, "r+", encoding="utf-8") as handle:
            handle.write(other)
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        return found

    monkeypatch.setattr(store_report._ev_all_ranks, "_look_at_ranks", look_then_rewrite)
    report, changed = store_report._store_document(folder, generated_at_utc=NOW)
    [entry] = report["progress"]["ranks"]
    assert entry["judge_revision"] is None and entry["report_written_at_utc"] is None
    assert A2 + 1 not in {i["attempt"] for i in report["incidents"]}


def _no_rank_folder(root, how):
    folder = run_folder(root, "run-nothing", [finished(0, A2, 12480)])
    if how == "loop":
        os.symlink(folder / "rank=9", folder / "rank=9")
    return folder


@pytest.mark.parametrize("how", ["mixed", "status_alone", "loop"])
@pytest.mark.parametrize("recompute", [False, True], ids=["default", "recompute"])
def test_freshness_is_never_current_while_a_rank_has_nothing_stored(tmp_path, how, recompute):
    if recompute:
        pytest.importorskip("pyarrow")
    if how == "mixed":
        run = "run-mixed"
        folder = settled(tmp_path, run, {0: rows(run, 0, A2, 12000, 12480)}, status_ranks=[
            finished(0, A2, 12480), {"rank": 1, "state": "running", "attempt": A2, "last_step": 12480}], real=recompute)
    else:
        folder = _no_rank_folder(tmp_path, how)
    report, _ = store_report._store_document(folder, generated_at_utc=NOW, recompute=recompute)
    fresh = report["progress"]["freshness"]
    assert (fresh["current"], fresh["why"], fresh["unjudged_steps"]) == (False, "nothing_judged", None)
    nothing = [r["rank"] for r in report["progress"]["ranks"] if r["report_state"] == "nothing_stored"]
    assert nothing == ([1] if how == "mixed" else [0])
    assert report["scope"]["ranks_missing"] == nothing
    assert set(nothing) <= set(report["scope"]["ranks_stale_or_unjudged"])
    text = rep._markdown(report)
    assert "**Freshness:** Not current (`nothing_judged`)" in text and "unjudged steps none counted" in text
    if not recompute and how == "mixed":
        assert "ranks not current: `[1]`" in text


# --- a store the real server wrote ----------------------------------------------------------------------------------

def _every_file(root):
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


def test_a_store_the_real_server_wrote_and_left_reads_by_both_paths_and_is_not_changed(tmp_path):
    pytest.importorskip("pyarrow")
    import _store_server as served

    if not served.BINARY:
        pytest.skip("tensorquill-server is not built")
    store, state = tmp_path / "store", tmp_path / "state"
    run, first = "r", list(range(1, 31))
    with served.Server(store, state, judge=True) as server:
        served.put(server.endpoint, run, 0, first, attempt=1)
        served.until(lambda: len(served.stored(store, run)) == 30, 30)
        judged = [{"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": s, "grad_norm": 1.0}
                  for s in first]
        report = stored_report(judged, attempt=1, last_step=30)
        assert served.judge_put(server, run, 0, report) == 204
        served.put(server.endpoint, run, 0, list(range(20, 31)), attempt=2)
        served.until(lambda: len(served.stored(store, run)) == 41, 30)
        served.until(lambda: (store / "runs" / run / "watchdog.json").exists(), 30)
    before = _every_file(store)
    folder = store / "runs" / run
    stored, _ = store_report._store_document(folder, generated_at_utc=NOW)
    [entry] = stored["progress"]["ranks"]
    assert (entry["current"], entry["why"]) == (False, "earlier_attempt")
    assert (place(entry["judged_place"]), place(entry["stored_place"])) == ((1, 30), (2, 30))
    assert entry["attempt_order"] == "first_seen"
    again, _ = store_report._store_document(folder, generated_at_utc=NOW, recompute=True)
    [entry] = again["progress"]["ranks"]
    assert entry["current"] is True and place(entry["judged_place"]) == (2, 30)
    sums = checksums(store)
    for extra, out in (([], tmp_path / "default"), (["--recompute"], tmp_path / "recomputed")):
        out.mkdir()
        done = command([folder, *extra, "-o", out], tmp_path, pyarrow=bool(extra))
        assert done.returncode == 0, done.stderr
        assert written(out, run)[0]["progress"]["ranks"][0]["current"] is bool(extra)
    assert checksums(store) == sums
    assert _every_file(store) == before
    assert os.listdir(store) and rep._verify(stored) == [] and rep._verify(again) == []


def test_the_report_of_records_and_of_their_stored_judgment_say_the_same_of_each_incident(tmp_path):
    """Steps 1 to 30 of rank 0 sent to the real server with the gradient norm not finite at step 20, judged into the
    stored report as the judge judges them, and the same records written to a records file: the report of the
    store's run folder and the report of the records file give the incident, `non_finite` (proven on a GPU run in
    the table), the same `proven` and the same sentence."""
    pa = pytest.importorskip("pyarrow")
    import _store_server as served

    from tensorquill import sink

    if not served.BINARY:
        pytest.skip("tensorquill-server is not built")
    store, state, run, steps = tmp_path / "store", tmp_path / "state", "said", list(range(1, 31))
    records = [{"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": s,
                "grad_norm": math.nan if s == 20 else 1.0} for s in steps]

    def nan_at_20(batch):
        where = batch.schema.get_field_index("grad_norm")
        return batch.set_column(where, "grad_norm", pa.array([r["grad_norm"] for r in records],
                                                             type=batch.schema.field(where).type))

    with served.Server(store, state, judge=True) as server:
        served.put(server.endpoint, run, 0, steps, attempt=1, change=nan_at_20)
        served.until(lambda: len(served.stored(store, run)) == 30, 30)
        assert served.judge_put(server, run, 0, stored_report(records, attempt=1, last_step=30)) == 204
        served.until(lambda: (store / "runs" / run / "watchdog.json").exists(), 30)
    from_store, _ = store_report._store_document(store / "runs" / run, generated_at_utc=NOW)
    writer = sink.JsonlSink(tmp_path / f"{run}.rank0.jsonl")
    writer.write(records)
    writer.close()
    from_records, _ = rep._rank_file_report(tmp_path / f"{run}.rank0.jsonl", generated_at_utc=NOW)
    said = [(e["kind"], e["step"], e["attempt"], e["proven"], e["sentence"]) for e in from_store["incidents"]]
    assert [s[:4] for s in said] == [("non_finite", 20, 1, "gpu")] and isinstance(said[0][4], str)
    assert [(e["kind"], e["step"], e["attempt"], e["proven"], e["sentence"]) for e in from_records["incidents"]] == said
    sentence_line = f"- **Sentence:** {rep._md(said[0][4])}"
    assert sentence_line in rep._markdown(from_store) and sentence_line in rep._markdown(from_records)


def test_a_stored_sentence_tells_private_names_by_the_sanitizer_s_mark_in_every_reader(tmp_path):
    """Steps 1 to 30 of rank 0 sent to the real server, judged into the stored report from records whose layer
    `../zqmadeup-secret/blk` and whose loss term `x`, a tab and `/home/zqmadeup/a` are not finite at step 20: the
    sentence the judge stores, as the store's incidents.json, the server's incidents over HTTP and the report of the
    store's run folder give it, has each name cleaned before the line was made, the layer whole, the loss term from
    its path on. MCP's `list_incidents` gives no other sentence, and the report holds the private part nowhere; the
    stored incident keeps the names as the judge read them."""
    pytest.importorskip("pyarrow")
    import _store_server as served

    from tensorquill import mcp_server

    if not served.BINARY:
        pytest.skip("tensorquill-server is not built")
    store, state, run, steps = tmp_path / "store", tmp_path / "state", "named", list(range(1, 31))
    nan = {"layers": {"../zqmadeup-secret/blk": {"mean": math.nan, "std": 1.0, "abs_max": 2.0}},
           "training_loss": {"name": "x\t/home/zqmadeup/a", "value": math.nan, "contributions": 1}}
    records = [{"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": s, "grad_norm": 1.0,
                **(nan if s == 20 else {})} for s in steps]
    expected = ("NaN or Inf at step 20 in training loss x\\t<redacted:private_path> = nan,"
                " layers <redacted:private_path>")
    def sentences(found):
        if isinstance(found, dict):
            return ([found["sentence"]] if "sentence" in found else []) + [s for v in found.values() for s in sentences(v)]
        return [s for v in found for s in sentences(v)] if isinstance(found, list) else []

    with served.Server(store, state, judge=True) as server:
        served.put(server.endpoint, run, 0, steps, attempt=1)
        served.until(lambda: len(served.stored(store, run)) == 30, 30)
        assert served.judge_put(server, run, 0, stored_report(records, attempt=1, last_step=30)) == 204
        served.until(lambda: (store / "runs" / run / "watchdog.json").exists(), 30)
        served.until(lambda: sentences(served.get(server, f"/v1/runs/{run}/incidents")[1]), 30)
        code, over_http = served.get(server, f"/v1/runs/{run}/incidents")
        assert code == 200
    stored = json.loads((store / "runs" / run / "rank=0" / "incidents.json").read_text(encoding="utf-8"))
    listed = mcp_server.list_incidents(mcp_server.Source(store / "runs" / run), {})
    from_store, _ = store_report._store_document(store / "runs" / run, generated_at_utc=NOW)

    said = {"incidents.json": stored, "http": over_http, "report": from_store["incidents"]}
    assert {where: sentences(found) for where, found in said.items()} == {where: [expected] for where in said}
    assert set(sentences(listed)) <= {expected}
    assert "zqmadeup" not in json.dumps(from_store, ensure_ascii=False) + rep._markdown(from_store)
    assert f"- **Sentence:** {rep._md(expected)}" in rep._markdown(from_store)


@pytest.mark.parametrize("written,said", [(1_766_670_000_000, "2025-12-25T13:40:00Z"), (10**30, None), ("soon", None)])
def test_the_status_time_is_said_only_when_it_is_a_time(tmp_path, no_pyarrow, written, said):
    folder = make_case(tmp_path, "judged_behind")
    status = json.loads((folder / "watchdog.json").read_text())
    (folder / "watchdog.json").write_text(json.dumps({**status, "written_at_ms": written}))
    report, _ = store_report._store_document(folder, generated_at_utc=NOW)
    assert report["progress"]["freshness"]["status_written_at_utc"] == said


# --- the command ----------------------------------------------------------------------------------------------------

SRC = str(Path(rep.__file__).resolve().parents[1])
NO_PYARROW_HERE = """
class _NoPyarrow:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] == "pyarrow":
            sys.stderr.write("pyarrow was asked for\\n")
            raise ImportError("pyarrow is not installed here")
sys.meta_path.insert(0, _NoPyarrow())
"""
ENTRY = {"console": "from tensorquill.evidence import main\nsys.argv = ['tensorquill', 'report', *sys.argv[1:]]\nmain()",
         "module": "import runpy\nsys.argv = ['tensorquill', 'report', *sys.argv[1:]]\n"
                   "runpy.run_module('tensorquill', run_name='__main__', alter_sys=True)"}


def command(args, cwd, entry="module", pyarrow=False):
    """`tensorquill report` (`console`) or `python -m tensorquill report` (`module`) in a child process, in which
    pyarrow cannot be imported unless `pyarrow`: an import of it is written to the child's stderr."""
    code = "import sys\n" + ("" if pyarrow else NO_PYARROW_HERE) + ENTRY[entry]
    env = {**os.environ, "PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], cwd=cwd, env=env, capture_output=True,
                          text=True, timeout=120)


def checksums(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "folder"
            for p in sorted(Path(root).rglob("*"))}


def written(out, run):
    data, text = (out / f"{run}.report.json").read_bytes(), (out / f"{run}.report.md").read_bytes()
    assert rep._check_published(data, text) == []
    return json.loads(data), text.decode("utf-8")


@pytest.mark.parametrize("entry", ["console", "module"])
def test_the_command_reports_a_run_of_a_store_without_pyarrow_and_leaves_the_store_as_it_was(tmp_path, entry):
    folder = make_case(tmp_path, "judged_behind")
    before = checksums(tmp_path / "store")
    (tmp_path / "out").mkdir()
    done = command([folder.relative_to(tmp_path), "-o", "out/"], tmp_path, entry)
    assert done.returncode == 0, done.stderr
    assert "pyarrow was asked for" not in done.stderr and checksums(tmp_path / "store") == before
    report, text = written(tmp_path / "out", folder.name)
    assert report["snapshot"]["source_kind"] == "server_store_reports"
    [rank] = report["progress"]["ranks"]
    assert (rank["current"], rank["why"], rank["unjudged_steps"]) == (False, "records_newer", 20)
    assert f"**Source:** the judge's reports in a tensorquill-server store, run `{folder.name}`," in text
    line = next(x for x in text.splitlines() if x.startswith("- **Rank** `0`: `behind`"))
    assert (f" · not current (`records_newer`) · stored through attempt `{A2}`, step `12480` · judged through attempt"
            f" `{A2}`, step `12460` · unjudged steps `20`") in line
    assert f"  - **Last known:** judged through attempt `{A2}`, step `12460`; report written at `" in text


def test_the_command_reports_one_rank_s_folder_of_a_store(tmp_path):
    folder = make_case(tmp_path, "thresholds_changed")
    (tmp_path / "out").mkdir()
    done = command([folder / "rank=1", "-o", tmp_path / "out"], tmp_path)
    assert done.returncode == 0, done.stderr
    report, text = written(tmp_path / "out", f"{folder.name}.rank1")
    assert [r["rank"] for r in report["progress"]["ranks"]] == [1] and report["scope"]["rank"] == 1
    assert [r["rank"] for r in report["scope"]["rank_states"]] == [1]
    assert "- **Single rank:** `This report covers rank 1 alone" in text


@pytest.mark.parametrize("case, rank, world", [("thresholds_changed", 1, 2), ("current", 0, 1), ("current", 0, None)],
                         ids=["two_ranks", "one_rank", "size_unknown"])
@pytest.mark.parametrize("where", ["default", "folder", "prefix", "one_file"])
def test_a_rank_s_folder_of_a_store_carries_the_rank_in_the_report_s_name(tmp_path, case, rank, world, where):
    """A rank's folder is always reported as that rank alone, also in a job of one rank, and named so. `-o` names
    the files as given; a folder given with `-o` takes the default name."""
    folder = make_case(tmp_path, case)
    if world is None:
        for name in ("run.json", "watchdog.json"):
            document = json.loads((folder / name).read_text(encoding="utf-8"))
            del document["world_size"]
            (folder / name).write_text(json.dumps(document), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    given = {"default": [], "folder": ["-o", out], "prefix": ["-o", out / "x"],
             "one_file": ["-o", out / "y.report.md"]}[where]
    done = command([folder / f"rank={rank}", *given], out)
    assert done.returncode == 0, done.stderr
    expected = {"prefix": "x", "one_file": "y"}.get(where, f"{folder.name}.rank{rank}")
    assert names(out) == [f"{expected}.report.json", f"{expected}.report.md"]
    assert [Path(line).name for line in done.stdout.splitlines()] == names(out)
    if where in ("default", "folder"):
        tied(out)


def test_two_ranks_folders_and_the_run_s_folder_are_reported_side_by_side(tmp_path):
    folder = make_case(tmp_path, "thresholds_changed")
    out = tmp_path / "out"
    out.mkdir()
    for given in (folder / "rank=0", folder / "rank=1", folder):
        done = command([given], out)
        assert done.returncode == 0, done.stderr
    assert tied(out) == sorted(f"{folder.name}{rank}.report.{kind}" for rank in ("", ".rank0", ".rank1")
                               for kind in ("json", "md"))
    before = checksums(out)
    again = command([folder / "rank=1"], out)
    assert again.returncode == 2 and "--overwrite" in again.stderr, again.stderr
    assert checksums(out) == before
    assert command([folder / "rank=1", "--overwrite"], out).returncode == 0


def test_the_command_recomputes_a_store_and_leaves_it_as_it_was(tmp_path):
    pytest.importorskip("pyarrow")
    folder = make_case(tmp_path, "judged_behind")
    _write_parts(folder / "rank=0", [(A2, rows(folder.name, 0, A2, 12000, 12480, nan_at=12480))])
    before = checksums(tmp_path / "store")
    (tmp_path / "out").mkdir()
    done = command([folder, "--recompute", "-o", tmp_path / "out"], tmp_path, "console", pyarrow=True)
    assert done.returncode == 0, done.stderr
    assert checksums(tmp_path / "store") == before
    report, text = written(tmp_path / "out", folder.name)
    assert report["snapshot"]["source_kind"] == "server_store_recomputed"
    assert [c["rank"] for c in report["recompute"]] == [0]
    assert f"**Source:** the parts of run `{folder.name}` in a tensorquill-server store, every rank judged here" in text
    assert (f"- **Compared with the stored report:** rank `0`, through attempt `{A2}`, step `12460`: `0` in both · only"
            " stored: none · only judged here: none · thresholds match: yes") in text


def test_the_command_refuses_with_the_folder_as_it_was_typed_and_writes_nothing(tmp_path):
    folder = make_case(tmp_path, "current")
    (tmp_path / "x.evidence.json").write_text("{}")
    run = f"./store/runs/{folder.name}/"
    cases = [
        (["./store/"], "./store/ is a server's store root; give one run's folder, ./store/runs/<run_id>, or a rank's"
                       " folder in it", False),
        ([run, "--rank", "0"], f"--rank is read with records files alone; {run} is a folder in a server's store (a"
                               " rank's folder in it, rank=<N>, reports that rank alone)", False),
        ([run, "--traincheck", "t.json"], "--traincheck is read with records files alone; ", False),
        (["x.evidence.json", "--recompute"], "--recompute is read with a run's folder or a rank's folder in a"
                                             " server's store alone", False),
        ([run, "--recompute"], "--recompute judges the store's parts here: reading Parquet parts needs pyarrow: pip"
                               " install pyarrow", False),
        ([run, "-o", f"{run}x"], "Refusing to write report inside a TensorQuill server store", False),
    ]
    before = checksums(tmp_path)
    for args, said, pyarrow in cases:
        done = command(args, tmp_path, pyarrow=pyarrow)
        assert done.returncode == 2 and said in done.stderr, (args, done.stderr)
        assert "Traceback" not in done.stderr and checksums(tmp_path) == before


def test_a_store_of_two_ranks_both_judged_behind_is_said_judged_as_of_the_lowest_step(tmp_path, no_pyarrow):
    from tensorquill.evidence import watch
    from tensorquill.evidence_status import run_state_line

    run = "run-two-behind"
    folder = run_folder(tmp_path, run, [finished(0, A2, 12480), finished(1, A2, 12480)], world_size=2)
    for rank in (0, 1):
        rank_folder(folder, rank, [(A2, 12000, 12460), (A2, 12461, 12480)],
                    stored_report(rows(run, rank, A2, 12000, 12460), attempt=A2, last_step=12460), order=(A2,))
    saved = json.loads(watch(folder, tmp_path / "all.json", interval=0.0, polls=1, rank="all").read_text())
    assert run_state_line(saved).endswith("; as of step 12460; records reach step 12480")
    fresh = rep._summary(saved, generated_at_utc=NOW)["progress"]["freshness"]
    assert (fresh["why"], fresh["judged_to_step"], fresh["records_to_step"]) == ("records_newer", 12460, 12480)


def test_a_store_read_under_the_reader_s_own_thresholds_is_not_said_behind_its_records(tmp_path, no_pyarrow):
    from tensorquill.evidence import all_ranks_evidence

    view = all_ranks_evidence(make_case(tmp_path, "current"), starve_window=20)
    reason = view["run_state"]["reasons"][0]
    assert reason["code"] == "report_not_current" and "(thresholds_changed)" in reason["detail"]
    assert "behind the records" not in reason["detail"]


def _apart(tmp_path):
    from tensorquill.evidence import watch

    run = "run-two-apart"
    folder = run_folder(tmp_path, run, [finished(0, A2, 12480), finished(1, A2, 12500)], world_size=2)
    for rank, judged, stored in ((0, 12440, 12480), (1, 12460, 12500)):
        rank_folder(folder, rank, [(A2, 12000, judged), (A2, judged + 1, stored)],
                    stored_report(rows(run, rank, A2, 12000, judged), attempt=A2, last_step=judged), order=(A2,))
    return json.loads(watch(folder, tmp_path / "all.json", interval=0.0, polls=1, rank="all").read_text())


def test_a_store_of_two_ranks_judged_behind_at_different_steps_is_said_judged_as_of_the_lowest(tmp_path, no_pyarrow):
    from tensorquill.evidence_status import run_state_line

    assert run_state_line(_apart(tmp_path)).endswith("; as of step 12440; records reach step 12500")


def test_the_report_of_such_a_store_counts_no_more_unjudged_steps_than_a_rank_has(tmp_path, no_pyarrow):
    fresh = rep._summary(_apart(tmp_path), generated_at_utc=NOW)["progress"]["freshness"]
    assert (fresh["judged_to_step"], fresh["records_to_step"], fresh["unjudged_steps"]) == (12440, 12500, 40)


def test_the_report_of_a_store_whose_ranks_are_behind_by_different_widths_counts_the_widest(tmp_path, no_pyarrow):
    from tensorquill.evidence import watch

    run = "run-two-widths"
    folder = run_folder(tmp_path, run, [finished(0, A2, 12480), finished(1, A2, 12490)], world_size=2)
    for rank, judged, stored in ((0, 12440, 12480), (1, 12470, 12490)):
        rank_folder(folder, rank, [(A2, 12000, judged), (A2, judged + 1, stored)],
                    stored_report(rows(run, rank, A2, 12000, judged), attempt=A2, last_step=judged), order=(A2,))
    evidence = json.loads(watch(folder, tmp_path / "all.json", interval=0.0, polls=1, rank="all").read_text())
    fresh = rep._summary(evidence, generated_at_utc=NOW)["progress"]["freshness"]
    assert (fresh["judged_to_step"], fresh["records_to_step"], fresh["unjudged_steps"]) == (12440, 12490, 40)


# ---- a stored incident whose kind, or what it names, is not of the shape a judge writes --------------------------------


def stored_with(root, change):
    """A store whose rank 0 holds a report with one non_finite incident at step 12400, changed by `change`."""
    folder = run_folder(root, "r", [finished(0, A2, 12480)])
    report = stored_report(rows("r", 0, A2, 12000, 12480, nan_at=12400), attempt=A2, last_step=12480)
    assert report["incidents"][0]["kind"] == "non_finite"
    change(report["incidents"][0])
    rank_folder(folder, 0, [(A2, 12000, 12480)], report, order=(A2,))
    return folder


def readings(folder, out):
    """What every reader of a store's run folder that reads its stored reports gives, with the root and the clock out."""
    from tensorquill import mcp_server
    from tensorquill.evidence import all_ranks_evidence

    root = str(folder.parents[2])
    found = {"all_ranks_evidence": {k: v for k, v in all_ranks_evidence(folder).items() if k != "written_at_ms"}}
    for tool, arguments in (("list_incidents", {}), ("get_all_ranks_status", {}), ("get_incident", {"id": "non_finite@12400"})):
        reply = mcp_server.call_tool(mcp_server.Source(folder), 1, {"name": tool, "arguments": arguments})["result"]
        found[tool] = (reply["isError"], reply["content"][0]["text"])
    done = subprocess.run([sys.executable, "-m", "tensorquill", str(folder), "--rank", "all", "-o", str(out / "all.json")],
                          capture_output=True, text=True, timeout=120, cwd=out)
    found["command --rank all"] = (done.returncode, done.stderr)
    found["saved"] = {k: v for k, v in json.loads((out / "all.json").read_text()).items() if k != "written_at_ms"}
    done = command([folder, "-o", out / "rep"], out)
    found["report"] = (done.returncode, done.stderr)
    found["report incidents"] = json.loads((out / "rep.report.json").read_text())["incidents"]
    text = json.dumps(found, sort_keys=True, default=str).replace(root, "<root>")
    return re.sub(r'"(age_seconds|written_at_utc|seconds_since[a-z_]*)": [0-9.]+', r'"\1": 0', text)


@pytest.mark.parametrize("kind", [["non_finite"], {"a": 1}], ids=["a list", "an object"])
def test_a_stored_incident_whose_kind_is_not_a_string_is_read_as_one_with_no_kind_by_every_reader(tmp_path, kind):
    """No judge writes such a kind: only a damaged or hand-altered report holds one. Until Dec 26, 2026 the all-ranks
    view raised `TypeError: unhashable type`, so `--rank all` and `tensorquill report` ended in a traceback and the MCP
    tools answered "failed inside the server". Both are listed as not checked (`incidents_not_read`), alike but for the
    words that say which shape was found."""
    roots = {name: tmp_path / name for name in ("damaged", "without")}
    for root in roots.values():
        (root / "out").mkdir(parents=True)
    damaged = readings(stored_with(roots["damaged"], lambda incident: incident.update(kind=kind)), roots["damaged"] / "out")
    without = readings(stored_with(roots["without"], lambda incident: incident.pop("kind")), roots["without"] / "out")
    assert "Traceback" not in damaged and "inside the server" not in damaged, damaged[:2000]
    assert "incidents_not_read" in without and "could not be read (no kind)" in without
    assert damaged.replace("(a kind that is not a text)", "(no kind)") == without


NAMED = {
    "moe_imbalance, overloaded holding a text and a number": ("moe_imbalance", "overloaded", ["x", 1]),
    "starved_experts, experts as an object": ("starved_experts", "experts", {"a": 1}),
    "grad_spike, parameters as an object": ("grad_spike", "parameters", {"a": 1}),
    "update_spike, parameters as a list of texts": ("update_spike", "parameters", ["x", "y"]),
    "activation_spike, modules as a list of texts": ("activation_spike", "modules", ["x"]),
    "routing_entropy_collapse, routers as an object": ("routing_entropy_collapse", "routers", {"a": 1}),
    "replica_drift, parameters as a list of objects": ("replica_drift", "parameters", [{"a": 1}, {"b": 2}]),
    "frozen_weights_changed, parameters holding a text and a number": ("frozen_weights_changed", "parameters", ["x", 1]),
}


@pytest.mark.parametrize("case", NAMED)
def test_a_stored_incident_naming_what_no_judge_writes_is_grouped_by_the_whole_incident(tmp_path, case):
    """The all-ranks view groups the current ranks' incidents by what each kind names; one whose named field is not of
    the shape a judge writes is the same as another only when the two are equal, as an incident of a kind not known
    here is. Until Dec 26, 2026 the grouping raised (`TypeError` or `AttributeError`) for every reader of the view."""
    from tensorquill.evidence import all_ranks_evidence

    kind, field, value = NAMED[case]
    folder = stored_with(tmp_path, lambda incident: incident.update({"kind": kind, field: value}))
    (group,) = all_ranks_evidence(folder)["incident_groups"]
    assert (group["kind"], group["step"], group["ranks"], group["incident"][field]) == (kind, 12400, [0], value)


def test_two_ranks_holding_one_incident_naming_what_no_judge_writes_are_one_group(tmp_path):
    """Each rank's copy names its own rank and attempt in its batch; the fallback must not count one incident once per rank."""
    from tensorquill.evidence import all_ranks_evidence

    folder = run_folder(tmp_path, "r", [finished(0, A2, 12480), finished(1, A2, 12480)], world_size=2)
    for rank in (0, 1):
        report = stored_report(rows("r", rank, A2, 12000, 12480, nan_at=12400), attempt=A2, last_step=12480)
        report["incidents"][0]["layers"] = 5
        rank_folder(folder, rank, [(A2, 12000, 12480)], report, order=(A2,))
    evidence = all_ranks_evidence(folder)
    assert [(g["kind"], g["step"], g["ranks"]) for g in evidence["incident_groups"]] == [("non_finite", 12400, [0, 1])]
    assert "1 incident listed" in json.dumps(evidence["run_state"])


def test_two_ranks_holding_different_incidents_naming_what_no_judge_writes_are_two_groups(tmp_path):
    """The fallback leaves out only what each rank names of itself: copies that differ in what they name stay apart."""
    from tensorquill.evidence import all_ranks_evidence

    folder = run_folder(tmp_path, "r", [finished(0, A2, 12480), finished(1, A2, 12480)], world_size=2)
    for rank in (0, 1):
        report = stored_report(rows("r", rank, A2, 12000, 12480, nan_at=12400), attempt=A2, last_step=12480)
        report["incidents"][0]["layers"] = 5 + rank
        rank_folder(folder, rank, [(A2, 12000, 12480)], report, order=(A2,))
    evidence = all_ranks_evidence(folder)
    assert [(g["kind"], g["step"], g["ranks"]) for g in evidence["incident_groups"]] == [
        ("non_finite", 12400, [0]), ("non_finite", 12400, [1])]
    assert "2 incidents listed" in json.dumps(evidence["run_state"])


def test_freshness_reasons_include_a_report_of_an_earlier_attempt():
    from tensorquill import evidence

    assert "earlier_attempt" in evidence.FRESHNESS_WHY


@pytest.mark.parametrize("case", ["equal_step_two_attempts", "earlier_attempt_by_status", "unreadable_order"])
def test_a_past_judgment_keeps_its_step_without_counting_across_attempts(tmp_path, no_pyarrow, case):
    from tensorquill import evidence_guidance_text as guidance
    from tensorquill.evidence import run_state_line, watch

    folder = make_case(tmp_path, case)
    saved = json.loads(watch(folder, tmp_path / "all.json", interval=0.0, polls=1, rank="all").read_text())
    summary = rep._summary(saved, generated_at_utc=NOW)
    assert _fresh(summary["progress"]["freshness"]) == (False, "earlier_attempt", 12480, 12480, None)
    assert "stored judgment through step 12480 (earlier_attempt)" in run_state_line(saved)
    assert "no step judged" not in rep._markdown(summary)
    expected = "stale_behind_stored" if case == "equal_step_two_attempts" else "static_snapshot"
    assert guidance._freshness(saved) == expected


@pytest.mark.parametrize("last", [0, 40])
def test_a_past_judgment_with_a_different_tip_needs_a_known_attempt_order(tmp_path, no_pyarrow, last):
    from tensorquill import evidence_guidance_text as guidance
    from tensorquill.evidence import all_ranks_evidence

    run = "new-attempt"
    folder = run_folder(tmp_path, run, [finished(0, A1, last)])
    rank_folder(folder, 0, [(A2, 0, 20), (A1, 0, last)],
                stored_report(rows(run, 0, A2, 0, 20), attempt=A2, last_step=20), order=(A2, A1))
    view = all_ranks_evidence(folder)
    assert guidance._freshness(view) == "stale_behind_stored"
    assert _fresh(rep._progress(view)[0]["freshness"]) == (False, "earlier_attempt", 20, last, None)
    # An unreadable order falls back to numeric ordering, which cannot prove which attempt came last.
    rank_folder(folder, 0, [], stored_report(rows(run, 0, A1, 0, last), attempt=A1, last_step=last), order_text="{")
    assert guidance._freshness(all_ranks_evidence(folder)) == "static_snapshot"


def test_some_judgments_and_one_missing_report_keep_the_stale_rank_and_the_gap_unknown(tmp_path, no_pyarrow):
    from tensorquill import mcp_source, mcp_status
    from tensorquill.evidence import run_state_line, watch

    run = "partial"
    folder = run_folder(tmp_path, run, [finished(n, A2, 400) for n in (0, 1)], world_size=2)
    rank_folder(folder, 0, [(A2, 0, 0), (A2, 1, 400)],
                stored_report(rows(run, 0, A2, 0, 0), attempt=A2, last_step=0), order=(A2,))
    rank_folder(folder, 1, [(A2, 0, 400)], order=(A2,))
    saved = json.loads(watch(folder, tmp_path / "all.json", interval=0.0, polls=1, rank="all").read_text())
    summary = rep._summary(saved, generated_at_utc=NOW)
    report, _ = store_report._store_document(folder, generated_at_utc=NOW)
    status = mcp_status.get_all_ranks_status(mcp_source.Source(folder), {})
    for fresh in (status["freshness"], report["progress"]["freshness"], summary["progress"]["freshness"]):
        assert fresh["why"] == "records_newer" and fresh["current"] is False
        assert fresh["judged_to_step"] is fresh["unjudged_steps"] is None
    assert [(r["why"], r["unjudged_steps"]) for r in report["progress"]["ranks"]] == [
        ("records_newer", 400), ("nothing_judged", None)]
    assert "only some ranks have a judgment" in run_state_line(saved)
    assert "only some ranks have a judgment" in rep._markdown(summary)


def test_threshold_disagreement_counts_only_a_real_gap_on_one_rank(tmp_path, no_pyarrow):
    from tensorquill.evidence import all_ranks_evidence

    for case, wanted in (("thresholds_changed", None), ("current", None), ("judged_behind", 20)):
        view = all_ranks_evidence(make_case(tmp_path / case, case), **({} if case == "thresholds_changed"
                                                                      else {"starve_window": 20}))
        fresh = rep._progress(view)[0]["freshness"]
        assert (fresh["why"], fresh["unjudged_steps"]) == ("thresholds_changed", wanted)


def test_different_tips_and_late_training_parts_give_no_count_even_when_every_tip_matches(tmp_path, no_pyarrow):
    from tensorquill.evidence import all_ranks_evidence

    run = "unchanged-tips"
    tips = [(0, 6), (1, 9)]
    folder = run_folder(tmp_path, run, [finished(rank, 2, tip) for rank, tip in tips], world_size=2)
    for rank, tip in tips:
        report = stored_report(rows(run, rank, 2, 5, tip, every=1), attempt=2, last_step=tip, training_parts=1)
        rank_folder(folder, rank, [(2, 5, tip)], report, order=(2,))
    assert all_ranks_evidence(folder)["judged_ranks"] == [0, 1]
    other = all_ranks_evidence(folder, starve_window=20)
    assert _fresh(rep._progress(other)[0]["freshness"]) == (False, "thresholds_changed", 6, 9, None)
    for rank, _ in tips:
        rank_folder(folder, rank, [(900, 4, 4)], order=(900, 2))
    saved = tmp_path / "all.json"
    saved.write_text(json.dumps(all_ranks_evidence(folder)), encoding="utf-8")
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    assert loaded["ranks_by_state"] == {"behind": [0, 1]}
    direct, _ = store_report._store_document(folder, generated_at_utc=NOW)
    assert all(row["unjudged_steps"] is None for row in direct["progress"]["ranks"])
    for block in (direct["progress"]["freshness"], rep._progress(loaded)[0]["freshness"]):
        assert block["current"] is False and block["why"] == "records_newer"
        assert block["unjudged_steps"] is None


def test_forward_steps_allow_a_count_only_while_the_judged_training_parts_still_match(tmp_path, no_pyarrow):
    from tensorquill.evidence import all_ranks_evidence

    run = "forward-and-older"
    folder = run_folder(tmp_path, run, [finished(0, 2, 7)])
    report = stored_report(rows(run, 0, 2, 5, 6, every=1), attempt=2, last_step=6, training_parts=1)
    rank_folder(folder, 0, [(2, 5, 6), (2, 7, 7)], report, order=(900, 2))
    for expected in (1, None):
        if expected is None:
            rank_folder(folder, 0, [(900, 4, 4)])
        direct, _ = store_report._store_document(folder, generated_at_utc=NOW)
        saved = json.loads(json.dumps(all_ranks_evidence(folder)))
        for block in (direct["progress"]["freshness"], rep._progress(saved)[0]["freshness"]):
            assert _fresh(block) == (False, "records_newer", 6, 7, expected)


def test_one_rank_gap_is_counted_even_when_another_rank_reports_an_earlier_attempt(tmp_path, no_pyarrow):
    from tensorquill.evidence import all_ranks_evidence

    view = all_ranks_evidence(two_whys(tmp_path))
    fresh = rep._progress(view)[0]["freshness"]
    assert (fresh["why"], fresh["unjudged_steps"]) == ("earlier_attempt", 20)
