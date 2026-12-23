"""`update_spike`'s `records` in `kind_checks` is its rule's own history: the pairs of records it compared and
the first record of them. A record the rule passes over is no history: one without the run's gradient total (once
any record holds the pre-clipping `clip_grad_norm` that is the total of the whole run), one the loss scaler skipped,
one of another attempt than the record before, one that shares no parameter with it. A rule that was given records
with update sizes and compared no pair is not `checked`, one record alone among them: the kind reads `unavailable`,
with an `update_pairs` entry under `not_checked` that says which records were passed over.
"""

from __future__ import annotations

import json

import pytest

from tensorquill import evidence

from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, judged

NEEDS = "update_rms with grad_norm or clip_grad_norm (updates=True)"


def _run(clip_from: int | None) -> list[dict]:
    """Three hundred steps with a gradient norm and one update size, which jumps 500 times at step 200; the steps
    from `clip_from` on also hold `clip_grad_norm`."""
    rows = []
    for step in range(300):
        row = {"schema_version": 1, "run_id": "late", "rank": 0, "attempt": 0, "step": step, "ts": float(step),
               "grad_norm": 1.0, "update_rms": {"w": 0.5 if step == 200 else 1e-3 * (1 + 0.01 * (step % 3))}}
        if clip_from is not None and step >= clip_from:
            row["clip_grad_norm"] = 1.0
        rows.append(row)
    return rows


def _entry(found: dict) -> dict | None:
    return next((entry for entry in found.get("not_checked", ()) if entry["check"] == "update_pairs"), None)


def test_a_run_whose_rule_compared_no_pair_reads_unavailable_and_says_which_records_it_passed_over():
    """Clipping seen at step 299 alone makes `clip_grad_norm` the run's total, which only that record holds: the rule
    had one record and no pair. Update sizes were recorded on 300 steps, so this is not a rule still waiting for
    its second record, and it is not a verdict on the jump at step 200."""
    found = evidence.build_evidence(_run(299))
    reason = ("none of the comparisons of update_spike was made, so nothing was judged: of 300 record(s) with update"
              " sizes, 299 without a finite clip_grad_norm (the run's gradient total)")
    assert _entry(found) == {"check": "update_pairs", "kinds": ["update_spike"], "records": 300, "compared": 0,
                             "passed_over": {"no_total": 299}, "step": 0, "reason": reason}
    assert found["kind_checks"]["update_spike"] == {
        "value": "unavailable", "records": 1, "records_needed": 102, "enough_history": False, "needs": NEEDS,
        "check": "update_pairs", "reason": reason}
    assert found["run_state"]["state"] == "degraded"
    assert evidence.input_counts(_run(299))["update"] == 1


def test_pairs_compared_but_fewer_than_the_first_baseline_stay_checked_without_enough_history():
    """Clipping seen from step 250 leaves the rule fifty records and 49 pairs, under the hundred of its first
    baseline: checked and still warming up, with nothing said under `not_checked`."""
    found = evidence.build_evidence(_run(250))
    assert _entry(found) is None
    assert found["kind_checks"]["update_spike"] == {
        "value": "checked", "records": 50, "records_needed": 102, "enough_history": False, "needs": NEEDS}
    assert evidence.input_counts(_run(250))["update"] == 50


def _rows(count: int, **by_step) -> list[dict]:
    """`count` steps with a gradient norm and one ordinary update size; `by_step` gives a function of the step
    for any field to replace or add (None leaves the field out)."""
    rows = []
    for step in range(count):
        row = {"schema_version": 1, "run_id": "pairs", "rank": 0, "attempt": 0, "step": step, "ts": float(step),
               "grad_norm": 1.0, "update_rms": {"w": 1e-3 * (1 + 0.01 * (step % 3))}}
        for field, value in by_step.items():
            if value(step) is None:
                row.pop(field, None)
            else:
                row[field] = value(step)
        rows.append(row)
    return rows


PASSED_OVER = {
    "no parameter shared": (
        _rows(300, update_rms=lambda step: {"a" if step % 2 else "b": 1e-3}),
        300, {"no_shared": 299}, "299 sharing no parameter with the record before"),
    "one record an attempt": (
        _rows(3, attempt=lambda step: step + 1),
        3, {"other_attempt": 2}, "2 after a record of another attempt"),
    "every later step skipped by the loss scaler": (
        _rows(10, step_skipped=lambda step: step > 0, grad_scale=lambda step: 1024.0),
        10, {"skipped": 9}, "9 skipped by the loss scaler"),
    "no finite size after the first": (
        _rows(5, update_rms=lambda step: {"w": "nan" if step else 1e-3}),
        5, {"no_size": 4}, "4 with no finite size"),
    "a total that is not finite, then another attempt": (
        _rows(4, grad_norm=lambda step: "inf" if step in (1, 2) else 1.0, attempt=lambda step: 1 + (step == 3)),
        4, {"no_total": 2, "other_attempt": 1},
        "2 without a finite grad_norm (the run's gradient total); 1 after a record of another attempt"),
}


@pytest.mark.parametrize("name", PASSED_OVER)
def test_each_cause_that_leaves_the_rule_no_pair_is_counted_and_said(name):
    rows, records, passed_over, words = PASSED_OVER[name]
    found = evidence.build_evidence(rows)
    entry = _entry(found)
    assert (entry["records"], entry["compared"], entry["passed_over"]) == (records, 0, passed_over)
    assert entry["reason"] == ("none of the comparisons of update_spike was made, so nothing was judged: of"
                               f" {records} record(s) with update sizes, {words}")
    check = found["kind_checks"]["update_spike"]
    assert (check["value"], check["check"], check["records"], check["enough_history"]) == (
        "unavailable", "update_pairs", 1, False)


ONE_RECORD = ("none of the comparisons of update_spike was made, so nothing was judged: of 1 record(s) with update"
              " sizes, 1 with no record before it to be compared with")


def test_one_record_alone_has_compared_nothing_and_reads_unavailable_until_the_second_is_compared():
    """One record with update sizes and a total is a rule that has compared no pair: the kind is not `checked`,
    it reads `unavailable` with its history of 1 and an `update_pairs` entry that says the record has none before
    it. The second record makes the first comparison, and from there the kind is checked and warming up, the run
    healthy, with nothing said under `not_checked`. The same judge gives each prefix what `build_evidence` does."""
    rows = _rows(2)
    judge = evidence.RankJudge()
    assert judge.feed([dict(rows[0])]) == "ok"
    first = judge.evidence()
    assert first == evidence.build_evidence([dict(rows[0])])
    assert _entry(first) == {"check": "update_pairs", "kinds": ["update_spike"], "records": 1, "compared": 0,
                             "passed_over": {}, "step": 0, "reason": ONE_RECORD}
    assert first["kind_checks"]["update_spike"] == {
        "value": "unavailable", "records": 1, "records_needed": 102, "enough_history": False, "needs": NEEDS,
        "check": "update_pairs", "reason": ONE_RECORD}
    assert first["run_state"]["state"] == "degraded"
    assert judge.feed([dict(rows[1])]) == "ok"
    both = judge.evidence()
    assert both == evidence.build_evidence([dict(row) for row in rows])
    assert _entry(both) is None
    assert both["kind_checks"]["update_spike"] == {
        "value": "checked", "records": 2, "records_needed": 102, "enough_history": False, "needs": NEEDS}
    assert both["run_state"]["state"] == "healthy"


def test_the_one_record_of_the_integration_check_is_not_checked():
    """The record the integration check fed, with no attempt and no time: zero comparisons, so not `checked`."""
    found = evidence.build_evidence([{"schema_version": 1, "run_id": "one", "rank": 0, "step": 0, "grad_norm": 1.0,
                                      "update_rms": {"a": 1.0}}])
    check = found["kind_checks"]["update_spike"]
    assert (check["value"], check["check"], check["records"], check["enough_history"], check["reason"]) == (
        "unavailable", "update_pairs", 1, False, ONE_RECORD)
    assert _entry(found)["compared"] == 0


ONE_PASSED_OVER = {
    "skipped by the loss scaler": (
        _rows(1, step_skipped=lambda step: True, grad_scale=lambda step: 1024.0), 0, {"skipped": 1},
        "1 skipped by the loss scaler"),
    "no finite size": (_rows(1, update_rms=lambda step: {"w": "nan"}), 1, {"no_size": 1}, "1 with no finite size"),
    "a total that is not finite": (
        _rows(1, grad_norm=lambda step: "inf"), 1, {"no_total": 1},
        "1 without a finite grad_norm (the run's gradient total)"),
}


@pytest.mark.parametrize("name", ONE_PASSED_OVER)
def test_one_record_the_rule_passed_over_reads_unavailable_and_says_why(name):
    rows, history, passed_over, words = ONE_PASSED_OVER[name]
    found = evidence.build_evidence(rows)
    entry = _entry(found)
    assert (entry["records"], entry["compared"], entry["passed_over"]) == (1, 0, passed_over)
    assert entry["reason"] == ("none of the comparisons of update_spike was made, so nothing was judged: of"
                               f" 1 record(s) with update sizes, {words}")
    check = found["kind_checks"]["update_spike"]
    assert (check["value"], check["check"], check["records"], check["enough_history"]) == (
        "unavailable", "update_pairs", history, False)


def test_one_record_with_update_sizes_and_no_gradient_total_stays_not_configured():
    """Update sizes with no total on any record is a capture the kind was never set up for: nothing is said."""
    found = evidence.build_evidence(_rows(1, grad_norm=lambda step: None))
    assert _entry(found) is None
    assert found["kind_checks"]["update_spike"] == {
        "value": "not_configured", "records": 0, "records_needed": 102, "enough_history": False, "needs": NEEDS}


def test_pairs_that_do_not_join_up_are_not_counted_as_the_history_the_rule_needs():
    """150 records whose parameter changes name every second step: the rule compares the 75 pairs inside each two
    steps and none across them, under the hundred of its first baseline. It is checked, and has not enough
    history, though 150 records hold update sizes and a total."""
    found = evidence.build_evidence(_rows(150, update_rms=lambda step: {f"p{step // 2}": 1e-3}))
    assert _entry(found) is None
    assert found["kind_checks"]["update_spike"] == {
        "value": "checked", "records": 76, "records_needed": 102, "enough_history": False, "needs": NEEDS}


def test_a_judge_that_compared_no_pair_so_far_judges_the_records_that_follow():
    """A prefix of five records that share no parameter reads unavailable; fed 120 records that do, and then a
    jump, the same judge reads checked with enough history and finds the jump, as `build_evidence` does on each
    prefix."""
    apart = _rows(5, update_rms=lambda step: {f"p{step}": 1e-3})
    rows = apart + [{**row, "step": row["step"] + 5} for row in _rows(120)]
    rows.append({**rows[-1], "step": 125, "update_rms": {"w": 0.5}})
    judge = evidence.RankJudge()
    assert judge.feed([dict(row) for row in apart]) == "ok"
    first = judge.evidence()
    assert (first["kind_checks"]["update_spike"]["value"], _entry(first)["passed_over"]) == ("unavailable", {"no_shared": 4})
    assert first == evidence.build_evidence([dict(row) for row in apart])
    assert judge.feed([dict(row) for row in rows[5:]]) == "ok"
    whole = judge.evidence()
    assert whole == evidence.build_evidence([dict(row) for row in rows])
    assert [(incident["kind"], incident["step"]) for incident in whole["incidents"]] == [("update_spike", 125)]
    assert _entry(whole) is None
    assert whole["kind_checks"]["update_spike"] == {
        "value": "checked", "records": 121, "records_needed": 102, "enough_history": True, "needs": NEEDS}


@pytest.mark.parametrize("clip_from", [None, 0])
def test_a_run_whose_every_record_holds_its_gradient_total_counts_each_and_finds_the_jump(clip_from):
    """Never clipped, or clipped from the first step: all three hundred records are the rule's history."""
    found = evidence.build_evidence(_run(clip_from))
    assert [(incident["kind"], incident["step"]) for incident in found["incidents"]] == [("update_spike", 200)]
    assert found["kind_checks"]["update_spike"] == {
        "value": "checked", "records": 300, "records_needed": 102, "enough_history": True, "needs": NEEDS}


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")
@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_the_server_shows_a_rank_whose_rule_compared_no_pair_as_unavailable_and_the_rank_beside_it_as_checked(tmp_path):
    """Through the judge worker, the server's intake and the store readers: rank 0 clips at step 299 alone and
    rank 1 never, so rank 0's report holds the `update_pairs` entry and calls the kind unavailable, rank 1's finds
    the jump at step 200, and the all-ranks view names each rank by its value."""
    from test_judge_worker import _rank_differences, _write

    records = tmp_path / "records"
    records.mkdir()
    rows = {0: _run(299), 1: [{**row, "rank": 1} for row in _run(None)]}
    files = {rank: _write(records, "late", rank, own) for rank, own in rows.items()}
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "late", {0: 299, 1: 299}), "both ranks judged through step 299")
        assert [d for rank, path in files.items() for d in _rank_differences(served, "late", rank, path)] == []
        reports = {rank: json.loads((served.store / "runs" / "late" / f"rank={rank}" / "incidents.json").read_text())
                   for rank in rows}
        assert _entry(reports[0])["passed_over"] == {"no_total": 299} and _entry(reports[1]) is None
        assert [reports[rank]["kind_checks"]["update_spike"]["value"] for rank in (0, 1)] == ["unavailable", "checked"]
        assert [(i["kind"], i["step"]) for i in reports[1]["incidents"]] == [("update_spike", 200)]
        check = evidence.all_ranks_evidence(served.store / "runs" / "late")["kind_checks"]["update_spike"]
        assert check["value"] == "unavailable" and check["ranks"] == {"checked": [1], "unavailable": [0]}, check
    finally:
        assert served.stop() == 0, served.said()


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")
@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_the_server_shows_a_rank_of_one_record_as_unavailable_and_checked_once_its_second_is_stored(tmp_path):
    """Through the judge worker, the server's intake and the store readers: rank 0 has written one record and
    rank 1 two, so rank 0's report holds the `update_pairs` entry of a record with none before it and rank 1's
    is checked. Rank 0's second record then reaches the server, and its report is checked with nothing said."""
    from test_judge_worker import _rank_differences, _write

    records = tmp_path / "records"
    records.mkdir()
    rows = {0: _rows(1), 1: [{**row, "rank": 1} for row in _rows(2)]}
    files = {rank: _write(records, "pairs", rank, own) for rank, own in rows.items()}
    served = Served(tmp_path, records, tmp_path / "store")

    def report(rank: int) -> dict:
        return json.loads((served.store / "runs" / "pairs" / f"rank={rank}" / "incidents.json").read_text())

    try:
        served.wait_for(lambda: judged(served.store, "pairs", {0: 0, 1: 1}), "rank 0 judged through step 0, rank 1 step 1")
        assert [d for rank, path in files.items() for d in _rank_differences(served, "pairs", rank, path)] == []
        assert _entry(report(0))["reason"] == ONE_RECORD and _entry(report(1)) is None
        assert [report(rank)["kind_checks"]["update_spike"]["value"] for rank in (0, 1)] == ["unavailable", "checked"]
        check = evidence.all_ranks_evidence(served.store / "runs" / "pairs")["kind_checks"]["update_spike"]
        assert check["value"] == "unavailable" and check["ranks"] == {"checked": [1], "unavailable": [0]}, check
        _write(records, "pairs", 0, _rows(2)[1:], mode="a")
        served.wait_for(lambda: judged(served.store, "pairs", {0: 1, 1: 1}), "rank 0 judged through step 1")
        assert _rank_differences(served, "pairs", 0, files[0]) == []
        assert _entry(report(0)) is None
        assert report(0)["kind_checks"]["update_spike"] == {
            "value": "checked", "records": 2, "records_needed": 102, "enough_history": False, "needs": NEEDS}
    finally:
        assert served.stop() == 0, served.said()
