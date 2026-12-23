"""Finite numbers near the largest float in a record: every rule that sums or prints them still gives a
judgment, and the steps after them are judged as before.

A record written by another tool, or edited by hand, can hold a finite value such as 1e308. The values are
finite and well formed, so they are judged; nothing raises.
"""

from __future__ import annotations

import json

import pytest

from tensorquill import evidence

HUGE = 1e308


def _step(step: int, **fields) -> dict:
    return {"schema_version": 1, "run_id": "huge", "rank": 0, "attempt": 0, "step": step, "ts": float(step),
            "grad_norm": 1.0, **fields}


def _found(evidence_: dict) -> list[tuple[str, int]]:
    return [(incident["kind"], incident["step"]) for incident in evidence_["incidents"]]


def _update_run() -> list[dict]:
    """Forty ordinary steps, 160 whose one update size alternates between 1e308 and 0, 200 ordinary steps, and a
    step whose update is 500 times the one before.

    From step 101 on the baseline is the mean of a hundred changes, of which up to a hundred are 1e308: their sum
    passes the largest float and their mean does not. That mean over `UPDATE_ALPHA` (0.05) is beyond every float,
    so no change of those steps is over the bound. By step 400 the hundred changes of the baseline are ordinary
    again (at most 0.00002), and the change of 0.499 is far over 0.001 / 0.05.
    """
    def size(step: int) -> float:
        if 40 <= step < 200:
            return 0.0 if step % 2 else HUGE
        return 0.5 if step == 400 else 1e-3 * (1 + 0.01 * (step % 3))
    return [_step(step, update_rms={"w": size(step)}) for step in range(401)]


def test_update_sizes_whose_window_sums_past_the_largest_float_are_judged_and_so_is_the_jump_after_them():
    found = evidence.build_evidence(_update_run())
    assert _found(found) == [("update_spike", 400)]
    check = found["kind_checks"]["update_spike"]
    assert (check["value"], check["records"], check["enough_history"]) == ("checked", 401, True)


def test_a_judge_fed_such_update_sizes_keeps_judging_what_it_is_fed_next():
    """One engine: a `RankJudge` fed the run in three parts gives, after each, what `build_evidence` gives of the
    records so far, and so finds the jump at step 400 that follows the huge values."""
    rows = _update_run()
    judge = evidence.RankJudge()
    for first, last in ((0, 40), (40, 200), (200, 401)):
        assert judge.feed([dict(row) for row in rows[first:last]]) == "ok"
        assert judge.evidence() == evidence.build_evidence([dict(row) for row in rows[:last]])
    assert _found(judge.evidence()) == [("update_spike", 400)]


def test_a_watcher_reads_past_such_update_sizes_and_writes_what_it_finds_after_them(tmp_path):
    """`watch` on a file that grows by the huge values and, among them, a gradient norm of NaN at step 150: it
    returns, and the evidence file it leaves says `non_finite`, not the healthy look from before the values."""
    rows = _update_run()[:200]
    rows[150]["grad_norm"] = "nan"
    path, out = tmp_path / "huge.rank0.jsonl", tmp_path / "huge.evidence.json"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows[:40]))
    looks = []

    def grow(found: dict, _path) -> None:
        looks.append((found["run_state"]["state"], _found(found)))
        if len(looks) == 1:
            with path.open("a") as file:
                file.write("".join(json.dumps(row) + "\n" for row in rows[40:]))

    assert evidence.watch(path, out, interval=0.05, polls=4, on_update=grow) == out
    assert looks == [("healthy", []), ("unhealthy", [("non_finite", 150)])]
    left = json.loads(out.read_text())
    assert (left["run_state"]["state"], _found(left)) == ("unhealthy", [("non_finite", 150)])


def _attention_run() -> list[dict]:
    """Ten probes whose two heads share half the largest entropy, then two whose heads both record 1e308."""
    def probe(step: int, share: float) -> dict:
        return _step(step, probe={"attention": {"blk.0.attn": {"entropy_share": [share, share], "max_logit": [1.0, 1.0]}}})
    return [probe(step, 0.5) for step in range(10)] + [probe(10, HUGE), probe(11, HUGE)]


def test_head_shares_that_sum_past_the_largest_float_are_judged_by_their_mean():
    """The mean of two heads at 1e308 is 1e308: at least `ATTN_UNIFORM` and far above the baseline of 0.5 on two
    probes in a row, which is the rule of `attention_uniform`, dated at the first of them."""
    found = evidence.build_evidence(_attention_run())
    assert _found(found) == [("attention_uniform", 10)]
    module = found["incidents"][0]["modules"][0]
    assert (module["module"], module["value"], module["baseline"], module["heads"]) == ("blk.0.attn", HUGE, 0.5, 2)


def _layer_run() -> list[dict]:
    """Five ordinary steps of one layer, then one whose `mean` is not finite beside an `abs_max` of 10**400, an
    integer a JSON line keeps and no float holds."""
    def layer(step: int, mean, peak) -> dict:
        return _step(step, layers={"blk.0": {"mean": mean, "std": 1.0, "abs_max": peak, "zero_frac": 0.0}})
    return [layer(step, 0.0, 1.0) for step in range(5)] + [layer(5, "inf", 10**400)]


def test_a_peak_no_float_holds_does_not_excuse_a_mean_that_is_not_finite():
    """`layer_overflow` excuses a `mean` that is not finite only beside a finite `abs_max`, which proves every value
    was finite. An integer too large for a float is unreadable where a float is wanted, so it proves nothing: the
    mean is a `non_finite` value, and nothing is said under `layer_overflow`."""
    found = evidence.build_evidence(_layer_run())
    assert _found(found) == [("non_finite", 5)]
    assert "layer_overflow" not in [entry["check"] for entry in found.get("not_checked", [])]


def _split_run() -> list[dict]:
    """A hundred and two ordinary steps whose one gradient norm is 1.5e154, then a step whose update is 500 times
    larger, whose total gradient norm is 5 and whose norms name another parameter: 0.9e154 for `a` and 1.2e154 for
    `c`. The squares of those two are finite and sum past the largest float; the square of 1.5e154 alone passes it."""
    big = 1.5e154
    rows = [_step(step, update_rms={"a": 1e-3 * (1 + 0.01 * (step % 3))}, grad_norms={"a": big}) for step in range(102)]
    rows.append(_step(102, grad_norm=5.0, update_rms={"a": 0.5}, grad_norms={"a": 0.6 * big, "c": 0.8 * big}))
    return rows


def test_gradient_norms_whose_squares_pass_the_largest_float_still_split_the_total_by_parameter():
    """The two records share `a`. It carries 0.6 of the later record's gradient (0.9 of a root of 0.9² + 1.2²) and
    all of the earlier one's, so the totals compared are 5 * 0.6 = 3 and 1, a rise of 2."""
    found = evidence.build_evidence(_split_run())
    spike = next(incident for incident in found["incidents"] if incident["kind"] == "update_spike")
    assert spike["step"] == 102
    assert (spike["grad_norm"], spike["grad_norm_before"], spike["grad_rise"]) == (
        pytest.approx(3.0, rel=1e-12), 1.0, pytest.approx(2.0, rel=1e-12))


def _replicas() -> list[dict]:
    """Three ranks' observations of one step: the first fingerprint of `w` is 1e308 on ranks 0 and 2 and half of
    that on rank 1. The three sum past the largest float; their mean is 0.83e308."""
    def observed(rank: int, norm: float) -> dict:
        return {"schema_version": 1, "run_id": "huge", "rank": rank, "attempt": 1, "step": 99, "replica": {
            "v": 1, "launch": "launch-1", "group": [0, 1, 2], "device": "cuda", "projection": "name-v1",
            "params": {"w": {"shape": [8, 4], "dtype": "float64", "fp": [norm, -1.25, 0.75]}}}}
    return [observed(0, HUGE), observed(1, HUGE / 2), observed(2, HUGE)]


def test_replica_fingerprints_that_sum_past_the_largest_float_are_compared_and_the_rank_apart_named():
    """The spread of the first fingerprint is half of 1e308, 0.6 of the ranks' mean and far over any tolerance, and
    rank 1 is the one away from the middle value."""
    found = evidence.compare_replicas(_replicas())
    assert [(raised["step"], raised["parameters"]) for raised in found["replica_drift"]] == [(99, ["w"])]
    assert [(named["by"], named["verdict"], named["outliers"]) for named in found["attribution"]] == [
        ("fingerprints", "attributed", [1])]
