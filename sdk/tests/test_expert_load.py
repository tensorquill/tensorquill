"""`expert_load`: each router's expert load over one rank's recorded steps, and the all-ranks group.

Every expected value is worked out by hand from the counts each case plants. MaxVio is (maximum minus mean) over
mean; minimum over median is worked out on its own. Counts are pooled before any ratio, over a rank's steps and over
ranks, and a population that is not whole never reads `complete`. The block is descriptive: no incident, no
threshold and no `not_checked` entry comes from it. Needs neither pyarrow nor the server program, except the plain
loop, which needs torch.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from tensorquill import evidence as ev
from tensorquill import evidence_moe as _ev_moe
from tensorquill import judge as jd
from tensorquill import mcp_server


def _row(step: int, counts: list[int] | None = None, *, router: str = "r", top_k: int = 1, unassigned: int | None = None,
         left_out: list[int] | None = None, rank: int = 0, attempt: int = 1, run: str = "r1") -> dict[str, Any]:
    row: dict[str, Any] = {"schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": step,
                           "ts": 1000.0 + step, "grad_norm": 1.0}
    if counts is not None:
        row["moe"] = {router: counts}
        row["moe_top_k"] = {router: top_k}
    if unassigned is not None:
        row["moe_unassigned"] = {router: unassigned}
    if left_out is not None:
        row["moe_left_out"] = {router: left_out}
    return row


def _load(rows: list[dict[str, Any]], router: str = "r") -> dict[str, Any]:
    return ev.build_evidence(rows)["expert_load"]["routers"][router]


# --- the ratios of one population -----------------------------------------------------------------------------


def test_the_counts_0_2_2_4_give_maxvio_1_and_min_over_median_0():
    # mean 8/4 = 2 and maximum 4: (4 - 2) / 2 = 1; sorted [0, 2, 2, 4], median (2 + 2) / 2 = 2, minimum 0: 0 / 2 = 0
    entry = _load([_row(0, [0, 2, 2, 4])])
    assert entry["max_vio"] == 1.0 and entry["min_over_median"] == 0.0
    assert entry["assignments"] == 8 and entry["experts"] == 4 and entry["counts"] == [0, 2, 2, 4]
    assert "max_vio" not in entry.get("not_computed", {})


@pytest.mark.parametrize("counts", [[3, 3, 3, 3], [1, 1], [7] * 8])
def test_a_balanced_nonempty_router_gives_0_and_1(counts):
    entry = _load([_row(0, counts)])
    assert entry["max_vio"] == 0.0 and entry["min_over_median"] == 1.0


def test_a_zero_total_leaves_both_ratios_unavailable_and_keeps_the_zero_counts():
    # Every id of the step was below 0: no assignment, 8 of them; the counts are an explicit [0, 0, 0, 0].
    entry = _load([_row(0, [0, 0, 0, 0], unassigned=8)])
    assert "max_vio" not in entry and "min_over_median" not in entry
    assert entry["not_computed"] == {"max_vio": "zero_total", "min_over_median": "zero_median",
                                     "left_out": "not_recorded"}
    assert entry["counts"] == [0, 0, 0, 0] and entry["assignments"] == 0 and entry["unassigned"] == 8
    assert entry["complete"] is True  # every step held counts: an explicit zero is a count


def test_a_zero_median_with_a_nonzero_total_leaves_only_min_over_median_unavailable():
    # [0, 0, 0, 4]: mean 1 and maximum 4: (4 - 1) / 1 = 3; median (0 + 0) / 2 = 0
    entry = _load([_row(0, [0, 0, 0, 4])])
    assert entry["max_vio"] == 3.0 and "min_over_median" not in entry
    assert entry["not_computed"]["min_over_median"] == "zero_median" and "max_vio" not in entry["not_computed"]


def test_min_over_median_is_computed_on_its_own_not_from_maxvio():
    # [1, 2, 3, 6]: mean 3 and maximum 6: MaxVio 1, as for [0, 2, 2, 4]; median 2.5 and minimum 1: 0.4, not 0
    entry = _load([_row(0, [1, 2, 3, 6])])
    assert entry["max_vio"] == 1.0 and entry["min_over_median"] == pytest.approx(0.4)


def test_an_odd_number_of_experts_takes_the_middle_count_as_median():
    # [1, 3, 5]: mean 3 and maximum 5: 2/3; median 3 and minimum 1: 1/3
    found = _ev_moe._load_ratios([1, 3, 5])
    assert found["max_vio"] == pytest.approx(2 / 3) and found["min_over_median"] == pytest.approx(1 / 3)


# --- one rank's window ----------------------------------------------------------------------------------------


def test_a_ranks_window_pools_its_steps_counts_before_the_ratios():
    # [4, 0, 0, 0] + [0, 4, 4, 4] = [4, 4, 4, 4]: balanced; the steps' own ratios would be 3 and 1/3
    entry = _load([_row(0, [4, 0, 0, 0]), _row(1, [0, 4, 4, 4])])
    assert entry["counts"] == [4, 4, 4, 4] and entry["max_vio"] == 0.0 and entry["min_over_median"] == 1.0
    assert entry["window"] == {"first_step": 0, "last_step": 1, "steps": 2, "steps_without_counts": 0}
    assert entry["complete"] is True and entry["top_k"] == 1 and entry["router"] == "r"


def test_a_step_with_no_record_is_not_seen_and_only_steps_against_the_window_shows_it():
    # Steps 0 to 3, then 6 to 9 after a resume: the records of 4 and 5 are lost. Every recorded step held counts once.
    rows = [_row(s, [1, 1]) for s in range(4)] + [_row(s, [1, 1], attempt=2) for s in range(6, 10)]
    entry = _load(rows)
    assert entry["complete"] is True and entry["window"] == {"first_step": 0, "last_step": 9, "steps": 8,
                                                             "steps_without_counts": 0}
    assert entry["window"]["steps"] < entry["window"]["last_step"] - entry["window"]["first_step"] + 1


def test_a_step_without_counts_is_named_and_the_window_is_not_complete():
    entry = _load([_row(0, [0, 2, 2, 4]), _row(1), _row(2, [0, 2, 2, 4])])
    assert entry["counts"] == [0, 4, 4, 8] and entry["complete"] is False
    assert entry["window"] == {"first_step": 0, "last_step": 2, "steps": 2, "steps_without_counts": 1}
    # [0, 4, 4, 8]: mean 4 and maximum 8: 1. The steps it holds are read, and named as only those.
    assert entry["max_vio"] == 1.0


def test_an_explicit_zero_step_is_a_step_with_counts_not_a_missing_one():
    entry = _load([_row(0, [0, 0], unassigned=3), _row(1, [2, 2], unassigned=0)])
    assert entry["window"]["steps"] == 2 and entry["window"]["steps_without_counts"] == 0 and entry["complete"]
    assert entry["unassigned"] == 3 and entry["unassigned_steps"] == 2


def test_explicit_zero_counters_survive_and_absent_ones_stay_absent():
    zeros = _load([_row(0, [1, 1], unassigned=0, left_out=[0, 0])])
    assert zeros["unassigned"] == 0 and zeros["left_out"] == [0, 0] and "not_computed" not in zeros
    absent = _load([_row(0, [1, 1])])
    assert absent["unassigned"] is None and absent["left_out"] is None
    assert absent["not_computed"] == {"unassigned": "not_recorded", "left_out": "not_recorded"}
    assert absent["unassigned_steps"] == 0 and absent["left_out_steps"] == 0


def test_one_missing_counter_is_not_summed_as_if_whole_and_leaves_the_ratios():
    entry = _load([_row(0, [1, 1], unassigned=2), _row(1, [1, 1])])
    assert entry["unassigned"] is None and entry["unassigned_steps"] == 1
    assert entry["not_computed"]["unassigned"] == "partial"
    assert entry["max_vio"] == 0.0 and entry["complete"] is True  # the counts are whole


@pytest.mark.parametrize(("key", "bad"), [
    ("unassigned", -3), ("unassigned", 2.0), ("unassigned", False), ("left_out", [1]), ("left_out", [0, -1]),
])
def test_an_invalid_counter_leaves_the_other_counter_and_the_load_intact(key, bad):
    row = _row(0, [1, 1], unassigned=0, left_out=[0, 0])
    row["moe_" + key]["r"] = bad
    other, zero = ("left_out", [0, 0]) if key == "unassigned" else ("unassigned", 0)
    rows = [row, _row(1, [1, 1], unassigned=0, left_out=[0, 0])]
    for size in (1, 2):
        own = ev.build_evidence(rows[:size])
        rank = own["expert_load"]["routers"]["r"]
        assert rank[key + "_steps"] == size - 1 and rank[other + "_steps"] == size
        peer = ev.build_evidence([_row(s, [1, 1], rank=1, unassigned=0, left_out=[0, 0]) for s in range(size)])
        group = ev.combine_rank_evidence({0: own, 1: peer})["expert_load"]["routers"]["r"]
        for entry, count in ((rank, size), (group, 2 * size)):
            assert entry["not_computed"] == {key: "invalid"}
            assert entry[key] is None and entry[other] == zero
            assert entry["complete"] is True and entry["counts"] == [count, count]
            assert entry["max_vio"] == 0.0 and entry["min_over_median"] == 1.0


def test_left_out_is_summed_per_expert_and_kept_apart_from_the_counts():
    entry = _load([_row(0, [1, 2, 0, 1], left_out=[1, 0, 2, 0]), _row(1, [1, 2, 0, 1], left_out=[0, 0, 1, 0])])
    assert entry["counts"] == [2, 4, 0, 2] and entry["left_out"] == [1, 0, 3, 0] and entry["left_out_steps"] == 2
    assert entry["assignments"] == 8  # the left-out entries are not assignments


def test_top_k_above_one_names_assignments_not_tokens():
    # Three tokens, each to two of four experts: 6 assignments. The population is assignments, with top_k beside it.
    entry = _load([_row(0, [2, 2, 1, 1], top_k=2)])
    assert entry["assignments"] == 6 and entry["top_k"] == 2 and not any("token" in key for key in entry)
    # mean 1.5 and maximum 2: 1/3; median 1.5 and minimum 1: 2/3
    assert entry["max_vio"] == pytest.approx(1 / 3) and entry["min_over_median"] == pytest.approx(2 / 3)


def test_a_top_k_that_changes_in_the_window_is_not_pooled_into_ratios():
    entry = _load([_row(0, [1, 1], top_k=1), _row(1, [2, 2], top_k=2)])
    assert entry["top_k"] is None and "max_vio" not in entry and "min_over_median" not in entry
    assert entry["not_computed"]["max_vio"] == "top_k_differs" and entry["complete"] is False
    assert entry["counts"] == [3, 3]


def test_a_router_that_changes_its_size_is_not_complete_and_its_counter_says_why():
    # Steps of 2, 3 and 2 experts, each recording its ids below 0: the counts hold the two steps of 2 experts alone.
    entry = _load([_row(0, [1, 1], unassigned=0), _row(1, [1, 1, 1], unassigned=0), _row(2, [1, 1], unassigned=0)])
    assert entry["complete"] is False and entry["counts"] == [2, 2]
    assert "max_vio" not in entry and "min_over_median" not in entry
    assert entry["unassigned"] is None and entry["unassigned_steps"] == 3
    assert entry["not_computed"] == {"max_vio": "experts_differ", "min_over_median": "experts_differ",
                                     "unassigned": "experts_differ", "left_out": "not_recorded"}


def test_a_top_k_not_recorded_is_named_so_not_as_one_that_differs():
    rows = [_row(s, [1, 2, 3, 6]) for s in range(2)]
    for row in rows:
        del row["moe_top_k"]
    entry = _load(rows)
    assert entry["complete"] is False and entry["top_k"] is None
    assert entry["not_computed"]["max_vio"] == entry["not_computed"]["min_over_median"] == "not_recorded"
    rows[0]["moe_top_k"] = {"r": 1}
    entry = _load(rows)
    assert entry["not_computed"]["max_vio"] == entry["not_computed"]["min_over_median"] == "partial"


def test_a_router_never_counted_has_no_block():
    assert "expert_load" not in ev.build_evidence([_row(0), _row(1)])


def test_a_router_refused_at_capture_has_no_entry_and_one_refused_later_leaves_its_window_not_complete():
    refused = [{**_row(s, [1, 1], router="ok"), "moe_refused": {"bad": "its top_k is 3 but it has 2 experts"}}
               for s in range(2)]
    load = ev.build_evidence(refused)["expert_load"]["routers"]
    assert list(load) == ["ok"]  # no entry, never zeros, for the router the capture refused
    # A negative count refuses the router from that record on: steps 0 and 1 are read, steps 2 and 3 are not.
    later = [_row(0, [1, 1]), _row(1, [1, 1]), _row(2, [5, -5]), _row(3, [1, 1])]
    entry = _load(later)
    assert entry["counts"] == [2, 2] and entry["complete"] is False
    assert entry["window"] == {"first_step": 0, "last_step": 3, "steps": 2, "steps_without_counts": 2}


def test_the_block_changes_no_run_state_no_check_and_no_incident(monkeypatch):
    # A zero total and a step without counts: both ratios unavailable and the window not complete.
    rows = [_row(0, [0, 0, 0, 0], unassigned=4), _row(1), _row(2, [0, 0, 0, 0], unassigned=4)]
    with_block = ev.build_evidence(rows)
    assert with_block["expert_load"]["routers"]["r"]["complete"] is False
    monkeypatch.setattr(_ev_moe._ExpertLoad, "block", lambda self, repeated, attempts, conflicts: None)
    without = ev.build_evidence(rows)
    assert "expert_load" not in without
    for key in ("run_state", "not_checked", "kind_checks", "incidents"):
        assert with_block.get(key) == without.get(key), key


# --- repeated steps, a second attempt, a rollback -------------------------------------------------------------


def test_a_step_written_twice_in_one_attempt_leaves_the_window_not_complete():
    evidence = ev.build_evidence([_row(0, [1, 1]), _row(1, [1, 1]), _row(1, [1, 1]), _row(2, [1, 1])])
    entry = evidence["expert_load"]["routers"]["r"]
    # Both writings of step 1 are read, so the sum holds step 1 twice: [4, 4] over 4 steps, and it is not complete.
    assert entry["counts"] == [4, 4] and entry["window"]["steps"] == 4 and entry["complete"] is False
    assert [i["steps"] for i in evidence["incidents"] if i["kind"] == "repeated_steps"] == [[1]]


def test_a_step_written_twice_in_a_resumed_attempt_leaves_the_window_not_complete():
    # Attempt 1 ran steps 0 to 5; attempt 2 resumed at step 3 and wrote step 4 twice: 0 to 2 of attempt 1 ([1, 1]
    # three times) and 3, 4, 4, 5 of attempt 2 ([2, 2] four times) = [11, 11] over 7 rows read in a window of 6 steps.
    # The window starts in attempt 1, so only the step read twice marks it not complete.
    rows = [_row(s, [1, 1], attempt=1) for s in range(6)] + [_row(s, [2, 2], attempt=2) for s in (3, 4, 4, 5)]
    evidence = ev.build_evidence(rows)
    entry = evidence["expert_load"]["routers"]["r"]
    assert entry["counts"] == [11, 11] and entry["window"]["steps"] == 7 and entry["complete"] is False
    assert [i["steps"] for i in evidence["incidents"] if i["kind"] == "repeated_steps"] == [[4]]


def test_a_second_attempt_that_restarts_the_numbering_leaves_the_window_not_complete():
    rows = [_row(s, [1, 1], attempt=1) for s in range(4)] + [_row(s, [2, 2], attempt=2) for s in range(4)]
    evidence = ev.build_evidence(rows)
    entry = evidence["expert_load"]["routers"]["r"]
    # The second attempt's rows replace the first's at steps 0 to 3: [2, 2] four times. The steps are reported as
    # written again, so the window does not read as the rank's whole routing.
    assert entry["counts"] == [8, 8] and entry["window"]["steps"] == 4 and entry["complete"] is False
    assert [i["kind"] for i in evidence["incidents"]] == ["repeated_steps"]


def test_a_resume_from_a_checkpoint_keeps_the_newer_rows_and_reads_complete():
    # Attempt 1 ran steps 0 to 5; attempt 2 resumed at step 3 and ran to 7: steps 0 to 2 of attempt 1 ([1, 1] three
    # times) and 3 to 7 of attempt 2 ([2, 2] five times) = [13, 13] over 8 steps.
    rows = [_row(s, [1, 1], attempt=1) for s in range(6)] + [_row(s, [2, 2], attempt=2) for s in range(3, 8)]
    rows[1]["seq"] = 5  # A schema 1 training row can have this extra key.
    rows.append({**_row(8, attempt=2), "schema_version": 2, "record": "scalars", "seq": 6, "scalars": {"x": 1}})
    evidence = ev.build_evidence(rows)
    entry = evidence["expert_load"]["routers"]["r"]
    assert entry["counts"] == [13, 13] and entry["complete"] is True
    assert entry["window"] == {"first_step": 0, "last_step": 7, "steps": 8, "steps_without_counts": 0}
    assert not any(i["kind"] == "repeated_steps" for i in evidence["incidents"])


def test_a_step_written_twice_only_in_rows_a_resume_replaced_leaves_the_window_complete():
    # Attempt 1 wrote steps 0 to 3, step 3 twice; attempt 2 resumed at step 2 and ran to 5. The rows read are steps 0
    # and 1 of attempt 1 ([1, 1] twice) and 2 to 5 of attempt 2 ([2, 2] four times) = [10, 10] over 6 steps, none
    # read twice. The run still reports step 3 as written again.
    rows = [_row(s, [1, 1], attempt=1) for s in (0, 1, 2, 3, 3)] + [_row(s, [2, 2], attempt=2) for s in range(2, 6)]
    evidence = ev.build_evidence(rows)
    entry = evidence["expert_load"]["routers"]["r"]
    assert entry["counts"] == [10, 10] and entry["complete"] is True
    assert entry["window"] == {"first_step": 0, "last_step": 5, "steps": 6, "steps_without_counts": 0}
    assert [i["steps"] for i in evidence["incidents"] if i["kind"] == "repeated_steps"] == [[3]]
    judge = ev.RankJudge()
    assert judge.feed(rows) == "ok"
    assert judge.evidence()["expert_load"] == evidence["expert_load"]


@pytest.mark.parametrize("previous", [(3,), (3, 3), ()], ids=["once", "twice", "never"])
def test_a_resume_skipping_a_previously_recorded_step_leaves_the_window_incomplete(previous):
    # Step 6 is outside the new window. A scalar logged at 3 is no training row.
    rows = [_row(s, [1, 1]) for s in (0, 1, 2, *previous, 4, 5, 6)]
    rows.append({**_row(3), "schema_version": 2, "record": "scalars", "seq": 0, "scalars": {"x": 1}})
    rows += [_row(s, [2, 2], attempt=2) for s in (2, 4, 5)]
    entry = _load(rows)
    assert entry["window"] == {"first_step": 0, "last_step": 5, "steps": 5, "steps_without_counts": 0}
    assert entry["counts"] == [8, 8] and entry["max_vio"] == 0.0 and entry["min_over_median"] == 1.0
    assert entry["complete"] is (not previous)
    judge = ev.RankJudge(samples=False)
    assert judge.feed_all(lambda: (rows[:-3], rows[-3:])) == "ok"
    assert judge.evidence()["expert_load"]["routers"]["r"] == entry


# --- one code path: the judge, fed whole and in parts -------------------------------------------------------------


def test_the_judge_fed_whole_or_in_parts_gives_the_block_build_evidence_gives():
    rows = [_row(s, [s % 3, 1, 2, s], unassigned=s % 2, left_out=[0, s % 2, 0, 1]) for s in range(9)]
    whole = ev.build_evidence(rows)["expert_load"]
    judge = ev.RankJudge()
    assert judge.feed(rows) == "ok"
    assert judge.evidence()["expert_load"] == whole
    parts = ev.RankJudge()
    for start in range(0, 9, 4):
        assert parts.feed(rows[start:start + 4]) == "ok"
    assert parts.evidence()["expert_load"] == whole
    # By hand: counts [0+1+2+0+1+2+0+1+2, 9, 18, 0+1+...+8] = [9, 9, 18, 36]; unassigned 4 (steps 1, 3, 5, 7)
    assert whole["routers"]["r"]["counts"] == [9, 9, 18, 36] and whole["routers"]["r"]["unassigned"] == 4
    assert whole["routers"]["r"]["left_out"] == [0, 4, 0, 9]


# --- the group of ranks ---------------------------------------------------------------------------------------


def _ranks(*per_rank: list[int], steps: range = range(1)) -> dict[int, dict[str, Any]]:
    return {rank: ev.build_evidence([_row(s, counts, rank=rank) for s in steps]) for rank, counts in enumerate(per_rank)}


def test_a_balanced_group_from_mirrored_ranks_is_pooled_before_the_ratios():
    # [0, 2, 2, 4] + [4, 2, 2, 0] = [4, 4, 4, 4]: 0 and 1; averaging the ranks' ratios would give 1 and 0
    view = ev.combine_rank_evidence(_ranks([0, 2, 2, 4], [4, 2, 2, 0]))
    group = view["expert_load"]["routers"]["r"]
    assert group["counts"] == [4, 4, 4, 4] and group["max_vio"] == 0.0 and group["min_over_median"] == 1.0
    assert group["ranks"] == [0, 1] and group["assignments"] == 16 and group["complete"] is True
    assert [e["expert_load"]["routers"]["r"]["max_vio"] for e in view["expert_load_by_rank"]] == [1.0, 1.0]
    vector = {"r": {"form": "counts", "point": "dispatched"}}
    choices = {"r": {"form": "scores", "point": "requested"}}
    first = dict(_row(0, [1, 3]), moe_source=vector)
    for source in (vector, choices):
        peer = dict(_row(0, [1, 3], rank=1), moe_source=source)
        separate = ev.combine_rank_evidence({0: ev.build_evidence([first]), 1: ev.build_evidence([peer])})
        assert "counts" not in separate["expert_load"]["routers"]["r"]
        assert [e["expert_load"]["routers"]["r"]["counts"] for e in separate["expert_load_by_rank"]] == [[1, 3]] * 2
    resumed = ev.build_evidence([first, dict(_row(1, [2, 2], attempt=2), moe_source=choices)])
    assert not resumed["moe_source"]["r"] and "expert_load" not in resumed
    assert any(e["check"] == "expert_load" and e["routers"] == ["r"] for e in resumed["not_checked"])


def test_only_a_consistent_assignment_population_can_build_a_detector_history():
    asked = {"r": {"form": "indices", "point": "requested"}}
    sent = {"r": {"form": "counts", "point": "dispatched"}}
    for idle in ([0, 0], [1, 0]):
        restart = [dict(_row(0, [999, 1]), moe_source=asked),
                   dict(_row(1, idle, attempt=2), moe_source=sent), _row(2, [999, 1], attempt=2)]
        result = ev.build_evidence(restart)
        assert ev.first_incident(result)["step"] == 2
        assert [i["step"] for i in result["incidents"] if i["kind"] == "moe_imbalance"] == [2]
    for attempt in (1, 2):
        for source in (asked, sent):
            rows = [_row(i, [1, 999]) for i in range(49)]
            rows[0]["moe_source"] = asked
            rows.append(dict(_row(49, [500, 500], attempt=attempt), moe_source=source))
            found = ev.build_evidence(rows)
            matches = source == asked
            assert any(hit["kind"] == "starved_experts" for hit in found["incidents"]) == matches
            assert found["kind_checks"]["starved_experts"]["enough_history"] == matches
            assert ("expert_load" in found) == matches
            if not matches:
                peer = ev.build_evidence([dict(r, rank=1) for r in rows])
                assert "expert_load" not in ev.combine_rank_evidence({0: found, 1: peer})

            history = [_row(i, [100] * 8, top_k=3) for i in range(18)]
            history[0]["moe_source"] = asked
            judge = ev.RankJudge()
            assert judge.feed(history) == "ok"
            jump = dict(_row(18, [799] + [1] * 7, attempt=attempt, top_k=3), moe_source=source)
            assert judge.feed([jump]) == "ok"
            assert any(hit["kind"] == "moe_imbalance" for hit in judge.evidence()["incidents"]) == matches


def test_unequal_rank_traffic_is_pooled_not_averaged():
    # [0, 2, 2, 4] (8) + [10, 10, 10, 10] (40) = [10, 12, 12, 14]: mean 12 and maximum 14: 1/6; median 12 and
    # minimum 10: 5/6. Averaging the ranks' ratios would give (1 + 0) / 2 and (0 + 1) / 2.
    group = ev.combine_rank_evidence(_ranks([0, 2, 2, 4], [10, 10, 10, 10]))["expert_load"]["routers"]["r"]
    assert group["max_vio"] == pytest.approx(1 / 6) and group["min_over_median"] == pytest.approx(5 / 6)


def test_a_rank_without_evidence_leaves_the_group_unavailable_and_keeps_the_other_rank():
    view = ev.combine_rank_evidence(_ranks([0, 2, 2, 4]), unknown_ranks={1: "no records"})
    group = view["expert_load"]["routers"]["r"]
    assert "max_vio" not in group and "counts" not in group and "complete" not in group
    assert group["not_computed"] == {"group": "rank_missing"} and group["missing_ranks"] == [1]
    assert group["ranks"] == [0]
    assert view["expert_load_by_rank"][0]["expert_load"]["routers"]["r"]["max_vio"] == 1.0


def test_a_rank_whose_router_was_refused_leaves_the_group_unavailable():
    by_rank = _ranks([1, 1])
    by_rank[1] = ev.build_evidence([{**_row(0, [1, 1], router="other", rank=1), "moe_refused": {"r": "refused"}}])
    group = ev.combine_rank_evidence(by_rank)["expert_load"]["routers"]["r"]
    assert group["not_computed"] == {"group": "rank_missing"} and group["missing_ranks"] == [1]


def test_a_rank_whose_capture_stopped_is_kept_out_of_the_pool():
    from test_evidence_all_ranks_attempt_without_steps import _status

    stopped = {"state": "capture_stopped", "capture_stopped": {"reason": "sink_error", "seconds": 2, "step": 2}}
    status = _status([{"rank": 0, "attempt": 1, "last_step": 2}, {"rank": 1, "attempt": 1, "last_step": 2, **stopped}])
    status["incidents"], status["world_size"] = [], None  # no world size: the stop alone keeps rank 1 out
    by_rank = {rank: {**evidence, "rank": rank, "last_step": 2,
                      "detection": {"source": "server", "state": "current", "report_attempt": 1}}
               for rank, evidence in _ranks([1, 1], [1, 1], steps=range(3)).items()}
    combined = ev.combine_rank_evidence(by_rank, status=status, status_expected=True)
    assert combined["unknown_ranks"] == [1]
    assert combined["expert_load"]["routers"]["r"] == {"router": "r", "ranks": [0], "missing_ranks": [1],
                                                       "not_computed": {"group": "rank_missing"}}


def _folder(tmp_path: Path, world: int, ranks: range = range(2)) -> Path:
    folder = tmp_path / "run"
    folder.mkdir()
    for rank in ranks:
        (folder / f"r1.rank{rank}.jsonl").write_text(
            "".join(json.dumps(_row(s, [1, 0, 2, 1], rank=rank)) + "\n" for s in range(3)))
    (folder / "r1.run.json").write_text(json.dumps({"run_id": "r1", "world_size": world}))
    return folder


def test_a_world_above_the_ranks_a_reader_lists_is_not_pooled_from_the_ranks_read(tmp_path):
    view = ev.all_ranks_evidence(_folder(tmp_path, 100_001))
    assert any(reason["code"] == "ranks_not_counted" for reason in view["run_state"]["reasons"])
    assert view["expert_load"]["routers"]["r"] == {
        "router": "r", "ranks": [0, 1], "missing_ranks": list(range(2, 18)), "missing_ranks_total": 99_999,
        "not_computed": {"group": "rank_missing"}}


def test_a_store_whose_status_names_a_world_above_the_ranks_listed_is_not_pooled(tmp_path):
    from test_evidence_all_ranks_attempt_without_steps import _store

    run = _store(tmp_path, [{"rank": 0, "attempt": 1, "last_step": 9}, {"rank": 1, "attempt": 1, "last_step": 9}])
    for rank in range(2):
        path = run / f"rank={rank}" / "incidents.json"
        report = json.loads(path.read_text())
        report["expert_load"] = ev.build_evidence([_row(s, [1, 0, 2, 1], rank=rank) for s in range(10)])["expert_load"]
        path.write_text(json.dumps(report))
    status = json.loads((run / "watchdog.json").read_text())
    pooled = ev.all_ranks_evidence(run)["expert_load"]["routers"]["r"]
    assert pooled["complete"] is True and pooled["counts"] == [20, 0, 40, 20]
    (run / "watchdog.json").write_text(json.dumps({**status, "world_size": 100_001}))
    assert ev.all_ranks_evidence(run)["expert_load"]["routers"]["r"] == {
        "router": "r", "ranks": [0, 1], "missing_ranks": list(range(2, 18)), "missing_ranks_total": 99_999,
        "not_computed": {"group": "rank_missing"}}


def test_the_missing_ranks_of_a_world_of_4096_with_one_rank_read_are_listed_16_and_counted(tmp_path):
    entry = ev.all_ranks_evidence(_folder(tmp_path, 4096, range(1)))["expert_load"]["routers"]["r"]
    assert entry == {"router": "r", "ranks": [0], "missing_ranks": list(range(1, 17)), "missing_ranks_total": 4095,
                     "not_computed": {"group": "rank_missing"}}
    assert len(json.dumps(entry)) < 200


def test_an_incomplete_rank_window_leaves_the_group_unavailable():
    by_rank = _ranks([1, 1], [1, 1], steps=range(2))
    by_rank[1] = ev.build_evidence([_row(0, [1, 1], rank=1), _row(1, rank=1)])
    group = ev.combine_rank_evidence(by_rank)["expert_load"]["routers"]["r"]
    assert "max_vio" not in group and group["not_computed"] == {"group": "rank_incomplete"}


def test_equal_window_summaries_cannot_prove_which_middle_steps_were_counted():
    by_rank = {}
    for rank, steps in enumerate(((0, 1, 3), (0, 2, 3))):
        rows = [_row(s, [1, 1], rank=rank) for s in steps]
        rows[1]["seq"] = 5  # Dropping this training row would make both windows look like just their endpoints.
        by_rank[rank] = ev.build_evidence(rows)
    for ranks in (by_rank, {r: json.loads(json.dumps(e)) for r, e in by_rank.items()}):
        view = ev.combine_rank_evidence(ranks)
        group = view["expert_load"]["routers"]["r"]
        assert group == {"router": "r", "ranks": [0, 1], "missing_ranks": [],
                         "not_computed": {"group": "rank_incomplete"}}
        for rank in view["expert_load_by_rank"]:
            entry = rank["expert_load"]["routers"]["r"]
            assert entry["complete"] is True and entry["counts"] == [3, 3]
            assert entry["window"] == {"first_step": 0, "last_step": 3, "steps": 3, "steps_without_counts": 0}


def test_sparse_steps_still_pool_for_one_rank_or_when_the_endpoints_are_all_the_steps():
    for ranks in (_ranks([1, 1], steps=range(0, 6, 2)), _ranks([1, 1], [2, 2], steps=range(0, 6, 3))):
        group = ev.combine_rank_evidence(ranks)["expert_load"]["routers"]["r"]
        assert group["complete"] is True and group["counts"] == [3 * len(ranks)] * 2


def test_ranks_with_other_windows_sizes_or_top_k_are_not_pooled():
    windows = _ranks([1, 1], [1, 1])
    windows[1] = ev.build_evidence([_row(0, [1, 1], rank=1), _row(1, [1, 1], rank=1)])
    assert ev.combine_rank_evidence(windows)["expert_load"]["routers"]["r"]["not_computed"] == {"group": "windows_differ"}
    sizes = _ranks([1, 1], [1, 1, 1])
    assert ev.combine_rank_evidence(sizes)["expert_load"]["routers"]["r"]["not_computed"] == {"group": "experts_differ"}
    top = _ranks([2, 2], [2, 2])
    top[1] = ev.build_evidence([_row(0, [2, 2], rank=1, top_k=2)])
    assert ev.combine_rank_evidence(top)["expert_load"]["routers"]["r"]["not_computed"] == {"group": "top_k_differs"}


def test_a_group_counter_is_summed_only_when_every_rank_recorded_it():
    by_rank = {0: ev.build_evidence([_row(0, [1, 1], unassigned=2)]),
               1: ev.build_evidence([_row(0, [1, 1], unassigned=0, rank=1)])}
    group = ev.combine_rank_evidence(by_rank)["expert_load"]["routers"]["r"]
    assert group["unassigned"] == 2 and group["left_out"] is None and group["not_computed"] == {"left_out": "not_recorded"}
    by_rank[1] = ev.build_evidence([_row(0, [1, 1], rank=1)])
    group = ev.combine_rank_evidence(by_rank)["expert_load"]["routers"]["r"]
    assert group["unassigned"] is None and group["not_computed"]["unassigned"] == "rank_missing_counter"
    assert group["max_vio"] == 0.0


def test_the_folder_view_pools_the_ranks_files(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    for rank, counts in ((0, [0, 2, 2, 4]), (1, [4, 2, 2, 0])):
        rows = [_row(s, counts, rank=rank) for s in range(3)]
        (folder / f"r1.rank{rank}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    view = ev.all_ranks_evidence(folder)
    # Three steps of each rank: [0, 6, 6, 12] + [12, 6, 6, 0] = [12, 12, 12, 12]
    group = view["expert_load"]["routers"]["r"]
    assert group["counts"] == [12, 12, 12, 12] and group["max_vio"] == 0.0 and group["min_over_median"] == 1.0
    assert [e["rank"] for e in view["expert_load_by_rank"]] == [0, 1]


# --- the same facts in the report, the store's evidence and the MCP answers ----------------------------------------


def test_the_report_and_the_evidence_read_back_from_it_carry_the_same_block(tmp_path):
    rows = [_row(s, [0, 2, 2, 4], unassigned=1, left_out=[0, 0, 1, 0]) for s in range(3)]
    judge = ev.RankJudge(samples=False)
    judge.feed(rows)
    evidence = judge.evidence()
    report = jd.report_from_evidence(evidence, attempt=1, last_step=2, steps=judge.count, moe_flagged=judge.moe_flagged())
    assert report["expert_load"] == evidence["expert_load"] == ev.build_evidence(rows)["expert_load"]
    folder = tmp_path / "runs" / "r1" / "rank=0"
    (folder / "attempt=1").mkdir(parents=True)
    (folder / "attempt=1" / f"part-{0:08}-{2:08}.parquet").write_bytes(b"")
    (folder / "attempts.json").write_text(json.dumps({"attempts": [{"attempt": 1}]}), encoding="utf-8")
    (folder / "incidents.json").write_bytes(jd.report_body(report))
    look = ev.read_server_report(folder)
    assert look["state"] == "current", look
    assert ev._report_evidence(folder, look, None)["expert_load"] == evidence["expert_load"]


def _call(where: Path, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    reply = mcp_server.call_tool(mcp_server.Source(where), 1, {"name": name, "arguments": arguments or {}})
    assert reply["result"]["isError"] is False, reply
    return json.loads(reply["result"]["content"][0]["text"])


def _wide(routers: int, experts: int, steps: int = 2) -> list[dict[str, Any]]:
    rows = []
    for step in range(steps):
        moe = {f"model.layers.{i}.mlp.gate": [2_000_000 + 7919 * ((i + e + step) % 97) for e in range(experts)]
               for i in range(routers)}
        rows.append({**_row(step), "moe": moe, "moe_top_k": dict.fromkeys(moe, 8),
                     "moe_unassigned": dict.fromkeys(moe, 0),
                     "moe_left_out": {name: [(e * 31) % 50_000 for e in range(experts)] for name in moe}})
    return rows


def test_the_judges_report_holds_a_block_of_48_routers_of_128_experts_well_within_the_intake():
    rows = _wide(48, 128)
    judge = ev.RankJudge(samples=False)
    judge.feed(rows)
    report = jd.report_from_evidence(judge.evidence(), attempt=1, last_step=1, steps=judge.count,
                                     moe_flagged=judge.moe_flagged())
    block = len(json.dumps(report["expert_load"], separators=(",", ":")))
    assert 60_000 < block < 150_000 and len(jd.report_body(report)) < jd.INTAKE_CAP // 100
    assert len(report["expert_load"]["routers"]) == 48


# --- a plain loop: assignments counted by hand against the capture's records ---------------------------------------


_PLAIN_LOOP = textwrap.dedent("""
    import json, sys, warnings
    import torch
    from torch import nn
    import tensorquill
    from tensorquill import evidence as ev

    IDS = [[0, 1], [3, -1], [3, 2], [-1, 3], [1, 3]]  # top-2, five tokens, two ids below 0

    class Ids(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("ids", torch.tensor(IDS))
            self.proj = nn.Linear(4, 4)

        def forward(self, h):
            return self.proj(h), self.ids.clone()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp, self.router = nn.Linear(4, 4), Ids()

        def forward(self, x):
            h = self.inp(x)
            return h.sum() + self.router(h)[0].sum()

    torch.manual_seed(0)
    model, sink = Model(), tensorquill.MemorySink()
    quiet = sys.argv[1] == "quiet"
    with warnings.catch_warnings():
        if quiet:
            warnings.simplefilter("ignore")
        session = tensorquill.init(model, sink=sink, routers={"router": tensorquill.Router(4, 2)})
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        for _ in range(3):
            opt.zero_grad()
            model(torch.ones(5, 4)).backward()
            opt.step()
        session.close()
    rows = [r for r in sink.records if r.get("seq") is None]
    print(json.dumps(ev.build_evidence(rows)["expert_load"]["routers"]["router"]))
""")


def _hand_counted() -> tuple[list[int], int]:
    counts, unassigned = [0, 0, 0, 0], 0
    for row in [[0, 1], [3, -1], [3, 2], [-1, 3], [1, 3]]:
        for expert in row:
            if expert < 0:
                unassigned += 1
            else:
                counts[expert] += 1
    return counts, unassigned


@pytest.mark.parametrize("flags", [[], ["-W", "error", "-W", "ignore:Failed to initialize NumPy"]],
                         ids=["plain", "warnings_as_errors"])
def test_a_plain_cpu_loop_pools_the_assignments_counted_by_hand(tmp_path, flags):
    # Without NumPy, importing PyTorch itself warns ("Failed to initialize NumPy"), which `-W error` would turn
    # into an error before the loop starts, so that one warning is let through.
    pytest.importorskip("torch")
    counts, unassigned = _hand_counted()
    assert counts == [1, 2, 1, 4] and unassigned == 2
    script = tmp_path / "loop.py"
    script.write_text(_PLAIN_LOOP)
    done = subprocess.run([sys.executable, *flags, str(script), "loud" if flags else "quiet"], capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    entry = json.loads(done.stdout.strip().splitlines()[-1])
    # Three steps of the same ids: [3, 6, 3, 12], 6 ids below 0, 24 assignments of five tokens at top-2.
    assert entry["counts"] == [3 * c for c in counts] and entry["unassigned"] == 3 * unassigned
    assert entry["assignments"] == 24 and entry["top_k"] == 2 and entry["complete"] is True
    # mean 6 and maximum 12: 1; median (3 + 6) / 2 = 4.5 and minimum 3: 2/3
    assert entry["max_vio"] == 1.0 and entry["min_over_median"] == pytest.approx(2 / 3)


def test_the_series_of_a_top_2_router_counts_assignments(tmp_path):
    # Three tokens, each to two of four experts: [2, 2, 1, 1] is 6 assignments, not 6 tokens.
    rows = [_row(s, [2, 2, 1, 1], top_k=2) for s in range(3)]
    capture = tmp_path / "r1.rank0.jsonl"
    capture.write_text("".join(json.dumps(row) + "\n" for row in rows))
    series = _call(capture, "get_series", {"kind": "router", "name": "r", "stat": "routed_tokens"})
    assert series["values"] == {"routed_tokens": [6, 6, 6]}


# --- no MCP answer of this version carries the block ------------------------------------------------------------


def _generated_block(routers: int, experts: int) -> dict[str, Any]:
    return {"routers": {f"model.layers.{r}.mlp.gate": {
        "router": f"model.layers.{r}.mlp.gate", "complete": True, "top_k": 8,
        "window": {"first_step": 0, "last_step": 9, "steps": 10, "steps_without_counts": 0},
        "counts": [123_456_789 + e for e in range(experts)], "experts": experts} for r in range(routers)}}


def _document(folder: Path, routers: int, experts: int, incidents: int, ranks: int,
              layers: int = 12) -> tuple[Path, dict[str, Any]]:
    """The bounded-reply tests' evidence of one rank, or their all-ranks view, with a block on each rank and the
    group's."""
    from test_mcp_bounded_replies import all_ranks, rank_evidence

    path = (rank_evidence(folder, incidents=incidents, layers=layers, name="load") if ranks == 1
            else all_ranks(folder, incidents=incidents, ranks=ranks, layers=layers))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["expert_load"] = _generated_block(routers, experts)
    if ranks > 1:
        document["expert_load_by_rank"] = [{"rank": r, "expert_load": _generated_block(routers, experts)}
                                           for r in range(ranks)]
    return path, document


def _calls(folder: Path) -> list[tuple[str, dict[str, Any]]]:
    """Every call of the bounded-reply tests' `every_call`, as it asks one source, and `list_incidents` at limits
    across 1 to 200."""
    from test_mcp_bounded_replies import every_call

    folder.mkdir()
    first, found = None, []
    for source, name, arguments in every_call(folder):
        if first is None:
            first = source
        if source is first:
            found.append((name, arguments))
    limits = sorted({*range(1, 201, 9), *range(54, 61), 200})
    return found + [("list_incidents", {"limit": limit}) for limit in limits]


def _checked_summary(source, arguments, reply):
    """The pointer costs bytes. Hold each answer to the last whole incident that fits, then compare the complete
    walks and both projections, including the incidents of the report before the wire cut."""
    from test_mcp_bounded_replies import expected, wire
    from test_mcp_run_summary import fitting, walk_ids

    shown = json.loads(reply["result"]["content"][0]["text"])
    full = mcp_server.get_run_summary(source, arguments)
    rank = arguments.get("rank")
    selection = {"order": "priority", **({"rank": rank} if rank is not None else {})}

    def prefix(count):
        listed = mcp_server.list_incidents(source, {**selection, "limit": count})
        entries = full["incidents"][:count]
        assert [e["id"] for e in entries] == [e["id"] for e in listed["incidents"]]
        cursor = listed["pagination"]["next_cursor"]
        return {"incidents": entries, "incidents_returned": count, "incidents_omitted": 300 - count,
                "incidents_continuation": {
                    "order": "priority", "rank": rank, "offset": count, "limit": 200, "remaining": 300 - count,
                    "cursor": cursor, "next_call": {"tool": "list_incidents", "arguments": {"cursor": cursor, "limit": 200}}}}

    assert shown["incident_count"] == full["incident_count"] == 300
    assert shown["incidents_sequence"] == full["incidents_sequence"] == {"matches_list_incidents": True, "listed_now": 300}
    assert "truncated" not in shown and wire(reply, 0) <= 50_000
    count = len(shown["incidents"])
    assert 0 < count < len(full["incidents"]) == 200
    for key, value in prefix(200).items():
        assert full[key] == value
    for key, value in prefix(count).items():
        assert shown[key] == value
    assert not fitting(0)({**shown, **prefix(count + 1)})
    ids = walk_ids(source, full)
    assert ids == walk_ids(source, shown)
    assert len(ids) == 300 and set(ids) == {name for name, _, _ in expected(300)}
    for key in ("incidents", "incidents_returned", "incidents_omitted", "incidents_continuation"):
        del shown[key]
    return shown, full, ids


def _replies(path: Path, calls: list[tuple[str, dict[str, Any]]]) -> list:
    source = mcp_server.Source(path)
    replies = []
    for name, arguments in calls:
        reply = mcp_server.call_tool(source, 1, {"name": name, "arguments": arguments})
        if name == "get_run_summary" and not reply["result"]["isError"]:
            replies.append(_checked_summary(source, arguments, reply))
        else:
            replies.append(json.dumps(reply, separators=(",", ":"), ensure_ascii=True))
    return replies


def _summary_names_the_block_and_holds_none_of_it(with_block: dict, bare: dict) -> None:
    """Only the pointer, missing block and sealed report identity distinguish the two projections."""
    named = [entry for entry in with_block["projection"]["left_out"] if entry["path"].endswith("expert_load")]
    assert [entry["call"]["tool"] for entry in named] == ["get_expert_load"], named
    assert set(named[0]) == {"path", "count", "reason", "call"} and set(named[0]["call"]) == {"tool", "arguments"}, named
    with_block["projection"]["left_out"].remove(named[0])
    assert "expert_load" not in json.dumps(with_block)
    assert not [entry for entry in bare["projection"]["left_out"] if "expert_load" in json.dumps(entry)]
    bare["learning_and_numerics"]["not_in_saved_evidence"].remove("expert_load")
    for answer in (with_block, bare):
        for key in ("generated_at_utc", "snapshot_id", "snapshot_sha256"):
            answer["snapshot"].pop(key)
    assert with_block == bare


def _same_answers(path: Path, document: dict[str, Any], calls: list[tuple[str, dict[str, Any]]]) -> int:
    """Each call answers on `document` what it answers on the same file with the block taken out here, byte for byte,
    and no answer holds the key. The run summary, where it answers, is the one call that speaks of the block. Gives
    how many run summaries answered."""
    path.write_text(json.dumps(document), encoding="utf-8")
    assert not {"expert_load", "expert_load_by_rank"} & set(mcp_server.Source(path).open(None)["evidence"])
    with_block = _replies(path, calls)
    bare = {key: value for key, value in document.items() if key not in ("expert_load", "expert_load_by_rank")}
    path.write_text(json.dumps(bare), encoding="utf-8")
    summaries = 0
    for call, one, other in zip(calls, with_block, _replies(path, calls), strict=True):
        if call[0] == "get_run_summary" and isinstance(one, tuple):
            assert isinstance(other, tuple)
            shown, full, ids = one
            bare_shown, bare_full, bare_ids = other
            assert ids == bare_ids
            _summary_names_the_block_and_holds_none_of_it(full, bare_full)
            _summary_names_the_block_and_holds_none_of_it(shown, bare_shown)
            summaries += 1
            continue
        if call[0] != "get_guide":  # the guide's text speaks of the tool, and is the same on any file
            assert "expert_load" not in one, call
        assert one == other, call
    return summaries


@pytest.mark.parametrize("ranks", [1, 4])
@pytest.mark.parametrize(("routers", "experts"), [(1, 4), (12, 64), (48, 128)])
def test_every_mcp_call_answers_on_a_file_with_the_block_what_it_answers_on_the_file_without_it(
        tmp_path, routers, experts, ranks):
    path, document = _document(tmp_path, routers, experts, 300, ranks)
    assert _same_answers(path, document, _calls(tmp_path / "calls")), "no run summary answered"


@settings(max_examples=5, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(routers=st.integers(1, 64), experts=st.integers(1, 6000), incidents=st.integers(0, 3000),
       limit=st.one_of(st.none(), st.integers(1, 200)), ranks=st.integers(1, 4))
def test_generated_files_with_the_block_answer_what_they_answer_without_it(
        tmp_path_factory, routers, experts, incidents, limit, ranks):
    path, document = _document(tmp_path_factory.mktemp("load"), routers, experts, incidents, ranks, layers=3)
    _same_answers(path, document, [("list_incidents", {} if limit is None else {"limit": limit}),
                                   ("get_all_ranks_status", {}), ("get_incident", {"id": "non_finite@100"})])


def test_compare_runs_answers_for_two_runs_with_other_blocks_what_it_answers_with_no_block(tmp_path, monkeypatch):
    for run, counts in (("r1", [0, 2, 2, 4]), ("r2", [4, 4, 0, 0])):
        (tmp_path / f"{run}.rank0.jsonl").write_text(
            "".join(json.dumps(_row(s, counts, run=run)) + "\n" for s in range(3)))
    loads = [ev.build_evidence(tmp_path / f"{run}.rank0.jsonl")["expert_load"] for run in ("r1", "r2")]
    assert loads[0] != loads[1]
    asked = {"name": "compare_runs", "arguments": {"runs": ["r1", "r2"]}}
    source = tmp_path / "r1.rank0.jsonl"
    with_blocks = _compared(source, asked)
    monkeypatch.setattr(_ev_moe._ExpertLoad, "block", lambda self, *args: None)
    assert "expert_load" not in ev.build_evidence(source)
    assert "expert_load" not in json.dumps(with_blocks)
    assert _compared(source, asked) == with_blocks


def _compared(source: Path, asked: dict[str, Any]) -> dict[str, Any]:
    """The comparison's answer without `written_at_ms`, the time it was written."""
    reply = mcp_server.call_tool(mcp_server.Source(source), 1, asked)
    assert reply["result"]["isError"] is False, reply
    answer = json.loads(reply["result"]["content"][0]["text"])
    assert isinstance(answer.pop("written_at_ms"), int)
    return answer
