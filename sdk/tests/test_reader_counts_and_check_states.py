"""What the readers tell from records that already exist.

- The count a TrainCheck summary gives, and the sentences that say it. The summaries are written as its
  `build_violations_summary` writes them (the count and the list both come from its one list of failed results, one
  result for each invariant checked), or contradict that on purpose.
- The memory comparison when a judged rank has no reading and the others differ: `not_configured`, since the run's
  `checked` means checked on every judged rank, beside the incident found among the ranks with readings.
- What the all-ranks view made from one evidence per rank carries for a rank whose capture stopped.

The stores are written by hand: no part is read, so none needs `pyarrow` or the server binary.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import tensorquill
import tensorquill.evidence as ev
from tensorquill import evidence_guidance as guide
from tensorquill.evidence_all_ranks import combine_rank_evidence
from tensorquill.evidence_status import _report_evidence, read_status_once
from tensorquill.invariants import read_traincheck, traincheck_incident

from _guidance_cases import contract_problems, marked, wording_problems
from test_kind_checks import CUDA, HAND_RUN, hand_store, steps, three_ways

RECORDS = [{"run_id": "r", "step": s, "grad_norm": 1.0} for s in range(9)]
NOT_A_SUMMARY = "is not a TrainCheck violations summary"
ITERATIONS = ". TrainCheck counts its own iterations, which match TensorQuill's steps only without gradient accumulation"
COUNTED_ONCE = " (an invariant named in several traces is counted once)"


def _violation(name: str, first: int | None, last: int | None = None) -> dict:
    return {"display_name": name, "relation_type": "APIContainRelation", "first_step": first,
            "last_step": first if last is None else last, "occurrences": 1}


def _write(path: Path, violations: list[dict], count: int | None = None, first: int | None = None) -> Path:
    """A summary of `violations`; `count` is its `distinct_invariants_violated`, by default the length of the list,
    as TrainCheck writes it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    steps_given = [v["first_step"] for v in violations if v["first_step"] is not None]
    path.write_text(json.dumps({
        "first_violation_step": first if first is not None else (min(steps_given) if steps_given else None),
        "distinct_invariants_violated": len(violations) if count is None else count,
        "violations": violations,
    }), encoding="utf-8")
    return path


def _codes(evidence: dict) -> list[str]:
    return [reason["code"] for reason in evidence["run_state"]["reasons"]]


def _said(evidence: dict) -> tuple[str, str]:
    """The incident summary's text and the guidance's summary of the one TrainCheck incident, the guidance held to its
    contract and its wording gate."""
    [index] = [i for i, hit in enumerate(evidence["incidents"]) if hit["kind"] == "traincheck_violation"]
    guidance = guide._read_guidance(evidence, sanitize=str)[index]
    assert contract_problems(guidance) == []
    assert wording_problems(guide._read_guidance(evidence, sanitize=marked)[index]) == []
    return tensorquill.incident_summary(evidence), guidance["observed"]["summary"]


# A summary whose count and list disagree: TrainCheck writes both from one list, so neither half is taken over the
# other. The file is refused as not in the format, as any other file not in it is: the check is unavailable, the run
# degraded, and no incident is listed or left out on its word.
CONTRADICTIONS = {
    "a_count_of_one_with_no_violation_listed": (1, []),
    "a_count_of_zero_with_one_violation_listed": (0, [_violation("Optimizer.zero_grad() changes Parameter.grad", 3)]),
    "a_count_of_three_with_two_listed": (3, [_violation("a", 3), _violation("b", 4)]),
}


@pytest.mark.parametrize("case", list(CONTRADICTIONS))
def test_a_summary_whose_count_and_list_disagree_is_neither_a_clean_check_nor_a_finding(tmp_path, case):
    count, violations = CONTRADICTIONS[case]
    path = _write(tmp_path / "trace_run" / "violations_summary.json", violations, count=count)
    with pytest.raises(ValueError, match=NOT_A_SUMMARY):
        read_traincheck(path)
    evidence = tensorquill.build_evidence(RECORDS, traincheck=path.parent)
    assert evidence["incidents"] == []
    assert evidence["not_checked"] == [{"check": "traincheck", "reason": f"{path} {NOT_A_SUMMARY}"}]
    check = evidence["kind_checks"]["traincheck_violation"]
    assert (check["value"], check["check"], check["enough_history"]) == ("unavailable", "traincheck", False)
    assert evidence["run_state"]["state"] == "degraded" and "not_checked" in _codes(evidence)
    assert "traincheck" not in evidence


def test_one_contradicting_summary_in_a_results_folder_refuses_the_folder_as_any_malformed_one_does(tmp_path):
    folder = tmp_path / "check_results"
    _write(folder / "trace_a" / "violations_summary.json", [_violation("a", 3)])
    bad = _write(folder / "trace_b" / "violations_summary.json", [], count=1)
    evidence = tensorquill.build_evidence(RECORDS, traincheck=folder)
    assert evidence["incidents"] == [] and evidence["run_state"]["state"] == "degraded"
    assert evidence["not_checked"] == [{"check": "traincheck", "reason": f"{bad} {NOT_A_SUMMARY}"}]
    assert evidence["kind_checks"]["traincheck_violation"]["value"] == "unavailable"


def test_a_summary_that_agrees_with_itself_reads_as_before(tmp_path):
    clean = _write(tmp_path / "clean" / "violations_summary.json", [])
    evidence = tensorquill.build_evidence(RECORDS, traincheck=clean)
    assert evidence["incidents"] == [] and evidence["kind_checks"]["traincheck_violation"]["value"] == "checked"
    assert evidence["traincheck"] == {"distinct_invariants_violated": 0, "first_violation_step": None}
    found = _write(tmp_path / "found" / "violations_summary.json", [_violation("a", 3, 5)])
    evidence = tensorquill.build_evidence(RECORDS, traincheck=found)
    assert [i["kind"] for i in evidence["incidents"]] == ["traincheck_violation"]
    assert evidence["traincheck"] == {"distinct_invariants_violated": 1, "first_violation_step": 3}


# The count. TrainCheck's `distinct_invariants_violated` is its number of failed results in the trace, one for each
# invariant: its names are not unique (a relation's display name leaves parameters out), so two failed results of
# one name are two invariants. Over several summaries an invariant is known by its name alone, so the count is the
# fewest invariants that explain the files, and the sentences say "at least".

def test_two_failed_results_of_one_name_are_two_violated_invariants_as_traincheck_counts_them(tmp_path):
    name = "Optimizer.zero_grad() changes Parameter.grad: non-zero --> None"
    path = _write(tmp_path / "violations_summary.json", [_violation(name, 3, 7), _violation(name, 5, 6)])
    summary = read_traincheck(path)
    assert summary["distinct_invariants_violated"] == 2
    assert [v["first_step"] for v in summary["violations"]] == [3, 5]
    incident = traincheck_incident(summary, step=99)
    assert incident["distinct_invariants_violated"] == 2 and incident["step"] == 3
    evidence = tensorquill.build_evidence(RECORDS, traincheck=path)
    assert evidence["traincheck"] == {"distinct_invariants_violated": 2, "first_violation_step": 3}
    text, observed = _said(evidence)
    assert (f"TrainCheck reports 2 violated invariants, the first at its step 3: {name} (steps 3-7); {name} (steps 5-6)"
            + ITERATIONS) in text, text
    assert observed == (f"TrainCheck's results at {path} report 2 violated invariant(s); the first listed is {name}"
                        " (APIContainRelation), 1 time(s), from its step 3 to its step 7."), observed


def test_one_summarys_sentences_read_word_for_word_as_before(tmp_path):
    """One summary of two invariants with two names: the base read it the same, count and sentences."""
    path = _write(tmp_path / "violations_summary.json", [_violation("a", 3, 4), _violation("b", 6)])
    text, observed = _said(tensorquill.build_evidence(RECORDS, traincheck=path))
    assert ("TrainCheck reports 2 violated invariants, the first at its step 3: a (steps 3-4); b (steps 6-6)"
            + ITERATIONS) in text, text
    assert observed == (f"TrainCheck's results at {path} report 2 violated invariant(s); the first listed is a"
                        " (APIContainRelation), 1 time(s), from its step 3 to its step 4."), observed
    single = _write(tmp_path / "one" / "violations_summary.json", [_violation("c", None)])
    text, observed = _said(tensorquill.build_evidence(RECORDS, traincheck=single))
    assert "TrainCheck reports 1 violated invariant, the first at its step 8: c" + ITERATIONS in text, text
    assert observed == (f"TrainCheck's results at {single} report 1 violated invariant(s); the first listed is c"
                        " (APIContainRelation), 1 time(s), with no step given."), observed


def test_two_summaries_that_list_one_name_once_each_read_at_least_one(tmp_path):
    folder = tmp_path / "check_results"
    first = _write(folder / "trace_a" / "violations_summary.json", [_violation("a", 10)])
    second = _write(folder / "trace_b" / "violations_summary.json", [_violation("a", 4)])
    evidence = tensorquill.build_evidence(RECORDS, traincheck=folder)
    assert evidence["traincheck"] == {"distinct_invariants_violated": 1, "first_violation_step": 4}
    text, observed = _said(evidence)
    assert ("TrainCheck's summaries of 2 traces list at least 1 violated invariant" + COUNTED_ONCE
            + ", the first at its step 4: a (steps 4-4); a (steps 10-10)" + ITERATIONS) in text, text
    assert observed == (f"TrainCheck's summaries at {first}, {second} list at least 1 violated invariant(s)"
                        + COUNTED_ONCE + "; the first listed is a (APIContainRelation), 1 time(s), from its step 4"
                        " to its step 4."), observed


def test_two_summaries_where_one_lists_a_name_twice_read_at_least_two(tmp_path):
    folder = tmp_path / "check_results"
    first = _write(folder / "trace_a" / "violations_summary.json", [_violation("a", 10), _violation("a", 12)])
    second = _write(folder / "trace_b" / "violations_summary.json", [_violation("a", 4)])
    evidence = tensorquill.build_evidence(RECORDS, traincheck=folder)
    assert evidence["traincheck"] == {"distinct_invariants_violated": 2, "first_violation_step": 4}
    text, observed = _said(evidence)
    assert ("TrainCheck's summaries of 2 traces list at least 2 violated invariants" + COUNTED_ONCE
            + ", the first at its step 4: a (steps 4-4); a (steps 10-10); a (steps 12-12)" + ITERATIONS) in text, text
    assert observed == (f"TrainCheck's summaries at {first}, {second} list at least 2 violated invariant(s)"
                        + COUNTED_ONCE + "; the first listed is a (APIContainRelation), 1 time(s), from its step 4"
                        " to its step 4."), observed


def test_over_several_traces_a_name_counts_as_often_as_one_trace_lists_it(tmp_path):
    """Trace a lists two invariants named "a"; trace b one named "a" and one named "b". At least three invariants
    were violated: trace b's "a" may be one of trace a's (the same invariant in two traces is counted once, as
    before), and "b" is another."""
    folder = tmp_path / "check_results"
    _write(folder / "trace_a" / "violations_summary.json", [_violation("a", 10), _violation("a", 12)])
    _write(folder / "trace_b" / "violations_summary.json", [_violation("a", 4), _violation("b", 8)])
    merged = read_traincheck(folder)
    assert merged["distinct_invariants_violated"] == 3 and merged["first_violation_step"] == 4
    assert len(merged["violations"]) == 4 and len(merged["files"]) == 2


# The memory comparison: ranks 0 and 1 peak at 3 GiB, rank 2 at 12 GiB, rank 3 has no reading. The median of the
# three readings is 3 GiB: rank 2 is over 1.25 times it and over 1 GiB above it.
GIB = 1 << 30
HIGH = {"system": {"cuda": {"allocated": GIB, "reserved": 2 * GIB, "peak_allocated": 12 * GIB, "total": 16 * GIB}}}
MEMORY_NEEDS = "system.cuda (system=True) on every judged rank, and at least two ranks"
NO_CUDA = {"check": "cuda", "kinds": ["memory_growth", "memory_pressure", "allocator_retries"], "reason": "no CUDA"}
NOT_EVERY_RANK = {"value": "not_configured", "enough_history": False, "needs": MEMORY_NEEDS,
                  "ranks": {"checked": [0, 1, 2], "not_configured": [3]}}


def _memory_store(tmp_path: Path, *, planted: bool, rank_3_unavailable: bool = False) -> Path:
    return hand_store(tmp_path, {0: steps(60, **CUDA), 1: steps(60, **CUDA), 2: steps(60, **(HIGH if planted else CUDA)),
                                 3: steps(60)},
                      not_checked={3: [NO_CUDA]} if rank_3_unavailable else None)


def _folder_view(folder: Path) -> dict:
    """The all-ranks view made from one evidence per rank, as `compare` makes it from a store's current reports."""
    status = read_status_once(folder / "watchdog.json")
    per_rank, memory = {}, {}
    for rank_folder in sorted(folder.glob("rank=*")):
        look, number = ev.read_server_report(rank_folder), int(rank_folder.name.split("=")[1])
        per_rank[number] = {**_report_evidence(rank_folder, look, status), "last_step": look["report"].get("last_step")}
        memory[number] = look["report"].get("memory")
    return combine_rank_evidence(per_rank, status=status, status_expected=True, memory=memory)


def test_a_memory_comparison_without_every_judged_rank_reads_not_configured_beside_its_incident(tmp_path):
    """The run's `checked` means checked on every judged rank: rank 3 brought no reading, so the run's value stays
    `not_configured`, the ranks' states name rank 3 and the others, and the incident names the three ranks it compared
    and no other."""
    folder = _memory_store(tmp_path, planted=True)
    evidence, _, status = three_ways(folder, tmp_path)
    assert status["kinds"]["differs_by_rank"]["memory_imbalance"] == {"checked": "0-2", "not_configured": "3"}
    for view in (evidence, _folder_view(folder)):
        assert view["kind_checks"]["memory_imbalance"] == NOT_EVERY_RANK
        [incident] = view["run_incidents"]
        assert {key: incident[key] for key in ("kind", "step", "ranks", "median_peak_allocated", "peak_allocated")} == {
            "kind": "memory_imbalance", "step": 59, "ranks": [2], "median_peak_allocated": float(3 * GIB),
            "peak_allocated": {"0": 3 * GIB, "1": 3 * GIB, "2": 12 * GIB}}


def test_the_memory_comparison_without_an_incident_or_with_an_unreadable_rank_reads_as_before(tmp_path):
    control = _memory_store(tmp_path / "control", planted=False)
    for evidence in (ev.all_ranks_evidence(control), _folder_view(control)):
        assert evidence["run_incidents"] == []
        assert evidence["kind_checks"]["memory_imbalance"] == NOT_EVERY_RANK
    broken = _memory_store(tmp_path / "broken", planted=True, rank_3_unavailable=True)
    for evidence in (ev.all_ranks_evidence(broken), _folder_view(broken)):
        assert [(i["kind"], i["ranks"]) for i in evidence["run_incidents"]] == [("memory_imbalance", [2])]
        check = evidence["kind_checks"]["memory_imbalance"]
        assert (check["value"], check["reason"], check["ranks"]) == (
            "unavailable", "no CUDA", {"checked": [0, 1, 2], "unavailable": [3]})


# A rank whose capture stopped: rank 1 stopped at step 7, and its report lists what it did not check.

def _stopped_store(tmp_path: Path) -> Path:
    folder = hand_store(tmp_path, {0: steps(10), 1: steps(8)}, status=None, not_checked={1: [NO_CUDA]})
    entries = [{"rank": 0, "attempt": 1, "last_step": 9, "phase": "train", "state": "active", "severity": None,
                "stream": "open"},
               {"rank": 1, "attempt": 1, "last_step": 7, "phase": "train", "state": "capture_stopped", "severity": None,
                "stream": "open", "capture_stopped": {"reason": "sink_error", "seconds": 2, "step": 7}}]
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": HAND_RUN, "summary": "active", "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "world_size": 2, "missing_ranks": [], "ranks": entries,
        "pauses": {}, "recommended_silent_seconds": None, "incidents": []}), encoding="utf-8")
    return folder


def test_the_folder_view_carries_a_stopped_ranks_gaps_as_the_store_view_does(tmp_path):
    folder = _stopped_store(tmp_path)
    store = ev.all_ranks_evidence(folder)
    assert (store["judged_ranks"], store["unknown_ranks"], store["capture_stopped_ranks"]) == ([0], [1], [1])
    assert [entry.get("not_checked") for entry in store["ranks"]] == [None, [NO_CUDA]]
    combined = _folder_view(folder)
    assert (combined["judged_ranks"], combined["unknown_ranks"], combined["capture_stopped_ranks"]) == ([0], [1], [1])
    assert combined.get("not_checked_by_rank") == [{"rank": 1, "not_checked": [NO_CUDA]}]
    assert combined["run_state"]["state"] == store["run_state"]["state"] == "unknown"
    assert _codes(combined) == _codes(store) and "not_checked" in _codes(store), (_codes(combined), _codes(store))
