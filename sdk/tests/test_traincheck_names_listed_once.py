"""The names and the count of TrainCheck summaries in the sentences that give them, read from more than one summary.

TrainCheck writes one summary for each trace, and the same invariant violated in two traces is listed in both. The
incident summary's line lists each name once and, whenever the count is above the names it shows, says at least how
many more there are. Where the incident may not hold every violation its summaries list (it keeps at most `SHOWN`, or
it lists fewer than its count), one clause says that the steps given are those of the violations it keeps. The count's fact in the guidance says "at least" where the incident summary's line and the
guidance's summary say it. One summary reads as before. The summaries are written as TrainCheck's
`build_violations_summary` writes them.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import tensorquill
from tensorquill import evidence_guidance as guide
from tensorquill.invariants import SHOWN

from _guidance_cases import contract_problems, marked, wording_problems

RECORDS = [{"run_id": "r", "step": s, "grad_norm": 1.0} for s in range(9)]
ITERATIONS = ". TrainCheck counts its own iterations, which match TensorQuill's steps only without gradient accumulation"
SEVERAL = "TrainCheck's summaries of {traces} traces list at least {count} violated invariants (an invariant named in" \
          " several traces is counted once), the first at its step {first}: "
KEPT = ". The steps given are those of the violations the incident keeps; a violation it does not keep may be earlier" \
       " or later"
COUNT_FACT = "distinct invariants violated, over every file read"


def _violation(name: str, first: int, last: int | None = None) -> dict:
    return {"display_name": name, "relation_type": "APIContainRelation", "first_step": first,
            "last_step": first if last is None else last, "occurrences": 1}


def _write(path: Path, violations: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"first_violation_step": min(v["first_step"] for v in violations),
                                "distinct_invariants_violated": len(violations), "violations": violations}),
                    encoding="utf-8")


def _traces(folder: Path, *traces: list[dict]) -> dict:
    for number, violations in enumerate(traces):
        _write(folder / f"trace_{number}" / "violations_summary.json", violations)
    return tensorquill.build_evidence(RECORDS, traincheck=folder)


def _line(evidence: dict) -> str:
    [line] = [text for text in tensorquill.incident_summary(evidence).splitlines() if "TrainCheck" in text]
    return line


def _guidance(evidence: dict) -> dict:
    [index] = [i for i, hit in enumerate(evidence["incidents"]) if hit["kind"] == "traincheck_violation"]
    found = guide._read_guidance(evidence, sanitize=str)[index]
    assert contract_problems(found) == []
    assert wording_problems(guide._read_guidance(evidence, sanitize=marked)[index]) == []
    return found


def _named(first: int, count: int, prefix: str = "x") -> list[dict]:
    return [_violation(f"{prefix}{n}", first + n) for n in range(count)]


def test_two_traces_that_list_the_same_five_names_list_each_name_once_and_at_least_the_rest(tmp_path):
    """Ten entries, the most the incident keeps: it cannot tell them from more, so the line says that the steps are
    those of the violations it keeps, though here none was left out."""
    evidence = _traces(tmp_path / "results", _named(3, 5), _named(3, 5))
    assert len(evidence["incidents"][0]["violations"]) == SHOWN
    assert (SEVERAL.format(count=5, traces=2, first=3) + "x0 (steps 3-3); x1 (steps 4-4); x2 (steps 5-5); and at least 2 more" + KEPT
            + ITERATIONS) in _line(evidence), _line(evidence)


def test_four_traces_whose_kept_entries_name_three_invariants_say_at_least_one_more(tmp_path):
    """Sixteen entries, of which the incident keeps a four times, b four times and c twice: d, violated at step 9 in
    every trace, is not kept, and the count of 4 is above the three names shown."""
    trace = [_violation("a", 1), _violation("b", 2), _violation("c", 3), _violation("d", 9)]
    evidence = _traces(tmp_path / "results", *[trace] * 4)
    assert (SEVERAL.format(count=4, traces=4, first=1) + "a (steps 1-1); b (steps 2-2); c (steps 3-3); and at least 1"
            " more" + KEPT + ITERATIONS) in _line(evidence), _line(evidence)


def test_a_name_whose_later_violation_was_not_kept_is_given_with_the_steps_kept_and_the_line_says_so(tmp_path):
    """c was violated at step 8 in the fourth trace; the incident keeps the ten earliest entries, c at step 3 twice."""
    trace = [_violation("a", 1), _violation("b", 2), _violation("c", 3)]
    evidence = _traces(tmp_path / "results", trace, trace, trace,
                       [_violation("a", 1), _violation("b", 2), _violation("c", 8)])
    line = _line(evidence)
    assert (SEVERAL.format(count=3, traces=4, first=1) + "a (steps 1-1); b (steps 2-2); c (steps 3-3)" + KEPT
            + ITERATIONS) in line, line
    assert line.count(KEPT) == 1


def test_two_traces_that_list_the_same_four_names_list_each_once_and_at_least_the_rest(tmp_path):
    """Eight entries, all kept: no word on the steps."""
    evidence = _traces(tmp_path / "results", _named(3, 4), _named(3, 4))
    assert (SEVERAL.format(count=4, traces=2, first=3) + "x0 (steps 3-3); x1 (steps 4-4); x2 (steps 5-5); and at least 1 more"
            + ITERATIONS) in _line(evidence), _line(evidence)


def test_a_name_listed_in_two_traces_is_given_from_its_first_step_in_either_to_its_last(tmp_path):
    evidence = _traces(tmp_path / "results", [_violation("a", 3, 5), _violation("b", 4)],
                       [_violation("a", 6, 9), _violation("c", 7)])
    assert (SEVERAL.format(count=3, traces=2, first=3) + "a (steps 3-9); b (steps 4-4); c (steps 7-7)" + ITERATIONS) in _line(evidence)


def test_two_traces_with_different_names_list_each_and_at_least_the_rest(tmp_path):
    evidence = _traces(tmp_path / "results", _named(3, 2), _named(4, 2, prefix="y"))
    assert (SEVERAL.format(count=4, traces=2, first=3) + "x0 (steps 3-3); x1 (steps 4-4); y0 (steps 4-4); and at least 1 more"
            + ITERATIONS) in _line(evidence), _line(evidence)


@pytest.mark.parametrize("files, expected", [
    (["trace_0/violations_summary.json"], "TrainCheck reports 3 violated invariants, the first at its step 3: ; and 3"
                                          " more" + ITERATIONS),
    (["trace_0/violations_summary.json", "trace_1/violations_summary.json"],
     SEVERAL.format(count=3, traces=2, first=3) + "; and at least 3 more" + KEPT + ITERATIONS),
], ids=["one_summary_as_before", "two_summaries"])
def test_a_count_with_no_names_listed_says_at_least_the_count_more_for_several_summaries(tmp_path, files, expected):
    """The reader refuses a summary whose count and list disagree; a document can still hold such an incident."""
    evidence = copy.deepcopy(_traces(tmp_path / "results", [_violation("a", 3)]))
    [incident] = evidence["incidents"]
    incident.update({"distinct_invariants_violated": 3, "violations": [], "source": files})
    assert expected in _line(evidence), _line(evidence)


@pytest.mark.parametrize("traces, label, at_least", [
    (1, COUNT_FACT, False),
    (2, COUNT_FACT + ", at least", True),
], ids=["one_summary", "two_summaries"])
def test_the_count_fact_says_at_least_where_the_summary_line_and_the_observed_line_do(tmp_path, traces, label, at_least):
    evidence = _traces(tmp_path / "results", *([_violation("a", 3), _violation("b", 4)] for _ in range(traces)))
    observed = _guidance(evidence)["observed"]
    [fact] = [f for f in observed["facts"] if f["source_field"] == "distinct_invariants_violated"]
    assert fact == {"label": label, "value": 2, "source_field": "distinct_invariants_violated"}
    assert ("at least 2" in _line(evidence)) is at_least
    assert ("at least 2" in observed["summary"]) is at_least
