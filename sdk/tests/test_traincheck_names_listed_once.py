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
KEPT = ". The steps given are those of the violations the incident keeps; it may not keep every violation, and one it" \
       " does not keep may be earlier or later"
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


# The guidance's summary names the first name of the line and gives what the incident's violations of that name give
# together: their occurrences summed, from the earliest of their first steps to the latest of their last steps.
OBSERVED = ("TrainCheck's summaries at {files} list at least {count} violated invariant(s) (an invariant named in"
            " several traces is counted once); the first listed is {name} (APIContainRelation), {times} time(s), from"
            " its step {first} to its step {last}.")


def _seen(name: str, first: int, last: int, times: int) -> dict:
    return {"display_name": name, "relation_type": "APIContainRelation", "first_step": first, "last_step": last,
            "occurrences": times}


def _observed(evidence: dict) -> str:
    return _guidance(evidence)["observed"]["summary"]


def _files(evidence: dict) -> str:
    return ", ".join(evidence["incidents"][0]["source"])


def test_the_guidance_gives_a_name_in_two_traces_with_its_occurrences_in_both_and_at_least_where_the_list_is_cut(
        tmp_path):
    """Two traces that each list x0 to x4 once: ten entries, the most the incident keeps, so a violation of x0 it does
    not keep may add to its occurrences and steps."""
    times, first = 1, 3
    evidence = _traces(tmp_path / "results", _named(first, 5), _named(first, 5))
    assert _observed(evidence) == OBSERVED.format(files=_files(evidence), count=5, name="x0",
                                                  times=f"at least {2 * times}", first=first, last=first) + KEPT[1:] + ".", \
        _observed(evidence)


def test_the_guidance_gives_a_name_in_two_traces_with_its_occurrences_summed_from_its_first_step_to_its_last(tmp_path):
    a_first, b_first = _seen("a", 3, 4, 2), _seen("a", 6, 8, 5)
    evidence = _traces(tmp_path / "results", [a_first, _seen("b", 5, 5, 1)], [b_first])
    assert _observed(evidence) == OBSERVED.format(
        files=_files(evidence), count=2, name="a", times=a_first["occurrences"] + b_first["occurrences"],
        first=a_first["first_step"], last=b_first["last_step"]), _observed(evidence)


def test_the_guidance_gives_a_first_name_listed_once_as_its_one_violation_gives_it(tmp_path):
    only = _seen("x0", 2, 6, 4)
    evidence = _traces(tmp_path / "results", [only, _seen("y0", 7, 7, 1)], [_seen("y0", 8, 9, 2)])
    assert _observed(evidence) == OBSERVED.format(
        files=_files(evidence), count=2, name="x0", times=only["occurrences"], first=only["first_step"],
        last=only["last_step"]), _observed(evidence)


NAME_CASES = {
    "the_same_five_names_in_two_traces": lambda: [_named(3, 5), _named(3, 5)],
    "a_name_in_two_traces": lambda: [[_seen("a", 3, 4, 2), _seen("b", 5, 5, 1)], [_seen("a", 6, 8, 5)]],
    "a_later_violation_of_the_first_name_not_kept": lambda: [[_seen("a", 1, 1, 1), _seen("b", 2, 2, 1)]] * 5
    + [[_seen("c", 1, 1, 1), _seen("a", 30, 31, 3)]],
}


@pytest.mark.parametrize("case", list(NAME_CASES))
def test_the_line_the_count_fact_and_the_guidance_give_the_first_name_alike(tmp_path, case):
    evidence = _traces(tmp_path / "results", *NAME_CASES[case]())
    line, observed = _line(evidence), _guidance(evidence)["observed"]
    [fact] = [f for f in observed["facts"] if f["source_field"] == "distinct_invariants_violated"]
    head, said = line.split(": ", 1)[1], observed["summary"].split("; the first listed is ", 1)[1]
    name, steps = head.split(" (steps ", 1)[0], head.split(" (steps ", 1)[1].split(")", 1)[0]
    assert said.startswith(name + " (")
    assert f"from its step {steps.replace('-', ' to its step ')}." in said
    assert fact["label"].endswith(", at least") and "list at least" in line and "list at least" in observed["summary"]
    assert (KEPT[2:] in line) is (KEPT[2:] in observed["summary"])


def _sentence(evidence: dict, name: str, relation: str, times: str, first: int, last: int) -> str:
    return (f"TrainCheck's summaries at {_files(evidence)} list at least 1 violated invariant(s) (an invariant named in"
            f" several traces is counted once); the first listed is {name} ({relation}), {times} time(s), from its"
            f" step {first} to its step {last}.")


def test_a_relation_not_given_beside_a_given_one_reads_not_recorded_as_one_alone_does(tmp_path):
    """The first trace's summary leaves relation_type out."""
    left_out = {key: value for key, value in _seen("a", 3, 4, 2).items() if key != "relation_type"}
    given = _seen("a", 5, 6, 1)
    evidence = _traces(tmp_path / "results", [left_out], [given])
    assert _observed(evidence) == _sentence(
        evidence, "a", f"not recorded, {given['relation_type']}", left_out["occurrences"] + given["occurrences"],
        left_out["first_step"], given["last_step"]), _observed(evidence)
    alone = _traces(tmp_path / "alone", [left_out], [{**left_out, "first_step": 5, "last_step": 6}])
    assert _observed(alone) == _sentence(alone, "a", "not recorded", 2 * left_out["occurrences"], 3, 6), _observed(alone)


def test_a_name_of_which_one_kept_violation_gives_no_occurrences_reads_at_least_the_others(tmp_path):
    """Both violations are kept, so the list is whole; the second gives no count."""
    counted = _seen("a", 2, 4, 3)
    uncounted = {**_seen("a", 5, 6, 0), "occurrences": None}
    evidence = _traces(tmp_path / "results", [counted], [uncounted])
    assert _observed(evidence) == _sentence(evidence, "a", counted["relation_type"],
                                            f"at least {counted['occurrences']}", counted["first_step"],
                                            uncounted["last_step"]), _observed(evidence)


def test_a_name_whose_violations_give_two_relations_gives_both(tmp_path):
    first, second = _seen("a", 3, 3, 1), {**_seen("a", 4, 4, 1), "relation_type": "EventContain"}
    evidence = _traces(tmp_path / "results", [first], [second])
    assert _observed(evidence) == _sentence(evidence, "a", f"{first['relation_type']}, {second['relation_type']}", 2,
                                            first["first_step"], second["last_step"]), _observed(evidence)


def test_the_clause_on_kept_steps_does_not_say_a_violation_was_left_out_where_ten_were_kept_and_none_cut(tmp_path):
    evidence = _traces(tmp_path / "results", _named(3, 5), _named(3, 5))
    assert len(evidence["incidents"][0]["violations"]) == SHOWN
    for text in (_line(evidence), _observed(evidence)):
        assert KEPT[2:] in text and "; a violation it does not keep may be" not in text, text


def _hand_written(folder: Path, *traces: list[dict]) -> dict:
    """Summaries as a hand-written file may hold them: a step or a count TrainCheck itself does not write."""
    for number, violations in enumerate(traces):
        path = folder / f"trace_{number}" / "violations_summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"first_violation_step": None, "distinct_invariants_violated": len(violations),
                                    "violations": violations}), encoding="utf-8")
    return tensorquill.build_evidence(RECORDS, traincheck=folder)


def test_a_negative_occurrence_count_is_not_summed_or_given_as_a_count(tmp_path):
    negative, counted = _seen("a", 3, 4, -7), _seen("a", 5, 6, 3)
    evidence = _hand_written(tmp_path / "two", [negative], [counted])
    assert [v["occurrences"] for v in evidence["incidents"][0]["violations"]] == [-7, 3]
    assert _observed(evidence) == _sentence(evidence, "a", "APIContainRelation", f"at least {counted['occurrences']}",
                                            3, 6), _observed(evidence)
    alone = _hand_written(tmp_path / "one", [negative])
    assert "-7 time(s)" not in _observed(alone) and ", not recorded time(s), from its step 3" in _observed(alone)
    ordinary = _hand_written(tmp_path / "ordinary", [counted])
    assert ", 3 time(s), from its step 5 to its step 6." in _observed(ordinary)


def test_a_relation_that_is_not_text_reads_not_recorded(tmp_path):
    listed, given = {**_seen("a", 3, 4, 1), "relation_type": ["x", "y"]}, _seen("a", 5, 6, 1)
    evidence = _hand_written(tmp_path / "two", [listed], [given])
    assert _observed(evidence) == _sentence(evidence, "a", "not recorded, APIContainRelation", 2, 3, 6), \
        _observed(evidence)
    for number, relation in enumerate(({"k": 1}, 5, ["x"])):
        alone = _hand_written(tmp_path / f"one-{number}", [{**_seen("a", 3, 4, 1), "relation_type": relation}])
        assert "the first listed is a (not recorded), 1 time(s)" in _observed(alone), _observed(alone)


def test_a_violation_with_no_step_is_said_beside_the_steps_of_its_name(tmp_path):
    stepped = _seen("a", 3, 4, 1)
    for number, missing in enumerate(({"first_step": None, "last_step": None}, {"last_step": None},
                                       {"first_step": None})):
        evidence = _hand_written(tmp_path / f"missing-{number}", [stepped],
                                 [{**_seen("a", 5, 6, 1), **missing}])
        assert _observed(evidence).endswith("; one or more of its violations give no first or last step."), \
            _observed(evidence)
    whole = _hand_written(tmp_path / "whole", [stepped], [_seen("a", 5, 6, 1)])
    assert _observed(whole) == _sentence(whole, "a", "APIContainRelation", 2, 3, 6), _observed(whole)
