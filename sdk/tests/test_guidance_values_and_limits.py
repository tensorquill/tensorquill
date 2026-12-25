"""Guidance kept within what its evidence document holds and within the limits of `evidence_guidance_common`.

Every incident is the detectors' own, changed only where a test says so, and every expected value is worked out from
what the case plants and from those limits.
"""

import copy
import time

import _guidance_cases as cases
from _guidance_cases import contract_problems, marked, wording_problems

from tensorquill import build_evidence
from tensorquill import evidence_guidance as guide
from tensorquill import evidence_guidance_common as guide_common
from tensorquill.evidence_all_ranks import combine_rank_evidence


def of_kind(evidence, kind, sanitize=str):
    found = [g for g in guide._read_guidance(evidence, sanitize=sanitize) if g is not None and g["kind"] == kind]
    assert len(found) == 1, [g["kind"] for g in found]
    return found[0]


def nested(depth):
    value = 0
    for _ in range(depth):
        value = [value]
    return value


CUT = "[[[[…]]]]"
"""What is left of a list nested deeper than six levels: `value` gives three levels as lists, and `text` writes three
more and marks the fourth as cut."""


def test_a_list_nested_thousands_deep_in_any_field_is_shown_cut_and_raises_nothing():
    deep = nested(5000)
    evidence = build_evidence(cases.twice_records())
    evidence["incidents"].append({"kind": deep, "class": "anomaly", "step": 3, "rank": 0, "detail": deep})
    repeated = next(hit for hit in evidence["incidents"] if hit["kind"] == "repeated_steps")
    repeated["repeated"] = deep
    read = guide._read_guidance(evidence, sanitize=str)
    unknown = next(g for g in read if g is not None and g["guidance_status"] == "unknown_kind_fallback")
    assert unknown["kind"] == CUT
    assert unknown["observed"]["summary"] == f"Incident of unrecognized kind '{CUT}' recorded at step 3."
    assert {fact["label"]: fact["value"] for fact in unknown["observed"]["facts"]}["detail"] == [[[CUT]]]
    known = next(g for g in read if g is not None and g["kind"] == "repeated_steps")
    assert known["observed"]["summary"] == f"{CUT} step number(s) were recorded more than once, the lowest being step 5."
    assert {fact["source_field"]: fact["value"] for fact in known["observed"]["facts"]}["repeated"] == [[[CUT]]]
    assert f"Only the first 1 of {CUT} repeated steps are listed." in known["incomplete_evidence_notes"]
    for found in guide._read_guidance(evidence, sanitize=marked):
        assert contract_problems(found) == [] and wording_problems(found) == []


def test_a_wide_value_below_the_depth_limit_reaches_the_sanitizer_cut_and_is_said_to_be_cut():
    handed = []

    def sanitize(text):
        handed.append(len(text))
        return text

    evidence = build_evidence(cases.twice_records())
    evidence["incidents"].append({"kind": cases.FUTURE_KIND, "class": "anomaly", "step": 3, "rank": 0,
                                  "detail": {"a": {"b": {"c": list(range(1_000_000)), "d": {"e": "x" * 5}}}}})
    started = time.perf_counter()
    found = of_kind(evidence, cases.FUTURE_KIND, sanitize=sanitize)
    took = time.perf_counter() - started
    detail = {fact["label"]: fact["value"] for fact in found["observed"]["facts"]}["detail"]
    assert detail == {"a": {"b": {"c": "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, …]", "d": "{'e': 'xxxxx'}"}}}
    assert max(handed) < 1_000, max(handed)
    assert took < 5.0, took


def test_the_label_of_a_list_the_detector_cut_gives_the_total_the_incident_holds_or_says_at_least():
    evidence = cases.INCOMPLETE["repeated_steps"]()

    def label(document):
        facts = of_kind(document, "repeated_steps")["observed"]["facts"]
        return [fact["label"] for fact in facts if fact["source_field"] == "steps"]

    assert label(evidence) == ["repeated steps (first 10 of 25)"]
    for count in (None, 19, "25", True, -1):
        changed = copy.deepcopy(evidence)
        incident = next(hit for hit in changed["incidents"] if hit["kind"] == "repeated_steps")
        if count is None:
            del incident["repeated"]
        else:
            incident["repeated"] = count
        assert label(changed) == ["repeated steps (first 10 of at least 20)"], count
    assert label(cases.VARIANTS["repeated_steps restarted numbering"]()) == ["repeated steps"]
    look = guide_common._Look({"kind": "moe_imbalance", "overloaded": list(range(1, 13))}, {}, str, rank=0, ranks=[0],
                              freshness="static_snapshot")
    assert look.facts(("experts listed as overloaded", "overloaded")) == [
        {"label": "experts listed as overloaded (first 10 of at least 12)", "value": list(range(1, 11)),
         "source_field": "overloaded"}]


def test_a_not_checked_entry_nested_far_too_deep_is_read_without_raising():
    combined = combine_rank_evidence({0: build_evidence(cases.twice_records())})
    combined["not_checked_by_rank"] = [{"rank": 0, "not_checked": [
        {"check": "repeated_steps", "kinds": ["repeated_steps"], "reason": nested(100_000)}]}]
    found = of_kind(combined, "repeated_steps")
    assert [(row["check"], row["reason"], row["ranks"]) for row in found["coverage_limits"]["not_checked_reasons"]] \
        == [("repeated_steps", CUT, [0])]
    alone = build_evidence(cases.twice_records())
    alone["not_checked"] = [{"check": nested(100_000), "reason": "a check named by no string"}]
    assert of_kind(alone, "repeated_steps")["coverage_limits"]["not_checked_reasons"] == []
