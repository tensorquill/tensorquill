"""Guidance kept within what its evidence document holds and within the limits of `evidence_guidance_common`.

Every incident is the detectors' own, changed only where a test says so, and every expected value is worked out from
what the case plants and from those limits.
"""

import copy
import json
import time

import _guidance_cases as cases
import _guidance_model_cases as model_cases
from _guidance_cases import contract_problems, marked, wording_problems

from tensorquill import build_evidence
from tensorquill import evidence as ev
from tensorquill import evidence_guidance as guide
from tensorquill import evidence_guidance_common as guide_common
from tensorquill import judge
from tensorquill import manifest
from tensorquill.evidence_all_ranks import combine_rank_evidence


def of_kind(evidence, kind, sanitize=str):
    found = [g for g in guide._read_guidance(evidence, sanitize=sanitize) if g is not None and g["kind"] == kind]
    assert len(found) == 1, [g["kind"] for g in found]
    return found[0]


def measured(guidance):
    return {entry["name"]: entry for entry in guidance["supporting_measurements"]}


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
    def read(width):
        handed = []

        def sanitize(text):
            handed.append(text)
            return text

        evidence = build_evidence(cases.twice_records())
        evidence["incidents"].append({"kind": cases.FUTURE_KIND, "class": "anomaly", "step": 3, "rank": 0,
                                      "detail": {"a": {"b": {"c": list(range(width)), "d": {"e": "x" * 5}}}}})
        found = of_kind(evidence, cases.FUTURE_KIND, sanitize=sanitize)
        return {fact["label"]: fact["value"] for fact in found["observed"]["facts"]}["detail"], handed

    detail, handed = read(1_000_000)
    assert detail == {"a": {"b": {"c": "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, …]", "d": "{'e': 'xxxxx'}"}}}
    assert max(len(text) for text in handed) < 1_000, max(len(text) for text in handed)
    assert (detail, handed) == read(guide_common._LIST_LIMIT + 1), len(handed)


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


def _nan_loss_records():
    """Ten steps of one attempt, each with an identified training loss; the one at step 7 is NaN."""
    return [cases.row(s, grad_norm=1.0, training_loss=cases.loss("nan" if s == 7 else 2.0)) for s in range(10)]


def _read_from_store(tmp_path, report):
    rank = tmp_path / "store" / "runs" / report["run_id"] / "rank=0"
    (rank / "attempt=1").mkdir(parents=True)
    (rank / "attempt=1" / "part-00000000-00000009.parquet").write_bytes(b"")
    (rank / "incidents.json").write_text(json.dumps(report))
    status = {"schema_version": 1, "run_id": report["run_id"], "summary": "active", "server_running": True,
              "refresh_seconds": 30.0, "written_at_ms": int(time.time() * 1000), "world_size": 1, "missing_ranks": [],
              "incidents": [], "ranks": [{"rank": 0, "attempt": 1, "last_step": 9, "state": "active"}]}
    return ev._report_evidence(rank, ev.read_server_report(rank), status)


NO_LOSS = "No record of this rank identified a training loss."


def test_a_store_report_carries_the_training_loss_block_exactly_where_a_record_identified_one(tmp_path):
    without = [cases.row(s, grad_norm=1.0) for s in range(9)] + [cases.row(9, grad_norm=float("nan"))]
    report = judge.report_from_evidence(build_evidence(without), attempt=1, last_step=9, steps=10)
    assert "training_loss" not in report
    read = _read_from_store(tmp_path / "without", report)
    assert read["detection"]["source"] == "server" and "training_loss" not in read
    found = of_kind(read, "non_finite", sanitize=marked)
    assert measured(found)["evidence.training_loss"]["note"] == NO_LOSS
    assert contract_problems(found) == [] and wording_problems(found) == []

    report = judge.report_from_evidence(build_evidence(_nan_loss_records()), attempt=1, last_step=9, steps=10)
    read = _read_from_store(tmp_path / "with", report)
    assert (read["training_loss"]["known"], read["training_loss"]["missing"]) == (10, 0)
    found = of_kind(read, "non_finite")
    assert measured(found)["evidence.training_loss"]["value"]["known"] == 10
    assert NO_LOSS not in json.dumps(found)


def test_a_gradients_entry_of_any_depth_width_or_type_is_shown_cut_and_raises_nothing():
    for planted, shown in ((nested(100_000), CUT), (list(range(1_000_000)), "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, …]"),
                           (12345, "12345"), ({"name": nested(100_000)}, CUT)):
        evidence = cases.COMPLETE["non_finite"]()
        next(hit for hit in evidence["incidents"] if hit["kind"] == "non_finite")["gradients"] = [planted, "<total>"]
        found = of_kind(evidence, "non_finite")
        assert found["location"]["entities"]["parameters"] == [shown], shown


def _imbalance(rows):
    evidence = build_evidence(rows)
    found = of_kind(evidence, "moe_imbalance")
    at = [s for s in evidence["samples"] if s["router"] == model_cases.ROUTER and s["step"] == found["location"]["step"]]
    return evidence, found, at


def test_the_router_counts_shown_are_the_incident_s_own_sample_where_its_step_was_written_twice():
    routed, even, uneven = model_cases.routed, model_cases.even(), model_cases.imbalance_counts()
    assignments = sum(uneven)

    _, found, at = _imbalance([routed(s, even) for s in range(26)]
                              + [routed(s, uneven if s >= 20 else even, attempt=2) for s in range(22)])
    assert found["location"]["step"] == 20 and [s["counts"] for s in at] == [uneven]
    own = measured(found)["evidence.samples at the incident's step"]["value"]
    assert (own["counts"], own["assignments"]) == (uneven, assignments)

    _, found, at = _imbalance([routed(s, even) for s in range(21)]
                              + [routed(s, uneven if s == 20 else even) for s in range(20, 30)])
    assert found["location"]["step"] == 20 and [s["counts"] for s in at] == [even, uneven]
    own = measured(found)["evidence.samples at the incident's step"]["value"]
    assert (own["counts"], own["assignments"]) == (uneven, assignments)
    assert "(overload_rule share)" in found["observed"]["summary"]

    evidence, found, at = _imbalance([routed(s, even) for s in range(20)] + [routed(20, uneven), routed(20, uneven)]
                                     + [routed(s, even) for s in range(21, 30)])
    assert found["location"]["step"] == 20 and [s["counts"] for s in at] == [uneven, uneven]
    entry = measured(found)["evidence.samples at the incident's step"]
    assert (entry["status"], entry["value"], entry["step"]) == ("unavailable", None, None)
    assert "overload_rule" not in found["observed"]["summary"]
    assert contract_problems(of_kind(evidence, "moe_imbalance", sanitize=marked)) == []
    assert wording_problems(of_kind(evidence, "moe_imbalance", sanitize=marked)) == []


def test_a_starved_expert_s_router_of_any_depth_width_or_type_is_shown_cut_and_raises_nothing():
    for planted, shown in ((nested(100_000), CUT), (list(range(1_000_000)), "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, …]"),
                           (7, "7")):
        handed = []

        def sanitize(text):
            handed.append(len(text))
            return text

        evidence = model_cases.COMPLETE["starved_experts"]()
        incident = next(hit for hit in evidence["incidents"] if hit["kind"] == "starved_experts")
        for expert in incident["experts"]:
            expert["router"] = planted
        found = of_kind(evidence, "starved_experts", sanitize=sanitize)
        assert found["location"]["entities"]["routers"] == [shown], shown
        assert max(handed) < 1_000, (shown, max(handed))


def _marks_in(text):
    import re

    return [(int(shown), int(count), path)
            for shown, count, path in re.findall(r"Only (\d+) of (\d+) are listed under (\S+?)\.(?= |$)", text)]


def _at_path(value, path):
    for key in path.split("."):
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def test_a_list_of_an_unknown_record_cut_at_the_top_or_inside_a_list_of_objects_is_marked_and_one_of_ten_is_not():
    for count in (10, 11):
        evidence = build_evidence(cases.twice_records())
        evidence["incidents"].append({"kind": cases.FUTURE_KIND, "class": "anomaly", "step": 3, "rank": 0,
                                      "names": [f"n{n}" for n in range(count)],
                                      "rows": [{"steps": list(range(count))}, {"steps": [1]}]})
        found = of_kind(evidence, cases.FUTURE_KIND)
        said = [mark for note in found["incomplete_evidence_notes"] for mark in _marks_in(note)]
        assert said == ([] if count == 10 else [(10, 11, "names"), (10, 11, "rows.0.steps")]), count
        facts = {fact["source_field"]: fact["value"] for fact in found["observed"]["facts"]}
        for shown, _, path in said:
            assert len(_at_path(facts, path)) == shown
        assert contract_problems(found) == [] and wording_problems(found) == []


def test_the_parameters_of_a_not_checked_entry_cut_at_ten_are_marked_under_their_entry():
    for count in (10, 11):
        evidence = cases.COMPLETE["grad_spike"]()
        evidence["not_checked"] = [
            {"check": "first", "kinds": ["grad_spike"], "reason": "not read", "records": 1, "step": 2},
            {"check": "second", "kinds": ["grad_spike"], "reason": "not read", "records": 1, "step": 2,
             "parameters": [f"layer.{n}.weight" for n in range(count)]}]
        found = of_kind(evidence, "grad_spike")
        said = [mark for note in found["incomplete_evidence_notes"] for mark in _marks_in(note)]
        assert said == ([] if count == 10 else [(10, 11, "coverage_limits.not_checked_reasons.1.parameters")]), count
        for shown, _, path in said:
            assert len(_at_path(found, path)) == shown
        assert contract_problems(found) == [] and wording_problems(found) == []


def test_a_not_checked_reason_cut_at_the_text_limit_says_where_the_whole_text_is():
    whole = " (cut here; the not_checked entry it comes from holds the whole text)"
    for length in (guide_common._TEXT_LIMIT, guide_common._TEXT_LIMIT + 1, 330):
        evidence = cases.COMPLETE["grad_spike"]()
        reason = ("r" * 9 + " ") * (length // 10) + "r" * (length % 10)
        evidence["not_checked"] = [{"check": "refused", "kinds": ["grad_spike"], "reason": reason, "records": 1,
                                    "step": 2}]
        found = of_kind(evidence, "grad_spike")
        shown = found["coverage_limits"]["not_checked_reasons"][0]["reason"]
        note = next(note for note in found["incomplete_evidence_notes"] if note.startswith("Not checked (refused)"))
        if length <= guide_common._TEXT_LIMIT:
            assert shown == reason and whole not in note
        else:
            assert len(shown) == guide_common._TEXT_LIMIT and shown.endswith("…") and note.endswith(whole), length
        assert contract_problems(found) == [] and wording_problems(found) == []


def test_a_group_on_several_ranks_says_the_not_checked_entries_that_name_a_rank_are_the_shown_rank_s():
    import _guidance_data_cases as data_cases

    said = "Ranks 0, 1 show this incident; the values and the batch shown are rank 0's"
    for listed in ((), (0, 1)):
        evidence = data_cases.VARIANTS["loss_mask_empty of an update on every rank"]()
        evidence["not_checked_by_rank"] = [
            {"rank": rank, "not_checked": [{"check": f"gap_of_rank_{rank}", "kinds": ["loss_mask_empty"],
                                            "reason": "not read", "records": 1, "step": 2}]} for rank in listed]
        found = of_kind(evidence, "loss_mask_empty")
        notes = found["incomplete_evidence_notes"]
        assert [n for n in notes if n.startswith("Not checked")] == (
            ["Not checked on rank(s) 0 (gap_of_rank_0), 1 record(s) from step 2: not read"] if listed else [])
        assert (said + (", and so are the not_checked entries that name a rank." if listed else ".")) in notes, listed
        assert contract_problems(found) == [] and wording_problems(found) == []


def test_a_run_refusal_keeps_its_own_ranks_apart_from_the_rank_showing_the_incident():
    import _guidance_data_cases as data_cases

    evidence = data_cases.VARIANTS["loss_mask_empty of an update on every rank"]()
    gap = {"check": "gap", "kinds": ["loss_mask_empty"], "reason": "not read", "records": 2, "step": 2}
    evidence["not_checked_by_rank"] = [{"rank": 0, "not_checked": [gap]}]
    for count in (10, 11):
        ranks = list(range(1, count + 1))
        evidence["not_checked"] = [{**gap, "ranks": [False, -1, "0", *ranks, 1]}]
        found = of_kind(evidence, "loss_mask_empty")
        local, run = found["coverage_limits"]["not_checked_reasons"]
        assert (local["ranks"], run["ranks"]) == ([0], ranks)
        notes = found["incomplete_evidence_notes"]
        assert "Not checked on rank(s) 0 (gap), 2 record(s) from step 2: not read" in notes
        shown = "1, 2, 3, 4, 5, 6, 7, 8, 9, 10" + (" and 1 more" if count == 11 else "")
        assert f"Not checked on rank(s) {shown} (gap), 2 record(s) in total from step 2: not read" in notes
        assert "Ranks 0, 1 show this incident; the values and the batch shown are rank 0's." in notes


def test_a_reason_the_sanitizer_replaces_whole_is_not_said_to_be_cut():
    evidence = cases.COMPLETE["grad_spike"]()
    evidence["not_checked"] = [{"check": "refused", "kinds": ["grad_spike"], "records": 1, "step": 2,
                                "reason": "reading it raised OSError at /home/alice/run/" + "r" * 300}]
    found = of_kind(evidence, "grad_spike", sanitize=manifest.sanitize_text)
    assert found["coverage_limits"]["not_checked_reasons"][0]["reason"] == "<redacted:private_path>"
    assert not any("(cut here;" in note for note in found["incomplete_evidence_notes"])
