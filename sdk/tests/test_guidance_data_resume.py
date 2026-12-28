"""The data, batch-plan and resume forms of the guidance catalog, each read from an incident that the detector raised
on records a training loop writes. Every expected value is worked out from the constants planted in
`_guidance_data_cases`, never taken from the form under test."""

import copy
import json

import pytest

import _guidance_cases as base
import _guidance_data_cases as cases
from _guidance_cases import contract_problems, marked, wording_problems
from tensorquill import build_evidence, data_checks, evidence_batch
from tensorquill import evidence_guidance as guide
from tensorquill import evidence_guidance_data, evidence_guidance_resume
from tensorquill.evidence_all_ranks import combine_rank_evidence

PLAN = evidence_batch.KIND
DATA_KINDS = ("data_stalled", "epoch_order_repeated", "loss_mask_empty", "duplicate_batches",
              "packed_position_mismatch", "packed_first_token_supervised", "packed_padding_supervised",
              "reply_terminator_masked")
RESUME_KINDS = ("resume_lr_change", "resume_data_mismatch", "resume_incomplete", "resume_config_mismatch")
UPDATES = ("planned", "attempted", "before_session", "recorded", "applied", "skipped", "partly_skipped", "unknown")
PASSED_OVER = (
    "observed ({observed}) is below what step {step} gives: step numbers before it have no record, and each of them can"
    " only add to the count, so observed is the least number of updates there can have been, a lower bound.")
NOT_TAKEN = (
    "The batch_plan block shows {before} updates before the session and {attempted} attempted in all, where the"
    " detector's own count is {compared}: the count before the session was shown and not taken, so observed is the"
    " least number of updates there can have been, a lower bound.")
NO_COUNT = (
    "before_session is null in the batch_plan block: the count of updates before the session was not known, or the"
    " step numbers did not bear it out. observed is then the least number of updates there can have been, a lower"
    " bound, and no earlier count is filled in.")
NEWEST = (
    "The batch_plan block is the newest attempt's: it counts {attempted} updates attempted, {before} of them before its"
    " session, against {recorded} recorded. It does not show whether the count of the incident's own attempt was whole,"
    " so observed is said as the least number of updates there can have been, a lower bound.")
KEY_NOTE = (
    "lower_bound is true on the incident: a step number before it has no record, or its attempt's count before the"
    " session was not judged, so observed is the least number of updates there can have been, a lower bound.")
LOWER_BOUND_NOTE = (
    "Step {step} is the record at which the count the detector made passed the plan's total. That count is the least"
    " there can have been, so the total may have been passed at an earlier update, and no step is named as the first"
    " past it.")


def plain(evidence):
    return guide._read_guidance(evidence, sanitize=str)


def incidents(evidence):
    return (evidence["incidents"] if "incidents" in evidence
            else [group["incident"] for group in evidence["incident_groups"]] + evidence["run_incidents"])


def key_of(incident):
    return incident["kind"], incident.get("category") if incident["kind"] == PLAN else None


def one(evidence, kind, category=None):
    """The guidance and the incident of the only incident of this kind and category in a document."""
    (index, incident), = [(i, hit) for i, hit in enumerate(incidents(evidence)) if key_of(hit) == (kind, category)]
    guidance = plain(evidence)[index]
    assert contract_problems(guidance) == []
    # The wording is judged on what this package wrote: the run's own text is bracketed and left out.
    assert wording_problems(guide._read_guidance(evidence, sanitize=marked)[index]) == []
    return guidance, incident


def case(table, name):
    kind, _, category = name.partition(" ")
    return one(getattr(cases, table)[name](), kind, category or None)


def facts(guidance):
    return {fact["source_field"]: fact["value"] for fact in guidance["observed"]["facts"]}


def measured(guidance):
    return {entry["name"]: entry for entry in guidance["supporting_measurements"]}


def when(guidance):
    timing = guidance["timing"]
    return timing["first_affected_step"], timing["detected_at_step"], timing["through_step"], timing["lag_kind"]


def reasons(guidance):
    return [(row["check"], row["first_step"]) for row in guidance["coverage_limits"]["not_checked_reasons"]]


def test_each_of_the_sixteen_forms_has_a_complete_and_an_incomplete_case_from_the_detectors():
    data = {(kind, None) for kind in DATA_KINDS} | {(PLAN, category) for category in evidence_batch.CATEGORIES}
    resume = {(kind, None) for kind in RESUME_KINDS}
    assert set(evidence_guidance_data._FORMS) == set(evidence_guidance_data._HYPOTHESES) == data
    assert set(evidence_guidance_resume._FORMS) == set(evidence_guidance_resume._HYPOTHESES) == resume
    assert len(data) == 12 and len(resume) == 4 and (data | resume) <= set(guide._FORMS)
    names = {" ".join(part for part in key if part) for key in data | resume}
    assert set(cases.COMPLETE) == set(cases.INCOMPLETE) == names
    first_steps = {
        "data_stalled": cases.STALL_FROM, "epoch_order_repeated": cases.ORDER_PASS, "loss_mask_empty": cases.EMPTY_STEP,
        "duplicate_batches": cases.DUPLICATE_FROM, "reply_terminator_masked": cases.MASKED_STEP,
        **dict.fromkeys(cases.PACKED_FIELDS, cases.PACKED_STEP), **dict.fromkeys(RESUME_KINDS, cases.RESUME_AT),
        PLAN + " grouping": cases.SHORT_STEP, PLAN + " units": cases.ROWS_STEP,
        # Numbered from 0, the first update past a plan of three is step 3; the restored session begins at step 5.
        PLAN + " total_updates": cases.UPDATES_PLANNED, PLAN + " plan_inconsistent": 5}
    for name in sorted(names):
        whole, incident = case("COMPLETE", name)
        partial, other = case("INCOMPLETE", name)
        for guidance, hit in ((whole, incident), (partial, other)):
            assert guidance["guidance_status"] == "known" and guidance["location"]["step"] == hit["step"]
            assert guidance["location"]["microbatch"]["status"] == "not_applicable", name
            assert 3 <= len(guidance["hypotheses"]["items"]) <= 4
        assert incident["step"] == first_steps[name], name
        assert whole["incomplete_evidence_notes"] == [], name
        assert whole["coverage_limits"]["kind_check_state"] == "checked", name
        assert partial["incomplete_evidence_notes"], name
    # A total judged in a session that started at step 10 without its earlier count: the fourth record is step 13.
    assert case("INCOMPLETE", PLAN + " total_updates")[1]["step"] == 10 + cases.UPDATES_PLANNED


def test_a_stalled_loader_is_dated_at_its_first_stuck_record_and_its_reason_decides_what_is_said():
    last = cases.STALL_FROM + data_checks.DATA_STALL_STEPS - 1
    guidance, incident = case("COMPLETE", "data_stalled")
    assert incident["reason"] == "same_batch"
    assert guidance["observed"]["summary"] == (
        f"From step {cases.STALL_FROM} through step {last}, {data_checks.DATA_STALL_STEPS} records in a row each drew"
        f" again the batch last drawn before the run (batch hash {base.digest(cases.STALL_FROM - 1)}).")
    assert facts(guidance) == {"reason": "same_batch", "through_step": last,
                               "batch_hash": base.digest(cases.STALL_FROM - 1)}
    assert when(guidance) == (cases.STALL_FROM, last, last, "confirmation_streak")
    assert guidance["timing"]["interval_note"].startswith(
        f"Step {cases.STALL_FROM}, the first record of the run, drew again the batch last drawn before the run; the"
        " incident does not name the step that drew it first.")
    assert (guidance["location"]["rank"], guidance["location"]["attempt"]) == (0, None)

    bare, incident = case("INCOMPLETE", "data_stalled")
    assert incident["reason"] == "no_batch" and "batch_hash" not in incident
    assert bare["observed"]["summary"] == (
        f"From step {cases.STALL_FROM} through step {last}, {data_checks.DATA_STALL_STEPS} records in a row drew no"
        " batch.")
    assert "batch_hash" not in facts(bare) and when(bare) == (cases.STALL_FROM, last, last, "confirmation_streak")
    assert bare["incomplete_evidence_notes"] == [
        "The incident carries no batch hash: its records drew no batch. It does not show whether the records before it"
        " carried batch hashes, so whether a batch drawn again could have been seen is not known from it."]
    assert "drawn one record earlier" not in bare["timing"]["interval_note"]


def test_all_ranks_separate_mixed_stalls_from_uniform_stalls_with_the_same_first_reason():
    from tensorquill.evidence_summary import incident_summary

    def stall(rank, draws):
        return build_evidence([cases.drew(4, rank=rank), *(
            cases.drew(step, base.digest(4), rank=rank, batches=draw)
            for step, draw in enumerate(draws, 5))])

    for first in (1, 0):
        uniform = (first, first, first)
        mixed = (first, 1 - first, first)
        for draws in ((uniform, mixed), (mixed, uniform)):
            evidence = combine_rank_evidence({rank: stall(rank, row) for rank, row in enumerate(draws)})
            groups = [g for g in evidence["incident_groups"] if g["kind"] == "data_stalled"]
            assert [g["ranks"] for g in groups] == [[0], [1]]
            summary = incident_summary({**evidence, "view": "all_ranks"})
            for rank, row in enumerate(draws):
                why = "the same batch again" if row == (1, 1, 1) else "no new batch"
                assert f"rank {rank} only: No data progress from step 5: steps advanced to 7 but each drew {why}" in summary
                assert groups[rank]["incident"].get("by_reason") == (
                    {"no_batch": row.count(0), "same_batch": row.count(1)} if row == mixed else None)

        other = (first, 1 - first, 1 - first)
        evidence = combine_rank_evidence({0: stall(0, mixed), 1: stall(1, other)})
        guidance, _ = one(evidence, "data_stalled")
        assert guidance["location"]["ranks"] == [0, 1]
        assert facts(guidance)["by_reason"] == {"no_batch": mixed.count(0), "same_batch": mixed.count(1)}
        assert "(rank 0's numbers)" in incident_summary({**evidence, "view": "all_ranks"})

        malformed = stall(1, uniform)
        hit, = [i for i in malformed["incidents"] if i["kind"] == "data_stalled"]
        hit["by_reason"] = {"no_batch": 3, "same_batch": 1}
        evidence = combine_rank_evidence({0: stall(0, uniform), 1: malformed})
        assert one(evidence, "data_stalled")[0]["location"]["ranks"] == [0, 1]


def test_a_stall_that_mixes_no_batch_with_the_same_batch_says_how_many_records_did_each():
    last, digest = cases.STALL_FROM + data_checks.DATA_STALL_STEPS - 1, base.digest(cases.STALL_FROM - 1)
    own = [cases.drew(step) for step in range(cases.STALL_FROM)]

    def none(step):
        return cases.drew(step, batches=0)

    def again(step):
        return cases.drew(step, digest)

    first, then, end = range(cases.STALL_FROM, last + 1)
    # The batch of the step before the run, then none, the same batch again, none.
    guidance, incident = one(build_evidence(own + [none(first), again(then), none(end)]), "data_stalled")
    assert guidance["observed"]["summary"] == (
        f"From step {first} through step {last}, 3 records in a row drew no new batch: 2 drew no batch and 1 drew again"
        " the batch last drawn before the run.")
    assert (incident["reason"], incident["by_reason"]) == ("no_batch", {"no_batch": 2, "same_batch": 1})
    assert facts(guidance) == {"reason": "no_batch", "through_step": last,
                               "by_reason": {"no_batch": 2, "same_batch": 1}}
    assert guidance["timing"]["interval_note"].startswith(f"Step {first}, the first record of the run, drew no batch.")
    assert guidance["incomplete_evidence_notes"] == [
        "The incident names no batch hash: its first record drew no batch. The batch that 1 of its records drew again"
        " is on the step records (data.batch_hash)."]
    assert "by_reason" in guidance["next_check"]["inspect"]
    assert when(guidance) == (first, last, last, "confirmation_streak")
    # The same batch again, none, the same batch again: the first record's batch is the one drawn just before it.
    guidance, incident = one(build_evidence(own + [again(first), none(then), again(end)]), "data_stalled")
    assert guidance["observed"]["summary"] == (
        f"From step {first} through step {last}, 3 records in a row drew no new batch: 2 drew again the batch last"
        f" drawn before the run (batch hash {digest}) and 1 drew no batch.")
    assert (incident["reason"], incident["by_reason"]) == ("same_batch", {"no_batch": 1, "same_batch": 2})
    assert guidance["timing"]["interval_note"].startswith(
        f"Step {first}, the first record of the run, drew again the batch last drawn before the run; the incident does"
        " not name the step that drew it first.")
    assert guidance["incomplete_evidence_notes"] == []
    for said in (guidance["observed"]["summary"], guidance["timing"]["interval_note"]):
        assert "records in a row each drew" not in said and "one record earlier" not in said


def test_a_stall_after_a_record_with_no_batch_count_does_not_say_the_batch_was_drawn_one_record_earlier():
    first, last = cases.STALL_FROM + 1, cases.STALL_FROM + data_checks.DATA_STALL_STEPS
    digest = base.digest(cases.STALL_FROM - 1)
    # Each step its own batch, a record with data and no batch count, then the batch drawn before it again.
    records = [cases.drew(step) for step in range(cases.STALL_FROM)] + [cases.drew(cases.STALL_FROM, batches=None)]
    records += [cases.drew(step, digest) for step in range(first, last + 1)]
    guidance, incident = one(build_evidence(records), "data_stalled")
    assert (incident["step"], incident["reason"], incident["through_step"], incident["batch_hash"]) == (
        first, "same_batch", last, digest)
    assert guidance["observed"]["summary"] == (
        f"From step {first} through step {last}, {data_checks.DATA_STALL_STEPS} records in a row each drew again the"
        f" batch last drawn before the run (batch hash {digest}).")
    assert guidance["timing"]["interval_note"].startswith(
        f"Step {first}, the first record of the run, drew again the batch last drawn before the run; the incident does"
        " not name the step that drew it first.")
    said = " ".join((guidance["observed"]["summary"], guidance["timing"]["interval_note"],
                     guidance["timing"]["lag_basis"]))
    assert "one record earlier" not in said
    assert "the record before it" not in said


def test_counts_by_reason_that_do_not_add_up_to_the_run_are_not_said():
    last, digest = cases.STALL_FROM + data_checks.DATA_STALL_STEPS - 1, base.digest(cases.STALL_FROM - 1)

    def said(counts):
        evidence = build_evidence(cases.same_batch_records())
        hit, = [i for i in incidents(evidence) if i["kind"] == "data_stalled"]
        hit["by_reason"] = counts
        guidance, _ = one(evidence, "data_stalled")
        return guidance["observed"]["summary"], "by_reason" in guidance["next_check"]["inspect"]

    # Written by hand on a stall whose records all drew one batch again: over the run, far over it, under it.
    for counts in ({"no_batch": 2, "same_batch": 2}, {"no_batch": 7, "same_batch": 9}, {"no_batch": 1, "same_batch": 1}):
        assert said(counts) == (
            f"From step {cases.STALL_FROM} through step {last}, {data_checks.DATA_STALL_STEPS} records in a row each"
            f" drew again the batch last drawn before the run (batch hash {digest}).", False), counts
    assert said({"no_batch": 1, "same_batch": 2}) == (
        f"From step {cases.STALL_FROM} through step {last}, {data_checks.DATA_STALL_STEPS} records in a row drew no new"
        f" batch: 2 drew again the batch last drawn before the run (batch hash {digest}) and 1 drew no batch.", True)


def test_a_repeated_order_names_both_passes_and_says_when_no_sampler_epoch_was_recorded():
    compared = data_checks.ORDER_MIN_BATCHES
    guidance, incident = case("COMPLETE", "epoch_order_repeated")
    assert guidance["observed"]["summary"] == (
        f"Pass 1, which begins at step {cases.ORDER_PASS}, drew its first {compared} batches in the order in which pass"
        " 0 drew them.")
    assert facts(guidance) == {
        "epoch": 1, "previous_epoch": 0, "batches_compared": compared, "shuffle": True, "sampler_epoch": 0,
        "previous_sampler_epoch": 0, "through_step": cases.ORDER_PASS + compared - 1}
    assert when(guidance) == (cases.ORDER_PASS, cases.ORDER_PASS + compared - 1, cases.ORDER_PASS + compared - 1,
                              "confirmation_streak")
    assert "Only the first positions were compared" in guidance["cannot_conclude"][0]

    bare, incident = case("INCOMPLETE", "epoch_order_repeated")
    assert incident["sampler_epoch"] is None and incident["previous_sampler_epoch"] is None
    assert bare["incomplete_evidence_notes"] == [
        "No sampler epoch was recorded for pass 1 (sampler_epoch is null), so the records do not show whether the"
        " sampler was told of the new pass.",
        "No sampler epoch was recorded for pass 0 (previous_sampler_epoch is null), so the records do not show whether"
        " the sampler was told of the new pass."]


def test_an_empty_loss_mask_keeps_to_the_scope_the_detector_gave_it():
    step = cases.EMPTY_STEP
    tail = f" 1 step(s) through step {step} had such a microbatch."
    guidance, incident = case("COMPLETE", "loss_mask_empty")
    assert incident["scope"] == "microbatch"
    assert guidance["observed"]["summary"] == (
        f"At step {step}, 1 of 2 microbatch(es) held input tokens that are not padding and no loss target (scope"
        " microbatch)." + tail)
    shown = facts(guidance)
    # Two microbatches of 32 tokens, 8 of them padding; one of the two holds its 12 targets.
    assert (shown["step_input_tokens"], shown["step_pad_tokens"], shown["step_non_pad_tokens"],
            shown["step_loss_tokens"]) == (64, 16, 48, 12)
    assert shown["microbatches"] == [cases.mask_microbatch(1, loss=0)] and shown["scope"] == "microbatch"
    assert guidance["coverage_limits"]["scope_limit"].startswith(
        "The finding is of single microbatches: scope microbatch does not say that the rank's step or the update held"
        " no target.")
    assert when(guidance) == (step, step, step, "immediate")
    assert "Read the token ids and the labels of microbatch(es) 1 at step 4" in guidance["next_check"]["action"]

    whole, incident = one(cases.VARIANTS["loss_mask_empty of a whole update on one rank"](), "loss_mask_empty")
    assert incident["scope"] == "update" and "ranks_covered" not in incident
    assert whole["observed"]["summary"] == (
        f"At step {step} every microbatch of the update (2 of 2 counted) held no loss target, on a run whose records"
        " give a world size of 1." + tail)
    rank_step, incident = one(cases.VARIANTS["loss_mask_empty of one rank's step"](), "loss_mask_empty")
    assert incident["scope"] == "rank_step" and incident["entire_update_empty"] is False
    assert rank_step["observed"]["summary"] == (
        f"At step {step} every microbatch of this rank (2 of 2 counted) held no loss target." + tail)
    assert rank_step["coverage_limits"]["scope_limit"].startswith(
        "The finding is this rank's step: scope rank_step does not say that the other ranks' microbatches of the update"
        " held no target.")
    every, incident = one(cases.VARIANTS["loss_mask_empty of an update on every rank"](), "loss_mask_empty")
    assert incident["scope"] == "update" and incident["ranks_covered"] == 2
    assert every["observed"]["summary"] == (
        f"At step {step} every microbatch of the update held no loss target on each of the 2 ranks expected."
        f" 1 step(s) through step {step} had every microbatch of the update empty on every expected rank.")
    assert every["location"]["ranks"] == [0, 1]
    assert "The token counts and microbatches shown are one rank's." in every["coverage_limits"]["scope_limit"]

    partial, incident = case("INCOMPLETE", "loss_mask_empty")
    assert incident["coverage_complete"] is False and incident["scope"] == "microbatch"
    assert partial["incomplete_evidence_notes"][0] == (
        f"coverage_complete is false: the targets of 1 of 2 microbatches of step {step} were counted, so the others are"
        " shown neither to hold targets nor to hold none.")
    assert reasons(partial) == [("loss_mask_coverage", 0)]
    for found in (guidance, whole, rank_step, every, partial):
        assert "does not show that the whole update had no loss target" in found["cannot_conclude"][0]


def test_duplicate_batches_guidance_is_across_ranks_and_keeps_a_rank_that_was_not_compared_apart():
    guidance, incident = case("COMPLETE", "duplicate_batches")
    duplicated = 10 - cases.DUPLICATE_FROM
    assert guidance["observed"]["summary"] == (
        f"At step {cases.DUPLICATE_FROM} each of ranks 0, 1 drew a batch that another rank reading a different share of"
        " the data also drew; the incident does not say which of them drew the same batch."
        f" {duplicated} step(s) were duplicated among the ranks compared (0, 1).")
    assert facts(guidance) == {"ranks": [0, 1], "duplicated_steps": duplicated, "ranks_compared": [0, 1]}
    location = guidance["location"]
    assert (location["scope"], location["rank"], location["ranks"], location["attempt"]) == ("cross_rank", None, [0, 1], None)
    assert when(guidance) == (cases.DUPLICATE_FROM, cases.DUPLICATE_FROM, None, "cross_rank_join")
    assert f"DUPLICATE_WINDOW={data_checks.DUPLICATE_WINDOW}" in guidance["timing"]["lag_basis"]
    assert measured(guidance)["kind_checks.duplicate_batches"]["value"]["value"] == "checked"

    partial, incident = case("INCOMPLETE", "duplicate_batches")
    assert incident["ranks_compared"] == [0, 1] and partial["coverage_limits"]["missing_ranks"] == [2]
    assert partial["incomplete_evidence_notes"][0] == (
        "Rank(s) 2 are not among ranks_compared: their batches were not compared, and they are not shown to have drawn"
        " batches of their own.")
    assert facts(partial) == facts(guidance)


@pytest.mark.parametrize("kind", sorted(cases.PACKED_FIELDS))
def test_packed_guidance_names_the_first_affected_microbatch_and_keeps_its_counts_from_the_totals(kind):
    checked = {"packed_position_mismatch": 5, "packed_first_token_supervised": 2, "packed_padding_supervised": 3}[kind]
    guidance, incident = case("COMPLETE", kind)
    assert guidance["observed"]["summary"] == (
        f"At step {cases.PACKED_STEP}, in training microbatch {cases.PACKED_MB} (microbatch {cases.PACKED_MB} of the"
        f" step), 2 of the {checked} places compared broke the rule: {incident['reason']}. 1 microbatch(es) are"
        " affected in all, with 2 such places.")
    shown = facts(guidance)
    assert (shown["mb"], shown["train_mb"], shown["checked"], shown["violations"]) == (
        cases.PACKED_MB, cases.PACKED_MB, checked, 2)
    assert (shown["affected_microbatches"], shown["total_violations"], shown["attempt"], shown["rank"]) == (1, 2, 1, 0)
    assert when(guidance) == (cases.PACKED_STEP, cases.PACKED_STEP, None, "immediate")
    assert guidance["location"]["attempt"] == 1 and reasons(guidance) == []
    assert f"training microbatch {cases.PACKED_MB} at step {cases.PACKED_STEP}" in guidance["next_check"]["action"]

    partial, _ = case("INCOMPLETE", kind)
    assert reasons(partial) == [(cases.PACKED_GAPS[kind], 5)]
    assert partial["coverage_limits"]["kind_check_state"] == "unavailable"
    assert "A microbatch listed as not checked is not shown to be clean." in partial["cannot_conclude"]


def test_a_gap_of_another_packed_rule_is_not_laid_on_this_one():
    records = cases.packed_records("packed_position_mismatch")
    records[5]["data"]["packed"][0]["first_token"] = cases.comparison(0, 0, ["packed_targets_missing"])
    evidence = build_evidence(records)
    assert [entry["check"] for entry in evidence["not_checked"]] == ["packed_targets_missing"]
    guidance, _ = one(evidence, "packed_position_mismatch")
    assert reasons(guidance) == [] and guidance["incomplete_evidence_notes"] == []
    assert guidance["coverage_limits"]["kind_check_state"] == "checked"


def test_a_masked_reply_ending_keeps_the_first_step_s_counts_from_the_totals():
    step = cases.MASKED_STEP
    guidance, incident = case("COMPLETE", "reply_terminator_masked")
    # One reply of four at each of two steps: 2 of 8 over the affected steps.
    assert guidance["observed"]["summary"] == (
        f"At step {step}, 1 of 4 replies whose content was trained ended on a declared terminator that was not a loss"
        f" target, under the declared policy require; over 2 step(s) through step {step + 1} it was 2 of 8.")
    shown = facts(guidance)
    assert (shown["masked"], shown["eligible"], shown["supervised"]) == (1, 4, 3)
    assert (shown["total_masked"], shown["total_eligible"], shown["steps_affected"]) == (2, 8, 2)
    assert (shown["first_microbatch"], shown["microbatches"], shown["terminators"]) == (1, [1], [2])
    assert when(guidance) == (step, step, step + 1, "immediate")
    assert "one reply in microbatch 1 at step 2" in guidance["next_check"]["action"]
    partial, _ = case("INCOMPLETE", "reply_terminator_masked")
    assert reasons(partial) == [("reply_endings_unread", 6)]


def test_the_four_plan_categories_each_say_their_own_unit_and_grouping_and_totals_stay_on_one_rank():
    grouping, incident = case("COMPLETE", PLAN + " grouping")
    assert grouping["observed"]["summary"] == (
        f"At step {cases.SHORT_STEP} of attempt 1, the update held 1 training microbatch(es) where the plan has 2 under"
        " the tail policy flush: the update holds fewer microbatches than planned, and its pass went on. 1 update(s) are"
        " counted as affected.")
    shown = facts(grouping)
    assert (shown["planned"], shown["observed"], shown["unit"], shown["tail"]) == (2, 1, "microbatches", "flush")
    assert grouping["location"]["entities"]["category"] == "grouping" and grouping["category"] == "grouping"
    assert "grouping is never judged across ranks" in grouping["coverage_limits"]["scope_limit"]
    # Judged once a later record showed that the pass went on: the incident does not name that record.
    assert when(grouping) == (cases.SHORT_STEP, None, None, "unknown")

    units, incident = case("COMPLETE", PLAN + " units")
    assert units["observed"]["summary"] == (
        f"At step {cases.ROWS_STEP} of attempt 1, the update held {cases.ROWS_SEEN} rows where the plan has"
        f" {cases.ROWS_PLANNED}: the update holds more rows than planned. 1 update(s) are counted as affected.")
    assert (facts(units)["planned"], facts(units)["observed"], facts(units)["unit"]) == (
        cases.ROWS_PLANNED, cases.ROWS_SEEN, "rows")
    assert when(units) == (cases.ROWS_STEP, cases.ROWS_STEP, None, "immediate")
    assert "a row is not an example" in units["coverage_limits"]["scope_limit"]

    total, incident = case("COMPLETE", PLAN + " total_updates")
    assert "the total is never judged across ranks" in total["coverage_limits"]["scope_limit"]
    assert facts(total)["unit"] == "updates" and total["location"]["attempt"] == 1

    restored, incident = case("COMPLETE", PLAN + " plan_inconsistent")
    assert restored["observed"]["summary"] == (
        f"The session that begins at step 5 of attempt 1 was restored with 5 updates already completed where the plan"
        f" has {cases.UPDATES_PLANNED} in all.")
    assert when(restored) == (5, 5, None, "immediate")
    for found, category in ((grouping, "grouping"), (units, "units"), (total, "total_updates"),
                            (restored, "plan_inconsistent")):
        assert found["location"]["entities"]["category"] == category
        assert measured(found)["evidence.batch_plan.categories"]["value"][category] == "mismatch"
        assert found["location"]["microbatch"]["status"] == "not_applicable"


def test_a_not_checked_entry_of_one_category_is_listed_under_that_category_alone():
    evidence = cases.INCOMPLETE[PLAN + " plan_inconsistent"]()
    held = [(entry["check"], entry["category"]) for entry in evidence["not_checked"]]
    assert sorted(held) == sorted(("batch_plan_missing", category) for category in evidence_batch.CATEGORIES)
    for category in ("total_updates", "plan_inconsistent"):
        guidance, _ = one(evidence, PLAN, category)
        assert reasons(guidance) == [("batch_plan_missing", 7)]
        assert len([note for note in guidance["incomplete_evidence_notes"] if note.startswith("Not checked")]) == 1
    grouping, _ = case("INCOMPLETE", PLAN + " grouping")
    units, _ = case("INCOMPLETE", PLAN + " units")
    assert (reasons(grouping), reasons(units)) == ([("batch_count_unknown", 3)], [("batch_units_unknown", 3)])


def test_a_legitimate_tail_raises_no_guidance_and_is_counted_apart_from_a_mismatch():
    ended = cases.planned(cases.FLUSH, [cases.group()], [cases.group(n=1, rows=4, end=True)],
                          [cases.group(cases.PASS_B)], [cases.group(cases.PASS_B)])
    evidence = build_evidence(ended)
    assert evidence["batch_plan"]["tails"] == {"legitimate": 1, "unresolved": 0}
    assert evidence["incidents"] == [] and plain(evidence) == []

    both = cases.planned(cases.FLUSH, [cases.group()], [cases.group(n=1, rows=4)], [cases.group()],
                         [cases.group(n=1, rows=4, end=True)], [cases.group(cases.PASS_B)])
    guidance, incident = one(build_evidence(both), PLAN, "grouping")
    assert incident["step"] == cases.SHORT_STEP and incident["affected_updates"] == 1
    tails = measured(guidance)["evidence.batch_plan.tails"]
    assert tails["value"] == {"legitimate": 1, "unresolved": 0} and "Neither is a mismatch." in tails["note"]
    assert f"At step {cases.SHORT_STEP} of attempt 1" in guidance["observed"]["summary"]
    assert measured(case("COMPLETE", PLAN + " grouping")[0])["evidence.batch_plan.tails"]["value"] == {
        "legitimate": 0, "unresolved": 0}


def test_token_counts_are_never_an_intended_row_count():
    guidance, incident = case("COMPLETE", PLAN + " units")
    # Five updates, each of 4096 input tokens, 96 of padding and 1024 supervised.
    tokens = {"input": 5 * 4096, "padding": 5 * 96, "supervised": 5 * 1024, "updates_counted": 5,
              "updates_not_counted": 0}
    entry = measured(guidance)["evidence.batch_plan.observed.tokens"]
    assert entry["value"] == tokens and entry["note"] == (
        "Token counts of the updates whose tokens were counted. They describe what was trained on: no plan declares a"
        " number of tokens, and none is compared with rows or examples.")
    assert "tokens" not in measured(guidance)["evidence.batch_plan.observed"]["value"]
    assert measured(guidance)["evidence.batch_plan.observed"]["value"]["rows"] == 4 * cases.ROWS_PLANNED + cases.ROWS_SEEN
    assert measured(guidance)["evidence.batch_plan.plan"]["value"] == {"rows": cases.ROWS_PLANNED, "scope": "rank"}
    assert (facts(guidance)["planned"], facts(guidance)["observed"]) == (cases.ROWS_PLANNED, cases.ROWS_SEEN)
    told = [guidance["observed"]["summary"], guidance["next_check"]["action"], *guidance["cannot_conclude"],
            guidance["coverage_limits"]["scope_limit"], json.dumps(guidance["observed"]["facts"])]
    for number in (4096, 96, 1024, *tokens.values()):
        assert not any(str(number) in text for text in told if number > 5), number
    assert f"where the plan has {cases.ROWS_PLANNED}:" in guidance["observed"]["summary"]
    assert f"with the plan's {cases.ROWS_PLANNED}," in guidance["next_check"]["action"]
    assert guidance["cannot_conclude"][0] == (
        "No amount of tokens is judged: the block's token counts are descriptions and no plan declares one.")


def test_units_across_ranks_are_summed_for_the_job_and_a_refused_update_is_listed_not_judged():
    guidance, incident = one(cases.VARIANTS["batch plan units across ranks"](), PLAN, "units")
    # Each of two ranks holds 12 rows of its own under a plan of 16 for the job.
    assert guidance["observed"]["summary"] == (
        "At step 0 of launch L1, across ranks 0, 1, the rows of the update add up to 24 where the job's plan has 16"
        " (rank 0: 12, rank 1: 12): the ranks' rows of the update add up to more than planned for the job. 4 update(s)"
        " are counted as affected.")
    assert facts(guidance)["by_rank"] == {"0": 12, "1": 12} and facts(guidance)["launch"] == "L1"
    assert (facts(guidance)["planned"], facts(guidance)["observed"], facts(guidance)["unit"]) == (16, 24, "rows")
    location = guidance["location"]
    assert (location["scope"], location["rank"], location["ranks"], location["attempt"]) == ("cross_rank", None, [0, 1], None)
    assert when(guidance) == (0, 0, None, "cross_rank_join")
    held = measured(guidance)
    assert "evidence.batch_plan.updates" not in held and held["evidence.batch_plan.launches"]["value"][0]["ranks"] == [0, 1]
    assert guidance["incomplete_evidence_notes"] == []

    records = cases.job_records()
    for record in records:
        if record["step"] == 3:
            del record["data"]["batch_hash"]
    partial, incident = one(cases.job_evidence(records), PLAN, "units")
    assert incident["affected_updates"] == 3 and reasons(partial) == [("batch_units_unknown", 3)]

    missing = cases.job_evidence(cases.job_records(), ranks=(0,), unknown={1: "no records were found for this rank"})
    assert missing["batch_plan"]["categories"]["units"]["state"] == "pending"
    assert incidents(missing) == [] and plain(missing) == []


def test_an_update_refused_for_shared_samples_names_both_ranks_but_counts_the_update_once():
    records = cases.job_records()
    for record in records:
        if record["step"] == 3:
            record["data"]["batch_hash"] = base.digest(3)
    evidence = cases.job_evidence(records)
    guidance, incident = one(evidence, PLAN, "units")
    assert incident["affected_updates"] == 3
    (gap,) = guidance["coverage_limits"]["not_checked_reasons"]
    assert (gap["ranks"], gap["records"], gap["first_step"]) == ([0, 1], 1, 3)
    assert ("Not checked on rank(s) 0, 1 (batch_units_unknown), 1 record(s) in total from step 3: "
            "ranks read the same batch, so adding up theirs would count its rows more than once"
            in guidance["incomplete_evidence_notes"])


def test_plan_inconsistent_has_one_shape_on_a_rank_and_another_across_ranks():
    guidance, incident = one(cases.VARIANTS["batch plan declared differently by two ranks"](), PLAN, "plan_inconsistent")
    assert guidance["observed"]["summary"] == (
        "At step 0 of launch L1, across ranks 0, 1, the ranks declare different plans, which differ in rows: the ranks"
        " of one launch declare different plans (rows). 1 launch(es) are counted as affected.")
    labels = {fact["source_field"]: fact["label"] for fact in guidance["observed"]["facts"]}
    assert labels["affected_updates"] == "launches counted as affected"
    assert facts(guidance)["plans"] == [{"ranks": [0], "plan": {"rows": 16, "scope": "job"}},
                                        {"ranks": [1], "plan": {"rows": 4, "scope": "job"}}]
    assert facts(guidance)["keys"] == ["rows"] and guidance["location"]["ranks"] == [0, 1]
    assert when(guidance) == (0, 0, None, "cross_rank_join")
    # The units of the job could not be summed while the plans differ; that entry is the units category's.
    assert reasons(guidance) == [] and guidance["coverage_limits"]["kind_check_state"] == "unavailable"
    assert "Compare the plans listed for ranks 0, 1 key by key, starting with rows" in guidance["next_check"]["action"]

    restored, incident = case("COMPLETE", PLAN + " plan_inconsistent")
    assert "ranks" not in incident and (facts(restored)["planned"], facts(restored)["observed"]) == (
        cases.UPDATES_PLANNED, 5)
    assert restored["location"]["scope"] == "rank" and "plans" not in facts(restored)


def test_the_updates_block_is_shown_whole_with_attempted_and_applied_kept_apart():
    skipped = (False, True, True, False, True)
    guidance, incident = one(build_evidence(cases.total_records(outcomes=skipped)), PLAN, "total_updates")
    entry = measured(guidance)["evidence.batch_plan.updates"]
    assert tuple(entry["value"]) == UPDATES
    assert entry["value"] == {"planned": cases.UPDATES_PLANNED, "attempted": 5, "before_session": 0, "recorded": 5,
                              "applied": 2, "skipped": 3, "partly_skipped": 0, "unknown": 0}
    assert entry["note"].startswith("attempted counts every update that was attempted, whatever became of it")
    # The fourth attempted update is past a plan of three, though only one update had been applied by then.
    assert (incident["step"], incident["observed"]) == (3, 4)
    assert "4 updates were counted as attempted where the plan has 3 in all." in guidance["observed"]["summary"]
    assert "applied" not in guidance["observed"]["summary"]
    assert guidance["cannot_conclude"][0] == (
        "The count does not show how many updates were applied: skipped updates are attempted too.")


def test_excess_shortfall_and_lower_bound_are_three_different_statements():
    excess, incident = case("COMPLETE", PLAN + " total_updates")
    planned, step = cases.UPDATES_PLANNED, cases.UPDATES_PLANNED
    assert excess["observed"]["summary"] == (
        f"At step {step} of attempt 1, {planned + 1} updates were counted as attempted where the plan has {planned} in"
        " all. 2 update(s) are counted as affected.")
    assert when(excess) == (step, step, None, "immediate") and excess["incomplete_evidence_notes"] == []

    short, incident = one(cases.VARIANTS["batch plan shortfall at a clean end"](), PLAN, "total_updates")
    assert (incident["planned"], incident["observed"], incident["step"]) == (planned, 2, 1)
    assert short["observed"]["summary"] == (
        f"The run was closed without an exception after step 1 of attempt 1 with 2 updates attempted where the plan has"
        f" {planned}: 1 fewer.")
    assert when(short) == (None, 1, None, "end_of_run") and short["incomplete_evidence_notes"] == []
    assert "verified clean end" in short["timing"]["lag_basis"]

    bound, incident = case("INCOMPLETE", PLAN + " total_updates")
    updates = measured(bound)["evidence.batch_plan.updates"]
    assert updates["value"] == {"planned": planned, "attempted": None, "before_session": None, "recorded": 5,
                                "applied": 5, "skipped": 0, "partly_skipped": 0, "unknown": 0}
    assert "before_session is null: the count of updates before the session was not taken" in updates["note"]
    # The session's fourth record is step 13, whose number gives 13 or 14 updates: numbers were passed over too.
    assert bound["incomplete_evidence_notes"] == [KEY_NOTE, PASSED_OVER.format(observed=planned + 1, step=13), NO_COUNT]
    # The session's fourth record: four updates at least, whatever came before step 10.
    assert (incident["step"], incident["observed"]) == (13, planned + 1)
    assert bound["observed"]["summary"] == (
        f"At step 13 of attempt 1, at least {planned + 1} updates had been attempted where the plan has {planned} in"
        " all. 2 update(s) are counted as affected.")
    assert when(bound) == (None, 13, None, "immediate")
    assert bound["timing"]["interval_note"] == LOWER_BOUND_NOTE.format(step=13)
    assert "Where the count before the session was not taken, observed is a lower bound" in bound["cannot_conclude"][2]

    told, incident = one(cases.VARIANTS["batch plan count that the step numbers contradict"](), PLAN, "total_updates")
    assert measured(told)["evidence.batch_plan.updates"]["value"]["before_session"] == 20
    # 20 given to a session from step 2: the fourth record is step 5, and the detector's own count of five records
    # stands against the 25 the block adds up.
    assert told["incomplete_evidence_notes"] == [
        KEY_NOTE, PASSED_OVER.format(observed=planned + 1, step=5), NOT_TAKEN.format(before=20, attempted=25, compared=5)]
    assert when(told) == (None, 5, None, "immediate") and "at least 4 updates had been attempted" in (
        told["observed"]["summary"])

    # A count of 2 given to a session whose steps start at 0 again: the detector shows it and judges the records alone.
    again, incident = one(cases.VARIANTS["batch plan count given to a session whose steps start again"](), PLAN,
                          "total_updates")
    updates = measured(again)["evidence.batch_plan.updates"]["value"]
    assert (incident["step"], incident["observed"]) == (planned, planned + 1)
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (2, 2 + 5, 5)
    assert again["observed"]["summary"] == (
        f"At step {planned} of attempt 1, at least {planned + 1} updates had been attempted where the plan has"
        f" {planned} in all. 2 update(s) are counted as affected.")
    assert again["incomplete_evidence_notes"] == [KEY_NOTE, NOT_TAKEN.format(before=2, attempted=7, compared=5)]
    assert when(again) == (None, planned, None, "immediate")
    assert again["timing"]["interval_note"] == LOWER_BOUND_NOTE.format(step=planned)
    assert "first update past the plan's total" in excess["timing"]["interval_note"]


def test_numbering_from_zero_and_from_one_gives_the_same_count_at_different_steps():
    zero, at_zero = one(build_evidence(cases.total_records(start=0)), PLAN, "total_updates")
    first, at_one = one(build_evidence(cases.total_records(start=1)), PLAN, "total_updates")
    planned = cases.UPDATES_PLANNED
    assert (at_zero["step"], at_one["step"]) == (planned, planned + 1)
    for guidance, step in ((zero, planned), (first, planned + 1)):
        assert guidance["observed"]["summary"] == (
            f"At step {step} of attempt 1, {planned + 1} updates were counted as attempted where the plan has {planned}"
            " in all. 2 update(s) are counted as affected.")
        assert facts(guidance)["observed"] == planned + 1 and guidance["incomplete_evidence_notes"] == []
        assert measured(guidance)["evidence.batch_plan.updates"]["value"]["attempted"] == 5

    hole = build_evidence([record for record in cases.total_records(steps=3) if record["step"] != 1])
    assert [entry["check"] for entry in hole["not_checked"]] == ["batch_plan_steps_missing"]
    assert hole["incidents"] == [] and plain(hole) == []


def test_an_interrupted_close_reports_no_shortfall():
    short = cases.total_records(steps=2)
    for evidence, state in ((cases.closed_evidence(short, outcome="exception"), "unavailable"),
                            (build_evidence(short), "pending")):
        assert evidence["batch_plan"]["categories"]["total_updates"]["state"] == state
        assert evidence["batch_plan"]["updates"]["attempted"] == 2 < cases.UPDATES_PLANNED
        assert evidence["incidents"] == [] and plain(evidence) == []

    plan = {"microbatches": 2, "tail": "flush", "updates": 9}
    updates = [[cases.group()], [cases.group(n=1, rows=4)], [cases.group()], [cases.group()], [cases.group()]]
    records = cases.planned(plan, *updates)
    for evidence, state in ((cases.closed_evidence(records, outcome="exception"), "unavailable"),
                            (build_evidence(records), "pending")):
        guidance, incident = one(evidence, PLAN, "grouping")
        assert [hit["category"] for hit in evidence["incidents"]] == ["grouping"]
        entry = measured(guidance)["evidence.batch_plan.updates"]
        assert (entry["value"]["planned"], entry["value"]["attempted"]) == (9, 5)
        assert entry["note"].endswith(
            f" The total reads {state}: it was not judged, and fewer updates than planned are no shortfall while it"
            " reads so.")
        # The kind's check reads unavailable for a total that no clean end settles, and the shared note says so.
        assert guidance["incomplete_evidence_notes"] == [
            f"The plan's total of updates reads {state} in the batch_plan block: it was not judged, and no shortfall is"
            " reported.",
            *(["The check of this kind reads unavailable in kind_checks (no clean end confirms the total at the last"
               " recorded update); steps that were not checked are not covered by this incident."]
              if state == "unavailable" else [])]
        assert measured(guidance)["evidence.batch_plan.categories"]["value"]["total_updates"] == state
        assert "closed" not in guidance["observed"]["summary"] and reasons(guidance) == []
        assert guidance["observed"]["summary"] == (
            "At step 1 of attempt 1, the update held 1 training microbatch(es) where the plan has 2 under the tail policy"
            " flush: the update holds fewer microbatches than planned, and its pass went on. 1 update(s) are counted as"
            " affected."), state


def test_two_attempts_that_resume_at_one_step_are_kept_apart():
    step = cases.RESUME_AT
    guidance, incident = one(cases.VARIANTS["resume_lr_change of two attempts at one step"](), "resume_lr_change")
    assert [(change["step"], change["attempt"]) for change in incident["changes"]] == [(step, 2), (step, 3)]
    shown = facts(guidance)
    # Attempt 2 starts the schedule again where attempt 1 had reached step 5; attempt 3 is compared with attempt 2.
    assert (shown["changes.0.attempt"], shown["changes.0.resumed_lr"], shown["changes.0.expected_lr"]) == (
        2, cases.lr_at(0), cases.lr_at(step))
    assert (shown["changes.1.attempt"], shown["changes.1.resumed_lr"], shown["changes.1.expected_lr"]) == (
        3, [5e-4], cases.lr_at(0))
    assert (shown["changes.0.equals_first_lr"], shown["changes.1.equals_first_lr"]) == (True, False)
    assert (shown["changes.0.previous_attempt"], shown["changes.1.previous_attempt"]) == (1, 2)
    assert guidance["observed"]["summary"] == (
        f"2 resume(s) or load(s) are reported, the earliest at step {step}."
        f" Attempt 2 of rank 0, which begins at step {step}: its first learning rate is 0.001 where the run's history"
        " gives 0.00095 (basis same_step)."
        f" Attempt 3 of rank 0, which begins at step {step}: its first learning rate is 0.0005 where the run's history"
        " gives 0.001 (basis same_step).")
    assert guidance["location"]["attempt"] is None and when(guidance) == (step, step, None, "immediate")
    labels = {fact["source_field"]: fact["label"] for fact in guidance["observed"]["facts"]}
    assert labels["changes.1.resumed_lr"] == "resume 2: learning rate at the entry's step"

    single, incident = case("COMPLETE", "resume_lr_change")
    assert facts(single)["resumes"] == 1 and "changes.1.attempt" not in facts(single)
    partial, _ = case("INCOMPLETE", "resume_lr_change")
    assert reasons(partial) == [("resume_lr", step)]


def test_a_resumed_batch_is_named_with_the_step_that_drew_it_before():
    step = cases.RESUME_AT
    guidance, incident = case("COMPLETE", "resume_data_mismatch")
    # Attempt 2 draws at step 5 the batch that attempt 1 drew at step 2.
    assert guidance["observed"]["summary"] == (
        f"1 resume(s) or load(s) are reported, the earliest at step {step}. Attempt 2 of rank 0, which begins at step"
        f" {step}: its first batch is not the one attempt 1 drew at that step (finding repeated, basis same_step); the"
        f" earlier records hold that batch at step {step - 3}, 3 step(s) away, and the entry does not name the attempt"
        " that drew it.")
    shown = facts(guidance)
    assert (shown["changes.0.resumed_hash"], shown["changes.0.expected_hash"], shown["changes.0.matched_step"]) == (
        base.digest(step - 3), base.digest(step), step - 3)
    partial, _ = case("INCOMPLETE", "resume_data_mismatch")
    assert reasons(partial) == [("resume_data", step)]


def test_a_late_save_is_placed_after_the_step_it_followed():
    guidance, incident = one(cases.VARIANTS["resume_incomplete judged from a late save"](), "resume_incomplete")
    change, = incident["changes"]
    assert (change["step"], change["source"], change["saved_after_step"]) == (8, "save", cases.SAVED_AFTER)
    assert guidance["observed"]["summary"] == (
        "1 resume(s) or load(s) are reported, the earliest at step 8. Attempt 2 of rank 0, which begins at step 8: data missing,"
        f" judged from the last save before it, which followed step {cases.SAVED_AFTER}.")
    assert facts(guidance)["changes.0.saved_after_step"] == cases.SAVED_AFTER
    assert f"step {cases.SAVE_LOGGED_AT}" not in json.dumps(guidance)
    assert "it can lie well before the resume and before the record the save was written with" in (
        guidance["timing"]["interval_note"])
    assert when(guidance) == (8, 8, None, "immediate") and guidance["incomplete_evidence_notes"] == []


def test_resume_incomplete_says_an_early_save_an_absent_identity_and_an_unread_load_as_they_are():
    assert cases.early_save(0)["checkpoint"]["save"]["after_step"] is None
    guidance, incident = one(cases.VARIANTS["resume_incomplete judged from a save before the first step"](),
                             "resume_incomplete")
    assert incident["changes"][0]["saved_after_step"] is None
    assert guidance["observed"]["summary"].endswith(
        "data missing, judged from the last save before it, which was taken before the first step of its session.")
    assert guidance["incomplete_evidence_notes"] == [
        "The save that attempt 2 is judged from was taken before the first step of its session (saved_after_step is"
        " null), so no step is named as its place."]

    def loaded(step):
        return {"checkpoint": {"load": cases.manifest("optimizer", "rng", "data")}} if step == cases.RESUME_AT else {}
    unnamed, incident = one(build_evidence(cases.resumed(lambda s: {}, loaded)), "resume_incomplete")
    assert incident["changes"][0]["findings"] == [{"component": "model", "finding": "not_identified"}]
    assert unnamed["incomplete_evidence_notes"] == [
        "The checkpoint of attempt 2 carries no identity for its model (not_identified): which weights were loaded is"
        " not shown, and none is assumed."]
    assert "model not_identified, judged from the manifest of the checkpoint load recorded at that step." in (
        unnamed["observed"]["summary"])

    whole, incident = case("COMPLETE", "resume_incomplete")
    assert whole["observed"]["summary"] == (
        f"1 resume(s) or load(s) are reported, the earliest at step {cases.RESUME_AT}. Attempt 2 of rank 0, which begins at step"
        f" {cases.RESUME_AT}: optimizer missing, rng missing, data missing, judged from the manifest of the checkpoint"
        " load recorded at that step.")
    partial, _ = case("INCOMPLETE", "resume_incomplete")
    assert reasons(partial) == [("resume_state", cases.RESUME_AT)]


def test_a_weights_only_load_is_shown_as_compared_and_never_reported():
    alone = build_evidence(cases.config_records(weights_only=True))
    assert alone["resume_config"]["loads"][0]["state"] == "weights_only"
    assert [hit["kind"] for hit in alone["incidents"]] == ["resume_incomplete"]
    assert [found["kind"] for found in plain(alone)] == ["resume_incomplete"]

    def loaded(*components):
        entry = cases.config(cases.SAVED, cases.CURRENT, *components)
        return lambda step: entry if step == cases.RESUME_AT else {}
    both = build_evidence(cases.resumed(lambda s: {}, loaded("model", "optimizer", "rng", "data"), third=loaded("model")))
    guidance, incident = one(both, "resume_config_mismatch")
    assert [change["attempt"] for change in incident["changes"]] == [2]
    block = measured(guidance)["evidence.resume_config"]
    assert block["value"] == {"saves": 0, "loads_compared": 2, "loads_unavailable": 0,
                              "states": ["differs", "weights_only"]}
    assert "weights_only is a load of weights alone, which is compared and never reported" in block["note"]
    assert "Attempt 3" not in guidance["observed"]["summary"] and guidance["incomplete_evidence_notes"] == []
    assert guidance["observed"]["summary"] == (
        f"1 resume(s) or load(s) are reported, the earliest at step {cases.RESUME_AT}. Attempt 2 of rank 0 loaded a checkpoint at"
        f" step {cases.RESUME_AT} whose saved configuration differs from the current one in 1 of 3 fields compared"
        f" (learning_rate); the checkpoint ckpt-5 was saved after step {cases.RESUME_AT - 1} of attempt 1.")
    shown = facts(guidance)
    assert shown["changes.0.differences"][0]["saved"] == cases.SAVED["learning_rate"]
    assert shown["changes.0.differences"][0]["current"] == cases.CURRENT["learning_rate"]
    assert shown["changes.0.checkpoint"]["after_step"] == cases.RESUME_AT - 1 and shown["changes.0.state"] == "differs"
    assert "it is not the step of the load" in guidance["timing"]["interval_note"]

    entry = cases.config(cases.SAVED, cases.CURRENT, "model", "optimizer", "rng", "data")
    del entry["checkpoint"]["load"]["resume_config"]["checkpoint"]
    unnamed, incident = one(build_evidence(cases.resumed(
        lambda s: {}, lambda step: entry if step == cases.RESUME_AT else {})), "resume_config_mismatch")
    assert "checkpoint" not in incident["changes"][0]
    assert unnamed["observed"]["summary"].endswith("(learning_rate); the load names no checkpoint.")
    assert unnamed["incomplete_evidence_notes"] == [
        f"The load of attempt 2 at step {cases.RESUME_AT} names no checkpoint: which save its configuration belongs to"
        " is not shown, and none is assumed."]
    partial, _ = case("INCOMPLETE", "resume_config_mismatch")
    assert reasons(partial) == [("resume_config", cases.RESUME_AT)]
    assert measured(partial)["evidence.resume_config"]["value"]["states"] == ["differs", "unavailable"]


def test_fields_and_blocks_of_the_wrong_type_never_raise_in_a_data_or_resume_form():
    odd_changes = [5, "changes", [3, None], [{"findings": 7, "checkpoint": 4, "differences": "x", "only_saved": [1],
                                              "only_current": [{}], "step": [], "attempt": {}, 3: 4, "saved_after_step": "x",
                                              "source": "save", "matched_step": "2"}],
                   [{"inside": True, "position": 5, "basis": 3, "after_step": "yes", "checkpoint": {"after_step": []}},
                    {"inside": True, "position": {"step": "x", "from": []}, "basis": "lookup", "matched_step": 2},
                    {"inside": "yes", "position": {"step": 3}, "basis": "same_step", "source": "load"}], {}]
    odd = {"step": "x", "through_step": [], "reason": 9, "scope": [], "microbatches": {"a": 1}, "ranks_covered": "2",
           "planned": "x", "observed": [], "unit": 3, "by_rank": 3, "plans": "p", "keys": 4, "launch": {}, "tail": [],
           "terminators": "t", "mb": [], "train_mb": {}, "resumes": "many", "note": 5, "ranks_compared": 7,
           "duplicated_steps": "all", "coverage_complete": "no", "epoch": [], "previous_epoch": {}, "shuffle": "x"}
    blocks = [{}, {"batch_plan": 3, "resume_config": 4, "kind_checks": 5, "unknown_ranks": 6},
              {"batch_plan": {"categories": 3, "updates": [], "observed": "x", "tails": 1, "plan": 2, "launches": 4},
               "resume_config": {"loads": 5}, "kind_checks": {"duplicate_batches": 4}},
              {"batch_plan": {"categories": {"total_updates": 4, 3: {"state": []}}, "updates": {"before_session": "x"},
                              "observed": {"tokens": 5}}, "resume_config": {"loads": [3, {"state": []}]},
               "kind_checks": {"duplicate_batches": {"not_compared_ranks": "all"}}, "incident_groups": []}]
    forms = {**evidence_guidance_data._FORMS, **evidence_guidance_resume._FORMS}
    for (kind, category), document, changes, ranks in (
            (key, document, changes, ranks) for key in forms for document in blocks for changes in odd_changes
            for ranks in (7, [0, 1])):
        incident = {"kind": kind, "category": category, **odd, "changes": changes, "ranks": ranks}
        before = copy.deepcopy((incident, document))
        found = guide._incident_guidance(incident, document, sanitize=marked)
        assert (incident, document) == before
        assert contract_problems(found) == [] and wording_problems(found) == [], (kind, category)
        assert found["guidance_status"] == "known" and found["location"]["step"] is None
        assert json.loads(json.dumps(found, allow_nan=False)) == found
    for category in (5, [], {"units": 1}, "unit", None):
        for document in blocks:
            incident = {"kind": PLAN, "category": category, **odd, "ranks": [0, 1]}
            before = copy.deepcopy((incident, document))
            assert guide._incident_guidance(incident, document, sanitize=marked) is None, category
            assert (incident, document) == before


def test_text_from_a_run_reaches_a_data_or_resume_form_only_through_the_sanitizer():
    records = cases.job_records()
    for record in records:
        record["batch_units"]["launch"] = base.HOSTILE
    across = cases.job_evidence(records)
    entry = cases.config(cases.SAVED, cases.CURRENT, "model", "optimizer", "rng", "data")
    entry["checkpoint"]["load"]["resume_config"]["checkpoint"]["id"] = base.HOSTILE
    config = build_evidence(cases.resumed(lambda s: {}, lambda step: entry if step == cases.RESUME_AT else {}))
    hashed = cases.job_records()
    for record in hashed:
        record["data"]["batch_hash"] = base.HOSTILE
    stalled = cases.job_evidence(hashed)
    masked = cases.mask_records()
    for record in masked:
        record["data"]["label_convention"] = base.HOSTILE
    seen = 0
    for evidence, kind in ((across, PLAN), (config, "resume_config_mismatch"), (stalled, "data_stalled"),
                           (build_evidence(masked), "loss_mask_empty")):
        for guidance in guide._read_guidance(evidence, sanitize=marked):
            if guidance is None or guidance["kind"] != kind:
                continue
            seen += 1
            text = json.dumps(guidance, ensure_ascii=False)
            assert "\u27e6blocks.0" in text, kind
            assert base.SECRET not in text and "\u202e" not in text and "\x1b" not in text and "\n" not in text
            assert contract_problems(guidance) == [] and wording_problems(guidance) == []
            assert max(len(value) for _, value in base.strings(guidance)) < 1000
    assert seen == 4


def test_a_load_inside_an_attempt_is_said_as_a_load_and_compared_at_the_step_it_resumes_at():
    at, placed = cases.LOAD_AT, cases.PLACED
    opening = (f"1 resume(s) or load(s) are reported, the earliest at step {at}. A checkpoint load recorded at step {at},"
               " inside attempt 1 of rank 0: ")
    rate, incident = one(cases.VARIANTS["resume_lr_change of a load inside an attempt"](), "resume_lr_change")
    change, = incident["changes"]
    assert (change["inside"], change["position"], change["attempt"]) == (True, {"step": placed, "from": "global_step"}, 1)
    # The schedule starts again on the record of the load; the history has the rate of step 3 for the place it resumes at.
    assert (change["resumed_lr"], change["expected_lr"]) == (cases.lr_at(0), cases.lr_at(placed))
    assert rate["observed"]["summary"] == opening + (
        f"the learning rate on that record is 0.001 where the run's history before the load gives 0.00097 for step"
        f" {placed}, at which the load resumes (basis same_step).")
    data, incident = one(cases.VARIANTS["resume_data_mismatch of a load inside an attempt"](), "resume_data_mismatch")
    change, = incident["changes"]
    assert (change["expected_hash"], change["resumed_hash"]) == (base.digest(placed), base.digest(0))
    assert data["observed"]["summary"] == opening + (
        f"the batch on that record is not the one attempt 1 drew at step {placed}, at which the load resumes (finding"
        f" repeated, basis same_step); the earlier records hold that batch at step 0, {placed} step(s) away, and the"
        " entry does not name the attempt that drew it.")
    state, incident = one(cases.VARIANTS["resume_incomplete of a load inside an attempt"](), "resume_incomplete")
    assert state["observed"]["summary"] == opening + (
        f"model missing_tensors, judged from the manifest of that load, which resumes at step {placed} (placed by"
        " global_step).")
    after, incident = one(cases.VARIANTS["resume_incomplete of a load after the last step"](), "resume_incomplete")
    change, = incident["changes"]
    assert change["after_step"] is True and change["inside"] is True and "position" not in change
    assert after["observed"]["summary"] == opening + (
        "model missing_tensors, judged from the manifest of that load, which was recorded after the last step taken.")
    for guidance in (rate, data, state, after):
        labels = {fact["source_field"]: fact["label"] for fact in guidance["observed"]["facts"]}
        assert labels["changes.0.step"] == (
            "resume 1: step of the entry (the first step of a resumed attempt, or the record of a load inside one)")
        assert labels["changes.0.inside"] == "resume 1: loaded inside an attempt"
        assert "begins at step" not in guidance["observed"]["summary"]
        assert "a load inside an attempt at the record that carries it" in guidance["timing"]["interval_note"] or (
            "the record that carries a load made inside an attempt" in guidance["timing"]["interval_note"])
        assert "first step of the resumed attempt" not in json.dumps(guidance)
        assert when(guidance) == (at, at, None, "immediate")
    assert {fact["source_field"]: fact["label"] for fact in after["observed"]["facts"]}["changes.0.after_step"] == (
        "resume 1: the load was recorded after the last step")
    assert facts(after)["changes.0.after_step"] is True and facts(rate)["changes.0.position"] == {
        "step": placed, "from": "global_step"}
    # An attempt that resumed is still said as one.
    assert "Attempt 2 of rank 0, which begins at step" in case("COMPLETE", "resume_lr_change")[0]["observed"]["summary"]


def test_the_attempt_named_beside_a_resumed_batch_is_the_one_whose_record_stands_at_the_compared_step():
    step = cases.RESUME_AT
    guidance, incident = one(cases.VARIANTS["resume_data_mismatch of a third attempt at one step"](),
                             "resume_data_mismatch")
    change, = incident["changes"]
    # Attempt 2 resumed with its data restored; attempt 3 draws at step 5 the batch of step 0, which attempt 1 drew.
    assert (change["attempt"], change["previous_attempt"], change["matched_step"]) == (3, 2, 0)
    assert guidance["observed"]["summary"] == (
        f"1 resume(s) or load(s) are reported, the earliest at step {step}. Attempt 3 of rank 0, which begins at step"
        f" {step}: its first batch is not the one attempt 2 drew at that step (finding repeated, basis same_step); the"
        f" earlier records hold that batch at step 0, {step} step(s) away, and the entry does not name the attempt that"
        " drew it.")
    assert "attempt 2 drew that batch" not in json.dumps(guidance)
    labels = {fact["source_field"]: fact["label"] for fact in guidance["observed"]["facts"]}
    assert labels["changes.0.previous_attempt"] == "resume 1: attempt whose record it is compared with"


def test_a_key_of_a_changes_entry_goes_through_the_sanitizer():
    token = "ghp_" + "a" * 36
    evidence = cases.COMPLETE["resume_lr_change"]()
    evidence["incidents"][0]["changes"][0][token] = 1
    evidence["incidents"][0]["changes"][0]["k" * 5000] = 2
    found, = guide._read_guidance(evidence, sanitize=lambda text: text.replace(token, "<redacted>"))
    assert token.isidentifier() and token not in json.dumps(found)
    fields = [fact["source_field"] for fact in found["observed"]["facts"]]
    assert "changes.0.<redacted>" in fields and "changes.0.resumed_lr" in fields
    assert max(len(name) for name in fields) < 250
    assert contract_problems(found) == []


def test_a_group_that_passed_without_an_update_is_not_said_as_an_update_that_held_it():
    guidance, incident = one(cases.VARIANTS["batch plan group that passed without an update"](), PLAN, "grouping")
    assert incident["reason"] == "a whole group of microbatches passed without an update"
    assert (incident["planned"], incident["observed"], incident["tail"]) == (2, 2, "drop")
    assert guidance["observed"]["summary"] == (
        "At step 1 of attempt 1, the detector reports: a whole group of microbatches passed without an update; its"
        " observed is 2 microbatch(es) where the plan has 2 for an update under the tail policy drop, and this guidance"
        " does not say that an update held them. 1 update(s) are counted as affected.")
    assert "the update held" not in guidance["observed"]["summary"]
    assert "the update held 1 training microbatch(es)" in case("COMPLETE", PLAN + " grouping")[0]["observed"]["summary"]


def test_launches_whose_plans_differ_are_counted_as_launches():
    guidance, incident = one(cases.VARIANTS["batch plan declared differently in two launches"](), PLAN,
                             "plan_inconsistent")
    # The same two plans in a launch L1 and in a launch L2: two launches, and no update is compared.
    assert (incident["affected_updates"], incident["launch"]) == (2, "L1")
    assert guidance["observed"]["summary"].endswith(
        "the ranks of one launch declare different plans (rows). 2 launch(es) are counted as affected.")
    assert "update(s) are counted" not in guidance["observed"]["summary"]
    assert [launch["updates_compared"] for launch in measured(guidance)["evidence.batch_plan.launches"]["value"]] == [0, 0]
    units, _ = one(cases.VARIANTS["batch plan units across ranks"](), PLAN, "units")
    assert units["observed"]["summary"].endswith("4 update(s) are counted as affected.")


def test_ranks_in_two_groups_are_not_said_to_have_drawn_one_batch():
    guidance, incident = one(cases.VARIANTS["duplicate_batches in two groups of ranks"](), "duplicate_batches")
    # Ranks 0 and 1 draw one batch at step 6 and ranks 2 and 3 another: the incident lists the four together.
    records = [record for record in cases.duplicate_records((0, 1, 2, 3)) if record["step"] == cases.DUPLICATE_FROM]
    assert len({record["data"]["batch_hash"] for record in records}) == 2 and incident["ranks"] == [0, 1, 2, 3]
    assert guidance["observed"]["summary"] == (
        f"At step {cases.DUPLICATE_FROM} each of ranks 0, 1, 2, 3 drew a batch that another rank reading a different"
        " share of the data also drew; the incident does not say which of them drew the same batch."
        " 4 step(s) were duplicated among the ranks compared (0, 1, 2, 3).")
    assert "drew the same batch while" not in json.dumps(guidance)
    labels = {fact["source_field"]: fact["label"] for fact in guidance["observed"]["facts"]}
    assert labels["ranks"] == "ranks that drew a batch another rank drew at the first duplicated step"


def test_a_checkpoint_that_names_no_step_is_not_given_one():
    guidance, incident = one(cases.VARIANTS["resume_config_mismatch of a checkpoint that names no step"](),
                             "resume_config_mismatch")
    assert incident["changes"][0]["checkpoint"] == {"id": "ckpt-5", "attempt": 1, "rank": 0}
    assert guidance["observed"]["summary"].endswith(
        "(learning_rate); the checkpoint ckpt-5 of attempt 1 names no step that its save followed.")
    assert guidance["incomplete_evidence_notes"] == [
        f"The checkpoint loaded by attempt 2 at step {cases.RESUME_AT} carries no after_step: a save taken before the"
        " first step and a save that names no step read the same here, so no step is given for it."]
    assert "not recorded" not in guidance["observed"]["summary"]


def exact(step, observed, planned, affected):
    return (f"At step {step} of attempt 1, {observed} updates were counted as attempted where the plan has {planned} in"
            f" all. {affected} update(s) are counted as affected.")


def at_least(step, observed, planned, affected):
    return (f"At step {step} of attempt 1, at least {observed} updates had been attempted where the plan has {planned}"
            f" in all. {affected} update(s) are counted as affected.")


def total(name):
    guidance, incident = one(cases.VARIANTS[name](), PLAN, "total_updates")
    return guidance, incident, guidance["incomplete_evidence_notes"]


def test_a_total_above_the_plan_is_exact_only_where_the_incident_and_the_block_bear_it():
    planned = cases.UPDATES_PLANNED
    # A first attempt of six steps from 0 passes a plan of three at step 3; three more records follow in a second.
    for name in ("batch plan passed in a first attempt that a second goes on from",
                 "batch plan passed in a first attempt whose count a second gives"):
        guidance, incident, notes = total(name)
        updates = measured(guidance)["evidence.batch_plan.updates"]["value"]
        assert (incident["attempt"], incident["step"], incident["observed"]) == (1, planned, planned + 1)
        assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (6, 9, 9)
        assert guidance["observed"]["summary"] == exact(planned, planned + 1, planned, 9 - planned)
        assert when(guidance) == (planned, planned, None, "immediate") and notes == []
        assert "given" not in json.dumps(guidance["incomplete_evidence_notes"])

    # Nothing said, the first record at step 10: the fourth record is step 13, where the numbers give 13 or 14.
    guidance, incident, notes = total("batch plan passed in records that begin at step 10")
    assert measured(guidance)["evidence.batch_plan.updates"]["value"]["before_session"] == 0
    assert guidance["observed"]["summary"] == at_least(13, planned + 1, planned, 2)
    assert notes == [KEY_NOTE, PASSED_OVER.format(observed=planned + 1, step=13)]
    assert when(guidance) == (None, 13, None, "immediate")
    assert guidance["timing"]["interval_note"] == LOWER_BOUND_NOTE.format(step=13)
    # Steps 0, 1, 5, 6, 7 and 8: the fourth record is step 6.
    guidance, incident, notes = total("batch plan passed after step numbers without a record")
    assert guidance["observed"]["summary"] == at_least(6, planned + 1, planned, 3)
    assert notes == [KEY_NOTE, PASSED_OVER.format(observed=planned + 1, step=6)]
    assert when(guidance) == (None, 6, None, "immediate")

    # Ten given and taken, the session from step 10 under a plan of eleven: step 11 holds the twelfth update.
    guidance, incident, notes = total("batch plan passed in a resumed session whose count was taken")
    updates = measured(guidance)["evidence.batch_plan.updates"]["value"]
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (10, 15, 5)
    taken = cases.VARIANTS["batch plan passed in a resumed session whose count was taken"]()["batch_plan"]
    assert taken["categories"]["total_updates"]["compared"] == taken["updates"]["attempted"] == 15
    shown = cases.VARIANTS["batch plan count given to a session whose steps start again"]()["batch_plan"]
    assert (shown["categories"]["total_updates"]["compared"], shown["updates"]["attempted"]) == (5, 7)
    assert guidance["observed"]["summary"] == exact(11, 12, 11, 4)
    assert when(guidance) == (11, 11, None, "immediate") and notes == []

    # Numbered from 1, and a count of 0 given: exact.
    for records, step in ((cases.total_records(start=1), planned + 1),
                          (cases.total_records(completed=0, known=True, start=0), planned)):
        guidance, incident = one(build_evidence(records), PLAN, "total_updates")
        assert guidance["observed"]["summary"] == exact(step, planned + 1, planned, 2)
        assert when(guidance) == (step, step, None, "immediate") and guidance["incomplete_evidence_notes"] == []
    restored, _ = one(cases.COMPLETE[PLAN + " plan_inconsistent"](), PLAN, "total_updates")
    assert restored["observed"]["summary"] == exact(5, 6, planned, 3) and restored["incomplete_evidence_notes"] == []

    # A first attempt whose given count of 2 was not taken; the block is the second attempt's and gives no count.
    for name in ("batch plan count not taken, then an attempt that gives none",
                 "batch plan count not taken, then an attempt whose count is taken"):
        guidance, incident, notes = total(name)
        updates = measured(guidance)["evidence.batch_plan.updates"]["value"]
        assert (incident["attempt"], incident["step"], incident["observed"]) == (1, planned, planned + 1)
        assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (None, None, 7)
        assert guidance["observed"]["summary"] == at_least(planned, planned + 1, planned, 4)
        assert notes == [KEY_NOTE, NO_COUNT] and when(guidance) == (None, planned, None, "immediate")
    # The second attempt gives 7 at step 7, which is taken: ten updates in all against the eight that have a record.
    guidance, incident, notes = total("batch plan count not taken, then an attempt whose larger count is taken")
    assert (incident["attempt"], incident["step"], incident["observed"]) == (1, planned, planned + 1)
    assert guidance["observed"]["summary"] == at_least(planned, planned + 1, planned, 5)
    assert notes == [KEY_NOTE, NEWEST.format(attempted=10, before=7, recorded=8)]
    assert when(guidance) == (None, planned, None, "immediate")


def test_a_total_marked_as_a_lower_bound_is_said_as_at_least_and_names_no_first_step():
    """Two runs whose document, but for the incident's `lower_bound`, is that of a run whose count is exact: the block
    bears the count out, and only the key says that it is the least there can have been."""
    planned, count = cases.UPDATES_PLANNED, cases.total_records
    # Steps 0, 2, 3 and 4: step 1 has no record. A first attempt that does not know its count, then one that gives 4.
    for records, step, affected in (
            ([record for record in count(steps=5, start=0) if record["step"] != 1], planned + 1, 1),
            (count(steps=4, completed=0, known=False) + count(steps=3, completed=4, start=8, attempt=2), planned, 4)):
        guidance, incident = one(build_evidence(records), PLAN, "total_updates")
        assert (incident["step"], incident["observed"], incident["lower_bound"]) == (step, planned + 1, True)
        assert guidance["observed"]["summary"] == at_least(step, planned + 1, planned, affected)
        assert guidance["incomplete_evidence_notes"] == [KEY_NOTE] and when(guidance) == (None, step, None, "immediate")
        assert guidance["timing"]["interval_note"] == LOWER_BOUND_NOTE.format(step=step)
        assert "lower_bound" in guidance["next_check"]["inspect"]
        # A report from a judge that wrote no such key: its block says nothing either, so it reads as exact.
        evidence = build_evidence(records)
        for found in evidence["incidents"]:
            found.pop("lower_bound", None)
        older, _ = one(evidence, PLAN, "total_updates")
        assert older["observed"]["summary"] == exact(step, planned + 1, planned, affected)
        assert "lower_bound" not in older["next_check"]["inspect"]


def test_a_restored_count_that_is_only_the_least_is_said_as_at_least():
    count = cases.total_records
    # Five records of an attempt that does not know its count; the next gives 0 at step 5, or nothing: not taken.
    for second in (count(steps=3, completed=0, known=True, start=5, attempt=2), count(steps=3, start=5, attempt=2)):
        guidance, incident = one(build_evidence(count(steps=5, completed=0, known=False) + second), PLAN,
                                 "plan_inconsistent")
        assert (incident["attempt"], incident["step"], incident["observed"], incident["lower_bound"]) == (2, 5, 5, True)
        assert guidance["observed"]["summary"] == (
            f"The session that begins at step 5 of attempt 2 was restored with at least 5 updates already completed"
            f" where the plan has {cases.UPDATES_PLANNED} in all.")
        assert when(guidance) == (5, 5, None, "immediate") and "lower_bound" in guidance["next_check"]["inspect"]
        assert "was taken" not in guidance["timing"]["lag_basis"] and "not taken" in guidance["timing"]["lag_basis"]
    restored, _ = case("COMPLETE", PLAN + " plan_inconsistent")
    assert "count of completed updates was taken" in restored["timing"]["lag_basis"]
    assert "lower_bound" not in restored["next_check"]["inspect"]


def test_resume_guidance_counts_fields_omitted_for_spaces_in_keys_and_the_field_limit():
    evidence = cases.COMPLETE["resume_lr_change"]()
    entry = evidence["incidents"][0]["changes"][0]
    whole = len(entry)
    assert whole < evidence_guidance_resume._FIELDS
    ordinary, _ = one(copy.deepcopy(evidence), "resume_lr_change")
    assert not any("field(s) of resume" in note for note in ordinary["incomplete_evidence_notes"])
    entry["a b"] = 1
    spaced, _ = one(copy.deepcopy(evidence), "resume_lr_change")
    assert "1 more field(s) of resume 1 are not listed here." in spaced["incomplete_evidence_notes"]
    entry.update({f"extra_{n}": n for n in range(evidence_guidance_resume._FIELDS)})
    wide, _ = one(copy.deepcopy(evidence), "resume_lr_change")
    shown = [fact for fact in wide["observed"]["facts"] if fact["source_field"].startswith("changes.0.")]
    assert len(shown) == evidence_guidance_resume._FIELDS - 1 and len(entry) == whole + 1 + evidence_guidance_resume._FIELDS
    assert f"{whole + 2} more field(s) of resume 1 are not listed here." in wide["incomplete_evidence_notes"]


def test_a_config_entry_cut_by_the_detector_counts_its_fields_from_differences_count_and_a_cut_load_list_is_marked():
    evidence = cases.COMPLETE["resume_config_mismatch"]()
    ordinary, _ = one(copy.deepcopy(evidence), "resume_config_mismatch")
    note = measured(ordinary)["evidence.resume_config"]["note"]
    assert note == ("Every load's state: differs is in this incident; weights_only is a load of weights alone, which is"
                    " compared and never reported; unavailable was not compared.")
    entry = evidence["incidents"][0]["changes"][0]
    entry["differences"] = [{"field": f"f{n:02d}", "saved": 1, "current": 2} for n in range(16)]
    entry["differences_count"], entry["fields_compared"] = 20, 30
    block = evidence["resume_config"]
    block["loads"] = [{**block["loads"][0], "state": "matched"} for _ in range(16)]
    block["loads_compared"], block["loads_unavailable"] = 18, 2
    guidance, _ = one(copy.deepcopy(evidence), "resume_config_mismatch")
    assert ("differs from the current one in 20 of 30 fields compared (f00, f01, f02, f03, f04, f05, f06, f07, f08, f09"
            " and 10 more);") in guidance["observed"]["summary"]
    shown = measured(guidance)["evidence.resume_config"]
    assert shown["value"]["states"] == ["matched"] * 10
    assert shown["note"] == (
        "The state of each load shown: differs is in this incident; weights_only is a load of weights alone, which is"
        " compared and never reported; unavailable was not compared. The block lists the last 16 of the 20 loads"
        " judged; the first 10 of them are shown.")
    block["loads"], block["loads_compared"], block["loads_unavailable"] = block["loads"][:12], 12, 0
    entry["differences"], entry["differences_count"] = entry["differences"][:12], 12
    twelve, _ = one(copy.deepcopy(evidence), "resume_config_mismatch")
    assert "(f00, f01, f02, f03, f04, f05, f06, f07, f08, f09 and 2 more);" in twelve["observed"]["summary"]
    assert measured(twelve)["evidence.resume_config"]["note"].endswith(
        " unavailable was not compared. The block lists 12 loads; the first 10 of them are shown.")
    for count, mark in ((10, ""), (11, " The block lists 11 loads; the first 10 of them are shown.")):
        block["loads"], block["loads_compared"], block["loads_unavailable"] = block["loads"][:1] * count, count, 0
        shown = measured(one(copy.deepcopy(evidence), "resume_config_mismatch")[0])["evidence.resume_config"]
        assert shown["value"]["states"] == ["matched"] * min(count, 10)
        assert shown["note"] == ("Every load's state" if not mark else "The state of each load shown") + (
            ": differs is in this incident; weights_only is a load of weights alone, which is compared and never"
            " reported; unavailable was not compared.") + mark, count


def test_the_attempt_that_drew_a_looked_up_batch_is_not_said_to_have_drawn_its_own_first_batch():
    evidence = cases.COMPLETE["resume_data_mismatch"]()
    entry = evidence["incidents"][0]["changes"][0]
    assert (entry["attempt"], entry["previous_attempt"]) == (2, 1)
    entry.update({"basis": "lookup", "expected_hash": None, "matched_step": 2, "batches_apart": 3})
    guidance, _ = one(copy.deepcopy(evidence), "resume_data_mismatch")
    assert guidance["observed"]["summary"].endswith(
        "the earlier records hold no batch hash at that step (finding repeated, basis lookup); attempt 1 drew the first"
        " batch of attempt 2 at step 2, 3 step(s) away.")
    assert "drew its first batch" not in json.dumps(guidance)
    entry.update({"inside": True, "position": {"step": 4, "from": "save"}})
    inside, _ = one(copy.deepcopy(evidence), "resume_data_mismatch")
    assert inside["observed"]["summary"].endswith(
        "the earlier records hold no batch hash at step 4, at which the load resumes (finding repeated, basis lookup);"
        " attempt 1 drew the batch on that record at step 2, 3 step(s) away.")


MARK = r"Only (\d+) of (\d+) are listed under (\S+?)\.(?= |$)"


def _marks_in(text):
    import re

    return [(int(shown), int(count), path) for shown, count, path in re.findall(MARK, text)]


def _at_path(value, path):
    for key in path.split("."):
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def _plan_across(rows_each):
    evidence = cases.job_evidence(cases.job_records(rows_each))
    found = [g for g in guide._read_guidance(evidence, sanitize=str) if g is not None and g["kind"] == PLAN]
    assert [g["category"] for g in found] == ["units"]
    return evidence, found[0]


def test_launches_the_detector_left_out_across_ranks_are_marked_with_the_whole_count():
    for omitted, said in ((None, []), (0, []), (3, [(1, 4, "evidence.batch_plan.launches")])):
        evidence, _ = _plan_across(12)
        if omitted is not None:
            evidence["batch_plan"]["launches_omitted"] = omitted
        found = next(g for g in guide._read_guidance(evidence, sanitize=str) if g is not None and g["kind"] == PLAN)
        launches = next(m for m in found["supporting_measurements"] if m["name"] == "evidence.batch_plan.launches")
        assert len(launches["value"]) == 1
        assert _marks_in(launches["note"]) == said, omitted
    for count, said in ((10, []), (11, [(10, 11, "evidence.batch_plan.launches.0.ranks")])):
        evidence, _ = _plan_across(12)
        evidence["batch_plan"]["launches"][0]["ranks"] = list(range(count))
        found = next(g for g in guide._read_guidance(evidence, sanitize=str) if g is not None and g["kind"] == PLAN)
        launches = next(m for m in found["supporting_measurements"] if m["name"] == "evidence.batch_plan.launches")
        assert _marks_in(launches["note"]) == said, count
        for shown, _, path in said:
            assert len(_at_path({"evidence": {"batch_plan": {"launches": launches["value"]}}}, path)) == shown


def test_a_sum_below_the_plan_across_ranks_says_where_it_was_judged_from_a_later_record_none_is_named():
    later = (" Where it was judged from a later record, the incident does not name that record, and detected_at_step"
             " is the update's own step.")
    _, short = _plan_across(6)
    assert short["observed"]["facts"] and short["timing"]["interval_note"].endswith(later)
    _, over = _plan_across(12)
    assert later not in over["timing"]["interval_note"]
    one = next(g for g in guide._read_guidance(cases.COMPLETE["batch_plan_mismatch units"](), sanitize=str)
               if g is not None and g["kind"] == PLAN)
    assert later not in one["timing"]["interval_note"]
    for found in (short, over):
        assert contract_problems(found) == [] and wording_problems(found) == []


def test_the_all_ranks_update_form_says_whose_range_and_whose_total_its_counts_are():
    every = next(g for g in guide._read_guidance(cases.VARIANTS["loss_mask_empty of an update on every rank"](),
                                                 sanitize=str) if g is not None and g["kind"] == "loss_mask_empty")
    labels = {fact["source_field"]: fact["label"] for fact in every["observed"]["facts"]}
    assert labels["through_step"] == "last step with every expected rank's update empty"
    assert labels["steps_affected"] == "steps with every expected rank's update empty"
    assert labels["total_empty_microbatches"] == ("microbatches without a target over all steps, on the incident's"
                                                  " rank alone")
    assert every["observed"]["summary"].endswith(
        f" 1 step(s) through step {cases.EMPTY_STEP} had every microbatch of the update empty on every expected rank.")
    assert every["timing"]["interval_note"].endswith(
        " Across ranks through_step and steps_affected are those of the steps at which every expected rank's update was"
        " empty, and total_empty_microbatches is the incident's rank's alone.")
    for name in ("loss_mask_empty of a whole update on one rank", "loss_mask_empty of one rank's step"):
        alone = next(g for g in guide._read_guidance(cases.VARIANTS[name](), sanitize=str)
                     if g is not None and g["kind"] == "loss_mask_empty")
        labels = {fact["source_field"]: fact["label"] for fact in alone["observed"]["facts"]}
        assert labels["through_step"] == "last step with an empty microbatch", name
        assert labels["total_empty_microbatches"] == "microbatches without a target over all steps", name
        assert "Across ranks" not in alone["timing"]["interval_note"], name
        assert alone["observed"]["summary"].endswith(" had such a microbatch."), name
    assert contract_problems(every) == [] and wording_problems(every) == []


def test_a_list_cut_inside_a_data_fact_or_the_duplicate_check_is_marked_and_one_of_ten_is_not():
    for count in (10, 11):
        evidence, _ = _plan_across(12)
        incident = next(hit for hit in evidence["run_incidents"] if hit["kind"] == PLAN)
        incident["plans"] = [{"rank": 0, "keys": [f"k{n}" for n in range(count)]}]
        found = next(g for g in guide._read_guidance(evidence, sanitize=str) if g is not None and g["kind"] == PLAN)
        said = [mark for note in found["incomplete_evidence_notes"] for mark in _marks_in(note)]
        assert said == ([] if count == 10 else [(10, 11, "plans.0.keys")]), count
        facts = {fact["source_field"]: fact["value"] for fact in found["observed"]["facts"]}
        for shown, _, path in said:
            assert len(_at_path(facts, path)) == shown
        duplicate = cases.duplicate_evidence()
        duplicate["kind_checks"]["duplicate_batches"]["not_compared_ranks"] = list(range(2, 2 + count))
        found = next(g for g in guide._read_guidance(duplicate, sanitize=str)
                     if g is not None and g["kind"] == "duplicate_batches")
        check = next(m for m in found["supporting_measurements"] if m["name"] == "kind_checks.duplicate_batches")
        said = _marks_in(check["note"])
        assert said == ([] if count == 10 else [(10, 11, "kind_checks.duplicate_batches.not_compared_ranks")]), count
        for shown, _, path in said:
            assert len(_at_path({"kind_checks": {"duplicate_batches": check["value"]}}, path)) == shown


def _first_empty_at(rank, first):
    rows = []
    for s in range(8):
        mbs = [cases.mask_microbatch(0, loss=0 if s == 4 else 12),
               cases.mask_microbatch(1, loss=0 if s in (first, 4) else 12)]
        rows.append(cases.drew(s, rank=rank, batches=2, batches_counted=2, world_size=2,
                               label_convention="labels_ignore_-100", input_tokens=64, pad_tokens=16,
                               non_pad_tokens=48, loss_tokens=sum(m["loss_tokens"] for m in mbs),
                               zero_loss_batches=sum(m["loss_tokens"] == 0 for m in mbs), microbatches=mbs))
    return rows


def test_an_update_empty_on_every_rank_with_no_group_at_its_step_names_no_total_it_does_not_hold():
    evidence = combine_rank_evidence({0: build_evidence(_first_empty_at(0, 2)),
                                      1: build_evidence(_first_empty_at(1, 3))})
    every = [g for g in guide._read_guidance(evidence, sanitize=str)
             if g and g["kind"] == "loss_mask_empty" and g["location"]["ranks"] == [0, 1]]
    assert len(every) == 1
    assert "total_empty_microbatches is the incident's rank's alone" not in every[0]["timing"]["interval_note"]
    assert every[0]["timing"]["interval_note"].endswith(
        "Across ranks through_step and steps_affected are those of the steps at which every expected rank's update"
        " was empty.")
