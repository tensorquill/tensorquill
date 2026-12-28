"""Guidance for the six numerical kinds and for a kind this version does not know, on evidence the detectors made.

Each expected number is worked out here from the planted records (`_guidance_cases`), not read back from the guidance
or the detector."""

import copy
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

import tensorquill as tq
from tensorquill import evidence as ev
from tensorquill import evidence_guidance as guide
from tensorquill import evidence_guidance_common as guide_common
from tensorquill import evidence_kinds
from tensorquill.evidence_all_ranks import combine_rank_evidence
from tensorquill.evidence_summary import incident_line

import _guidance_cases as cases
import _guidance_data_cases as data_cases
import _guidance_model_cases as model_cases
import _guidance_system_cases as system_cases
from test_evidence_all_ranks_attempt_without_steps import NAN, _per_rank, _status
from _guidance_cases import contract_problems, marked, wording_problems

SDK = Path(__file__).resolve().parents[1]


def read(evidence, **options):
    return guide._read_guidance(evidence, sanitize=marked, **options)


def plain(evidence, **options):
    return guide._read_guidance(evidence, sanitize=str, **options)


def form_of(name):
    """The catalog key of a case's name: the kind, and for `batch_plan_mismatch` the category after it."""
    kind, _, category = name.partition(" ")
    return kind, category or None


def key_of(incident):
    """The catalog key of an incident or of its guidance."""
    return incident["kind"], incident.get("category") if incident["kind"] == "batch_plan_mismatch" else None


def one(evidence, kind, reader=plain):
    """The guidance and the incident of the only incident of `kind`, a case's name, in one rank's evidence."""
    (index, incident), = [(i, hit) for i, hit in enumerate(evidence["incidents"]) if key_of(hit) == form_of(kind)]
    return reader(evidence)[index], incident


def facts(guidance):
    return {fact["source_field"]: fact["value"] for fact in guidance["observed"]["facts"]}


def measured(guidance):
    return {entry["name"]: entry for entry in guidance["supporting_measurements"]}


CASE_MODULES = (cases, data_cases, model_cases, system_cases)


def gathered(table):
    """One table of every family's case module; a name that two of them hold is refused."""
    found = {}
    for module in CASE_MODULES:
        assert not found.keys() & getattr(module, table).keys(), (module.__name__, table)
        found.update(getattr(module, table))
    return found


COMPLETE, INCOMPLETE, VARIANTS = gathered("COMPLETE"), gathered("INCOMPLETE"), gathered("VARIANTS")


def every_case():
    for group, made in (("complete", COMPLETE), ("incomplete", INCOMPLETE), ("variant", VARIANTS)):
        for name, make in made.items():
            yield group, name, make


def field(incident, path):
    for key in path.split("."):
        incident = incident[int(key)] if isinstance(incident, list) else incident[key]
    return incident


def test_every_form_gives_the_nine_elements_from_fields_the_detectors_emitted():
    assert set(guide._FORMS) == set(guide._HYPOTHESES) == {form_of(name) for name in COMPLETE}
    assert set(INCOMPLETE) == set(COMPLETE)
    assert all(kind in evidence_kinds.INCIDENT_CLASSES for kind, _ in guide._FORMS)
    seen = {"complete": set(), "incomplete": set(), "unknown": 0}
    for group, name, make in every_case():
        evidence, found = cases.unchanged(make, plain)
        incidents = (evidence["incidents"] if "incidents" in evidence
                     else [g["incident"] for g in evidence["incident_groups"]] + evidence["run_incidents"])
        assert len(found) == len(incidents) and found, (group, name)
        for guidance, incident in zip(found, incidents):
            if guidance is None:
                assert key_of(incident) not in guide._FORMS and incident["kind"] in evidence_kinds.INCIDENT_CLASSES
                continue
            assert contract_problems(guidance) == [], name
            assert json.loads(json.dumps(guidance, allow_nan=False)) == guidance
            assert guidance["kind"] == incident["kind"] and guidance["class"] == incident["class"]
            assert guidance["location"]["step"] == incident["step"]
            known = guidance["guidance_status"] == "known"
            assert known == (key_of(incident) in guide._FORMS)
            for fact in guidance["observed"]["facts"] if known else ():
                raw = field(incident, fact["source_field"])
                assert fact["value"] == (raw[:10] if isinstance(raw, list) else raw), (name, fact)
            if not known:
                seen["unknown"] += 1
            elif key_of(incident) == form_of(name):
                gaps = guidance["incomplete_evidence_notes"]
                state = guidance["location"]["microbatch"]["status"]
                if group == "complete":
                    assert gaps == [] and state in ("verified", "not_applicable"), (name, gaps)
                    assert guidance["coverage_limits"]["kind_check_state"] == "checked"
                else:
                    assert gaps and state in ("unavailable", "not_applicable"), name
                seen[group].add(name)
    assert seen == {"complete": set(COMPLETE), "incomplete": set(INCOMPLETE), "unknown": 1}


def test_a_filtered_loss_after_a_rollback_is_shown_with_its_own_attempt_and_no_example_is_blamed():
    evidence = cases.COMPLETE["non_finite"]()
    assert [hit["kind"] for hit in evidence["incidents"]] == ["non_finite"]
    guidance, incident = one(evidence, "non_finite")
    step = cases.NAN_STEP
    assert incident["gradients"] == [] and incident["layers"] == []
    assert facts(guidance) == {"layers": [], "gradients": [], "training_loss.name": "train/loss",
                               "training_loss.value": "nan", "training_loss.contributions": 2}
    assert guidance["observed"]["summary"] == (
        f"A value that is not finite was recorded at step {step} of attempt 2 in the identified training loss"
        " train/loss (nan).")
    assert measured(guidance)["scalars.loss"]["value"] == {"value": 1.9, "median_before": 2.0}
    loss = measured(guidance)["evidence.training_loss"]
    assert loss["status"] == "present" and loss["step"] is None
    assert loss["value"] == {"known": 30, "missing": 0, "first_non_finite": {
        "attempt": 2, "step": step, "name": "train/loss", "value": "nan", "contributions": 2}}
    assert measured(guidance)["kind_checks.loss_mask_empty"]["status"] == "present"
    location = guidance["location"]
    assert (location["scope"], location["rank"], location["ranks"]) == ("rank", 0, [0])
    assert (location["attempt"], location["attempt_known"], location["step"]) == (2, True, step)
    assert location["microbatch"] == {
        "status": "verified", "batch_hash": cases.digest(step), "microbatches": 2, "train_batches": 2,
        "step_skipped": None, "incomplete_reasons": [],
        "references": [{"mb": 0, "ref": {"indices": [2 * step]}}, {"mb": 1, "ref": {"indices": [2 * step + 1]}}]}
    timing = guidance["timing"]
    assert (timing["first_affected_step"], timing["detected_at_step"], timing["lag_kind"]) == (step, step, "immediate")
    assert guidance["coverage_limits"]["proven_tier"] == "cpu"
    assert "Replay the recorded microbatches of step 27" in guidance["next_check"]["action"]
    assert "do not single out one example" in " ".join(guidance["cannot_conclude"])
    assert "A finite logged loss at this step does not show that the update was clean." in guidance["cannot_conclude"]
    assert [item["id"] for item in guidance["hypotheses"]["items"]] == [
        "non_finite.degenerate_microbatch_input", "non_finite.reduced_precision_overflow",
        "non_finite.unstable_operation", "non_finite.filtered_logged_loss"]


def test_absent_references_change_the_check_and_are_never_filled_from_another_step():
    evidence = cases.INCOMPLETE["non_finite"]()
    guidance, incident = one(evidence, "non_finite")
    codes = ["microbatches_unknown", "no_batch_notes", "hash_unavailable", "references_unavailable"]
    assert incident["batch"]["incomplete"] == codes
    assert guidance["location"]["microbatch"] == {
        "status": "unavailable", "batch_hash": None, "microbatches": None, "train_batches": None, "step_skipped": None,
        "references": [], "incomplete_reasons": codes}
    assert facts(guidance)["layers"] == ["blocks.0"] and guidance["location"]["entities"]["layers"] == ["blocks.0"]
    assert guidance["coverage_limits"]["proven_tier"] == "gpu"
    notes = guidance["incomplete_evidence_notes"]
    assert notes[0] == ("Batch attribution unavailable (" + ", ".join(codes)
                        + "); no other step's or attempt's batch stands in for it.")
    assert notes[1:] == ["Not checked (training_loss), 5 record(s) from step 5: no identified training loss"]
    assert guidance["coverage_limits"]["not_checked_reasons"] == [{
        "check": "training_loss", "reason": "no identified training loss", "records": 5, "first_step": 5, "parameters": [],
        "ranks": []}]
    assert guidance["coverage_limits"]["kind_check_state"] == "checked"
    assert measured(guidance)["scalars"]["status"] == "missing"
    assert measured(guidance)["evidence.training_loss"]["value"] == {"known": 5, "missing": 5, "first_non_finite": None}
    assert measured(guidance)["kind_checks.loss_mask_empty"]["status"] == "unavailable"
    action = guidance["next_check"]["action"]
    assert action.startswith("Check how this run records its microbatch count and batch notes") and "Replay the recorded" not in action
    assert guidance["next_check"]["inspect"][0] == "batch.incomplete"


def test_a_total_gradient_spike_is_immediate_and_a_parameter_spike_is_dated_at_its_onset():
    rows = cases.total_spike_records()
    step = cases.SPIKE_STEP
    median = statistics.median(row["grad_norm"] for row in rows[:step])
    evidence = tq.build_evidence(rows)
    guidance, incident = one(evidence, "grad_spike")
    assert incident["step"] == step and "trigger" not in incident and "sustained" not in incident
    found = facts(guidance)
    assert "trigger" not in found and "sustained" not in found
    assert (found["grad_norm"], found["baseline"], found["ratio"]) == (cases.SPIKE_TOTAL, median, cases.SPIKE_TOTAL / median)
    assert (found["spike_count"], found["spike_steps"]) == (1, [step])
    timing = guidance["timing"]
    assert (timing["first_affected_step"], timing["detected_at_step"], timing["lag_kind"]) == (step, step, "immediate")
    assert timing["lag_basis"] == (
        "Total-norm rule: one reading of the total gradient norm at least 5 times the median of the previous 50"
        " readings, once 10 readings are held (SPIKE_FACTOR=5, SPIKE_WINDOW=50, SPIKE_MIN_HISTORY=10). One reading is"
        " enough; no run of readings is required.")
    assert guidance["class"] == "observation" and guidance["coverage_limits"]["proven_tier"] == "gpu"
    assert guidance["location"]["entities"]["parameters"] == ["a.weight", "b.weight"]
    assert guidance["location"]["attempt"] == 1
    assert "A total-norm spike is one reading; it does not show that the rise lasted." in guidance["cannot_conclude"]

    for skipped, confirmed in (((), step + 2), ((step + 1,), step + 3)):
        rows = cases.parameter_spike_records(skipped)
        evidence = tq.build_evidence(rows)
        assert tq.build_evidence(rows[:confirmed])["incidents"] == [] and evidence["incidents"]
        guidance, incident = one(evidence, "grad_spike")
        found = facts(guidance)
        assert (found["trigger"], found["sustained"], found["spike_count"], found["spike_steps"]) == ("parameter", 3, 0, [])
        assert [entry["name"] for entry in found["parameters"]] == [cases.RISING]
        assert found["parameters"][0]["rising_since"] == step
        timing = guidance["timing"]
        assert (timing["first_affected_step"], timing["detected_at_step"]) == (step, None)
        assert timing["lag_kind"] == "confirmation_streak" and "SPIKE_SUSTAIN=3" in timing["lag_basis"]
        assert timing["lag_basis"].startswith("Single-parameter rule:")
        assert timing["interval_note"] == (
            f"The incident is dated at the onset, step {step}. The rule was met at reading 3 of that run, no earlier"
            f" than step {step + 2}; the incident does not name that step, and it is later where skipped or unjudged"
            " steps lie between.")
        assert guidance["location"]["microbatch"]["batch_hash"] == cases.digest(step)


def test_a_gradient_spike_without_dispersion_batch_or_parameters_says_what_is_missing():
    guidance, incident = one(cases.INCOMPLETE["grad_spike"](), "grad_spike")
    assert incident["score_note"] == "no_dispersion" and incident["parameters"] == []
    found = facts(guidance)
    assert found["score_note"] == "no_dispersion" and "score" in found and found["score"] is None
    assert (found["grad_norm"], found["baseline"], found["ratio"]) == (cases.SPIKE_TOTAL, 1.0, cases.SPIKE_TOTAL)
    notes = guidance["incomplete_evidence_notes"]
    assert notes[0].startswith("No robust score is given (no_dispersion): ")
    assert notes[1] == "No parameter is listed: only the total gradient norm is shown for this step."
    assert notes[2].startswith("Batch attribution unavailable (microbatches_unknown, no_batch_notes,")
    assert guidance["location"]["microbatch"]["status"] == "unavailable"
    assert measured(guidance)["scalars.loss"]["value"]["value"] == 2.0 - cases.SPIKE_STEP / 100


def test_an_update_spike_is_judged_against_twenty_times_the_mean_of_the_100_changes_before_it():
    sizes = cases.update_sizes()
    step = cases.UPDATE_STEP
    changes = [abs(b - a) for a, b in zip(sizes, sizes[1:])]
    mean = math.fsum(changes[step - 101:step - 1]) / 100
    assert len(changes[step - 101:step - 1]) == 100 and mean > 40 * statistics.median(changes[step - 101:step - 1])
    change = (sizes[step] + cases.UPDATE_JUMP) - sizes[step - 1]
    evidence = cases.COMPLETE["update_spike"]()
    guidance, incident = one(evidence, "update_spike")
    assert incident["step"] == step
    found = facts(guidance)
    assert found["baseline"] == pytest.approx(mean, rel=1e-12) and found["threshold"] == pytest.approx(mean / 0.05, rel=1e-12)
    assert found["change"] == pytest.approx(change, rel=1e-12) and found["change"] > found["threshold"]
    assert (found["update_rms"], found["previous"]) == (sizes[step] + cases.UPDATE_JUMP, sizes[step - 1])
    assert (found["lr"], found["lr_before"], found["grad_rise"]) == ([1e-2], [1e-3], 0.0)
    assert "flat_history" not in found and found["spike_steps"] == [step]
    timing = guidance["timing"]
    assert (timing["first_affected_step"], timing["detected_at_step"], timing["lag_kind"]) == (step, step, "sliding_window")
    assert timing["lag_basis"] == (
        "The change in the largest update size from the record before is compared with 20 times the mean of the 100"
        " changes before it (UPDATE_ALPHA=0.05, UPDATE_WINDOW=100); a change that was itself reported is left out of"
        " that mean. The first 101 compared records are not judged, and records of different attempts, or with no"
        " shared parameter, are not compared.")
    assert guidance["location"]["entities"]["parameters"] == ["w", "v"]

    flat, incident = one(cases.VARIANTS["update_spike flat history"](), "update_spike")
    found = facts(flat)
    assert incident["step"] == cases.FLAT_STEP and found["flat_history"] is True
    assert (found["baseline"], found["previous"], found["threshold"]) == (0.0, 0.01, 0.01 / 0.05)
    assert flat["timing"]["lag_basis"].endswith(
        " Here the history was flat (the mean change was at most 2^-23 of the previous size), so the change was"
        " compared with 20 times the previous size.")
    assert "The learning rate was not recorded on both updates" in flat["incomplete_evidence_notes"][0]

    short = tq.build_evidence(cases.update_spike_records(), update_window=50)
    assert "of the 50 changes before it (UPDATE_ALPHA=0.05, UPDATE_WINDOW=50)" in one(short, "update_spike")[0]["timing"]["lag_basis"]


def test_loss_scale_guidance_separates_a_run_of_skips_from_a_bad_scale():
    guidance, incident = one(cases.COMPLETE["loss_scale_trouble"](), "loss_scale_trouble")
    last = cases.SKIP_LAST
    assert last - cases.SKIP_FIRST + 1 == 10
    assert facts(guidance) == {"reason": "skips", "consecutive_skips": 10, "grad_scale": 65536.0 / 2 ** 10,
                               "skipped_steps": 12, "recorded_steps": 30}
    timing = guidance["timing"]
    assert (timing["first_affected_step"], timing["detected_at_step"], timing["lag_kind"]) == (None, last, "confirmation_streak")
    assert "SCALE_SKIP_RUN=10" in timing["lag_basis"]
    assert timing["interval_note"].endswith(f"which lies at least 9 scaler-judged updates before step {last}.")
    location = guidance["location"]
    assert (location["attempt"], location["attempt_known"], location["microbatch"]["status"]) == (None, False, "not_applicable")
    assert measured(guidance)["evidence.skipped_updates"]["value"] == {"caller": 0, "scaler": 12, "both": 0}

    bare, incident = one(cases.INCOMPLETE["loss_scale_trouble"](), "loss_scale_trouble")
    assert facts(bare)["grad_scale"] is None and incident["grad_scale"] is None
    assert bare["incomplete_evidence_notes"] == [
        "No loss scale was recorded at this step: the skip flags are shown, the scale is not."]

    low, _ = one(cases.VARIANTS["loss_scale_trouble low scale"](), "loss_scale_trouble")
    assert facts(low)["reason"] == "scale" and facts(low)["grad_scale"] == 0.5
    assert low["observed"]["summary"] == "The loss scale recorded at step 6 was 0.5, below 1 after a higher recorded scale."
    assert (low["timing"]["first_affected_step"], low["timing"]["detected_at_step"], low["timing"]["lag_kind"]) == (6, 6, "immediate")
    zero, _ = one(tq.build_evidence(cases.low_scale_records(0.0, 0)), "loss_scale_trouble")
    assert zero["observed"]["summary"] == "The loss scale recorded at step 0 was 0, which is not above zero."


def test_loss_weighting_guidance_shows_both_values_and_fills_in_no_missing_target_count():
    guidance, incident = one(cases.COMPLETE["loss_weighting_mismatch"](), "loss_weighting_mismatch")
    expected, observed = (30.0 + 20.0) / (30 + 10), (30.0 / 30 + 20.0 / 10) / 2
    found = facts(guidance)
    assert (found["observed"], found["expected"], found["loss_sum"], found["target_count"]) == (observed, expected, 50.0, 40)
    assert found["tolerance"] == (8 + 2 * 2) * 2 ** -23 * expected
    assert (found["objective"], found["precision"], found["rank_reduction"], found["contributions"]) == (
        "token_mean", "float32", "local", 2)
    assert "step_skipped" not in found and "ranks" not in found
    assert guidance["observed"]["summary"] == (
        "At step 3 the reported training loss train/loss was 1.5 and the loss summed independently under the declared"
        " objective token_mean was 1.25 (50 over 40 targets); the two differ by more than the tolerance 1.78814e-06.")
    assert guidance["timing"]["lag_kind"] == "immediate" and guidance["location"]["scope"] == "rank"
    assert guidance["location"]["attempt_known"] is False
    assert measured(guidance)["evidence.loss_weighting"]["value"] == {"compared": 5, "missing": 0}
    assert measured(guidance)["loss_weighting.terms"]["status"] == "unavailable"

    partial, incident = one(cases.INCOMPLETE["loss_weighting_mismatch"](), "loss_weighting_mismatch")
    refusal = "missing or invalid independent loss sums or target counts"
    assert facts(partial)["step_skipped"] is True and facts(partial)["target_count"] == 40
    assert partial["coverage_limits"]["kind_check_state"] == "unavailable"
    assert partial["coverage_limits"]["not_checked_reasons"] == [
        {"check": "loss_weighting", "reason": refusal, "records": 1, "first_step": 1, "parameters": [], "ranks": []}]
    assert partial["incomplete_evidence_notes"] == [
        f"The check of this kind reads unavailable in kind_checks ({refusal}); steps that were not checked are not"
        " covered by this incident.",
        f"Not checked (loss_weighting), 1 record(s) from step 1: {refusal}"]
    assert measured(partial)["evidence.loss_weighting"]["value"] == {"compared": 4, "missing": 1}

    rows, both = cases.cross_rank_weighting()
    across, = plain(both)
    found = facts(across)
    assert (found["observed"], found["expected"], found["loss_sum"], found["target_count"]) == (1.25, 1850.0 / 1000, 1850.0, 1000)
    assert (found["ranks"], found["attempts"], found["world_size"], found["window_id"]) == ([0, 1], {"0": 1, "1": 2}, 2, "w-0")
    location = across["location"]
    assert (location["scope"], location["rank"], location["ranks"], location["attempt"]) == ("cross_rank", None, [0, 1], None)
    assert across["timing"]["lag_kind"] == "cross_rank_join"
    alone = combine_rank_evidence({0: tq.build_evidence(rows[:1])}, replica_records=rows[:1])
    assert plain(alone) == [] and alone["kind_checks"]["loss_weighting_mismatch"]["value"] == "unavailable"


def test_repeated_steps_guidance_names_both_conditions_and_a_rollback_raises_none():
    twice, incident = one(cases.COMPLETE["repeated_steps"](), "repeated_steps")
    assert facts(twice) == {"step": 5, "repeated": 1, "steps": [5]}
    basis = twice["timing"]["lag_basis"]
    assert "the same step written more than once within one attempt" in basis
    assert "a later attempt that begins at or below the run's first step" in basis
    assert "begins above the run's first step resumed from a checkpoint" in basis
    assert twice["timing"]["interval_note"].endswith("the incident does not say which of the two conditions was met.")
    assert (twice["timing"]["first_affected_step"], twice["timing"]["lag_kind"]) == (5, "immediate")
    assert twice["location"]["attempt_known"] is True and twice["location"]["attempt"] == incident["attempt"]
    assert twice["location"]["microbatch"]["status"] == "not_applicable"
    assert measured(twice)["attempts of the repeated steps"]["status"] == "unavailable"
    assert measured(twice)["attempts of the repeated steps"]["note"].startswith(
        "The incident names the attempt that first wrote its lowest repeated step again (attempt), not the attempts of"
        " its other repeated steps")

    again, _ = one(cases.VARIANTS["repeated_steps restarted numbering"](), "repeated_steps")
    assert facts(again) == {"step": 0, "repeated": 4, "steps": [0, 1, 2, 3]}
    many, incident = one(cases.INCOMPLETE["repeated_steps"](), "repeated_steps")
    assert incident["repeated"] == 25 and len(incident["steps"]) == 20
    assert facts(many)["steps"] == list(range(10))
    assert [fact["label"] for fact in many["observed"]["facts"]][2] == "repeated steps (first 10 of 25)"
    assert many["incomplete_evidence_notes"] == ["Only the first 20 of 25 repeated steps are listed."]

    rollback = cases.COMPLETE["non_finite"]()
    assert all(hit["kind"] != "repeated_steps" for hit in rollback["incidents"])
    assert rollback["kind_checks"]["repeated_steps"]["value"] == "checked"
    assert all("repeated_steps" not in note for g in plain(rollback) for note in g["incomplete_evidence_notes"])

    rows = cases.total_spike_records() + [cases.row(cases.SPIKE_STEP, grad_norm=1.0)]
    spike, _ = one(tq.build_evidence(rows), "grad_spike")
    assert spike["incomplete_evidence_notes"] == [
        f"repeated_steps lists step {cases.SPIKE_STEP} on rank 0: batch attribution and measurements at that step may"
        " belong to more than one record."]


def _later_judges_store(tmp_path):
    """The evidence a reader of a server's store reads from a rank's report as a later judge would write it: beside
    what the detectors found, `future_incident` with the `proven` and `guidance` a judge puts on each incident."""
    from tensorquill import judge as jd

    records = [{**r, "run_id": "r"} for r in cases.total_spike_records()]
    report = jd.report_from_evidence(tq.build_evidence(records), attempt=1, last_step=records[-1]["step"],
                                     steps=len(records))
    report["incidents"].append({**cases.future_incident(), "proven": "gpu", "guidance": {"guidance_version": 9}})
    folder = tmp_path / "runs" / "r" / "rank=0"
    (folder / "attempt=1").mkdir(parents=True)
    (folder / "attempt=1" / f"part-00000000-{records[-1]['step']:08}.parquet").write_bytes(b"")
    (folder / "attempts.json").write_text(json.dumps({"attempts": [{"attempt": 1}]}), encoding="utf-8")
    (folder / "incidents.json").write_bytes(jd.report_body(report))
    look = ev.read_server_report(folder)
    assert look["state"] == "current", look
    [held] = [i for i in look["report"]["incidents"] if i["kind"] == cases.FUTURE_KIND]
    assert held == cases.future_incident()
    return ev._report_evidence(folder, look, None)


def test_an_unknown_kind_keeps_its_record_and_gets_the_fallback_without_an_explanation(tmp_path):
    future = cases.future_incident()
    kept = [copy.deepcopy(future)]
    evidence_kinds.with_classes(kept)
    assert kept == [future] and incident_line(future) == f"Incident at step 8200: {cases.FUTURE_KIND}"
    rank = tq.build_evidence(cases.total_spike_records())
    rank["incidents"].append(copy.deepcopy(future))
    both = combine_rank_evidence({0: rank})
    assert [g["incident"] for g in both["incident_groups"] if g["kind"] == cases.FUTURE_KIND] == [future]
    stored = _later_judges_store(tmp_path)

    for document in (cases.future_evidence(), both, stored):
        before = copy.deepcopy(document)
        found = read(document)
        assert document == before
        guidance, = [g for g in found if g["guidance_status"] == "unknown_kind_fallback"]
        assert contract_problems(guidance) == [] and wording_problems(guidance) == []
        assert guidance["kind"] == marked(cases.FUTURE_KIND) and guidance["class"] == "anomaly"
        assert guidance["hypotheses"]["items"] == []
        assert guidance["hypotheses"]["disclaimer"].startswith("No hypotheses offered: ")
        timing = guidance["timing"]
        assert (timing["first_affected_step"], timing["detected_at_step"], timing["lag_kind"]) == (8190, 8200, "unknown")
        coverage = guidance["coverage_limits"]
        assert (coverage["proven_tier"], coverage["kind_check_state"]) == ("unknown", "unknown")
        location = guidance["location"]
        assert (location["scope"], location["rank"], location["attempt"], location["step"]) == ("rank", 0, 1, 8200)
        assert location["microbatch"]["status"] == "not_applicable" and location["entities"]["layers"] == []
        action = cases.authored(guidance["next_check"]["action"])
        assert action == ("Inspect the raw incident record, the logged scalars of the same step and the release notes of"
                          " the TensorQuill version that wrote '', before changing training.")
        fields = {fact["source_field"]: fact["value"] for fact in guidance["observed"]["facts"]}
        assert fields[marked("scale")] == 1e-38 and fields[marked("first_step")] == 8190
        assert list(fields)[:5] == [marked(key) for key in ("layer", "scale", "first_step", "confirmed_step", "detail")]
        assert len(fields) == 6 and list(fields)[5].startswith("\u27e6blocks.0\\u202e")
        assert guidance["observed"]["summary"].startswith(marked("FP8 scale underflowed in blocks.0")[:20])
        assert fields[marked("detail")][marked("many")] == list(range(10))
        text = json.dumps(guidance, ensure_ascii=False)
        assert cases.SECRET not in text and "\u202e" not in text and "\x1b" not in text and "\n" not in text
        assert "\\u202e" in text and "\\x1b" in text
        assert max(len(value) for _, value in cases.strings(guidance)) < 400

    bare = guide._incident_guidance({"kind": "later_kind", "step": 4}, {}, sanitize=str)
    assert bare["class"] == "unknown" and bare["location"]["scope"] == "unknown"
    assert bare["observed"]["summary"] == "Incident of unrecognized kind 'later_kind' recorded at step 4."
    assert contract_problems(bare) == []
    without = [kind for kind in evidence_kinds.INCIDENT_CLASSES if kind not in {held for held, _ in guide._FORMS}]
    assert without == []
    # A built-in kind without a form reads None: today a batch-plan incident of a category this version has no form
    # for, or of one that is not text.
    for category in ("later_category", 5, ["order"]):
        assert guide._incident_guidance({"kind": "batch_plan_mismatch", "category": category, "step": 4}, {},
                                        sanitize=str) is None


def test_the_wording_gate_refuses_a_cause_a_confidence_and_an_example_called_bad():
    rendered = [g for _, _, make in every_case() for g in read(make()) if g is not None]
    assert len(rendered) >= 13
    for guidance in rendered:
        assert wording_problems(guidance) == [], guidance["kind"]
    known = next(g for g in rendered if g["kind"] == "grad_spike")
    for path, words in (
            (("hypotheses", "items", 0, "statement"), "The long microbatch may have caused the spike."),
            (("hypotheses", "items", 0, "statement"), "The learning rate is too high."),
            (("hypotheses", "items", 0, "statement"), "The schedule may have changed (0.8)."),
            (("hypotheses", "items", 0, "provenance_scope"), "reader:some_trainer"),
            (("hypotheses", "disclaimer"), "Causes of this incident:"),
            (("observed", "summary"), "The spike was due to the batch."),
            (("timing", "interval_note"), "This is the root cause."),
            (("coverage_limits", "scope_limit"), "It is likely the data."),
            (("next_check", "what_it_separates"), "It proves the batch is at fault."),
            (("next_check", "action"), "Lower the learning rate."),
            (("next_check", "action"), "Read the records. Then replay them before changing the rate."),
            (("incomplete_evidence_notes",), ["A bad example is in this batch."]),
            (("supporting_measurements", 0, "note"), "With 90% confidence."),
    ):
        broken = copy.deepcopy(known)
        target = broken
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = words
        assert wording_problems(broken), words
    ranked = copy.deepcopy(known)
    ranked["hypotheses"]["items"][0]["confidence"] = 0.7
    assert wording_problems(ranked)
    for statements in guide._HYPOTHESES.values():
        assert 3 <= len(statements) <= 4 and len({slug for slug, _ in statements}) == len(statements)


def test_every_string_from_the_run_passes_the_sanitizer_once_and_is_bounded():
    rows = cases.total_spike_records()
    for record in rows:
        record["grad_norms"] = {cases.HOSTILE: record["grad_norms"]["a.weight"], "b.weight": record["grad_norms"]["b.weight"]}
        record["scalars"] = {cases.HOSTILE: record["scalars"]["loss"]}
        record["data"]["microbatches"][0]["ref"] = {"ids": [cases.SECRET + "/shard-0"]}
    evidence = tq.build_evidence(rows)
    guidance, incident = one(evidence, "grad_spike", read)
    assert incident["parameters"][0]["name"] == cases.HOSTILE
    text = json.dumps(guidance, ensure_ascii=False)
    assert cases.SECRET not in text and "\u202e" not in text and "\x1b" not in text and "\n" not in text
    assert "\u27e6\u27e6" not in text and text.count("\u27e6") == text.count("\u27e7")
    name = guidance["location"]["entities"]["parameters"][0]
    assert name.startswith("\u27e6blocks.0\\u202e\\x1b[31m<script>alert(1)</script>\\n<redacted>?X-Amz-Signature=aaa")
    assert guidance["location"]["microbatch"]["references"][0] == {"mb": 0, "ref": {marked("ids"): [marked("<redacted>/shard-0")]}}
    assert wording_problems(guidance) == []
    clean, _ = one(evidence, "grad_spike")
    cut = clean["location"]["entities"]["parameters"][0]
    assert len(cut) == guide_common._TEXT_LIMIT and cut.endswith("aaa\u2026") and cases.SECRET in cut
    assert max(len(value) for _, value in cases.strings(clean)) < 600
    odd = guide._incident_guidance({"kind": "later_kind", "class": cases.HOSTILE, "step": 1}, {}, sanitize=marked)
    assert odd["class"].startswith("\u27e6blocks.0\\u202e") and cases.SECRET not in odd["class"]


def test_guidance_changes_nothing_and_is_the_same_for_every_prefix_and_partition():
    rows = cases.rollback_records() + [cases.row(s, attempt=2, grad_norm=cases.wobble(s), lr=[1e-3]) for s in range(30, 45)]
    rows[-5]["grad_norm"] = cases.SPIKE_TOTAL
    judge = ev.RankJudge()
    kinds = []
    for end, record in enumerate(rows, 1):
        if judge.feed([record]) == "start_over":
            judge = ev.RankJudge()
            assert judge.feed(rows[:end]) == "ok"
        expected = tq.build_evidence(rows[:end])
        before = copy.deepcopy(expected)
        wanted = plain(expected)
        assert expected == before and plain(judge.evidence()) == wanted
        if end in (31, 38, len(rows)):
            for size in (1, 7):
                replay = ev.RankJudge()
                assert replay.feed_all(lambda: (rows[i:min(i + size, end)] for i in range(0, end, size))) == "ok"
                assert plain(replay.evidence()) == wanted
        kinds = [g["kind"] for g in wanted]
    assert kinds == ["grad_spike", "non_finite"]
    for options in ({}, {"freshness": "current"}):
        assert plain(expected, **options)[0]["coverage_limits"]["report_freshness"] == options.get("freshness", "static_snapshot")
    stale = plain(expected, freshness="stale_behind_stored")[0]
    assert stale["incomplete_evidence_notes"][-1].startswith("The report is behind the stored records")
    with pytest.raises(ValueError):
        plain(expected, freshness="fresh")
    with pytest.raises(TypeError):
        guide._read_guidance(expected)


def test_missing_and_stopped_ranks_are_kept_apart_in_an_all_ranks_document():
    rows = cases.rollback_records()
    both = combine_rank_evidence({0: tq.build_evidence(rows)}, unknown_ranks={1: "no evidence"})
    guidance, = plain(both)
    coverage = guidance["coverage_limits"]
    assert (coverage["missing_ranks"], coverage["stopped_ranks"]) == ([1], [])
    assert guidance["incomplete_evidence_notes"] == [
        "Rank(s) 1 have no evidence in this document; this guidance covers the judged ranks only."]
    assert guidance["location"]["ranks"] == [0] and guidance["location"]["attempt"] == 2
    assert measured(guidance)["evidence.training_loss"]["value"]["known"] == 30

    status = _status([{"rank": 0, "attempt": 1, "last_step": 9},
                      {"rank": 1, "attempt": 1, "last_step": 9, "state": "capture_stopped",
                       "capture_stopped": {"reason": "sink_error", "seconds": 2, "step": 7}}])
    status["incidents"] = []
    stopped = combine_rank_evidence({0: _per_rank(0, 1), 1: _per_rank(1, 1, [NAN])}, status=status, status_expected=True)
    assert stopped["unknown_ranks"] == [1] and stopped["capture_stopped_ranks"] == [1]
    guidance, = plain(stopped)
    coverage = guidance["coverage_limits"]
    assert (coverage["missing_ranks"], coverage["stopped_ranks"], coverage["kind_check_state"]) == ([], [1], "unknown")
    assert (guidance["location"]["rank"], guidance["location"]["microbatch"]["status"]) == (1, "unavailable")
    assert guidance["incomplete_evidence_notes"] == [
        "Batch attribution unavailable: the incident carries no batch that this reader can show.",
        "The check of this kind reads unknown in the run's kind_checks; steps that were not checked are not covered by this"
        " incident.",
        "Capture stopped on rank(s) 1: what followed the stop is unknown, and a stopped capture does not show that"
        " training stopped."]


def test_ranks_whose_numbers_differ_and_fields_of_the_wrong_type_are_said_and_never_raise():
    quiet, loud = cases.total_spike_records(), cases.total_spike_records()
    for record in loud:
        record["rank"] = 1
    loud[cases.SPIKE_STEP]["grad_norm"] = 2 * cases.SPIKE_TOTAL
    both = combine_rank_evidence({0: tq.build_evidence(quiet), 1: tq.build_evidence(loud)})
    group, = both["incident_groups"]
    assert group["ranks"] == [0, 1] and group["numbers_differ"] is True and group["incident_rank"] == 0
    guidance, = plain(both)
    assert facts(guidance)["grad_norm"] == cases.SPIKE_TOTAL
    assert (guidance["location"]["rank"], guidance["location"]["ranks"]) == (0, [0, 1])
    assert guidance["incomplete_evidence_notes"] == [
        "Ranks 0, 1 show this incident; the values and the batch shown are rank 0's, and the other ranks' numbers differ."]

    calm = [dict(record, rank=0) for record in cases.update_spike_records()[:100]]
    short = [dict(record, rank=1) for record in cases.update_spike_records()]
    apart = combine_rank_evidence({0: tq.build_evidence(calm), 1: tq.build_evidence(short, update_window=50)})
    assert apart["thresholds"]["update_window"] == 100 and apart["thresholds_by_rank"][1]["ranks"] == [1]
    guidance, = plain(apart)
    assert guidance["location"]["rank"] == 1 and "UPDATE_WINDOW=50" in guidance["timing"]["lag_basis"]
    assert "The first 51 compared records are not judged" in guidance["timing"]["lag_basis"]

    odd = {"step": "x", "parameters": 5, "score_note": [], "trigger": "parameter", "sustained": "3", "steps": "all",
           "repeated": None, "ranks": 7, "training_loss": "nan", "layers": {"a": 1}, "gradients": None, "batch": [1],
           "scalars": [2], "reason": 9, "grad_scale": "low", "attempts": [1], "lr": {}, "flat_history": "yes",
           "peak_allocated": dict.fromkeys(["9" * 5000, "-1", " 3", "\u0663", "\u00b2", "", "07"], 1)}
    named = {"check": [], "kinds": [kind for kind, _ in guide._FORMS], "reason": {}, "parameters": 4, "step": "x", "records": -1}
    document = {"rank": "0", "kind_checks": [1], "not_checked": [named, {"check": 2, "kinds": 3}, 5],
                "unknown_ranks": 3, "capture_stopped_ranks": "all", "run_end": 1, "thresholds": {"update_window": "wide"},
                "incident_groups": 2, "training_loss": [], "loss_weighting_by_rank": {}, "skipped_updates": 0,
                "thresholds_by_rank": [3, {"ranks": 1}, {"ranks": [None], "thresholds": 4}]}
    for kind, category in guide._FORMS:
        found = guide._incident_guidance({"kind": kind, "category": category, **odd}, document, sanitize=marked)
        assert contract_problems(found) == [] and wording_problems(found) == [], (kind, category)
        assert found["location"]["step"] is None and found["location"]["microbatch"]["status"] == "unavailable"
        assert found["coverage_limits"]["not_checked_reasons"] == [{
            "check": marked("[]"), "reason": marked("{}"), "records": None, "first_step": None, "parameters": [],
            "ranks": []}]
        assert (found["coverage_limits"]["missing_ranks"], found["coverage_limits"]["stopped_ranks"]) == ([], [])
    assert plain({"incidents": "none"}) == [] and plain({"incident_groups": [3, {"incident": 4}], "run_incidents": 5}) == []


def all_ranks_views(evidence, rank=0):
    """The two all-ranks documents of one rank's evidence: its ranks' evidence combined, where a rank's own
    `not_checked` entries are under `not_checked_by_rank`, and the shape a store's reports give, where they are on the
    rank's entry of `ranks`."""
    combined = combine_rank_evidence({rank: evidence})
    store = {key: copy.deepcopy(value) for key, value in combined.items() if key != "not_checked_by_rank"}
    store["ranks"] = [{"rank": entry["rank"], "detection": {}, "not_checked": copy.deepcopy(entry["not_checked"])}
                      for entry in combined.get("not_checked_by_rank", ())] or [{"rank": rank, "detection": {}}]
    return {"combined": combined, "store": store}


def of_kind(document, kind):
    found, = [guidance for guidance in plain(document) if guidance is not None and key_of(guidance) == form_of(kind)]
    return found


def gaps(guidance):
    return (guidance["coverage_limits"]["not_checked_reasons"],
            [note for note in guidance["incomplete_evidence_notes"] if note.startswith("Not checked")])


def one_rank_cases():
    """The complete and the incomplete case of every kind whose case is one rank's evidence."""
    return [(group, kind, make) for group, kind, make in every_case() if group != "variant" and "incidents" in make()]


def test_a_rank_s_not_checked_entries_reach_its_guidance_in_both_all_ranks_views():
    listed = 0
    for group, kind, make in one_rank_cases():
        evidence = make()
        alone, _ = one(evidence, kind)
        listed += len(gaps(alone)[0])
        rows, notes = gaps(alone)
        assert all(row["ranks"] == [] for row in rows)
        on_its_rank = ([{**row, "ranks": [0]} for row in rows],
                       [note.replace("Not checked (", "Not checked on rank(s) 0 (") for note in notes])
        for view, document in all_ranks_views(evidence).items():
            assert gaps(of_kind(document, kind)) == on_its_rank, (group, kind, view)
    # 13 of the numerical, model and routing cases, and one of each of the twelve incomplete data, batch-plan and
    # resume cases that list a check (a stall, a repeated order and a total of updates list none), and the two system
    # cases with a reading that could not be taken (the memory of the last records, the Xid events).
    assert listed == 13 + 12 + 2
    assert gaps(one(cases.INCOMPLETE["non_finite"](), "non_finite")[0]) == (
        [{"check": "training_loss", "reason": "no identified training loss", "records": 5, "first_step": 5, "parameters": [],
          "ranks": []}],
        ["Not checked (training_loss), 5 record(s) from step 5: no identified training loss"])
    assert gaps(of_kind(combine_rank_evidence({0: cases.INCOMPLETE["non_finite"]()}), "non_finite")) == (
        [{"check": "training_loss", "reason": "no identified training loss", "records": 5, "first_step": 5, "parameters": [],
          "ranks": [0]}],
        ["Not checked on rank(s) 0 (training_loss), 5 record(s) from step 5: no identified training loss"])

    named = {"non_finite": [{"check": "layer_overflow"}],
             "loss_weighting_mismatch": [{"check": "loss_weighting", "kinds": ["loss_weighting_mismatch"]}],
             "update_spike": [{"check": "clip_groups", "kinds": ["update_spike"]},
                              {"check": "update_pairs", "kinds": ["update_spike"]}, {"check": "update_size"}]}
    for kind, entries in named.items():
        own = [{**entry, "reason": entry["check"] + " was not read", "records": 3, "step": 7} for entry in entries]
        elsewhere = {**own[0], "reason": "a gap of another rank"}
        run = {"check": "run_level", "kinds": [kind], "reason": "a gap of the whole run", "records": 2, "step": 4}
        apart = {"check": "run_level", "kinds": ["another_kind"], "reason": "a gap of another kind", "records": 2, "step": 4}
        combined = combine_rank_evidence({0: cases.COMPLETE[kind]()})
        combined["not_checked"] = [run, apart]
        rows = [{"rank": 0, "not_checked": own}, {"rank": 1, "not_checked": [elsewhere]}]
        for view, document in (("combined", {**combined, "not_checked_by_rank": rows}), ("store", {**combined, "ranks": rows})):
            reasons, notes = gaps(of_kind(document, kind))
            assert reasons == [
                *({"check": entry["check"], "reason": entry["reason"], "records": 3, "first_step": 7, "parameters": [],
                   "ranks": [0]} for entry in own),
                {"check": "run_level", "reason": "a gap of the whole run", "records": 2, "first_step": 4, "parameters": [],
                 "ranks": []}], (kind, view)
            assert notes == [
                *(f"Not checked on rank(s) 0 ({entry['check']}), 3 record(s) from step 7: {entry['reason']}" for entry in own),
                "Not checked (run_level), 2 record(s) from step 4: a gap of the whole run"], (kind, view)

    across = copy.deepcopy(cases.cross_rank_weighting()[1])
    gap = {"check": "loss_weighting", "kinds": ["loss_weighting_mismatch"], "reason": "terms missing", "records": 1, "step": 3}
    other = {**gap, "reason": "objective not declared"}
    across["not_checked"] = [{**gap, "reason": "a window without every rank"}]
    listed = [{"rank": 0, "not_checked": [gap]}, {"rank": 1, "not_checked": [dict(gap), other, {**gap, "records": 4}]}]

    def row(reason, records, ranks):
        return {"check": "loss_weighting", "reason": reason, "records": records, "first_step": 3, "parameters": [],
                "ranks": ranks}

    for view in ("not_checked_by_rank", "ranks"):
        found = of_kind({**across, view: listed}, "loss_weighting_mismatch")
        assert gaps(found) == (
            [row("a window without every rank", 1, []), row("terms missing", 1, [0, 1]),
             row("objective not declared", 1, [1]), row("terms missing", 4, [1])],
            ["Not checked (loss_weighting), 1 record(s) from step 3: a window without every rank",
             "Not checked on rank(s) 0, 1 (loss_weighting), 1 record(s) on each from step 3: terms missing",
             "Not checked on rank(s) 1 (loss_weighting), 1 record(s) from step 3: objective not declared",
             "Not checked on rank(s) 1 (loss_weighting), 4 record(s) from step 3: terms missing"]), view
        assert contract_problems(found) == [] and wording_problems(found) == []


def test_a_block_the_document_lacks_for_a_stopped_rank_is_not_said_of_that_rank_s_records():
    own = tq.build_evidence([dict(record, rank=1) for record in cases.rollback_records()])
    assert own["training_loss"]["known"] == 30
    alone, _ = one(own, "non_finite")
    assert measured(alone)["evidence.training_loss"]["value"]["known"] == 30
    status = _status([{"rank": 0, "attempt": 1, "last_step": 9},
                      {"rank": 1, "attempt": 2, "last_step": 39, "state": "capture_stopped",
                       "capture_stopped": {"reason": "sink_error", "seconds": 2, "step": 39}}])
    status["incidents"] = []
    combined = combine_rank_evidence({0: _per_rank(0, 1), 1: own}, status=status, status_expected=True)
    assert combined["capture_stopped_ranks"] == [1] and 1 not in combined["judged_ranks"]
    assert [(group["kind"], group["ranks"]) for group in combined["incident_groups"]] == [("non_finite", [1])]
    assert not any(row["rank"] == 1 for row in combined.get("training_loss_by_rank", ()))
    store = {**combined, "ranks": [{"rank": 0, "detection": {}},
                                   {"rank": 1, "detection": {"capture_stopped": status["ranks"][1]["capture_stopped"]}}]}
    for view, document in (("combined", combined), ("store", store)):
        found = of_kind(document, "non_finite")
        entry = measured(found)["evidence.training_loss"]
        assert (entry["status"], entry["value"]) == ("missing", None), view
        assert entry["note"] == "The document carries no count of records with an identified training loss for this rank."
        assert "No record of this rank" not in json.dumps(found) and found["coverage_limits"]["stopped_ranks"] == [1]
        assert contract_problems(found) == [] and wording_problems(found) == []
    del own["training_loss"]
    assert measured(one(own, "non_finite")[0])["evidence.training_loss"]["note"] == (
        "No record of this rank identified a training loss.")

    absent = {"loss_weighting_mismatch": ("evidence.loss_weighting", "The document carries no count of compared records for this rank."),
              "loss_scale_trouble": ("evidence.skipped_updates",
                                     "The document carries no count of skipped updates by reporter for this rank."),
              "repeated_steps": ("evidence.resume_position", "The document carries no recorded resume position.")}
    for kind, (name, note) in absent.items():
        document = combine_rank_evidence({0: cases.COMPLETE[kind]()})
        for key in [key for key in document if key.endswith("_by_rank")]:
            del document[key]
        entry = measured(of_kind(document, kind))[name]
        assert (entry["status"], entry["value"], entry["note"]) == ("missing", None, note), kind


def test_an_all_ranks_document_shows_a_rank_its_own_blocks_and_calls_the_run_s_reading_the_run_s():
    shown = 0
    for group, kind, make in one_rank_cases():
        evidence = make()
        alone, _ = one(evidence, kind)
        for view, document in all_ranks_views(evidence).items():
            found = of_kind(document, kind)
            for name, entry in measured(alone).items():
                if name.startswith("evidence.samples"):
                    # An all-ranks document carries no rank's router samples, and nothing stands in for them.
                    held = {key: (value["status"], value["value"]) for key, value in measured(found).items()
                            if key.startswith("evidence.samples")}
                    assert held == {"evidence.samples": ("missing", None)}, (group, kind, view)
                elif name == "evidence.resume_config":
                    # Nor does it carry a rank's compared loads.
                    held = measured(found)[name]
                    assert (held["status"], held["value"]) == ("missing", None), (group, kind, view)
                    assert held["note"].startswith("An all-ranks document carries no resume_config block")
                elif name in ("evidence.memory", "evidence.watchdog", "evidence.flight_recorder", "evidence.traincheck"):
                    # Nor a rank's latest memory reading, a status or another tool's report.
                    held = measured(found)[name]
                    assert (held["status"], held["value"]) == ("missing", None), (group, kind, view)
                    assert held["note"].startswith(f"An all-ranks document carries no {name.partition('.')[2]} block")
                elif name.startswith("evidence."):
                    assert measured(found)[name] == entry, (group, kind, view, name)
                    shown += entry["status"] == "present"
    # In each of the two views: 18 of the other families, and the six parts of a rank's batch_plan block in each of
    # the eight batch-plan cases.
    assert shown == 2 * (18 + 8 * 6)

    evidence = cases.COMPLETE["loss_weighting_mismatch"]()
    own = {key: evidence["loss_weighting"][key] for key in ("compared", "missing")}
    document = combine_rank_evidence({0: evidence})
    document["loss_weighting"] = {"compared": 99, "missing": 77, "last": {}}
    assert measured(of_kind(document, "loss_weighting_mismatch"))["evidence.loss_weighting"]["value"] == own != {
        "compared": 99, "missing": 77}
    del document["loss_weighting_by_rank"]
    entry = measured(of_kind(document, "loss_weighting_mismatch"))["evidence.loss_weighting"]
    assert (entry["status"], entry["value"]) == ("missing", None)
    assert entry["note"] == "The document carries no count of compared records for this rank."
    assert measured(one(evidence, "loss_weighting_mismatch")[0])["evidence.loss_weighting"]["value"] == own

    across = cases.cross_rank_weighting()[1]
    assert across["loss_weighting_by_rank"][0]["loss_weighting"]["compared"] == 0
    assert measured(of_kind(across, "loss_weighting_mismatch"))["evidence.loss_weighting"]["value"] == {
        "compared": 1, "missing": 0}

    evidence = cases.COMPLETE["non_finite"]()
    alone, _ = one(evidence, "non_finite")
    assert "on this rank" in measured(alone)["kind_checks.loss_mask_empty"]["note"]
    for view, document in all_ranks_views(evidence).items():
        for value in (document["kind_checks"]["loss_mask_empty"]["value"], "checked"):
            document["kind_checks"]["loss_mask_empty"]["value"] = value
            entry = measured(of_kind(document, "non_finite"))["kind_checks.loss_mask_empty"]
            assert entry["value"] == value and entry["status"] == ("present" if value == "checked" else "unavailable")
            assert "this rank" not in entry["note"] and "the run's reading and not that of one rank" in entry["note"], view
        document["kind_checks"]["non_finite"]["value"] = "unavailable"
        found = of_kind(document, "non_finite")
        assert found["coverage_limits"]["kind_check_state"] == "unavailable"
        assert any(note.startswith("The check of this kind reads unavailable in the run's kind_checks")
                   for note in found["incomplete_evidence_notes"]), view
        assert contract_problems(found) == [] and wording_problems(found) == []
    evidence["kind_checks"]["non_finite"]["value"] = "unavailable"
    assert any(note.startswith("The check of this kind reads unavailable in kind_checks")
               for note in one(evidence, "non_finite")[0]["incomplete_evidence_notes"])


def test_a_list_past_the_limit_says_how_many_it_leaves_out():
    sixteen = combine_rank_evidence({rank: tq.build_evidence([dict(record, rank=rank) for record in cases.total_spike_records()])
                                     for rank in range(16)})
    group, = sixteen["incident_groups"]
    assert group["ranks"] == list(range(16)) and group["numbers_differ"] is False
    sixteen["unknown_ranks"], sixteen["capture_stopped_ranks"] = list(range(16, 32)), list(range(32, 48))
    found, = plain(sixteen)
    assert found["location"]["ranks"] == list(range(16))
    assert found["coverage_limits"]["missing_ranks"] == list(range(16, 32))
    assert found["coverage_limits"]["stopped_ranks"] == list(range(32, 48))
    assert found["incomplete_evidence_notes"] == [
        "Ranks 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 and 6 more show this incident; the values and the batch shown are rank 0's.",
        "Rank(s) 16, 17, 18, 19, 20, 21, 22, 23, 24, 25 and 6 more have no evidence in this document; this guidance covers"
        " the judged ranks only.",
        "Capture stopped on rank(s) 32, 33, 34, 35, 36, 37, 38, 39, 40, 41 and 6 more: what followed the stop is unknown,"
        " and a stopped capture does not show that training stopped."]
    assert contract_problems(found) == [] and wording_problems(found) == []
    ten = copy.deepcopy(sixteen)
    ten["unknown_ranks"] = list(range(16, 26))
    assert "Rank(s) 16, 17, 18, 19, 20, 21, 22, 23, 24, 25 have no evidence in this document" in plain(ten)[0][
        "incomplete_evidence_notes"][1]

    across = copy.deepcopy(cases.cross_rank_weighting()[1])
    across["run_incidents"][0]["ranks"] = list(range(16))
    found = of_kind(across, "loss_weighting_mismatch")
    assert found["location"]["ranks"] == list(range(16))
    assert ", ranks 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 and 6 more)" in found["observed"]["summary"]

    evidence = cases.COMPLETE["grad_spike"]()
    evidence["not_checked"] = [{"check": f"gap_{n}", "kinds": ["grad_spike"], "reason": "not read", "records": 1, "step": n}
                               for n in range(13)]
    found, _ = one(evidence, "grad_spike")
    assert [reason["check"] for reason in found["coverage_limits"]["not_checked_reasons"]] == [f"gap_{n}" for n in range(10)]
    assert found["incomplete_evidence_notes"][-1] == "Only 10 of 13 are listed under coverage_limits.not_checked_reasons."
    assert contract_problems(found) == [] and wording_problems(found) == []
    del evidence["not_checked"][11:]
    assert one(evidence, "grad_spike")[0]["incomplete_evidence_notes"][-1] == (
        "Only 10 of 11 are listed under coverage_limits.not_checked_reasons.")
    del evidence["not_checked"][10:]
    assert not any("coverage_limits.not_checked_reasons." in note
                   for note in one(evidence, "grad_spike")[0]["incomplete_evidence_notes"])


def test_a_parameter_spike_that_lists_ten_parameters_gives_their_number_as_a_lower_bound():
    for rising, said in ((1, "The gradient norm of 1 parameter(s), first "), (9, "The gradient norm of 9 parameter(s), first "),
                         (10, "The gradient norm of at least 10 parameters (the incident lists at most 10), first "),
                         (12, "The gradient norm of at least 10 parameters (the incident lists at most 10), first ")):
        records = cases.parameter_spike_records()
        for record in records:
            for extra in range(1, rising):
                record["grad_norms"][f"extra.{extra:02d}"] = record["grad_norms"][cases.RISING]
        guidance, incident = one(tq.build_evidence(records), "grad_spike")
        assert incident["trigger"] == "parameter" and len(incident["parameters"]) == min(rising, 10), rising
        assert guidance["observed"]["summary"].startswith(said), (rising, guidance["observed"]["summary"])
        assert len(guidance["location"]["entities"]["parameters"]) == min(rising, 10)
        assert contract_problems(guidance) == [] and wording_problems(guidance) == []


def test_the_catalog_refuses_a_form_without_its_hypotheses_and_a_kind_that_two_families_hold(monkeypatch):
    from types import SimpleNamespace

    families, key, other = guide._FAMILIES, ("grad_spike", None), ("a_kind_no_family_holds", None)
    numerical, = [family for family in families if key in family._FORMS]
    form, statements = numerical._FORMS[key], numerical._HYPOTHESES[key]
    refused = {"its hypotheses": [({other: form}, {}), ({other: form}, {other: ()}), ({other: form}, {key: statements}),
                                  ({}, {other: statements})],
               "another family": [({key: form}, {key: statements})]}
    for why, tables in refused.items():
        for forms, hypotheses in tables:
            added = SimpleNamespace(__name__="added", _FORMS=forms, _HYPOTHESES=hypotheses)
            monkeypatch.setattr(guide, "_FAMILIES", (*families, added))
            with pytest.raises(ValueError, match="added: .*" + why):
                guide._catalog()
    added = SimpleNamespace(__name__="added", _FORMS={other: form}, _HYPOTHESES={other: statements})
    monkeypatch.setattr(guide, "_FAMILIES", (*families, added))
    forms, hypotheses = guide._catalog()
    assert set(forms) == set(hypotheses) == {*guide._FORMS, other} and forms[other] is form
    monkeypatch.setattr(guide, "_FAMILIES", families)
    assert guide._catalog() == (guide._FORMS, guide._HYPOTHESES)


def test_guidance_is_private_and_imports_without_torch():
    modules = sorted((SDK / "src/tensorquill").glob("evidence_guidance*.py"))
    names = [path.stem for path in modules]
    families = [name for name in names if name not in ("evidence_guidance", "evidence_guidance_common",
                                                       "evidence_guidance_text")]
    assert names[:2] == ["evidence_guidance", "evidence_guidance_common"] and families == [
        "evidence_guidance_data", "evidence_guidance_distributed", "evidence_guidance_model",
        "evidence_guidance_numerical", "evidence_guidance_resume", "evidence_guidance_routing", "evidence_guidance_system"]
    assert [family.__name__.rpartition(".")[2] for family in guide._FAMILIES] == families
    imported = {path.stem: set(re.findall(r"^from \. import (evidence_guidance\w*)", path.read_text(), re.M))
                for path in modules}
    assert imported["evidence_guidance"] == {"evidence_guidance_common", *families}
    assert imported["evidence_guidance_common"] == set()
    assert all(imported[family] == {"evidence_guidance_common"} for family in families)
    assert imported["evidence_guidance_text"] == {"evidence_guidance"}
    code = ("import sys, importlib, tensorquill, tensorquill.evidence\n"
            "assert not any('evidence_guidance' in name for name in sys.modules)\n"
            "import tensorquill.offline\n"
            f"loaded = [importlib.import_module('tensorquill.' + name) for name in {names!r}]\n"
            "assert 'torch' not in sys.modules and 'numpy' not in sys.modules and 'pyarrow' not in sys.modules\n"
            "for g in loaded:\n"
            "    public = [n for n in vars(g) if not n.startswith('_') and getattr(vars(g)[n], '__module__', None) == g.__name__]\n"
            "    assert public == [], public\n"
            "    assert g.__name__.rpartition('.')[2] not in tensorquill.__all__\n"
            "assert not any('guidance' in n.lower() for n in dir(tensorquill.evidence))\n"
            "assert not any('guidance' in n.lower() for n in tensorquill.__all__)\n")
    env = {key: value for key, value in os.environ.items() if not key.startswith("TENSORQUILL")}
    done = subprocess.run([sys.executable, "-c", code], cwd=SDK, env={**env, "PYTHONPATH": str(SDK / "src")},
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    users = [path.name for path in (SDK / "src/tensorquill").rglob("*.py")
             if path not in modules and "evidence_guidance" in path.read_text()]
    assert sorted(users) == ["evidence.py", "evidence_report.py", "judge.py", "offline.py"]
    evidence = cases.COMPLETE["non_finite"]()
    assert "guidance" not in json.dumps(evidence)
