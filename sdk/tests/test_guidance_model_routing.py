"""Guidance for the nine model kinds and the three router kinds, on evidence the detectors made from records a plain
training loop writes.

Each expected number is worked out here from the planted records (`_guidance_model_cases`), not read back from the
guidance or the detector."""

import copy
import json
import math
import re
import statistics

import pytest

import tensorquill as tq
from tensorquill import evidence as ev
from tensorquill import evidence_guidance as guide
from tensorquill import evidence_guidance_model, evidence_guidance_routing, evidence_thresholds
from tensorquill.evidence_all_ranks import combine_rank_evidence

import _guidance_cases as cases
import _guidance_model_cases as model
from _guidance_cases import contract_problems, marked, wording_problems

ATTENTION_KINDS = ("attention_collapse", "attention_uniform", "attention_logit_growth")
MODEL_KINDS = ("activation_spike", "activation_drift", "dead_activations", *ATTENTION_KINDS, "stalled_weights",
               "frozen_weights_changed", "replica_activation_mismatch")
ROUTER_KINDS = ("moe_imbalance", "starved_experts", "routing_entropy_collapse")
# Where each kind's own fields are shown: every key the detector put on the incident, apart from its kind, class and
# step, is a fact, but for the batch, rank and attempt (the location's) and the stall onsets (a supporting measurement).
ELSEWHERE = {"activation_spike": {"batch"}, "stalled_weights": {"onsets"}, "frozen_weights_changed": {"rank", "attempt"}}
# (first affected step, detection step, how the lag arises, batch tier, scope) of each complete case.
PLACED = {
    "activation_spike": (15, 15, "immediate", "verified", "rank"),
    "activation_drift": (None, None, "sliding_window", "not_applicable", "rank"),
    "dead_activations": (None, 74, "sliding_window", "not_applicable", "rank"),
    "attention_collapse": (60, 70, "periodic_sample", "not_applicable", "rank"),
    "attention_uniform": (60, 70, "periodic_sample", "not_applicable", "rank"),
    "attention_logit_growth": (60, 70, "periodic_sample", "not_applicable", "rank"),
    "stalled_weights": (None, 7, "confirmation_streak", "not_applicable", "rank"),
    "frozen_weights_changed": (None, 5, "periodic_sample", "not_applicable", "rank"),
    "replica_activation_mismatch": (11, 11, "cross_rank_join", "not_applicable", "cross_rank"),
    "moe_imbalance": (20, 20, "immediate", "not_applicable", "rank"),
    "starved_experts": (None, 49, "sliding_window", "not_applicable", "rank"),
    "routing_entropy_collapse": (20, 22, "confirmation_streak", "not_applicable", "rank"),
}


def plain(evidence, **options):
    return guide._read_guidance(evidence, sanitize=str, **options)


def incidents_of(evidence):
    return (evidence["incidents"] if "incidents" in evidence
            else [g["incident"] for g in evidence["incident_groups"]] + evidence["run_incidents"])


def one(evidence, kind, reader=plain):
    """The guidance and the incident of the only `kind` incident of a document."""
    (index, incident), = [(i, hit) for i, hit in enumerate(incidents_of(evidence)) if hit["kind"] == kind]
    return reader(evidence)[index], incident


def facts(guidance):
    return {fact["source_field"]: fact["value"] for fact in guidance["observed"]["facts"]}


def measured(guidance):
    return {entry["name"]: entry for entry in guidance["supporting_measurements"]}


def reasons(guidance):
    return {entry["check"]: entry for entry in guidance["coverage_limits"]["not_checked_reasons"]}


def text_of(guidance):
    return json.dumps(guidance, ensure_ascii=False)


def worded(document, incident=None):
    """The guidance of a document, or of one incident of it, made with the marking sanitizer, holds to the contract
    and the wording gate."""
    made = (guide._read_guidance(document, sanitize=marked) if incident is None else
            [guide._incident_guidance(incident, document, sanitize=marked, rank=document.get("rank"))])
    for guidance in made:
        assert contract_problems(guidance) == [] and wording_problems(guidance) == [], guidance["kind"]


def test_each_of_the_twelve_forms_has_a_complete_and_an_incomplete_case_that_keep_the_incidents_own_fields():
    assert set(model.COMPLETE) == set(model.INCOMPLETE) == set(PLACED) == {*MODEL_KINDS, *ROUTER_KINDS}
    assert {kind for kind, _ in evidence_guidance_model._FORMS} == set(MODEL_KINDS)
    assert {kind for kind, _ in evidence_guidance_routing._FORMS} == set(ROUTER_KINDS)
    for kind in PLACED:
        assert guide._FORMS[(kind, None)] is {**evidence_guidance_model._FORMS, **evidence_guidance_routing._FORMS}[(kind, None)]
        evidence, _ = cases.unchanged(model.COMPLETE[kind], plain)
        guidance, incident = one(evidence, kind)
        assert contract_problems(guidance) == [] and guidance["guidance_status"] == "known", kind
        shown = {field.split(".")[0] for field in facts(guidance)}
        assert shown == set(incident) - {"kind", "class", "step"} - ELSEWHERE.get(kind, set()), kind
        first, detected, lag, batch, scope = PLACED[kind]
        timing, location = guidance["timing"], guidance["location"]
        if kind != "activation_drift":
            assert (timing["first_affected_step"], timing["detected_at_step"]) == (first, detected), kind
        assert timing["lag_kind"] == lag and location["microbatch"]["status"] == batch and location["scope"] == scope
        assert location["step"] == incident["step"] and guidance["incomplete_evidence_notes"] == [], kind
        assert guidance["coverage_limits"]["kind_check_state"] == "checked"
        assert guidance["coverage_limits"]["proven_tier"] == ("cpu" if kind == "replica_activation_mismatch" else "gpu")
        assert len(guidance["hypotheses"]["items"]) in (3, 4) and guidance["next_check"]["action"].count(" before changing ") == 1
        partial, _ = cases.unchanged(model.INCOMPLETE[kind], plain)
        lacking, same = one(partial, kind)
        assert contract_problems(lacking) == [] and lacking["incomplete_evidence_notes"], kind
        assert same["step"] == incident["step"] and lacking["class"] == guidance["class"] == incident["class"]
        assert lacking["timing"] == timing and lacking["hypotheses"] == guidance["hypotheses"], kind


def test_no_model_or_router_guidance_asserts_a_cause_or_names_a_saturation_a_global_norm_or_what_an_expert_does():
    rendered = []
    for table in (model.COMPLETE, model.INCOMPLETE, model.VARIANTS):
        for name, make in table.items():
            for guidance in guide._read_guidance(make(), sanitize=marked):
                assert guidance is not None and wording_problems(guidance) == [], name
                rendered.append(guidance)
    assert len(rendered) >= 26
    for guidance in rendered:
        words = cases.authored(text_of(guidance)).lower()
        assert not any(banned in words for banned in ("saturat", "global norm", "global gradient", "specializes in")), guidance["kind"]
        assert all(str(expert).strip("\u27e6\u27e7").isdigit() for expert in guidance["location"]["entities"]["experts"])


def test_activation_spike_and_drift_guidance_show_the_detectors_numbers_with_the_first_module_in_order_leading():
    spike, incident = one(model.COMPLETE["activation_spike"](), "activation_spike")
    before = [3.0 * cases.wobble(s) for s in range(model.ACT_SPIKE_STEP)]
    first, later = incident["modules"]
    assert (first["module"], later["module"]) == (model.FIRST, model.LATER) and later["ratio"] > first["ratio"]
    assert first["baseline"] == statistics.median(before) and first["ratio"] == 30.0 / statistics.median(before)
    assert spike["location"]["entities"]["modules"] == [model.FIRST, model.LATER]
    batch = spike["location"]["microbatch"]
    assert (batch["batch_hash"], spike["location"]["attempt"]) == (cases.digest(model.ACT_SPIKE_STEP), 1)
    assert "replay the recorded microbatches of step 15" in spike["next_check"]["action"]
    bare, _ = one(model.INCOMPLETE["activation_spike"](), "activation_spike")
    assert bare["location"]["microbatch"]["status"] == "unavailable" and "replay" not in bare["next_check"]["action"]
    assert bare["location"]["attempt"] == 1 and bare["location"]["microbatch"]["batch_hash"] is None
    assert reasons(bare)["layers"]["reason"] == "layer not read: blocks.2: its output is a tuple"
    assert measured(bare)["kind_checks.activation_spike"]["value"]["modules_not_judged"] == ["blocks.2"]

    drift, incident = one(model.COMPLETE["activation_drift"](), "activation_drift")
    spread = [model.drift_std(s) for s in range(130)]
    met = next(s for s in range(109, 130) if max(
        statistics.median(spread[s - 9:s + 1]) / statistics.median(spread[s - 59:s - 9]),
        statistics.median(spread[s - 59:s - 9]) / statistics.median(spread[s - 9:s + 1])) >= 3.0)
    assert incident["step"] == met and model.DRIFT_FROM < met < model.DRIFT_FROM + 10
    (module,) = incident["modules"]
    assert module["recent"] == statistics.median(spread[met - 9:met + 1])
    assert module["baseline"] == statistics.median(spread[met - 59:met - 9])
    timing = drift["timing"]
    assert (timing["first_affected_step"], timing["detected_at_step"]) == (None, met)
    assert "at a record the incident does not name" in timing["interval_note"]
    assert drift["location"]["attempt"] is None and "names no attempt" in drift["coverage_limits"]["scope_limit"]


def test_dead_activations_are_judged_against_the_first_fifty_records_of_the_module_and_not_a_trailing_window():
    guidance, incident = one(model.COMPLETE["dead_activations"](), "dead_activations")
    zeros = [model.DEAD_HIGH if s >= model.DEAD_FROM else model.DEAD_BASE for s in range(90)]
    (module,) = incident["modules"]
    assert incident["step"] == model.DEAD_FROM + 4
    assert module["baseline"] == statistics.median(zeros[:50]) == model.DEAD_BASE
    assert module["recent"] == statistics.median(zeros[65:75])
    basis = guidance["timing"]["lag_basis"]
    assert "over the module's first 50 records, a reference that is fixed once and does not move with the run" in basis
    assert "ACT_DEAD_RISE=0.25" in basis and "A module is judged from record 60 on." in basis
    assert (guidance["timing"]["first_affected_step"], guidance["timing"]["detected_at_step"]) == (None, incident["step"])
    assert measured(guidance)["counts of padded or masked positions"]["status"] == "unavailable"

    # A share that rises slowly: 0.25 above the first 50 records at one step, never 0.25 above the 50 that trail the
    # last ten.
    ramp = [model.ramp_zero(s) for s in range(160)]
    against_first = [s for s in range(59, 160) if statistics.median(ramp[s - 9:s + 1]) - statistics.median(ramp[:50]) >= 0.25]
    against_trailing = [s for s in range(59, 160)
                        if statistics.median(ramp[s - 9:s + 1]) - statistics.median(ramp[s - 59:s - 9]) >= 0.25]
    assert against_first[0] == 117 and against_trailing == []
    slow, incident = one(model.VARIANTS["dead_activations slow rise"](), "dead_activations")
    assert incident["step"] == against_first[0] and incident["affected_steps"] == len(against_first)
    assert incident["modules"] == [{"module": model.FIRST, "baseline": 0.0, "recent": statistics.median(ramp[108:118])}]
    assert slow["timing"]["detected_at_step"] == 117 and "has risen slowly since then" in slow["timing"]["interval_note"]
    assert [i["kind"] for i in tq.build_evidence(model.dead_ramp_records(117))["incidents"]] == []


@pytest.mark.parametrize("kind", ATTENTION_KINDS)
def test_attention_guidance_is_dated_at_the_first_probe_that_met_the_rule_and_detected_at_the_next(kind):
    rows = model.attention_records(kind, last=80)
    onset, again = model.PROBE_ONSET, model.PROBE_ONSET + model.PROBE_EVERY
    assert [i["kind"] for i in tq.build_evidence(rows[:again])["incidents"]] == []
    guidance, incident = one(tq.build_evidence(rows[:again + 1]), kind)
    assert (incident["step"], incident["confirmed_step"], incident["probes"]) == (onset, again, 8)
    (module,) = incident["modules"]
    quiet = 0.7 if kind == "attention_uniform" else 0.8
    if kind == "attention_logit_growth":
        assert (module["value"], module["baseline"], module["ratio"]) == (10.0, 4.0, 10.0 / 4.0)
    elif kind == "attention_uniform":
        assert (module["value"], module["baseline"]) == (0.99, quiet) and module["rise"] == 0.99 - quiet
    else:
        assert (module["value"], module["baseline"], module["ratio"]) == (0.3, quiet, 0.3 / quiet)
    assert module["baseline_probes"] == 5 and module["heads"] == 4
    timing = guidance["timing"]
    assert (timing["first_affected_step"], timing["detected_at_step"], timing["lag_kind"]) == (onset, again, "periodic_sample")
    assert "the values shown are those of the probe at step 60" in timing["interval_note"]
    assert "When the change began is not in the evidence" in timing["interval_note"]
    assert "ATTN_WINDOW=5, ATTN_MIN_HISTORY=2, ATTN_SUSTAIN=2" in timing["lag_basis"]
    assert guidance["location"]["microbatch"]["status"] == "not_applicable" and guidance["location"]["attempt"] is None
    assert guidance["location"]["entities"]["modules"] == [model.ATTENTION]
    assert "fixed inputs" in guidance["coverage_limits"]["scope_limit"]


@pytest.mark.parametrize("kind", ATTENTION_KINDS)
def test_an_old_probe_is_shown_at_its_own_step_and_never_as_the_current_reading(kind):
    last_probe = 80
    recent, _ = one(tq.build_evidence(model.attention_records(kind, last=last_probe)), kind)
    assert recent["incomplete_evidence_notes"] == []
    assert measured(recent)["evidence.attention_trends"]["step"] == last_probe
    old, incident = one(tq.build_evidence(model.attention_records(kind, last=model.LAST_STEP)), kind)
    trend = measured(old)["evidence.attention_trends"]
    assert trend["step"] == last_probe and trend["value"]["last_step"] == last_probe and trend["value"]["points"] == 9
    assert measured(old)["evidence.gradient_trend.last_step"]["value"] == model.LAST_STEP
    assert measured(old)["evidence.gradient_trend.last_step"]["step"] == model.LAST_STEP
    assert old["incomplete_evidence_notes"] == [
        f"The last probe that read {model.ATTENTION} was at step 80, and this rank's records run to step 300: the values"
        " shown are those of the probe at step 60, not a current reading, and attention after step 80 is not shown."]
    assert (old["timing"]["first_affected_step"], old["timing"]["detected_at_step"]) == (incident["step"], 70)
    assert old["location"]["step"] == 60 and all(entry["step"] != model.LAST_STEP or entry["name"].startswith("evidence.gradient_trend")
                                                 for entry in old["supporting_measurements"])


@pytest.mark.parametrize("kind", ATTENTION_KINDS)
def test_a_fused_attention_path_without_its_reading_is_named_as_not_checked_and_gets_no_values(kind):
    guidance, _ = one(model.INCOMPLETE[kind](), kind)
    entry = reasons(guidance)["attention_not_read"]
    assert entry["reason"] == f"the probe read no attention of {model.FUSED}: {model.FUSED_WHY}" and entry["first_step"] == 0
    assert measured(guidance)[f"kind_checks.{kind}"]["value"]["modules_not_judged"] == [model.FUSED]
    assert guidance["location"]["entities"]["modules"] == [model.ATTENTION]
    assert guidance["coverage_limits"]["kind_check_state"] == "checked"
    assert any(model.FUSED_WHY in note for note in guidance["incomplete_evidence_notes"])
    # With no module read at all there is no incident, the kind is unavailable, and no guidance is made.
    rows = model.attention_records(kind, last=80)
    for row in rows:
        if "probe" in row:
            row["probe"] = {"attention_not_read": {model.FUSED: model.FUSED_WHY}}
    unread = tq.build_evidence(rows)
    assert unread["kind_checks"][kind]["value"] == "unavailable" and plain(unread) == []


def test_stalled_and_frozen_weight_guidance_keep_the_rules_of_their_checks():
    stalled, incident = one(model.COMPLETE["stalled_weights"](), "stalled_weights")
    assert incident["step"] == model.STALL_FROM + 2 and incident["consecutive"] == 3
    timing = stalled["timing"]
    assert (timing["first_affected_step"], timing["detected_at_step"], timing["lag_kind"]) == (None, 7, "confirmation_streak")
    assert "at least 2 weight checks before step 7" in timing["interval_note"]
    shown = facts(stalled)
    assert shown["optimizer.not_held"] == [model.STALLED] and shown["optimizer.state"] == "known"
    assert shown["weight_dtypes"] == {"float32": 2} and "optimizer.reason" not in shown
    assert measured(stalled)["onsets"]["value"] == [{"step": 7, "stalled": 1, "trained_before": 1}]
    assert stalled["location"]["entities"]["parameters"] == [model.STALLED]
    unowned, _ = one(model.INCOMPLETE["stalled_weights"](), "stalled_weights")
    assert facts(unowned)["optimizer.reason"] == "not recorded by this capture" and "weight_dtypes" not in facts(unowned)
    assert unowned["incomplete_evidence_notes"] == [
        "Which optimizer holds the listed parameters is not shown (not recorded by this capture), so a parameter left"
        " out of every optimizer is neither shown nor ruled out.",
        "The weights' dtypes are not on this incident, so an update below the precision of a reduced dtype is neither"
        " shown nor ruled out."]
    # A parameter without a gradient is not judged: one frozen on purpose raises nothing here.
    rows = model.stalled_records()
    for row in rows:
        row["grad_norms"][model.STALLED] = 0.0
    assert plain(tq.build_evidence(rows)) == []

    frozen, incident = one(model.COMPLETE["frozen_weights_changed"](), "frozen_weights_changed")
    assert (incident["since_step"], incident["step"]) == (model.FROZEN_BASELINE, model.FROZEN_CHANGED)
    location, timing = frozen["location"], frozen["timing"]
    assert (location["rank"], location["attempt"], location["attempt_known"]) == (0, 1, True)
    assert (timing["first_affected_step"], timing["detected_at_step"], timing["lag_kind"]) == (None, 5, "periodic_sample")
    assert timing["interval_note"].startswith("The change lies after step 4 and at or before step 5; the check does not say")
    assert facts(frozen)["evidence"] == {model.FROZEN: {"since": 4, "positions_changed": 3, "positions_compared": 64,
                                                        "norm_changed": True, "max_abs_diff": 0.001}}
    assert measured(frozen)["kind_checks.frozen_weights_changed.coverage"]["value"]["compared_checks"] == 9
    assert "method sampled_positions, 64 positions a tensor" in frozen["coverage_limits"]["scope_limit"]
    refused, same = one(model.INCOMPLETE["frozen_weights_changed"](), "frozen_weights_changed")
    assert same == incident and refused["coverage_limits"]["kind_check_state"] == "unavailable"
    assert reasons(refused)["frozen_weights"]["reason"] == (
        "the frozen-parameter check (frozen_check=) could not run from step 7: every frozen parameter is refused")
    assert reasons(refused)["frozen_weights"]["first_step"] == 7


def test_stalled_weight_guidance_lists_a_weight_not_read_and_checks_at_a_learning_rate_of_zero_and_names_the_stall():
    """A weight whose norm is not read (a sharded tensor with an empty local part) from step 2 on leaves the stall
    check unavailable, and weight checks whose learning rates were all 0 are not judged: the guidance of the stall
    still raised lists each entry with its reason and first step, and its notes say so. An entry that names no kinds
    bears on the stall through the form's own checks alike."""
    why = "a sharded tensor whose local part is empty"
    said = f"weight norm not read for shard.weight: {why}"
    sharded = model.stalled_records()
    for row in sharded[2:]:
        row["weights_not_read"] = {"shard.weight": why}
    for row in sharded:
        row["grad_norms"]["shard.weight"] = 0.5
    idle = model.stalled_records()
    for row in idle[1:3]:
        row["lr"] = [0.0]
    zero = ("every learning rate recorded since the weight check before was 0, so weights were not expected to move"
            " and 2 weight check(s) of stalled_weights were not judged (steps 1 to 2)")
    for rows, state, reason, notes in (
        (sharded, "unavailable",
         {"check": "weight_norms", "reason": said, "records": None, "first_step": 2, "parameters": ["shard.weight"],
          "ranks": []},
         [f"The check of this kind reads unavailable in kind_checks ({said}); steps that were not checked are not"
          " covered by this incident.", f"Not checked (weight_norms), no count of records given, from step 2: {said}"]),
        (idle, "checked",
         {"check": "zero_lr", "reason": zero, "records": None, "first_step": 1, "parameters": [], "ranks": []},
         [f"Not checked (zero_lr), no count of records given, from step 1: {zero}"]),
    ):
        evidence = tq.build_evidence(rows)
        stalled, incident = one(evidence, "stalled_weights")
        assert incident["step"] == model.STALL_FROM + 2, reason["check"]
        assert stalled["location"]["entities"]["parameters"] == [model.STALLED]
        assert stalled["coverage_limits"]["kind_check_state"] == state
        assert stalled["coverage_limits"]["not_checked_reasons"] == [reason]
        assert stalled["incomplete_evidence_notes"] == notes
        assert contract_problems(stalled) == [] and wording_problems(stalled) == []
        unnamed = {**evidence, "not_checked": [{k: v for k, v in entry.items() if k != "kinds"}
                                               for entry in evidence["not_checked"]]}
        assert one(unnamed, "stalled_weights")[0]["coverage_limits"]["not_checked_reasons"] == [reason], reason["check"]

def test_replica_activation_guidance_is_given_for_cpu_ranks_and_none_is_made_from_gpu_evidence():
    evidence = model.replica_evidence()
    guidance, incident = one(evidence, "replica_activation_mismatch")
    location, timing = guidance["location"], guidance["timing"]
    assert (location["scope"], location["rank"], location["ranks"]) == ("cross_rank", None, [0, 1])
    assert location["attempt"] is None and location["entities"]["replica_group"] == ["0", "1"]
    assert location["entities"]["modules"] == [model.FIRST]
    assert (timing["first_affected_step"], timing["detected_at_step"], timing["through_step"]) == (model.REPLICA_STEP,) * 3
    assert facts(guidance)["numbers"] == {model.FIRST: {"0": {"std": 0.5, "abs_max": 1.0, "nonfinite": 0},
                                                         "1": {"std": 0.75, "abs_max": 1.0, "nonfinite": 0}}}
    assert guidance["coverage_limits"]["proven_tier"] == "cpu"
    counts = measured(guidance)["evidence.activation_across_ranks"]["value"]
    assert counts["steps"]["count"] == len(model.PROBE_STEPS) and counts["differ"] == {"count": 1, "first": 11, "last": 11}
    assert "bitwise_not_measured_on_gpu" in timing["lag_basis"]

    # The same records from GPU ranks: the difference is kept as evidence, no incident is raised and no guidance made.
    on_gpu = model.replica_evidence(device="cuda")
    assert on_gpu["run_incidents"] == [] and plain(on_gpu) == []
    kept, = on_gpu["activation_across_ranks"]["differ"]["entries"]
    assert (kept["step"], kept["evidence_only"], kept["can_raise"]) == (11, "bitwise_not_measured_on_gpu", False)
    assert on_gpu["kind_checks"]["replica_activation_mismatch"]["value"] == "unavailable"

    # A rank of the declared group without a probe is not compared and is named; a rank without evidence is listed.
    short, incident = one(model.replica_evidence(group=(0, 1, 2)), "replica_activation_mismatch")
    assert incident["group"] == [0, 1, 2] and short["location"]["ranks"] == [0, 1]
    assert short["location"]["entities"]["replica_group"] == ["0", "1", "2"]
    assert short["incomplete_evidence_notes"] == [
        "Rank(s) 2 of the group have no probe at step 11 and were not compared; the comparison is among rank(s) 0, 1."]
    lost, _ = one(model.INCOMPLETE["replica_activation_mismatch"](), "replica_activation_mismatch")
    assert lost["coverage_limits"]["missing_ranks"] == [2] and lost["location"]["ranks"] == [0, 1]


def test_router_guidance_counts_assignments_and_not_tokens():
    for top_k in (1, 2):
        guidance, incident = one(tq.build_evidence(model.imbalance_records(top_k=top_k)), "moe_imbalance")
        assert (incident["step"], incident["overloaded"], incident["dead"]) == (model.IMBALANCE_STEP, [1], [8])
        sample = measured(guidance)["evidence.samples at the incident's step"]
        tokens = 780
        assert sample["step"] == 20 and sample["value"]["assignments"] == tokens * top_k
        assert sample["value"]["experts_per_token"] == top_k and sample["value"]["counts"][0] == 660 * top_k
        assert "a token sent to several experts is counted once for each" in sample["note"]
        starved, incident = one(tq.build_evidence(model.starved_records(top_k=top_k)), "starved_experts")
        (expert,) = incident["experts"]
        assert expert == {"layer": 1, "router": model.ROUTER, "expert": model.STARVED_EXPERT, "step": 49,
                          "window_share": (50 * top_k) / (50 * 800 * top_k)}
        window = measured(starved)["evidence.samples at the incident's step"]
        assert window["value"]["assignments"] == 800 * top_k and window["value"]["starved_shares"] == {"8": expert["window_share"]}
        assert "window_share is a share of assignments, not of tokens" in starved["coverage_limits"]["scope_limit"]
        assert starved["location"]["entities"]["experts"] == ["8"] and starved["location"]["entities"]["routers"] == [model.ROUTER]
        assert (starved["timing"]["first_affected_step"], starved["timing"]["detected_at_step"]) == (None, 49)
        assert "up to 49 samples earlier" in starved["timing"]["interval_note"]


def test_a_router_missing_from_a_record_is_absent_and_never_a_count_of_zero():
    guidance, incident = one(tq.build_evidence(model.imbalance_records(missing=range(26, 30))), "moe_imbalance")
    assert incident["dead"] == [8] and facts(guidance)["dead"] == [8]  # the zero that was observed, at step 20
    found = measured(guidance)
    assert found["evidence.samples marked missing"]["value"] == 4
    last = found["evidence.samples, the router's last sample"]
    assert last["step"] == 25 and last["value"]["counts"] == model.imbalance_counts() and last["value"]["dead"] == [8]
    assert guidance["incomplete_evidence_notes"] == [
        f"4 record(s) are marked missing for router {model.ROUTER}, the first at step 26: each held no counts for the"
        " router, or counts that sum to zero; they were not judged, and no expert is read as unused from them."]
    # A router that is even while it is seen and then absent: nothing is raised and no guidance is made.
    assert plain(tq.build_evidence(model.imbalance_records(missing=range(20, 30)))) == []
    # A window of 50 samples with counts: the ten records without counts are not part of it.
    rows = model.starved_records(steps=70)
    for row in rows[10:20]:
        del row["moe"][model.ROUTER]
    starved, incident = one(tq.build_evidence(rows), "starved_experts")
    assert incident["step"] == 59 and incident["experts"][0]["window_share"] == 50 / (50 * 800)
    assert measured(starved)["evidence.samples marked missing"]["value"] == 10
    assert "the first at step 10" in starved["incomplete_evidence_notes"][0]


def test_a_refused_router_and_low_traffic_are_listed_with_their_own_text_and_no_expert_is_named_for_them():
    guidance, _ = one(model.INCOMPLETE["moe_imbalance"](), "moe_imbalance")
    listed = reasons(guidance)
    assert list(listed) == ["router", "imbalance_traffic"]
    assert listed["router"]["reason"] == f"router {model.OTHER_ROUTER} is not counted: {model.REFUSED_WHY}"
    assert listed["router"]["first_step"] == 0 and "16 assignments" in listed["imbalance_traffic"]["reason"]
    assert guidance["coverage_limits"]["kind_check_state"] == "unavailable"
    assert guidance["location"]["entities"]["routers"] == [model.ROUTER]
    assert guidance["location"]["entities"]["experts"] == ["1", "8"]
    thin, _ = one(model.INCOMPLETE["starved_experts"](), "starved_experts")
    assert reasons(thin)["starve_traffic"]["reason"] == (
        f"router {model.OTHER_ROUTER}: every window of 50 steps expected fewer than 100 tokens an expert, so starvation"
        " was not judged")
    assert thin["location"]["entities"]["routers"] == [model.ROUTER]
    unread, _ = one(model.INCOMPLETE["routing_entropy_collapse"](), "routing_entropy_collapse")
    assert reasons(unread)["token_entropy"]["reason"].startswith(f"router {model.OTHER_ROUTER} is not read: ")
    assert unread["location"]["entities"]["routers"] == [model.ROUTER]


def test_a_router_incident_shows_the_sample_it_names_and_the_last_sample_apart_at_its_own_step():
    guidance, incident = one(model.COMPLETE["moe_imbalance"](), "moe_imbalance")
    counts = model.imbalance_counts()
    shares = [c / sum(counts) for c in counts]
    assert shares[0] > 0.35 and incident["step"] == model.IMBALANCE_STEP
    found = measured(guidance)
    assert found["evidence.samples at the incident's step"]["value"]["overload_rule"] == {"rule": "share", "threshold": 0.35}
    assert found["evidence.samples, the router's last sample"]["step"] == 29
    assert "the incident's values are those of step 20, not of the router's last sample" in guidance["timing"]["interval_note"]
    rows = model.start_imbalance_records()
    assert [i["kind"] for i in tq.build_evidence(rows[:9])["incidents"]] == []
    early, incident = one(tq.build_evidence(rows[:10]), "moe_imbalance")
    assert (incident["step"], incident["since_start"], incident["reportable_step"]) == (0, True, 9)
    timing = early["timing"]
    assert (timing["first_affected_step"], timing["detected_at_step"], timing["lag_kind"]) == (0, 9, "confirmation_streak")
    assert "MOE_START_GRACE=10" in timing["lag_basis"]

    entropy, incident = one(model.COMPLETE["routing_entropy_collapse"](), "routing_entropy_collapse")
    baseline = statistics.median(model.entropy_before(s) for s in range(model.ENTROPY_ONSET))
    assert (incident["step"], incident["confirmed_step"]) == (model.ENTROPY_ONSET, model.ENTROPY_ONSET + 2)
    assert math.isclose(incident["share"], model.ENTROPY_LOW) and math.isclose(incident["baseline"], baseline)
    assert math.isclose(incident["ratio"], model.ENTROPY_LOW / baseline) and incident["n_experts"] == model.EXPERTS
    timing = entropy["timing"]
    assert (timing["first_affected_step"], timing["detected_at_step"], timing["lag_kind"]) == (20, 22, "confirmation_streak")
    assert "are those of step 20, not of a later reading" in timing["interval_note"]
    even = measured(entropy)["evidence.samples at the incident's step"]["value"]["counts"]
    assert even == model.even() and "it is not the spread of the expert counts" in entropy["coverage_limits"]["scope_limit"]


def test_a_not_checked_entry_without_a_count_of_records_or_a_first_step_says_which_is_not_given():
    why = "layer not read: blocks.2: its output is a tuple"
    evidence = model.INCOMPLETE["activation_spike"]()
    (entry,) = evidence["not_checked"]
    assert entry["check"] == "layers" and entry["step"] == 2 and "records" not in entry
    for change, said in (({}, "Not checked (layers), no count of records given, from step 2: "),
                         ({"records": 3}, "Not checked (layers), 3 record(s) from step 2: "),
                         ({"records": 3, "step": None}, "Not checked (layers), 3 record(s), no first step given: "),
                         ({"step": None}, "Not checked (layers), no count of records given, no first step given: ")):
        document = copy.deepcopy(evidence)
        document["not_checked"][0].update(change)
        guidance, _ = one(document, "activation_spike")
        (row,) = guidance["coverage_limits"]["not_checked_reasons"]
        assert (row["records"], row["first_step"]) == (change.get("records"), change.get("step", 2))
        assert [note for note in guidance["incomplete_evidence_notes"] if note.startswith("Not checked")] == [said + why]
    for kind in (*MODEL_KINDS, *ROUTER_KINDS):
        guidance, _ = one(model.INCOMPLETE[kind](), kind)
        assert "not recorded record" not in text_of(guidance) and "step not recorded" not in text_of(guidance), kind

    # An entry that several ranks list for themselves, read for an incident across ranks: no count is said of each.
    across = model.COMPLETE["replica_activation_mismatch"]()
    gap = {"check": "replica_probe", "reason": "no probe on this rank", "step": 3}
    across["not_checked_by_rank"] = [{"rank": 0, "not_checked": [gap]}, {"rank": 1, "not_checked": [dict(gap)]}]
    guidance, _ = one(across, "replica_activation_mismatch")
    assert guidance["location"]["scope"] == "cross_rank"
    assert guidance["coverage_limits"]["not_checked_reasons"] == [
        {"check": "replica_probe", "reason": "no probe on this rank", "records": None, "first_step": 3, "parameters": [],
         "ranks": [0, 1]}]
    assert guidance["incomplete_evidence_notes"] == [
        "Not checked on rank(s) 0, 1 (replica_probe), no count of records given, from step 3: no probe on this rank"]
    assert contract_problems(guidance) == [] and wording_problems(guidance) == []


def test_in_an_all_ranks_document_a_rank_gets_its_own_probes_and_thresholds_and_no_router_samples():
    for kind in (*MODEL_KINDS, *ROUTER_KINDS):
        for made in (model.COMPLETE[kind], model.INCOMPLETE[kind]):
            evidence = made()
            found, _ = one(combine_rank_evidence({0: evidence}) if "incidents" in evidence else evidence, kind,
                           lambda document: guide._read_guidance(document, sanitize=marked))
            assert contract_problems(found) == [] and wording_problems(found) == [], kind
            assert found["location"]["scope"] == PLACED[kind][4] and "No record of this rank" not in text_of(found)
    for kind in ROUTER_KINDS:
        evidence = model.COMPLETE[kind]()
        assert measured(one(evidence, kind)[0])["evidence.samples at the incident's step"]["status"] == "present"
        document = combine_rank_evidence({0: evidence})
        assert "samples" not in document and "top_k" not in document
        found, _ = one(document, kind)
        held = {name: entry for name, entry in measured(found).items() if name.startswith("evidence.samples")}
        assert list(held) == ["evidence.samples"], kind
        assert (held["evidence.samples"]["status"], held["evidence.samples"]["value"]) == ("missing", None)
        assert held["evidence.samples"]["note"] == (
            "The document carries no router samples for this rank, so the counts behind this incident and the router's"
            " later samples are not shown.")
        # Samples that a document of every rank holds beside its groups are not read as this rank's.
        document["samples"], document["top_k"] = evidence["samples"], evidence["top_k"]
        assert one(document, kind)[0] == found
        assert contract_problems(found) == [] and wording_problems(found) == []
        del evidence["samples"]
        assert measured(one(evidence, kind)[0])["evidence.samples"]["note"].startswith(
            "The document holds no router samples, "), kind

    short = tq.build_evidence([dict(row, rank=1) for row in model.starved_records()], starve_window=30)
    alone, incident = one(short, "starved_experts")
    assert incident["step"] == 29 and "over a window of 30 samples" in alone["observed"]["summary"]
    both = combine_rank_evidence({0: tq.build_evidence(model.starved_records(steps=20)), 1: short})
    assert both["thresholds"]["starve_window"] == 50 and both["thresholds_by_rank"][1]["ranks"] == [1]
    found, _ = one(both, "starved_experts")
    assert found["location"]["rank"] == 1 and found["observed"]["summary"] == alone["observed"]["summary"]
    assert found["timing"]["lag_basis"] == alone["timing"]["lag_basis"] and "last 30 samples" in found["timing"]["lag_basis"]
    assert "up to 29 samples earlier" in found["timing"]["interval_note"]

    spike = model.INCOMPLETE["activation_spike"]()
    own = measured(one(spike, "activation_spike")[0])["kind_checks.activation_spike"]
    assert own["note"] == "How many records the check read, how many it needs, and what it names as not judged."
    run = measured(one(combine_rank_evidence({0: spike}), "activation_spike")[0])["kind_checks.activation_spike"]
    assert run["value"] == own["value"] and run["note"] == (
        "How many records the check read, how many it needs, and what it names as not judged, which is the run's reading"
        " and not that of one rank.")
    across = measured(one(model.COMPLETE["replica_activation_mismatch"](), "replica_activation_mismatch")[0])
    assert across["kind_checks.replica_activation_mismatch"]["note"] == own["note"]

    for kind in ATTENTION_KINDS:
        evidence = model.INCOMPLETE[kind]()
        alone, _ = one(evidence, kind)
        stale = [note for note in alone["incomplete_evidence_notes"] if note.startswith("The last probe that read")]
        document = combine_rank_evidence({0: evidence})
        document["attention_trends"] = {"listed": [{"module": model.ATTENTION, "points": 1, "first_step": 4321,
                                                    "last_step": 4321, "first": 1.0, "last": 1.0}]}
        document["gradient_trend"] = {"last_step": 4321}
        found, _ = one(document, kind)
        assert len(stale) == 1 and "4321" not in text_of(found)
        assert stale[0].replace("records run to", "gradient norms run to") in found["incomplete_evidence_notes"]
        for name in ("evidence.attention_trends", "evidence.gradient_trend.last_step"):
            assert measured(found)[name] == measured(alone)[name], (kind, name)
        del document["attention_trends_by_rank"], document["gradient_trend_by_rank"]
        bare, _ = one(document, kind)
        trend = measured(bare)["evidence.attention_trends"]
        assert (trend["status"], trend["value"], trend["step"]) == ("missing", None, None)
        assert trend["note"] == ("The document carries no probe series of this module for this rank, so its last probe step"
                                 " is not shown.")
        assert "evidence.gradient_trend.last_step" not in measured(bare) and "4321" not in text_of(bare)
        assert not any(note.startswith("The last probe that read") for note in bare["incomplete_evidence_notes"])


@pytest.mark.parametrize("name", ["dead_activations", "attention_collapse", "stalled_weights", "frozen_weights_changed",
                                  "starved_experts", "routing_entropy_collapse"])
def test_model_and_router_guidance_changes_no_document_and_is_the_same_from_a_judge_fed_record_by_record(name):
    rows = {"dead_activations": model.dead_activation_records, "stalled_weights": model.stalled_records,
            "attention_collapse": lambda: model.attention_records("attention_collapse", fused=True, last=90),
            "frozen_weights_changed": lambda: model.frozen_records(unavailable_from=7),
            "starved_experts": lambda: model.starved_records(thin=True),
            "routing_entropy_collapse": lambda: model.entropy_records(refused=True)}[name]()
    judge = ev.RankJudge()
    seen = False
    for end, record in enumerate(rows, 1):
        assert judge.feed([record]) == "ok"
        if end % 7 and end != len(rows):
            continue
        expected = tq.build_evidence(rows[:end])
        before = copy.deepcopy(expected)
        wanted = plain(expected)
        assert expected == before and plain(judge.evidence()) == wanted
        seen = seen or any(g["kind"] == name for g in wanted)
    assert seen


WRONG = (None, 3, -1, 2.5, True, "x", [], {}, [3], ["x"], [[1]], [{"a": 1}], {"a": 1}, {"a": {"b": [1]}})


@pytest.mark.parametrize("kind", [*MODEL_KINDS, *ROUTER_KINDS])
def test_a_field_of_the_wrong_type_never_raises_and_still_gives_the_nine_elements(kind):
    evidence = model.INCOMPLETE[kind]()
    _, incident = one(evidence, kind)
    incident = {"score_note": "no_dispersion", **incident}
    for key in [k for k in incident if k not in ("kind", "class")]:
        for wrong in WRONG:
            guidance = guide._incident_guidance({**incident, key: wrong}, evidence, sanitize=marked, rank=evidence.get("rank"))
            assert contract_problems(guidance) == [], (key, wrong)
            json.dumps(guidance, allow_nan=False)
        for inner in (incident[key] if isinstance(incident[key], list) else [incident[key]]):
            if isinstance(inner, dict):
                for name in inner:
                    for wrong in WRONG:
                        broken = [{**inner, name: wrong}] if isinstance(incident[key], list) else {**inner, name: wrong}
                        guidance = guide._incident_guidance({**incident, key: broken}, evidence, sanitize=marked,
                                                            rank=evidence.get("rank"))
                        assert contract_problems(guidance) == [], (key, name, wrong)
    for key in ("samples", "top_k", "attention_trends", "gradient_trend", "activation_across_ranks", "kind_checks",
                "not_checked", "replica", "starve_window", "starve_ratio", "thresholds", "thresholds_by_rank",
                "detection"):
        for wrong in WRONG:
            guidance = guide._incident_guidance(incident, {**evidence, key: wrong}, sanitize=marked, rank=evidence.get("rank"))
            assert contract_problems(guidance) == [], (key, wrong)
    for name in evidence_thresholds.THRESHOLD_NAMES:
        for wrong in WRONG:
            for held in ({"thresholds": {name: wrong}}, {"detection": {"thresholds": {name: wrong}}},
                         {"thresholds_by_rank": [{"ranks": [evidence.get("rank")], "thresholds": {name: wrong}}]}):
                guidance = guide._incident_guidance(incident, {**evidence, **held}, sanitize=marked,
                                                    rank=evidence.get("rank"))
                assert contract_problems(guidance) == [], (held, wrong)
                json.dumps(guidance, allow_nan=False)
    for block, key in (("attention_trends", "listed"), ("activation_across_ranks", "differ")):
        if isinstance(evidence.get(block), dict):
            for wrong in WRONG:
                guidance = guide._incident_guidance(incident, {**evidence, block: {**evidence[block], key: wrong}},
                                                    sanitize=marked, rank=evidence.get("rank"))
                assert contract_problems(guidance) == [], (block, key, wrong)
    if kind == "replica_activation_mismatch":
        for odd in ("\u00b2", "9" * 5000, "-1", "1.5", ""):
            numbers = {block: {**ranks, odd: {"std": 1.0}} for block, ranks in incident["numbers"].items()}
            guidance = guide._incident_guidance({**incident, "numbers": numbers}, evidence, sanitize=marked)
            assert contract_problems(guidance) == [], odd
            assert guidance["location"]["ranks"] == [0, 1], odd


def test_names_from_the_run_in_model_and_router_guidance_pass_the_sanitizer_and_are_bounded():
    def renamed(value, old):
        if isinstance(value, dict):
            return {(cases.HOSTILE if key == old else key): renamed(item, old) for key, item in value.items()}
        if isinstance(value, list):
            return [renamed(item, old) for item in value]
        return cases.HOSTILE if value == old else value

    made = [tq.build_evidence(renamed(model.activation_spike_records(), model.FIRST)),
            tq.build_evidence(renamed(model.dead_activation_records(), model.FIRST)),
            tq.build_evidence(renamed(model.attention_records("attention_collapse", fused=True), model.ATTENTION)),
            tq.build_evidence(renamed(model.stalled_records(), model.STALLED)),
            tq.build_evidence(renamed(model.frozen_records(), model.FROZEN)),
            tq.build_evidence(renamed(model.imbalance_records(refused=True), model.ROUTER)),
            tq.build_evidence(renamed(model.starved_records(), model.ROUTER)),
            tq.build_evidence(renamed(model.entropy_records(), model.ROUTER))]
    rows = renamed(model.replica_records(), model.FIRST)
    made.append(model.combine_rank_evidence({r: tq.build_evidence([x for x in rows if x["rank"] == r]) for r in (0, 1)},
                                            replica_records=rows))
    kinds = set()
    for evidence in made:
        for guidance in guide._read_guidance(evidence, sanitize=marked):
            kinds.add(guidance["kind"])
            assert contract_problems(guidance) == [] and wording_problems(guidance) == []
            text = text_of(guidance)
            assert "\u27e6blocks.0" in text, guidance["kind"]
            assert cases.SECRET not in text and "\u202e" not in text and "\x1b" not in text and "\n" not in text
            assert max(len(value) for _, value in cases.strings(guidance)) < 800
            for _, value in cases.strings(guidance):
                depth = 0
                for mark in value:
                    depth += (mark == "\u27e6") - (mark == "\u27e7")
                    assert depth in (0, 1), value
    assert kinds >= {"activation_spike", "dead_activations", "attention_collapse", "stalled_weights", "frozen_weights_changed",
                     "moe_imbalance", "starved_experts", "routing_entropy_collapse", "replica_activation_mismatch"}


def test_replica_guidance_reads_the_comparison_of_its_own_launch_and_group_at_a_step_two_places_share():
    first = model.replica_records()
    second = [dict(row, rank=row["rank"] + 2) for row in model.replica_records(group=(2, 3, 4))]
    rows = first + second
    document = combine_rank_evidence({rank: tq.build_evidence([row for row in rows if row["rank"] == rank])
                                      for rank in range(4)}, replica_records=rows)
    kept = document["activation_across_ranks"]["differ"]["entries"]
    assert [(e["step"], e["launch"], e["group"], e["compared"], e.get("missing")) for e in kept] == [
        (11, "L1", [0, 1], [0, 1], None), (11, "L1", [2, 3, 4], [2, 3], [4])]
    raised = document["activation_across_ranks"]["incidents"]
    assert [(incident["step"], incident["launch"], incident["group"]) for incident in raised] == [
        (11, "L1", [0, 1]), (11, "L1", [2, 3, 4])]
    expected = {(0, 1): ([0, 1], []),
                (2, 3, 4): ([2, 3], ["Rank(s) 4 of the group have no probe at step 11 and were not compared; the"
                                     " comparison is among rank(s) 2, 3."])}
    for incident in raised:
        guidance = guide._incident_guidance(incident, document, sanitize=str)
        ranks, notes = expected[tuple(incident["group"])]
        assert (guidance["location"]["scope"], guidance["location"]["ranks"]) == ("cross_rank", ranks), incident["group"]
        assert guidance["incomplete_evidence_notes"] == notes
        assert guidance["location"]["entities"]["replica_group"] == [str(rank) for rank in incident["group"]]
        assert contract_problems(guidance) == [] and wording_problems(guidance) == []
    # Through the reader, which is given a document's first incident: the first group ran on a GPU, where its
    # difference at the same step is kept as evidence and raises nothing, and the incident is the second group's.
    rows = model.replica_records(device="cuda") + second
    mixed = combine_rank_evidence({rank: tq.build_evidence([row for row in rows if row["rank"] == rank])
                                   for rank in range(4)}, replica_records=rows)
    assert [(e["group"], e["can_raise"]) for e in mixed["activation_across_ranks"]["differ"]["entries"]] == [
        ([0, 1], False), ([2, 3, 4], True)]
    guidance, incident = one(mixed, "replica_activation_mismatch")
    assert incident["group"] == [2, 3, 4] and guidance["location"]["ranks"] == [2, 3]
    assert guidance["incomplete_evidence_notes"] == expected[(2, 3, 4)][1]
    # Another launch of the second group at the same step, whose own comparison the document does not list.
    later = guide._incident_guidance({**raised[1], "launch": "L2"}, document, sanitize=str)
    assert later["location"]["ranks"] == [2, 3] and later["location"]["entities"]["replica_group"] == ["2", "3", "4"]
    assert later["incomplete_evidence_notes"] == [
        "The document does not list the comparison of this incident's launch and group at step 11, so the ranks"
        " compared are those the incident gives numbers for, and a rank of the group without a probe is not named."]


def held_at(document, path):
    for key in path.removeprefix("evidence.").split("."):
        document = document[key]
    return document


def test_a_threshold_given_as_a_whole_number_is_stated_as_the_rank_was_judged_with_it():
    evidence = tq.build_evidence(model.starved_records(), starve_ratio=1)
    document = combine_rank_evidence({0: evidence})
    assert evidence["starve_ratio"] == 1 and document["thresholds"]["starve_ratio"] == 1
    for source in (evidence, document):
        guidance, _ = one(source, "starved_experts")
        assert "received less than 1 of an even share of the assignments over a window of 50 samples" in guidance[
            "observed"]["summary"]
        assert "is below 1 of an even share" in guidance["timing"]["lag_basis"]
        (path,) = [name for name in guidance["next_check"]["inspect"] if "thresholds" in name or "starve" in name]
        assert held_at(source, path)["starve_ratio"] == 1 and held_at(source, path)["starve_window"] == 50
    usual = model.COMPLETE["starved_experts"]()
    guidance, _ = one(usual, "starved_experts")
    (path,) = [name for name in guidance["next_check"]["inspect"] if "thresholds" in name or "starve" in name]
    assert path == "evidence.starve_window" and held_at(usual, path) == 50
    assert "received less than 0.1 of an even share" in guidance["observed"]["summary"]
    yes = {**evidence, "thresholds": {**evidence["thresholds"], "starve_ratio": True}}
    assert "received less than 0.1 of an even share" in one(yes, "starved_experts")[0]["observed"]["summary"]

    evidence = tq.build_evidence(model.imbalance_records(), overload_threshold=1)
    document = combine_rank_evidence({0: evidence})
    assert evidence["overload_threshold"] == 1 and document["thresholds"]["overload_threshold"] == 1
    for source in (evidence, document):
        guidance, _ = one(source, "moe_imbalance")
        assert "(OVERLOAD_THRESHOLD=1)" in guidance["timing"]["lag_basis"]
    assert "(OVERLOAD_THRESHOLD=0.35)" in one(model.COMPLETE["moe_imbalance"](), "moe_imbalance")[0]["timing"]["lag_basis"]


def test_a_sample_marked_missing_is_said_to_hold_no_counts_or_counts_that_sum_to_zero():
    rows = model.imbalance_records(missing=range(26, 28))
    for row in rows[28:]:
        row["moe"][model.ROUTER] = [0] * model.EXPERTS
    assert model.ROUTER not in rows[27]["moe"] and rows[29]["moe"][model.ROUTER] == [0] * 8
    evidence = tq.build_evidence(rows)
    assert [sample["step"] for sample in evidence["samples"] if sample.get("missing")] == [26, 27, 28, 29]
    guidance, incident = one(evidence, "moe_imbalance")
    assert incident["step"] == model.IMBALANCE_STEP
    found = measured(guidance)["evidence.samples marked missing"]
    assert found["value"] == 4 and found["note"] == (
        "Records whose sample of this router is marked missing: the record held no counts for the router, or counts"
        " that sum to zero. They were not judged.")
    assert guidance["incomplete_evidence_notes"] == [
        f"4 record(s) are marked missing for router {model.ROUTER}, the first at step 26: each held no counts for the"
        " router, or counts that sum to zero; they were not judged, and no expert is read as unused from them."]
    assert measured(guidance)["evidence.samples, the router's last sample"]["step"] == 25
    for kind in ROUTER_KINDS:
        for made in (model.COMPLETE[kind], model.INCOMPLETE[kind]):
            text = text_of(one(made(), kind)[0])
            assert "absent, not" not in text and "carried no counts" not in text and "samples without counts" not in text


@pytest.mark.parametrize("kind", ATTENTION_KINDS)
def test_no_attention_guidance_says_when_the_change_began(kind):
    for made in (model.COMPLETE[kind], model.INCOMPLETE[kind]):
        guidance, incident = one(made(), kind)
        text = text_of(guidance)
        assert "began after" not in text and "between two probes" not in text and "probe before" not in text
        timing = guidance["timing"]
        assert (timing["first_affected_step"], timing["detected_at_step"]) == (incident["step"], incident["confirmed_step"])
        assert timing["interval_note"] == (
            f"Step {incident['step']} is the first probe that met the rule and step {incident['confirmed_step']} the"
            f" probe that met it again; the values shown are those of the probe at step {incident['step']}. When the"
            " change began is not in the evidence: the rule can be met some probes after a change began, an earlier"
            " probe need not have read the module, and the training steps between probes were not read.")
        assert guidance["cannot_conclude"][0] == (
            "The training step at which the change began is not known: the incident names the first probe that met the"
            " rule and the probe that met it again, and nothing earlier.")


def test_the_overload_summary_names_only_the_rule_the_incident_s_own_sample_gives():
    each = 3
    rows = [model.routed(s, [count * each for count in model.even()], each) for s in range(5)]
    rows += [model.routed(s, [780, 390, 390, 390, 390, 0, 0, 0], each) for s in range(5, 9)]
    evidence = tq.build_evidence(rows)
    guidance, incident = one(evidence, "moe_imbalance")
    assert (incident["step"], incident["overloaded"], incident["dead"]) == (5, [1], [6, 7, 8])
    threshold = max(2 / 8, 1 / 8 + 3 * math.sqrt((1 / 8) * (7 / 8) / (780 * each)))
    assert threshold == 0.25 < 1 / each
    sample = measured(guidance)["evidence.samples at the incident's step"]["value"]
    assert sample["overload_rule"] == {"rule": "collapse", "threshold": threshold} and sample["experts_per_token"] == 3
    summary = guidance["observed"]["summary"]
    assert summary.startswith(f"At step 5 router {model.ROUTER} had expert(s) 1 listed as overloaded (overload_rule"
                              " collapse) and no assignment to expert(s) 6, 7, 8; ")
    assert "share threshold" not in summary
    labels = {fact["source_field"]: fact["label"] for fact in guidance["observed"]["facts"]}
    assert labels["overloaded"] == "experts listed as overloaded"
    assert "(overload_rule collapse)" in guidance["timing"]["lag_basis"]
    usual, _ = one(model.COMPLETE["moe_imbalance"](), "moe_imbalance")
    assert usual["observed"]["summary"].startswith(
        f"At step 20 router {model.ROUTER} had expert(s) 1 listed as overloaded (overload_rule share) and no assignment"
        " to expert(s) 8; ")
    bare, _ = one(combine_rank_evidence({0: evidence}), "moe_imbalance")
    assert bare["observed"]["summary"].startswith(
        f"At step 5 router {model.ROUTER} had expert(s) 1 listed as overloaded and no assignment to expert(s) 6, 7, 8; ")
    assert "overload_rule" not in bare["observed"]["summary"]


def test_an_imbalance_after_a_short_flagged_start_is_not_called_the_first_sample_flagged():
    rows = [model.routed(s, model.imbalance_counts() if s < 3 or s >= 15 else model.even()) for s in range(20)]
    evidence = tq.build_evidence(rows)
    assert [sample["step"] for sample in evidence["samples"] if sample["overloaded"]][:4] == [0, 1, 2, 15]
    guidance, incident = one(evidence, "moe_imbalance")
    assert incident["step"] == 15 and "since_start" not in incident
    assert guidance["timing"]["interval_note"] == (
        "The first affected step and the detection step are the same sample: the router's first flagged sample after 3"
        " flagged sample(s) from step 0, fewer than the 10 flagged samples in a row from step 0 the rule needs to report"
        " a router flagged from its start (MOE_START_GRACE=10), so those are not reported; the incident's values are"
        " those of step 15, not of the router's last sample.")
    assert "the first one flagged" not in text_of(one(model.COMPLETE["moe_imbalance"](), "moe_imbalance")[0])
    worded(evidence)


def test_the_padding_sentences_of_dead_activations_hold_where_the_document_counts_padded_positions():
    evidence = model.COMPLETE["dead_activations"]()
    bare, _ = one(evidence, "dead_activations")
    assert measured(bare)["counts of padded or masked positions"]["note"] == (
        "The incident and this evidence carry no count of padded or masked positions for the module's inputs.")
    evidence["batch_plan"] = {"observed": {"tokens": {"input": 9000, "padding": 700, "supervised": 8000,
                                                      "updates_counted": 40, "updates_not_counted": 0}}}
    guidance, _ = one(evidence, "dead_activations")
    entry = measured(guidance)["counts of padded or masked positions"]
    assert (entry["status"], entry["value"]) == ("unavailable", None)
    assert entry["note"] == (
        "The incident carries no count of padded or masked positions for the module's inputs; the batch plan's count of"
        " padded positions, 700, is a total over the updates it counted (batch_plan.observed.tokens.padding), not a"
        " count at the records the rule compared.")
    assert guidance["cannot_conclude"][-1] == (
        "Padding is not excluded: the batch plan's count of padded positions is a total over the updates it counted,"
        " not a count at the records the rule compared.")
    assert "in this evidence" not in text_of(guidance)
    document = combine_rank_evidence({0: evidence})
    document["batch_plan_by_rank"] = [{"rank": 0, "batch_plan": evidence["batch_plan"]}]
    across, _ = one(document, "dead_activations")
    assert measured(across)["counts of padded or masked positions"]["note"] == entry["note"]
    worded(evidence)
    worded(document)


def test_replica_guidance_says_attribution_names_ranks_apart_and_a_failed_probe_is_not_called_no_probe():
    rows = model.replica_records(ranks=(0, 1, 2), group=(0, 1, 2))
    for row in rows:
        if row["rank"] == 2 and row["step"] == model.REPLICA_STEP:
            row["replica_probe"] = {"v": 1, "launch": "L1", "group": [0, 1, 2], "error": "the probe ran out of memory"}
    document = combine_rank_evidence({rank: tq.build_evidence([row for row in rows if row["rank"] == rank])
                                      for rank in (0, 1, 2)}, replica_records=rows)
    (entry,) = document["activation_across_ranks"]["differ"]["entries"]
    assert entry["missing"] == [2] and entry["missing_why"] == {"2": "its probe failed: the probe ran out of memory"}
    guidance, _ = one(document, "replica_activation_mismatch")
    assert guidance["incomplete_evidence_notes"] == [
        "Rank(s) 2 of the group have no probe reading at step 11 and were not compared, the probe of rank(s) 2 having"
        " failed there; the comparison is among rank(s) 0, 1."]
    scope = guidance["coverage_limits"]["scope_limit"]
    assert "unless attribution names outliers" not in scope
    assert ("It does not say which rank is right: where attribution names outliers, they are the ranks that stand apart"
            " from the others, which need not be the wrong ones, and it says nothing for a rank without a probe reading"
            " at that step.") in scope
    assert guidance["cannot_conclude"][-1] == "Nothing follows for a rank of the group that has no probe reading at this step."
    worded(document)


@pytest.mark.parametrize("kind", ATTENTION_KINDS)
def test_the_attention_summary_says_how_many_modules_met_the_rule_at_both_probes_and_not_that_they_began(kind):
    guidance, incident = one(model.COMPLETE[kind](), kind)
    summary = guidance["observed"]["summary"]
    assert "began there" not in summary and incident["affected"] == 1
    assert summary.endswith("and the rule was met again at the next probe, step 70; 1 module(s) met it at both probes.")
    worded(model.COMPLETE[kind]())


@pytest.mark.parametrize("kind", ATTENTION_KINDS)
def test_the_old_probe_note_reads_the_rank_s_last_record_also_where_gradient_norms_stop_or_are_absent(kind):
    expected = (f"The last probe that read {model.ATTENTION} was at step 80, and this rank's records run to step 300: the"
                " values shown are those of the probe at step 60, not a current reading, and attention after step 80 is"
                " not shown.")
    for stop in (0, 201):
        rows = model.attention_records(kind)
        for row in rows[stop:]:
            del row["grad_norm"]
        evidence = tq.build_evidence(rows)
        assert evidence.get("gradient_trend", {}).get("last_step") == (200 if stop else None)
        guidance, _ = one(evidence, kind)
        assert guidance["incomplete_evidence_notes"] == [expected], stop
        worded(evidence)
    report = model.COMPLETE[kind]()
    report["last_step"] = 450
    guidance, _ = one(report, kind)
    assert guidance["incomplete_evidence_notes"] == [expected.replace("step 300", "step 450")]
    document = combine_rank_evidence({0: tq.build_evidence(model.attention_records(kind))})
    guidance, _ = one(document, kind)
    assert guidance["incomplete_evidence_notes"] == [expected.replace("records run", "gradient norms run")]
    worded(report)
    worded(document)


def test_a_list_cut_to_ten_in_model_and_router_guidance_says_so_with_its_length():
    experts = 32
    rows = [cases.row(s, batch=False, grad_norm=1.0, moe={model.ROUTER: [100] * experts if s < 20 else
                                                          [100] * 11 + [3000] + [100] * 3 + [0] * 17},
                      moe_top_k={model.ROUTER: 1}) for s in range(30)]
    guidance, incident = one(tq.build_evidence(rows), "moe_imbalance")
    assert incident["overloaded"] == [12] and len(incident["dead"]) == 17
    sample = measured(guidance)["evidence.samples at the incident's step"]
    assert len(sample["value"]["counts"]) == 10 and sample["note"].endswith(" Only 10 of 32 are listed under counts.")
    last = measured(guidance)["evidence.samples, the router's last sample"]
    assert last["note"].endswith(" Only 10 of 32 are listed under counts. Only 10 of 17 are listed under dead.")
    assert len(guidance["location"]["entities"]["experts"]) == 10
    assert "Only 10 of 18 are listed under location.entities.experts." in guidance["incomplete_evidence_notes"]
    worded(tq.build_evidence(rows))

    rows = model.activation_spike_records()
    rows[2]["layers_not_read"] = {f"blocks.{n}": "its output is a tuple" for n in range(2, 14)}
    rows[model.ACT_SPIKE_STEP]["layers"].update({f"head.{n}": model.stats(peak=60.0) for n in range(12)})
    for row in rows[:model.ACT_SPIKE_STEP]:
        row["layers"].update({f"head.{n}": model.steady(row["step"], 2) for n in range(12)})
    guidance, incident = one(tq.build_evidence(rows), "activation_spike")
    assert incident["affected"] == 14 and len(incident["modules"]) == 14
    check = measured(guidance)["kind_checks.activation_spike"]
    assert len(check["value"]["modules_not_judged"]) == 10
    assert check["note"].endswith(" Only 10 of 12 are listed under modules_not_judged.")
    assert len(guidance["location"]["entities"]["modules"]) == 10
    assert "Only 10 of 14 are listed under location.entities.modules." in guidance["incomplete_evidence_notes"]
    worded(tq.build_evidence(rows))
    for kind in (*MODEL_KINDS, *ROUTER_KINDS):
        assert "Only 10 of" not in text_of(one(model.COMPLETE[kind](), kind)[0]), kind


def test_frozen_weight_guidance_says_so_where_the_incident_names_no_attempt():
    evidence = model.COMPLETE["frozen_weights_changed"]()
    (incident,) = [hit for hit in evidence["incidents"] if hit["kind"] == "frozen_weights_changed"]
    named = guide._incident_guidance(incident, evidence, sanitize=str, rank=0)
    assert named["location"]["attempt"] == 1 and "names no attempt" not in named["coverage_limits"]["scope_limit"]
    bare = guide._incident_guidance({k: v for k, v in incident.items() if k != "attempt"}, evidence, sanitize=str, rank=0)
    assert bare["location"]["attempt"] is None
    assert bare["coverage_limits"]["scope_limit"] == named["coverage_limits"]["scope_limit"] + " " + (
        "The incident names no attempt, so this guidance does not scope it to one attempt; where a run wrote the same step"
        " in more than one attempt, the step number alone does not say which.")
    worded(evidence, {k: v for k, v in incident.items() if k != "attempt"})


def test_starved_guidance_names_experts_of_its_own_router_only_and_no_router_that_is_missing():
    other = [3, 114, 114, 114, 114, 114, 114, 226]
    rows = [model.routed(s, model.starved_counts(), more={model.OTHER_ROUTER: other}) for s in range(60)]
    guidance, incident = one(tq.build_evidence(rows), "starved_experts")
    assert [(e["router"], e["expert"]) for e in incident["experts"]] == [(model.ROUTER, 8), (model.OTHER_ROUTER, 1)]
    entities = guidance["location"]["entities"]
    assert (entities["routers"], entities["experts"]) == ([model.ROUTER, model.OTHER_ROUTER], ["8"])
    assert guidance["incomplete_evidence_notes"] == [
        f"Of the 2 starved expert(s) the incident lists, 1 are not of router {model.ROUTER}, so location.entities.experts"
        " leaves them out."]
    worded(tq.build_evidence(rows))
    evidence = model.COMPLETE["starved_experts"]()
    (incident,) = [hit for hit in evidence["incidents"] if hit["kind"] == "starved_experts"]
    lost = {**incident, "experts": [{k: v for k, v in incident["experts"][0].items() if k != "router"}]}
    guidance = guide._incident_guidance(lost, evidence, sanitize=str, rank=0)
    assert guidance["location"]["entities"]["routers"] == [] and "None" not in text_of(guidance)
    worded(evidence, lost)


def test_records_after_a_refusal_for_a_negative_count_are_not_said_to_hold_no_counts():
    rows = model.imbalance_records(missing=[22])
    rows[25]["moe"][model.ROUTER] = [5, -3, 1, 1, 1, 1, 1, 1]
    evidence = tq.build_evidence(rows)
    assert [s["step"] for s in evidence["samples"] if s.get("missing")] == [22, 25, 26, 27, 28, 29]
    assert all(model.ROUTER in row["moe"] for row in rows[25:])
    guidance, incident = one(evidence, "moe_imbalance")
    assert incident["step"] == model.IMBALANCE_STEP
    found = measured(guidance)["evidence.samples marked missing"]
    assert found["value"] == 6 and found["note"] == (
        "Records whose sample of this router is marked missing: the record held no counts for the router, or counts"
        " that sum to zero. They were not judged. From step 25 on the router is not counted (not_checked: router), so"
        " its records from then on are marked missing whatever they held.")
    assert guidance["incomplete_evidence_notes"][:2] == [
        f"1 record(s) are marked missing for router {model.ROUTER}, the first at step 22: each held no counts for the"
        " router, or counts that sum to zero; they were not judged, and no expert is read as unused from them.",
        f"5 record(s) of router {model.ROUTER} from step 25 on are marked missing, whatever they held: the router is not"
        " counted from step 25 (not_checked: router); they were not judged, and no expert is read as unused from them."]
    worded(evidence)


def test_a_replica_group_of_the_wrong_type_is_not_said_to_have_its_numbers_cut():
    evidence = model.COMPLETE["replica_activation_mismatch"]()
    (incident,) = evidence["run_incidents"]
    for group in ("0,1", 3, {"0": 1}):
        guidance = guide._incident_guidance({**incident, "group": group}, evidence, sanitize=str)
        assert "numbers" in incident and "cut for size" not in text_of(guidance), group
        assert guidance["incomplete_evidence_notes"] == [
            "The incident's group is not a list of ranks and the document lists no entry for this step, so no rank is"
            " shown as compared."], group
        assert guidance["location"]["ranks"] == [] and contract_problems(guidance) == []
        worded(evidence, {**incident, "group": group})
    other = guide._incident_guidance({**incident, "launch": "L2", "numbers": {model.FIRST: {"7": {"std": 1.0}}}},
                                     evidence, sanitize=str)
    assert other["incomplete_evidence_notes"] == [
        "The incident gives no numbers for the ranks of its group and the document lists no entry for this step, so the"
        " ranks compared are shown as the declared group."]
    cut = guide._incident_guidance({k: v for k, v in {**incident, "launch": "L2"}.items() if k != "numbers"}, evidence,
                                   sanitize=str)
    assert cut["incomplete_evidence_notes"] == [
        "The incident's numbers were cut for size and the document lists no entry for this step, so the ranks compared"
        " are shown as the declared group."]
    worded(evidence, {**incident, "launch": "L2", "numbers": {model.FIRST: {"7": {"std": 1.0}}}})


def test_the_thresholds_path_names_only_a_place_read_as_the_rank_s_thresholds():
    evidence = model.COMPLETE["starved_experts"]()
    (incident,) = [hit for hit in evidence["incidents"] if hit["kind"] == "starved_experts"]

    def path(document):
        guidance = guide._incident_guidance(incident, document, sanitize=str, rank=0)
        return [name for name in guidance["next_check"]["inspect"] if "thresholds" in name or "starve" in name]

    assert path(evidence) == ["evidence.starve_window"]
    for odd in ({"thresholds": [1, 2]}, {"thresholds": "x"}, {"detection": {"thresholds": 7}},
                {"thresholds_by_rank": {"ranks": [0]}}, {"thresholds_by_rank": [{"ranks": [5], "thresholds": {}}]},
                {"thresholds_by_rank": [{"ranks": [0], "thresholds": [1]}]}):
        assert path({**evidence, **odd}) == ["evidence.starve_window"], odd
    assert path({**evidence, "starve_window": "50"}) == []
    assert path({**evidence, "detection": {"thresholds": {"starve_window": 30}}}) == ["evidence.detection.thresholds"]
    assert path({**evidence, "thresholds_by_rank": [{"ranks": [0], "thresholds": {}}]}) == ["evidence.thresholds_by_rank"]


def test_the_start_grace_is_not_named_where_the_router_s_samples_show_no_earlier_flagged_sample():
    evidence = model.COMPLETE["moe_imbalance"]()
    assert [sample["step"] for sample in evidence["samples"] if sample["overloaded"]][0] == model.IMBALANCE_STEP
    guidance, _ = one(evidence, "moe_imbalance")
    assert guidance["timing"]["interval_note"] == (
        "The first affected step and the detection step are the same sample: the router's first flagged sample; the"
        " incident's values are those of step 20, not of the router's last sample.")
    worded(evidence)


def test_the_start_grace_is_worded_as_a_condition_where_the_document_holds_no_samples_of_the_router():
    document = combine_rank_evidence({0: model.COMPLETE["moe_imbalance"]()})
    assert "samples" not in document
    guidance, _ = one(document, "moe_imbalance")
    assert guidance["timing"]["interval_note"] == (
        "The first affected step and the detection step are the same sample: the router's first flagged sample, or, if"
        " the router was flagged from step 0 for fewer than 10 flagged samples in a row (MOE_START_GRACE=10), which the"
        " rule does not report, the first flagged sample after them; the document holds no samples of the router to"
        " tell which; the incident's values are those of step 20, not of the router's last sample.")
    worded(document)


def test_stalled_weight_onsets_cut_to_ten_say_so_and_the_later_onsets_fact_says_what_it_counts():
    names = [f"p{n}" for n in range(15)]
    rows = [cases.row(s, batch=False, grad_norm=1.0, grad_norms={name: 0.5 for name in names}, lr=[1e-3],
                      weights_unchanged=[name for n, name in enumerate(names) if s >= 3 + n], weight_dtypes={"float32": 15},
                      optimizer_ownership={"state": "known", "unheld": [], "unheld_count": 0}) for s in range(30)]
    evidence = tq.build_evidence(rows)
    guidance, incident = one(evidence, "stalled_weights")
    assert (len(incident["onsets"]), incident["onsets_omitted"]) == (15, 0)
    onsets = measured(guidance)["onsets"]
    assert len(onsets["value"]) == 10 and onsets["note"].endswith(" Only 10 of 15 are listed under onsets.")
    labels = {fact["source_field"]: fact["label"] for fact in guidance["observed"]["facts"]}
    assert labels["onsets_omitted"] == "later onsets the incident does not hold"
    worded(evidence)


def test_a_list_inside_a_fact_or_a_measurement_cut_to_ten_says_so_with_its_path():
    evidence = model.COMPLETE["replica_activation_mismatch"]()
    (incident,) = evidence["run_incidents"]
    wide = {**incident, "attribution": {"verdict": "attributed", "outliers": list(range(1, 13))}}
    guidance = guide._incident_guidance(wide, evidence, sanitize=str)
    assert len(facts(guidance)["attribution"]["outliers"]) == 10
    assert "Only 10 of 12 are listed under attribution.outliers." in guidance["incomplete_evidence_notes"]
    worded(evidence, wide)
    frozen = model.COMPLETE["frozen_weights_changed"]()
    coverage = frozen["kind_checks"]["frozen_weights_changed"]["coverage"]
    coverage.update({f"extra_{n}": n for n in range(12 - len(coverage))})
    assert len(coverage) == 12
    guidance, _ = one(frozen, "frozen_weights_changed")
    entry = measured(guidance)["kind_checks.frozen_weights_changed.coverage"]
    assert len(entry["value"]) == 10 and entry["note"].endswith(
        " Only 10 of 12 are listed under kind_checks.frozen_weights_changed.coverage.")
    worded(frozen)


def test_a_batch_plan_that_counted_no_update_is_not_read_as_zero_padded_positions():
    evidence = model.COMPLETE["dead_activations"]()
    evidence["batch_plan"] = {"observed": {"tokens": {"input": 0, "padding": 0, "supervised": 0, "updates_counted": 0,
                                                      "updates_not_counted": 40}}}
    guidance, _ = one(evidence, "dead_activations")
    assert measured(guidance)["counts of padded or masked positions"]["note"] == (
        "The incident and this evidence carry no count of padded or masked positions for the module's inputs.")
    assert guidance["cannot_conclude"][-1] == (
        "Padding is not excluded: no count of padded or masked positions is in this evidence.")
    evidence["batch_plan"]["observed"]["tokens"]["updates_counted"] = 40
    counted, _ = one(evidence, "dead_activations")
    assert ", 0, is a total over the updates it counted" in measured(counted)["counts of padded or masked positions"]["note"]
    worded(evidence)


def stalled_together(count):
    """`count` parameters with a gradient that all stall at the same weight check."""
    names = [f"p{n}" for n in range(count)]
    return [cases.row(s, batch=False, grad_norm=1.0, grad_norms={name: 0.5 for name in names}, lr=[1e-3],
                      weights_unchanged=names if s >= 3 else [], weight_dtypes={"float32": count},
                      optimizer_ownership={"state": "known", "unheld": [], "unheld_count": 0}) for s in range(12)]


def test_no_cut_mark_is_said_of_a_place_the_measurement_does_not_show():
    evidence = tq.build_evidence(stalled_together(15))
    guidance, incident = one(evidence, "stalled_weights")
    (onset,) = incident["onsets"]
    assert len(onset["parameters"]) == 15 and onset["stalled"] == 15
    shown = measured(guidance)["onsets"]
    assert shown["value"] == [{"step": onset["step"], "stalled": 15, "trained_before": onset["trained_before"]}]
    assert "Only" not in shown["note"] and "onsets.0" not in text_of(guidance)
    worded(evidence)


def test_a_list_of_exactly_ten_gets_no_mark_and_one_of_eleven_shown_nested_is_marked_at_its_path():
    evidence = tq.build_evidence(model.stalled_records())
    check = evidence["kind_checks"]["stalled_weights"]
    for count, said in ((10, None), (11, "Only 10 of 11")):
        names = [f"layer.{n}.weight" for n in range(count)]
        check["parameters_not_judged"] = names
        check["below_precision"] = {"state": "known", "parameters": names, "count": count}
        guidance, _ = one(evidence, "stalled_weights")
        entry = measured(guidance)["kind_checks.stalled_weights"]
        assert len(entry["value"]["parameters_not_judged"]) == len(entry["value"]["below_precision"]["parameters"]) == 10
        if said is None:
            assert "Only" not in entry["note"], count
        else:
            assert entry["note"].endswith(" Only 10 of 11 are listed under below_precision.parameters. Only 10 of 11 are"
                                          " listed under parameters_not_judged.")
        for shown, place in re.findall(r"Only (\d+) of \d+ are listed under (\S+?)\.(?= |$)", entry["note"]):
            found = entry["value"]
            for part in place.split("."):
                found = found[part]
            assert len(found) == int(shown), place
        worded(evidence)
    replica = model.COMPLETE["replica_activation_mismatch"]()
    (incident,) = replica["run_incidents"]
    for count in (10, 11):
        wide = {**incident, "attribution": {"verdict": "attributed", "outliers": list(range(1, count + 1))}}
        guidance = guide._incident_guidance(wide, replica, sanitize=str)
        assert len(facts(guidance)["attribution"]["outliers"]) == 10
        said = [note for note in guidance["incomplete_evidence_notes"] if "attribution.outliers" in note]
        assert said == ([] if count == 10 else ["Only 10 of 11 are listed under attribution.outliers."]), count
    ten = [f"block.{n}" for n in range(10)]
    guidance = guide._incident_guidance({**incident, "blocks": ten}, replica, sanitize=str)
    assert guidance["location"]["entities"]["modules"] == ten
    assert not [note for note in guidance["incomplete_evidence_notes"] if "location.entities" in note]
    check["below_precision"] = {"state": "known", "by": {"group": {"names": [f"x{n}" for n in range(11)]}}}
    check["parameters_not_judged"] = []
    guidance, _ = one(evidence, "stalled_weights")
    entry = measured(guidance)["kind_checks.stalled_weights"]
    assert isinstance(entry["value"]["below_precision"]["by"]["group"], str) and "Only" not in entry["note"]


def frozen_later(count):
    """A frozen-parameter check on every step: head.weight changes at step 3, and `count` other declared-frozen
    tensors first change at the later check of step 6."""
    names = [f"enc.{n}.weight" for n in range(count)]
    rows = []
    for s in range(10):
        entry = {"v": 1, "method": "sampled_positions", "samples": 64, "watched": count + 1,
                 "compared": count + 1 if s else 0, "baselined": 0 if s else count + 1, "changed": 0, "positions": 128,
                 "elements": 4096}
        changed = ["head.weight"] if s == 3 else names if s == 6 else []
        if changed:
            entry.update(changed=len(changed), parameters={name: {
                "since": 0, "positions_changed": 3, "positions_compared": 64, "norm_changed": True,
                "max_abs_diff": 0.001} for name in changed})
        rows.append(cases.row(s, batch=False, grad_norm=1.0, frozen_weights=entry))
    return rows


def resolved(value, place):
    for part in place.split("."):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def test_a_list_inside_an_entry_of_a_list_of_objects_is_marked_at_eleven_and_not_at_ten_in_model_guidance():
    for count in (10, 11):
        evidence = tq.build_evidence(frozen_later(count))
        guidance, incident = one(evidence, "frozen_weights_changed")
        (later,) = incident["later"]
        assert (later["step"], len(later["parameters"])) == (6, count)
        assert len(facts(guidance)["later"][0]["parameters"]) == 10
        said = [note for note in guidance["incomplete_evidence_notes"] if note.startswith("Only")]
        assert said == ([] if count == 10 else ["Only 10 of 11 are listed under later.0.parameters."]), count
        assert len(resolved(facts(guidance)["later"], "0.parameters")) == 10
        assert len(resolved(incident["later"], "0.parameters")) == count
        worded(evidence)


def test_a_list_inside_an_entry_of_a_list_of_objects_is_marked_at_eleven_and_not_at_ten_in_router_guidance():
    evidence = model.COMPLETE["starved_experts"]()
    (incident,) = [hit for hit in incidents_of(evidence) if hit["kind"] == "starved_experts"]
    for count in (10, 11):
        shares = [0.001 * n for n in range(count)]
        wide = {**incident, "experts": [{**incident["experts"][0], "shares": shares}, *incident["experts"][1:]]}
        guidance = guide._incident_guidance(wide, evidence, sanitize=str)
        assert len(facts(guidance)["experts"][0]["shares"]) == 10
        said = [note for note in guidance["incomplete_evidence_notes"] if note.startswith("Only")]
        assert said == ([] if count == 10 else ["Only 10 of 11 are listed under experts.0.shares."]), count
        assert len(resolved(facts(guidance)["experts"], "0.shares")) == 10
        assert len(resolved(wide["experts"], "0.shares")) == count
        worded(evidence, wide)
