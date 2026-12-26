"""Guidance for the three distributed kinds and the ten system, liveness and external kinds, on evidence the
detectors, the judge and the readers made (`_guidance_system_cases`).

Each expected number is worked out here from the planted constants, not read back from the guidance or the detector.
A value is held to the rank, the run, the server or the external reader it belongs to."""

import copy
import json
import re
import statistics

import pytest

import _guidance_cases as base
import _guidance_system_cases as cases
from _guidance_cases import authored, contract_problems, marked, wording_problems
from tensorquill import build_evidence, kind_support
from tensorquill import evidence_guidance as guide
from tensorquill import evidence_guidance_distributed, evidence_guidance_system

DISTRIBUTED = ("replica_drift", "collective_hang", "collective_desync")
SYSTEM = ("memory_growth", "memory_pressure", "allocator_retries", "memory_imbalance", "hardware_errors",
          "gpu_throttled", "input_starvation", "job_stalled", "rank_silent", "traincheck_violation")
STALLS = ("job_stalled", "rank_silent")
EXTERNAL = ("collective_hang", "collective_desync", "traincheck_violation")
UNTESTED = "Rule proven: not yet tried on a planted failure."
CPU_ONLY = "Rule proven: caught a planted failure on CPU only."
ANALYZER = "torch.distributed.flight_recorder.components.builder"
ASSESSMENTS = {
    "suspected_hang": "a stopped rank is still connected and no lost rank stands for the stop; a long pause for an"
                      " evaluation, a save or a compilation reads the same.",
    "lost_connection": "the stream of every stopped rank dropped and did not return, or the whole job stopped and at"
                       " least one stream did.",
    "ranks_never_connected": "no connected rank is stopped: ranks the server expected never opened a stream.",
    "confirmed_hang": "the reader found a stuck collective in complete Flight Recorder dumps that are not older than"
                      " the last record, and put this label in place of the status's own.",
}
EPISODE = ("Nothing in the incident says which stall episode it belongs to: this reading is identified by its kind,"
           " its step, each stopped rank's rank, attempt and last_step, and written_at_ms; a later reading with another"
           " kind or step can be of the same stall.")


def incidents(evidence):
    return (evidence["incidents"] if "incidents" in evidence
            else [group["incident"] for group in evidence["incident_groups"]] + evidence["run_incidents"])


def one(evidence, kind, sanitize=str):
    """The guidance and the incident of the only incident of `kind` in a document."""
    (index, incident), = [(i, hit) for i, hit in enumerate(incidents(evidence)) if hit["kind"] == kind]
    guidance = guide._read_guidance(evidence, sanitize=sanitize)[index]
    assert contract_problems(guidance) == [], kind
    assert wording_problems(guide._read_guidance(evidence, sanitize=marked)[index]) == [], kind
    return guidance, incident


def case(table, name, sanitize=str):
    return one(getattr(cases, table)[name](), name.partition(" ")[0], sanitize)


def facts(guidance):
    return {fact["source_field"]: fact["value"] for fact in guidance["observed"]["facts"]}


def measured(guidance):
    return {entry["name"]: entry for entry in guidance["supporting_measurements"]}


def when(guidance):
    timing = guidance["timing"]
    return timing["first_affected_step"], timing["detected_at_step"], timing["through_step"], timing["lag_kind"]


def notes(guidance):
    return guidance["incomplete_evidence_notes"]


def own_words(guidance, *left_out):
    """What this package wrote in a guidance made with `marked`, without the elements named."""
    return " ".join(authored(text) for path, text in base.strings({k: v for k, v in guidance.items() if k not in left_out}))


def test_each_of_the_thirteen_forms_has_a_complete_and_an_incomplete_case_from_the_real_code():
    distributed, system = {(kind, None) for kind in DISTRIBUTED}, {(kind, None) for kind in SYSTEM}
    assert set(evidence_guidance_distributed._FORMS) == set(evidence_guidance_distributed._HYPOTHESES) == distributed
    assert set(evidence_guidance_system._FORMS) == set(evidence_guidance_system._HYPOTHESES) == system
    assert len(distributed) == 3 and len(system) == 10 and (distributed | system) <= set(guide._FORMS)
    assert set(cases.COMPLETE) == set(cases.INCOMPLETE) == set(DISTRIBUTED + SYSTEM)
    steps = {
        "replica_drift": cases.DRIFT_STEP, "collective_hang": cases.LAST, "collective_desync": cases.LAST,
        "memory_growth": cases.GROWTH_STEP, "memory_pressure": cases.PRESSURE_STEP, "allocator_retries": cases.RETRY_STEP,
        # Each rank's four records end at step 3, and the incident's step is the highest step of the readings.
        "memory_imbalance": 3, "hardware_errors": cases.ECC_STEP, "gpu_throttled": cases.THROTTLE_STEP,
        # The median of twenty shares is the slow one from the eleventh slow record on.
        "input_starvation": cases.STARVE_FROM + 10,
        # A stalled job is dated at the highest last step, a silent rank at the lowest among the stopped ranks.
        "job_stalled": max(cases.STALL_STEPS.values()), "rank_silent": cases.STALL_STEPS[1],
        "traincheck_violation": cases.TRAINCHECK_FIRST}
    scopes = {**dict.fromkeys(DISTRIBUTED + SYSTEM, "rank"), **dict.fromkeys(EXTERNAL, "external"),
              **dict.fromkeys(STALLS, "run_liveness"), "memory_imbalance": "cross_rank"}
    for name in DISTRIBUTED + SYSTEM:
        whole, incident = case("COMPLETE", name)
        partial, other = case("INCOMPLETE", name)
        for guidance, hit in ((whole, incident), (partial, other)):
            assert guidance["guidance_status"] == "known" and guidance["location"]["step"] == hit["step"]
            assert guidance["location"]["microbatch"]["status"] == "not_applicable", name
            assert 3 <= len(guidance["hypotheses"]["items"]) <= 4
        assert incident["step"] == steps[name], name
        assert whole["location"]["scope"] == scopes[name], name
        assert notes(whole) == [], name
        assert whole["coverage_limits"]["kind_check_state"] == "checked", name
        assert notes(partial), name
    # The incomplete replica case is the comparison of the ranks' observations, which is the run's.
    assert case("INCOMPLETE", "replica_drift")[0]["location"]["scope"] == "cross_rank"


def test_a_replica_drift_of_one_rank_names_no_group_and_one_from_observations_names_launch_and_group():
    local, incident = case("COMPLETE", "replica_drift")
    spreads = dict(zip(("norm_spread", "sum_spread", "projection_spread"), cases.DRIFT_SPREAD))
    assert facts(local)["parameters"] == {"w": spreads} and facts(local)["tolerance"] == 1e-6
    assert not {"launch", "group", "source"} & set(facts(local))
    assert (local["location"]["scope"], local["location"]["rank"], local["location"]["ranks"]) == ("rank", 0, [0])
    assert local["location"]["entities"]["parameters"] == ["w"] and local["location"]["entities"]["replica_group"] == []
    assert when(local) == (None, cases.DRIFT_STEP, None, "periodic_sample")
    assert "The incident names no group, no launch and no rank's own value: which replica differs is not shown." in (
        local["cannot_conclude"])
    # A rank judged with its own tolerance is told that one, not the default.
    loose = [0.5 * value for value in cases.DRIFT_SPREAD]
    own, _ = one(build_evidence(cases.spread_records(loose), drift_tolerance=1e-4), "replica_drift")
    assert "tolerance 0.0001" in own["observed"]["summary"] and "1e-06" not in json.dumps(own)

    across, hit = case("VARIANTS", "replica_drift from the ranks' observations")
    assert hit["source"] == "replica" and "ranks" not in hit
    place = across["location"]
    assert (place["scope"], place["rank"], place["ranks"], place["attempt"]) == ("cross_rank", None, [0, 1], None)
    assert place["entities"]["replica_group"] == ["0", "1"] and place["entities"]["parameters"] == ["w"]
    assert (facts(across)["launch"], facts(across)["group"], facts(across)["source"]) == ("L1", [0, 1], "replica")
    assert facts(across)["attribution"] == hit["attribution"] and hit["attribution"][0]["step"] == hit["step"]
    assert when(across) == (None, cases.OBSERVED_DRIFT_STEP, None, "cross_rank_join")
    assert across["observed"]["summary"].startswith(
        f"At step {cases.OBSERVED_DRIFT_STEP} of launch L1, the fingerprints the ranks of group 0, 1 recorded")
    gapped, _ = case("INCOMPLETE", "replica_drift")
    assert (f"Step {cases.OBSERVED_GAP_STEP} of launch L1, group 0, 1 was not compared (insufficient, missing rank(s)"
            " 1).") in notes(gapped)
    assert not any("was not compared" in note for note in notes(across))


def test_a_parameter_that_is_not_listed_is_not_called_equal():
    unlisted = ("A parameter that is not listed was within the tolerance or its entry could not be read: the incident"
                " does not tell the two apart.")
    rows = cases.spread_records()
    for record in rows:
        record["replica_spread"]["b"] = "garbled"
    for evidence in (cases.COMPLETE["replica_drift"](), build_evidence(rows)):
        guidance, incident = one(evidence, "replica_drift", marked)
        assert list(incident["parameters"]) == ["w"] and unlisted in guidance["cannot_conclude"]
        assert not re.search(r"\b(equal|agree|within the tolerance)\b", own_words(guidance, "cannot_conclude", "hypotheses"))


def test_a_stuck_collective_is_an_external_report_dated_by_no_step_of_its_own():
    for kind in ("collective_hang", "collective_desync"):
        guidance, incident = case("COMPLETE", kind)
        place = guidance["location"]
        assert (place["scope"], place["rank"], place["attempt"], place["ranks"]) == ("external", None, None, [0, 1])
        assert when(guidance) == (None, None, None, "external_snapshot")
        assert guidance["observed"]["summary"].startswith("PyTorch's Flight Recorder analyzer, over the dumps of ranks 0, 1,")
        assert f"step {cases.LAST} is the last step TensorQuill had recorded" in guidance["timing"]["interval_note"]
        assert "No step record of this run was read for this incident; its step is not when the collective stuck." in (
            guidance["cannot_conclude"])
        found = facts(guidance)
        assert (found["collective"], found["collective_seq_id"], found["group.desc"], found["buffer_start"]) == (
            "all_reduce", 2, "0:default_pg", 1)
        assert measured(guidance)["evidence.flight_recorder"]["value"]["problem_count"] == 1
        assert f"which it lists as a {kind.rpartition('_')[2]}: " in guidance["observed"]["summary"]
    desync, _ = case("COMPLETE", "collective_desync", marked)
    assert facts(desync)["mismatch"] == marked(cases.MISMATCH)
    assert "culprit" not in own_words(desync).lower()


def test_ranks_without_a_dump_are_kept_apart_from_ranks_that_did_not_enter():
    whole, _ = case("COMPLETE", "collective_hang")
    assert "of the expected ranks 0, 1, rank(s) 1 dumped and did not enter it." in whole["observed"]["summary"]
    for kind in ("collective_hang", "collective_desync"):
        partial, incident = case("INCOMPLETE", kind)
        assert incident["missing_ranks"] == [] and incident["all_ranks_entered"] is None
        assert partial["location"]["ranks"] == [0, 1, 2]
        assert ("Rank(s) 2 of the expected ranks have no dump: whether they entered the collective is not known, and"
                " nothing else is known of them.") in notes(partial)
        assert "did not enter" not in json.dumps(partial)
        assert (facts(partial)["dumped_ranks"], facts(partial)["expected_ranks"]) == ([0, 1], [0, 1, 2])


def test_memory_forms_show_the_readings_of_their_own_rank_and_fill_in_no_unread_one():
    growth, _ = case("COMPLETE", "memory_growth")
    first, last = (4 + cases.GROWTH_FIRST) * cases.GIB, (4 + cases.GROWTH_STEP) * cases.GIB
    found = facts(growth)
    assert (found["allocated_first"], found["allocated"], found["first_step"]) == (first, last, cases.GROWTH_FIRST)
    assert found["bytes_per_step"] == (last - first) / (cases.GROWTH_STEP - cases.GROWTH_FIRST)
    assert found["steps_to_total"] == (cases.GROWTH_TOTAL - last) / cases.GIB
    assert when(growth) == (None, cases.GROWTH_STEP, None, "sliding_window")
    assert f"step {cases.GROWTH_FIRST} is the oldest reading of the window and not an onset" in growth["timing"]["interval_note"]
    # The rank's latest reading is shown at its own step, which is not the incident's.
    assert measured(growth)["evidence.memory"]["step"] == 7 and measured(growth)["evidence.memory"]["status"] == "present"
    unread, incident = case("INCOMPLETE", "memory_growth")
    assert incident["total"] is None and facts(unread)["steps_to_total"] is None
    assert "The device's total memory was not read with these readings, so no count of steps to it is given." in notes(unread)

    pressure, _ = case("COMPLETE", "memory_pressure")
    assert facts(pressure)["fraction"] == cases.PRESSURE_RESERVED / cases.PRESSURE_TOTAL
    assert facts(pressure)["allocated"] == cases.PRESSURE_ALLOCATED and "0.95" in pressure["timing"]["lag_basis"]
    assert when(pressure) == (cases.PRESSURE_STEP, cases.PRESSURE_STEP, None, "immediate")
    partial, _ = case("INCOMPLETE", "memory_pressure")
    assert ("allocated was not read with this reading: what part of the reserved memory held tensors is not shown."
            ) in notes(partial)

    retries, _ = case("COMPLETE", "allocator_retries")
    assert (facts(retries)["alloc_retries"], facts(retries)["ooms"]) == (cases.RETRIES, 0)
    assert when(retries) == (None, cases.RETRY_STEP, None, "periodic_sample")
    partial, incident = case("INCOMPLETE", "allocator_retries")
    assert incident["ooms"] is None and "ooms was not read: that is not a count of zero." in notes(partial)

    # In an all-ranks document each rank's incident keeps its own rank and reads no other rank's block.
    quiet = cases.system_records(lambda step: cases.cuda(cases.GIB))
    both = cases.combine_rank_evidence({0: build_evidence(quiet), 1: build_evidence(
        [dict(record, rank=1) for record in cases.growth_records()])})
    apart, _ = one(both, "memory_growth")
    assert (apart["location"]["rank"], apart["location"]["ranks"]) == (1, [1]) and facts(apart)["allocated"] == last
    assert measured(apart)["evidence.memory"]["status"] == "missing"


def test_memory_imbalance_names_the_compared_ranks_and_the_ranks_left_out():
    guidance, incident = case("COMPLETE", "memory_imbalance")
    peaks = {rank: gib * cases.GIB for rank, gib in cases.PEAKS_GIB.items()}
    assert {rank: facts(guidance)[f"peak_allocated.{rank}"] for rank in peaks} == peaks
    assert facts(guidance)["median_peak_allocated"] == statistics.median(peaks.values())
    assert (guidance["location"]["scope"], guidance["location"]["ranks"]) == ("cross_rank", [2])
    assert guidance["observed"]["summary"].startswith("Across the compared ranks 0, 1, 2, 3, the peak allocated memory of rank(s) 2")
    assert when(guidance) == (None, None, None, "cross_rank_join")
    partial, _ = case("INCOMPLETE", "memory_imbalance")
    assert "Rank(s) 3 had no reading: they are in neither the median nor the list." in notes(partial)
    assert "peak_allocated.3" not in facts(partial)
    absent, _ = case("VARIANTS", "memory_imbalance with a rank that has no evidence")
    assert "The median is of the ranks compared; it can move when rank(s) 3 are read." in notes(absent)
    assert absent["coverage_limits"]["missing_ranks"] == [3]


def test_an_empty_xid_list_is_not_called_no_xid_when_it_could_not_be_read():
    read, incident = case("COMPLETE", "hardware_errors")
    assert incident["xid"] == [] and "The incident lists no Xid event." in read["observed"]["summary"]
    assert "rose to 1 from 0, its first reading of the attempt" in read["observed"]["summary"]
    assert when(read) == (None, cases.ECC_STEP, None, "periodic_sample")
    unread, other = case("INCOMPLETE", "hardware_errors")
    assert other["xid"] == []
    assert "The Xid events could not be read (not supported): the empty list is not a reading of none." in notes(unread)
    assert "The incident lists no Xid event." not in unread["observed"]["summary"]
    event, hit = case("VARIANTS", "hardware_errors of an Xid event")
    assert facts(event)["xid"] == [cases.XID] and f"lists Xid event(s) {cases.XID}" in event["observed"]["summary"]
    assert hit["ecc_uncorrected"] is None
    assert "The count of uncorrected ECC errors could not be read (not supported): no count is given." in notes(event)


def test_a_hardware_form_asserts_no_hardware_fault():
    asserted = re.compile(r"\b(hardware|fault\w*|fail\w*|defect\w*|damag\w*|broken|overheat\w*|degrad\w*|dying)\b", re.I)
    counted = ("With the record of step 4 the count of uncorrected ECC errors rose to 1 from 0, its first reading of the"
               " attempt.")
    clocks = ("With the record of step 7 the device gave the clock reasons \u27e6hw_thermal\u27e7, \u27e6gpu_idle\u27e7;"
              " of them \u27e6hw_thermal\u27e7 are among those the rule reports.")
    summaries = {("COMPLETE", "hardware_errors"): "The incident lists no Xid event. " + counted,
                 ("INCOMPLETE", "hardware_errors"): counted,
                 ("VARIANTS", "hardware_errors of an Xid event"): f"The record of step 6 lists Xid event(s) {cases.XID}.",
                 ("COMPLETE", "gpu_throttled"): clocks + " Read with it: temperature_c 91, sm_clock_mhz 900, power_w 250,"
                                                         " power_limit_w 300.",
                 ("INCOMPLETE", "gpu_throttled"): clocks}
    seen = 0
    for table in ("COMPLETE", "INCOMPLETE", "VARIANTS"):
        for name in getattr(cases, table):
            if name.partition(" ")[0] in ("hardware_errors", "gpu_throttled"):
                guidance, _ = case(table, name, marked)
                assert not asserted.search(own_words(guidance, "hypotheses", "cannot_conclude")), name
                assert guidance["observed"]["summary"] == summaries[table, name], name
                seen += 1
    assert seen == 5
    guidance, _ = case("COMPLETE", "hardware_errors")
    assert guidance["cannot_conclude"][0] == (
        "The readings do not show a hardware fault: an Xid event is also written for a fault of the software that uses"
        " the device.")
    throttled, _ = case("COMPLETE", "gpu_throttled")
    assert facts(throttled) == {"reasons": ["hw_thermal", "gpu_idle"], **cases.THROTTLE}
    assert "of them hw_thermal are among those the rule reports" in throttled["observed"]["summary"]
    assert throttled["observed"]["summary"].endswith(
        " Read with it: temperature_c 91, sm_clock_mhz 900, power_w 250, power_limit_w 300.")
    unread, _ = case("INCOMPLETE", "gpu_throttled")
    assert unread["observed"]["summary"].endswith("are among those the rule reports.")
    assert ("temperature_c, sm_clock_mhz, power_w, power_limit_w were not read with this record: no value is given"
            " for them.") in notes(unread)


def test_input_starvation_names_its_rule_and_the_window_its_baseline_is_of():
    share, incident = case("COMPLETE", "input_starvation")
    assert incident["rule"] == "share" and facts(share)["median_share"] == cases.WAIT_SLOW
    assert "was 0.4, at or over the limit of 0.3 (rule share)" in share["observed"]["summary"]
    assert when(share) == (None, cases.STARVE_FROM + 10, None, "sliding_window")
    rise, other = case("VARIANTS", "input_starvation by a rise")
    assert other["rule"] == "rise" and facts(rise)["baseline_share"] == cases.WAIT_BEFORE
    assert ("was 0.27, which is 0.2 or more above 0.05, the median of the attempt's first full window (rule rise)"
            ) in rise["observed"]["summary"]
    assert "0.3" not in rise["observed"]["summary"]


def test_each_of_the_four_assessments_gets_its_own_sentence_and_the_label_as_written():
    made = {"suspected_hang": ("COMPLETE", "job_stalled"), "lost_connection": ("INCOMPLETE", "rank_silent"),
            "ranks_never_connected": ("VARIANTS", "rank_silent with ranks that never connected"),
            "confirmed_hang": ("VARIANTS", "job_stalled beside a stuck collective")}
    for label, (table, name) in made.items():
        guidance, incident = case(table, name, marked)
        assert incident["assessment"] == label and facts(guidance)["assessment"] == marked(label)
        assert f"The assessment is {marked(label)}: {ASSESSMENTS[label]}" in guidance["observed"]["summary"]
        assert label not in own_words(guidance)
        assert sum(sentence in guidance["observed"]["summary"] for sentence in ASSESSMENTS.values()) == 1
    corroborated, incident = case("VARIANTS", "job_stalled beside a stuck collective")
    assert incident["corroborated_by"] == "collective_hang" and facts(corroborated)["corroborated_by"] == "collective_hang"
    whole, incident = case("VARIANTS", "job_stalled of a job whose streams dropped")
    assert incident["assessment"] == "lost_connection" and facts(whole)["lost_ranks"] == [0]
    evidence = cases.COMPLETE["job_stalled"]()
    evidence["incidents"][0]["assessment"] = "later_label"
    later, _ = one(evidence, "job_stalled")
    assert "The assessment is later_label: this version has no sentence for it." in later["observed"]["summary"]
    assert "The assessment later_label is not one this version knows; it is shown as written." in notes(later)


def test_silence_thresholds_are_the_status_s_and_never_a_default():
    said = "silent_floor_seconds reads {floor} and critical_seconds reads {critical}"
    for name in STALLS:
        guidance, incident = case("COMPLETE", name)
        assert (facts(guidance)["silent_floor_seconds"], facts(guidance)["critical_seconds"]) == (cases.FLOOR, cases.CRITICAL)
        assert said.format(floor="120", critical="600") in guidance["timing"]["lag_basis"]
        assert not re.search(r"\b(300|900)\b", json.dumps(guidance))
        assert "a rank's own thresholds can be longer and are not carried" in guidance["timing"]["lag_basis"]
    other, _ = one(cases.stall_evidence(cases.stalled_status(silent_floor_seconds=45.0, critical_seconds=75.0)), "job_stalled")
    assert said.format(floor="45", critical="75") in other["timing"]["lag_basis"]
    found = cases.stalled_status()
    del found["silent_floor_seconds"], found["critical_seconds"]
    bare, incident = one(cases.stall_evidence(found), "job_stalled")
    assert incident["silent_floor_seconds"] is None
    assert said.format(floor="not recorded", critical="not recorded") in bare["timing"]["lag_basis"]
    assert not re.search(r"\b(300|900)\b", json.dumps(bare))


def test_missing_lost_stopped_and_capture_stopped_ranks_are_four_sets():
    guidance, incident = case("INCOMPLETE", "rank_silent")
    found = facts(guidance)
    assert (found["missing_ranks"], found["lost_ranks"], found["world_size"]) == ([2], [1], 3)
    assert guidance["location"]["ranks"] == [1] and found["other_ranks.0.rank"] == 0
    assert found["ranks.0.capture_stopped"] == {"reason": "queue full", "seconds": 640.0, "step": cases.STALL_STEPS[1]}
    # The document's own lists are another matter: rank 2 is in neither, and rank 1 is the rank whose capture stopped.
    assert (guidance["coverage_limits"]["missing_ranks"], guidance["coverage_limits"]["stopped_ranks"]) == ([], [1])
    assert ("The server expected rank(s) 2 (world_size 3) and received no stream from them: they are in no value"
            " here.") in notes(guidance)
    assert (f"Rank 1's capture had stopped (reason queue full, capture_stopped.step {cases.STALL_STEPS[1]}): its"
            " silence does not show that its training stopped.") in notes(guidance)
    counted, _ = case("VARIANTS", "job_stalled with missing ranks that are counted and not listed")
    assert ("The server expected rank(s) 2, 3 and 5 more that the status counts and does not list (world_size 9) and"
            " received no stream from them: they are in no value here.") in notes(counted)
    never, incident = case("VARIANTS", "rank_silent with ranks that never connected")
    assert incident["ranks"] == [] and never["location"]["ranks"] == []
    assert never["observed"]["summary"].startswith("The server's status, written at")


def test_each_rank_s_quiet_time_and_stack_are_its_own():
    guidance, incident = case("COMPLETE", "job_stalled")
    found = facts(guidance)
    for index, rank in enumerate((0, 1)):
        assert found[f"ranks.{index}.rank"] == rank
        assert found[f"ranks.{index}.seconds_since_progress"] == cases.QUIET[rank]
        assert found[f"ranks.{index}.last_step"] == cases.STALL_STEPS[rank]
        assert found[f"stuck_at.{index}.rank"] == rank
        assert found[f"stuck_at.{index}.function"] == cases.FRAMES[rank][0]["function"]
        assert found[f"stuck_at.{index}.unchanged_seconds"] == cases.QUIET[rank] - 60.0
    assert "rank 0 (silent, last step 9, attempt 1, quiet for 700 s)" in guidance["observed"]["summary"]
    assert "rank 1 (silent, last step 8, attempt 1, quiet for 650 s)" in guidance["observed"]["summary"]
    assert guidance["location"]["ranks"] == [0, 1] and guidance["location"]["rank"] is None
    silent, _ = case("COMPLETE", "rank_silent")
    assert facts(silent)["other_ranks.0.last_step"] == cases.ACTIVE_STEP == facts(silent)["newest_step"]
    assert facts(silent)["ranks.0.last_step"] == cases.STALL_STEPS[1]
    assert "Not stopped: rank 0 (active, last step 30, attempt 1)." in silent["observed"]["summary"]
    assert "rank 1 (silent, last step 8, attempt 1, quiet for 650 s)" in silent["observed"]["summary"]


def test_a_stall_names_no_episode_and_no_rank_at_fault():
    timed = re.compile(r"\b(culprit|at fault|slow(est|er)? rank|straggler|stopped first|first to stop|held up|waits? for"
                       r" rank|guilty|offending)\b", re.I)
    seen = 0
    for table in ("COMPLETE", "INCOMPLETE", "VARIANTS"):
        for name in getattr(cases, table):
            kind = name.partition(" ")[0]
            if kind not in STALLS + ("collective_hang", "collective_desync"):
                continue
            guidance, incident = case(table, name, marked)
            assert not timed.search(own_words(guidance, "hypotheses")), name
            seen += 1
            if kind in STALLS:
                assert EPISODE in guidance["cannot_conclude"] and "episode" not in incident
                assert when(guidance) == (None, None, None, "watchdog_timeout")
                assert ("The stacks and the quiet times are each rank's own last report, taken at different moments:"
                        " they do not order the ranks in time.") in guidance["cannot_conclude"]
    assert seen == 12


def test_an_old_status_and_a_rank_without_a_stack_are_said():
    guidance, incident = case("INCOMPLETE", "job_stalled")
    assert [place["rank"] for place in incident["stuck_at"]] == [0]
    assert "Rank(s) 1 are stopped and the incident holds no stack of theirs: where they were is not shown." in notes(guidance)
    assert ("The status was old when this document was made (run_state reason status_old): the ranks may have moved"
            " on since.") in notes(guidance)
    assert facts(guidance)["written_at_ms"] == cases.OLD_STATUS_MS
    assert "stuck_at.1.rank" not in facts(guidance) and facts(guidance)["stuck_at.0.rank"] == 0
    fresh, _ = case("COMPLETE", "job_stalled")
    assert not any("old" in note or "no stack" in note for note in notes(fresh))
    assert measured(fresh)["evidence.watchdog"]["value"]["silent_floor_seconds"] == cases.FLOOR


def test_a_traincheck_step_is_called_its_own_count_and_a_fallback_step_is_said():
    guidance, incident = case("COMPLETE", "traincheck_violation")
    place = guidance["location"]
    assert (place["scope"], place["rank"], place["ranks"], place["attempt"]) == ("external", None, [], None)
    assert when(guidance) == (None, None, None, "external_snapshot")
    found = facts(guidance)
    assert (found["violations.0.first_step"], found["violations.0.last_step"], found["violations.0.occurrences"]) == (
        cases.TRAINCHECK_FIRST, cases.TRAINCHECK_LAST, cases.TRAINCHECK_TIMES)
    assert found["violations.0.display_name"] == cases.INVARIANT and found["source"] == incident["source"]
    assert guidance["observed"]["summary"].startswith("TrainCheck's results at ")
    assert guidance["observed"]["summary"].endswith(
        f"(APIContainRelation), {cases.TRAINCHECK_TIMES} time(s), from its step {cases.TRAINCHECK_FIRST} to its step"
        f" {cases.TRAINCHECK_LAST}.")
    assert incident["note"] in guidance["timing"]["interval_note"]
    assert "No step record of this run was read for this incident." in guidance["cannot_conclude"]
    stepless, other = case("INCOMPLETE", "traincheck_violation")
    assert other["step"] == cases.LAST and facts(stepless)["distinct_invariants_violated"] == 11
    assert (f"TrainCheck gave no step for any violation: step {cases.LAST} is the last step TensorQuill recorded, not"
            " a step of TrainCheck's.") in notes(stepless)
    assert "The incident lists at most 10 violations and lists 10: it does not say whether more were found." in notes(stepless)
    assert "violations.10.display_name" not in facts(stepless)
    assert stepless["observed"]["summary"].endswith("invariant 0 (APIContainRelation), 1 time(s), with no step given.")


def test_the_proof_words_follow_kind_support_for_every_kind(monkeypatch):
    words = {"untested": UNTESTED, "cpu": CPU_ONLY}
    assert kind_support.PROVEN_WORDS["untested"] == UNTESTED and kind_support.PROVEN_WORDS["cpu"] == CPU_ONLY
    assert {kind for kind in DISTRIBUTED + SYSTEM if kind_support.KIND_PROVEN[kind] == "untested"} == {
        "hardware_errors", "gpu_throttled"}
    for name in DISTRIBUTED + SYSTEM:
        for table in ("COMPLETE", "INCOMPLETE"):
            guidance, _ = case(table, name)
            tier = kind_support.KIND_PROVEN[name]
            assert guidance["coverage_limits"]["proven_tier"] == tier
            said = [line for line in guidance["cannot_conclude"] if line.startswith("Rule proven:")]
            assert said == ([words[tier]] if tier in words else []), name
    for name in ("hardware_errors", "gpu_throttled"):
        assert case("COMPLETE", name)[0]["cannot_conclude"][-1] == UNTESTED
    for tier in ("untested", "cpu", "gpu"):
        monkeypatch.setitem(kind_support.KIND_PROVEN, "memory_growth", tier)
        guidance, _ = case("COMPLETE", "memory_growth")
        assert guidance["coverage_limits"]["proven_tier"] == tier
        assert [line for line in guidance["cannot_conclude"] if line.startswith("Rule proven:")] == (
            [words[tier]] if tier in words else [])


CLOCKS = (" The status is dated by the server's clock in written_at_ms, and a stop by no step. The quiet times are"
          " intervals the server measured on its own clock up to that writing, and a stack's unchanged_seconds comes"
          " from the rank's own heartbeat.")


def unstepped(rank):
    return cases.entry(rank, "silent", last=None, severity="critical", quiet_seconds=cases.QUIET[rank])


def test_a_stall_s_step_is_called_what_its_own_entries_show_it_to_be():
    stalled, incident = case("COMPLETE", "job_stalled")
    assert stalled["timing"]["interval_note"] == (
        f"step {max(cases.STALL_STEPS.values())} is the highest last step the server had stored for a stopped rank when"
        " the status was written." + CLOCKS)
    silent, _ = case("COMPLETE", "rank_silent")
    assert silent["timing"]["interval_note"] == (
        f"step {cases.STALL_STEPS[1]} is the lowest last step the server had stored for a stopped rank when the status"
        " was written." + CLOCKS)
    for guidance in (stalled, silent):
        assert not any("gives no step" in note for note in notes(guidance))


def test_a_stall_with_no_stopped_rank_gives_its_step_as_a_connected_rank_s():
    guidance, incident = case("VARIANTS", "rank_silent with ranks that never connected")
    assert incident["ranks"] == [] and incident["step"] == cases.ACTIVE_STEP
    assert guidance["timing"]["interval_note"] == (
        f"No rank is stopped: step {cases.ACTIVE_STEP} is the highest last step the server had stored for a rank that"
        " is not stopped, and a rank that never connected has no step." + CLOCKS)
    assert "among the stopped ranks" not in json.dumps(guidance) and "for a stopped rank" not in json.dumps(guidance)
    assert (guidance["location"]["ranks"], guidance["location"]["step"]) == ([], cases.ACTIVE_STEP)


def test_a_stopped_rank_without_a_stored_step_is_not_given_a_peer_s_step():
    evidence = cases.run_evidence(cases.status([cases.entry(0), unstepped(1)], "degraded"))
    guidance, incident = one(evidence, "rank_silent")
    # The reader dates the incident at the active rank's step, the only stored one.
    assert incident["step"] == cases.ACTIVE_STEP and incident["ranks"][0]["last_step"] is None
    assert (guidance["location"]["ranks"], guidance["location"]["step"]) == ([1], None)
    assert guidance["timing"]["interval_note"] == (
        f"No stopped rank has a stored step: the incident's step {cases.ACTIVE_STEP} is the last step of a rank that is"
        " not stopped, and it is given for no stopped rank." + CLOCKS)
    assert (f"The incident's step {cases.ACTIVE_STEP} is the last step of a rank that is not stopped: this guidance"
            " gives no step for the incident's location.") in notes(guidance)
    assert "rank 1 (silent, last step not recorded, attempt 1, quiet for 650 s)" in guidance["observed"]["summary"]
    assert facts(guidance)["other_ranks.0.last_step"] == cases.ACTIVE_STEP


def test_a_stall_before_any_stored_step_does_not_call_the_default_a_stored_step():
    guidance, incident = one(cases.stall_evidence(cases.status([unstepped(0), unstepped(1)], "stalled")), "job_stalled")
    assert incident["step"] == 0 and all(held["last_step"] is None for held in incident["ranks"])
    assert (guidance["location"]["ranks"], guidance["location"]["step"]) == ([0, 1], None)
    assert guidance["timing"]["interval_note"] == (
        "No listed rank's entry carries the incident's step 0 (a rank that finished is not listed, and where no rank"
        " has a stored step the reader writes 0): it is given for no listed rank." + CLOCKS)
    assert ("The incident's step 0 is no stored step of a listed rank: this guidance gives no step for the incident's"
            " location.") in notes(guidance)
    assert not re.search(r"step 0 is (a|the) ", json.dumps(guidance))
    assert "given as no stored step" not in json.dumps(guidance)


def test_a_stalled_job_s_step_held_by_a_rank_that_is_not_stopped_is_called_that_rank_s():
    apart = cases.entry(2, "capture_stopped", last=40, quiet_seconds=700.0,
                        capture_stopped={"reason": "queue full", "seconds": 640.0, "step": 40})
    for held, ranks in (([cases.stopped(0)], [0]), ([cases.stopped(0), cases.stopped(1)], [0, 1])):
        guidance, incident = one(cases.stall_evidence(cases.status([*held, apart], "stalled")), "job_stalled")
        index = len(held)
        assert incident["step"] == 40 and incident["ranks"][index]["state"] == "capture_stopped"
        assert facts(guidance)[f"ranks.{index}.last_step"] == 40 and facts(guidance)["ranks.0.last_step"] == 9
        assert (guidance["location"]["ranks"], guidance["location"]["step"]) == (ranks, None)
        assert guidance["timing"]["interval_note"] == (
            "The incident's step 40 is the highest last step of a listed rank that is not stopped; the stopped ranks'"
            " own last steps are lower, and it is given for no stopped rank." + CLOCKS)
        assert ("The incident's step 40 is the last step of a rank that is not stopped: this guidance gives no step for"
                " the incident's location.") in notes(guidance)
        assert "No listed rank's entry" not in json.dumps(guidance) and "no stored step" not in json.dumps(guidance)
    # The reader dates a silent rank at the lowest step of the stopped ranks whenever one has a step, so it does not
    # write this shape for that kind; an incident that holds it all the same is read the same way.
    evidence = cases.COMPLETE["rank_silent"]()
    evidence["run_incidents"][0]["step"] = cases.ACTIVE_STEP
    silent, _ = one(evidence, "rank_silent")
    assert silent["location"]["step"] is None and silent["timing"]["interval_note"].startswith(
        f"The incident's step {cases.ACTIVE_STEP} is the highest last step of a listed rank that is not stopped; the"
        " stopped ranks' own last steps are lower, and it is given for no stopped rank.")


def crowd(count):
    """A stalled job of `count` ranks whose captures stopped together, each in a new attempt without a step."""
    return cases.status([cases.entry(rank, "silent", last=5, severity="critical", quiet_seconds=700.0,
                                     capture_stopped={"reason": "sink failed", "seconds": 640.0, "step": 5},
                                     attempt_without_steps=True) for rank in range(count)], "stalled")


def test_many_stopped_ranks_give_a_bounded_guidance():
    guidance, incident = one(cases.stall_evidence(crowd(128)), "job_stalled")
    assert len(incident["ranks"]) == 128 and guidance["location"]["ranks"] == list(range(128))
    found = notes(guidance)
    assert len([note for note in found if "'s capture had stopped (reason" in note]) == 10
    assert "118 more stopped rank(s) had a stopped capture and are not listed here." in found
    assert len([note for note in found if "began a new attempt and stored no step of it" in note]) == 10
    assert "118 more stopped rank(s) began a new attempt without a stored step and are not listed here." in found
    assert "rank 9 (silent, last step 5, attempt 1, quiet for 700 s) and 118 more." in guidance["observed"]["summary"]
    assert "rank 10 (" not in guidance["observed"]["summary"]
    # Ten entries of thirteen facts, eleven facts of the incident, twenty-two notes of the form and the shared ones:
    # the same whether 128 ranks stopped or 1,024, but for the location's list of rank numbers.
    assert len(found) <= 30 and len(guidance["observed"]["facts"]) <= 11 + 10 * 13
    size = len(json.dumps(guidance))
    more, _ = one(cases.stall_evidence(crowd(1024)), "job_stalled")
    assert size < 32_000 and len(json.dumps(more)) - size < 8 * (1024 - 128)
    few, _ = one(cases.stall_evidence(crowd(3)), "job_stalled")
    assert not any("more stopped rank(s)" in note for note in notes(few)) and " more." not in few["observed"]["summary"]

    rows = cases.observation_records()
    for record in rows:
        if "replica" in record:
            record["replica"]["params"] = {f"w{n:02d}": dict(record["replica"]["params"]["w"]) for n in range(13)}
    wide = cases.combine_rank_evidence({rank: build_evidence([x for x in rows if x["rank"] == rank]) for rank in (0, 1)},
                                       replica_records=rows)
    drift, hit = one(wide, "replica_drift")
    assert len(hit["attribution"]) == 13
    assert drift["observed"]["summary"].count("the comparison sets no rank apart") == 10
    assert drift["observed"]["summary"].endswith(" The comparison lists 3 more parameter(s) that are not shown here.")


def test_memory_imbalance_shows_the_high_rank_s_own_peak_before_the_cut():
    guidance, incident = one(cases.imbalance_evidence({**dict.fromkeys(range(11), 20), 11: 30}), "memory_imbalance")
    assert incident["ranks"] == [11] and len(incident["peak_allocated"]) == 12
    found = facts(guidance)
    assert found["peak_allocated.11"] == 30 * cases.GIB
    assert [name for name in found if name.startswith("peak_allocated.")] == [
        "peak_allocated.11", *(f"peak_allocated.{rank}" for rank in range(9))]
    assert ("peak_allocated holds 12 ranks; the peaks of rank(s) 11, which the incident names, and of the first 9"
            " others are listed.") in notes(guidance)
    assert not any(note.startswith("peak_allocated holds") for note in notes(case("COMPLETE", "memory_imbalance")[0]))


def test_an_external_report_or_a_status_in_a_combined_document_is_called_no_rank_s(tmp_path):
    found = cases.stalled_status()
    (tmp_path / "violations_summary.json").write_text(json.dumps({
        "first_violation_step": cases.TRAINCHECK_FIRST, "distinct_invariants_violated": 1,
        "violations": [{"display_name": cases.INVARIANT, "relation_type": "APIContainRelation",
                        "first_step": cases.TRAINCHECK_FIRST, "last_step": cases.TRAINCHECK_LAST,
                        "occurrences": cases.TRAINCHECK_TIMES}]}), encoding="utf-8")
    made = {
        "collective_hang": lambda rank: cases.collective_evidence("hang", rank=rank),
        "collective_desync": lambda rank: cases.collective_evidence("desync", rank=rank),
        "traincheck_violation": lambda rank: build_evidence(cases.quiet_records(rank), traincheck=tmp_path),
        "job_stalled": lambda rank: build_evidence(cases.quiet_records(rank), watchdog=found),
    }
    said = {"job_stalled": "The evidence of ranks 0, 1 each carries this reading of the server's status."}
    for kind, make in made.items():
        document = cases.combine_rank_evidence({rank: make(rank) for rank in (0, 1)})
        group, = [group for group in document["incident_groups"] if group["kind"] == kind]
        assert group["ranks"] == [0, 1]
        guidance, _ = one(document, kind)
        assert guidance["location"]["rank"] is None
        assert said.get(kind, "The evidence of ranks 0, 1 each carries this report.") in notes(guidance), kind
        assert not re.search(r"rank \d+'s\b|values and the batch", " ".join(notes(guidance))), kind
    # A rank's own incident in the same kind of document keeps the note that says whose values are shown.
    document = cases.combine_rank_evidence({rank: build_evidence(
        [dict(record, rank=rank) for record in cases.growth_records()]) for rank in (0, 1)})
    assert "Ranks 0, 1 show this incident; the values and the batch shown are rank 0's." in notes(
        one(document, "memory_growth")[0])


def test_a_traincheck_fallback_step_is_not_called_traincheck_s_count():
    own, incident = case("COMPLETE", "traincheck_violation")
    assert incident["note"] == "step is TrainCheck's own iteration count" and facts(own)["note"] == incident["note"]
    assert own["timing"]["interval_note"].startswith(f"The reader's note: {incident['note']}.")
    fallback, other = case("INCOMPLETE", "traincheck_violation")
    assert other["step"] == cases.LAST and other["note"] == incident["note"]
    assert fallback["timing"]["interval_note"] == (
        f"TrainCheck gave no step for any violation: step {cases.LAST} is the last step TensorQuill had recorded when"
        " the report was read, and no count of TrainCheck's.")
    assert "own iteration count" not in json.dumps(fallback) and "note" not in facts(fallback)
    assert fallback["location"]["step"] == cases.LAST
    evidence = cases.COMPLETE["traincheck_violation"]()
    del evidence["traincheck"]
    unknown, _ = one(evidence, "traincheck_violation")
    assert unknown["timing"]["interval_note"] == (
        f"The document holds no block of TrainCheck's summary: whether step {cases.TRAINCHECK_FIRST} is a count of"
        " TrainCheck's or the last step TensorQuill had recorded when the report was read is not shown.")
    assert "own iteration count" not in json.dumps(unknown)


NO_RANK_KEYS = ["9" * 5000, "-1", "+2", " 3", "3 ", "\u0663", "\u00b2", "", "07", "1e3", "1_0"]


def test_a_key_that_names_no_rank_is_left_out_and_never_raises():
    evidence = cases.COMPLETE["memory_imbalance"]()
    incident, = [hit for hit in incidents(evidence) if hit["kind"] == "memory_imbalance"]
    incident["peak_allocated"].update({key: 7 for key in NO_RANK_KEYS})
    guidance, _ = one(evidence, "memory_imbalance", marked)
    assert [name for name in facts(guidance) if name.startswith("peak_allocated.")] == [
        "peak_allocated.2", "peak_allocated.0", "peak_allocated.1", "peak_allocated.3"]
    assert guidance["observed"]["summary"].startswith("Across the compared ranks 0, 1, 2, 3, the peak")
    assert f"{len(NO_RANK_KEYS)} key(s) of peak_allocated name no rank and are left out." in notes(guidance)
    for key in NO_RANK_KEYS:
        for kind in DISTRIBUTED + SYSTEM:
            odd = {"kind": kind, "step": 3, "peak_allocated": {key: 1, "0": 2}, "parameters": {key: {"norm_spread": 1.0}},
                   "ranks": [{"rank": key, "state": "silent"}], "stuck_at": [{"rank": key}], "missing_ranks": [key],
                   "expected_ranks": [key], "dumped_ranks": [key], "group": [key], "lost_ranks": [key]}
            found = guide._incident_guidance(odd, {"unknown_ranks": [key]}, sanitize=marked)
            assert contract_problems(found) == [] and wording_problems(found) == [], (kind, key[:8])


ODD = {"step": "x", "ranks": 7, "parameters": 5, "tolerance": "tight", "source": 3, "launch": {}, "group": "g",
       "attribution": 4, "also": {}, "numerical_settings": [], "dumped_ranks": "all", "expected_ranks": 3,
       "missing_ranks": "none", "incomplete_dumps": "yes", "all_ranks_entered": [], "collective": 9, "type": [],
       "collective_seq_id": {}, "state": 4, "buffer_start": "0", "mismatch": 5, "problems": "many", "first_step": [],
       "allocated": "lots", "allocated_first": None, "bytes_per_step": "x", "total": [], "steps_to_total": {},
       "readings": "six", "reserved": {}, "fraction": "most", "alloc_retries": "1", "ooms": [], "xid": 79,
       "ecc_uncorrected": "1", "ecc_uncorrected_at_start": [], "reasons": "hw_thermal", "temperature_c": "hot",
       "rule": 3, "median_share": "x", "baseline_share": [], "window": "wide", "peak_allocated": [1, 2],
       "median_peak_allocated": "m", "assessment": 5, "severity": [], "written_at_ms": "now", "world_size": "big",
       "silent_floor_seconds": [], "critical_seconds": {}, "lost_ranks": 3, "stuck_at": {"rank": 0},
       "other_ranks": 4, "newest_step": "x", "capture_stopped": 3, "missing_ranks_omitted": "5", "violations": 7,
       "distinct_invariants_violated": "one", "note": 4, "corroborated_by": []}
ODD_LISTS = [{}, {"ranks": [3, "x", {"rank": "0", "state": 5, "capture_stopped": 4}, {"rank": 1, "state": "silent"}],
                  "stuck_at": [4, {"rank": []}, {"rank": 1, "caller": 3}], "other_ranks": [None, {"rank": {}}],
                  "violations": [3, {"display_name": 5, "first_step": "x"}], "peak_allocated": {"x": 1, "2": "big", 3: 4},
                  "parameters": {"w": 3, 4: {"norm_spread": "x"}}, "group": {"id": [], "desc": 4, "size": "x"},
                  "attribution": [3, {"step": []}], "xid": ["a", 1], "reasons": [3, "hw_thermal"],
                  "missing_ranks": [None, 2], "expected_ranks": ["0", 1], "dumped_ranks": [1, {}], "source": [3, "f"]},
             {"peak_allocated": dict.fromkeys(["9" * 5000, "-1", " 3", "\u0663", "\u00b2", "", "07"], 1)}]
ODD_DOCUMENTS = [{}, {"kind_checks": 5, "watchdog": 3, "flight_recorder": [], "traincheck": "t", "memory": 4,
                      "run_state": 3, "replica": 7, "unknown_ranks": 6, "not_checked": 8, "stopped_stacks": "s"},
                 {"kind_checks": {"memory_imbalance": {"ranks": 4}, "replica_drift": {"coverage": 3}}, "rank": "0",
                  "run_state": {"reasons": 4}, "traincheck": {"first_violation_step": "x"}, "incident_groups": [],
                  "not_checked": [{"check": "nvml", "metric": [], "kinds": 3, "reason": {}}, 4]},
                 {"kind_checks": {"memory_imbalance": {"ranks": {"unavailable": "all"}},
                                  "replica_drift": {"coverage": {"not_compared": [3, {"step": "x", "missing": 4}]}}},
                  "run_state": {"reasons": [3, {"code": []}]}, "flight_recorder": {"ignored_before_buffer_start": "x"},
                  "not_checked": [{"check": "nvml", "metric": "xid", "kinds": ["hardware_errors"], "reason": 5}]}]


@pytest.mark.parametrize("kind", DISTRIBUTED + SYSTEM)
def test_fields_of_the_wrong_type_never_raise_in_a_distributed_or_system_form(kind):
    for lists in ODD_LISTS:
        for document in ODD_DOCUMENTS:
            for more in ({}, {"source": "replica"}):
                incident = {"kind": kind, **ODD, **lists, **more}
                before = copy.deepcopy((incident, document))
                found = guide._incident_guidance(incident, document, sanitize=marked)
                assert (incident, document) == before
                assert contract_problems(found) == [] and wording_problems(found) == [], kind
                assert found["guidance_status"] == "known" and found["location"]["step"] is None
                assert json.loads(json.dumps(found, allow_nan=False)) == found


def test_text_from_a_run_reaches_these_forms_only_through_the_sanitizer():
    signed = "X-Amz-Signature=" + base.SECRET
    violations = [{"display_name": base.HOSTILE, "relation_type": base.HOSTILE, "first_step": 3, "last_step": 7,
                   "occurrences": 5}]
    external = cases.traincheck_evidence(violations, folder_name=signed)
    assert signed in external["incidents"][0]["source"][0]
    held = cases.stopped(0)
    held["phase"] = base.HOSTILE
    held["stack"]["threads"][0]["frames"][0].update(file="/job/" + base.SECRET + "/train.py", function=base.HOSTILE)
    stalled = cases.stall_evidence(cases.status([held, cases.stopped(1)], "stalled"))
    found = cases.analysis("desync", (0, 1))
    found["problem"]["mismatch"] = base.HOSTILE
    found["problem"]["group"]["desc"] = base.HOSTILE
    with cases.handed(found):
        desync = build_evidence(cases.quiet_records(), flight_recorder=".")
    rows = cases.spread_records()
    for record in rows:
        record["replica_spread"] = {base.HOSTILE: record["replica_spread"]["w"]}
    seen = 0
    for evidence, kind in ((external, "traincheck_violation"), (stalled, "job_stalled"), (desync, "collective_desync"),
                           (build_evidence(rows), "replica_drift")):
        guidance, incident = one(evidence, kind, marked)
        text = json.dumps(guidance, ensure_ascii=False)
        assert base.SECRET in json.dumps(incident) and "\u27e6" in text, kind
        assert base.SECRET not in text and "\u202e" not in text and "\x1b" not in text and "\n" not in text, kind
        assert "\u27e6\u27e6" not in text and text.count("\u27e6") == text.count("\u27e7")
        assert max(len(value) for _, value in base.strings(guidance)) < 2000
        seen += 1
    assert seen == 4
    source, = facts(one(external, "traincheck_violation", marked)[0])["source"]
    assert source.startswith("\u27e6") and "X-Amz-Signature=<redacted>" in source


def test_the_hand_written_analysis_is_what_pytorch_s_analyzer_gives_for_the_dumps(tmp_path):
    pytest.importorskip(ANALYZER, reason="PyTorch's Flight Recorder analyzer is in PyTorch 2.10 or later")
    from tensorquill.collectives import analyze_flight_recorder

    for kind in ("hang", "desync"):
        for world in ((0, 1), (0, 1, 2)):
            folder = tmp_path / f"{kind}-{len(world)}"
            folder.mkdir()
            cases.write_dumps(folder, kind, world)
            real, written = analyze_flight_recorder(folder), cases.analysis(kind, world)
            assert isinstance(real.pop("newest_dump_time"), float) and written.pop("newest_dump_time") == cases.DUMP_TIME
            assert real == written, (kind, world)


def test_uncompared_steps_the_document_left_out_are_counted_beside_those_it_lists():
    evidence = cases.INCOMPLETE["replica_drift"]()
    coverage = evidence["kind_checks"]["replica_drift"]["coverage"]
    assert len(coverage["not_compared"]) == 1 and "not_compared_omitted" not in coverage
    plain_notes = notes(one(copy.deepcopy(evidence), "replica_drift")[0])
    assert not any("leaves out" in note for note in plain_notes)
    coverage["not_compared_omitted"] = 75
    found = notes(one(evidence, "replica_drift")[0])
    assert (f"Step {cases.OBSERVED_GAP_STEP} of launch L1, group 0, 1 was not compared (insufficient, missing rank(s)"
            " 1).") in found
    assert ("The document leaves out 75 more step(s) that were not compared, whose launch and group it does not"
            " give.") in found
    assert len(found) == len(plain_notes) + 1


def test_the_flight_recorder_measurement_reads_the_keys_the_block_keeps():
    for kind in ("collective_hang", "collective_desync"):
        guidance, _ = case("COMPLETE", kind)
        evidence = cases.COMPLETE[kind]()
        held = evidence["flight_recorder"]
        shown = measured(guidance)["evidence.flight_recorder"]
        assert shown["value"] == held and None not in shown["value"].values()
        assert shown["note"] == "The analysis as this document keeps it."
    evidence = cases.COMPLETE["collective_hang"]()
    evidence["flight_recorder"]["dumped_ranks"] = list(range(12))
    wide, _ = one(evidence, "collective_hang")
    shown = measured(wide)["evidence.flight_recorder"]
    assert shown["value"]["dumped_ranks"] == list(range(10))
    assert shown["note"] == "The analysis as this document keeps it. The block lists 12 dumped ranks; the first 10 are shown."
    for count, mark in ((10, ""), (11, " The block lists 11 dumped ranks; the first 10 are shown.")):
        evidence = cases.COMPLETE["collective_hang"]()
        evidence["flight_recorder"]["dumped_ranks"] = list(range(count))
        shown = measured(one(evidence, "collective_hang")[0])["evidence.flight_recorder"]
        assert shown["value"]["dumped_ranks"] == list(range(min(count, 10)))
        assert shown["note"] == "The analysis as this document keeps it." + mark, count


def test_memory_imbalance_with_more_than_ten_named_ranks_says_the_others_are_not_shown():
    guidance, incident = one(cases.imbalance_evidence({**dict.fromkeys(range(13), 20), **dict.fromkeys(range(13, 25), 30)}),
                             "memory_imbalance")
    assert incident["ranks"] == list(range(13, 25)) and len(incident["peak_allocated"]) == 25
    assert [name for name in facts(guidance) if name.startswith("peak_allocated.")] == [
        f"peak_allocated.{rank}" for rank in range(13, 23)]
    held = [note for note in notes(guidance) if note.startswith("peak_allocated holds")]
    assert held == ["peak_allocated holds 25 ranks; the peaks of rank(s) 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, which"
                    " the incident names, are listed; the peaks of 2 more rank(s) the incident names are not shown."]
    assert "first 0" not in json.dumps(guidance)
    few, _ = one(cases.imbalance_evidence({**dict.fromkeys(range(11), 20), 11: 30}), "memory_imbalance")
    assert ("peak_allocated holds 12 ranks; the peaks of rank(s) 11, which the incident names, and of the first 9"
            " others are listed.") in notes(few)
    assert not any("are not shown" in note for note in notes(few))


def test_memory_imbalance_with_no_ranks_list_is_called_no_rank_s():
    incident = {"kind": "memory_imbalance", "step": 3, "peak_allocated": {"0": 20 * cases.GIB, "1": 30 * cases.GIB},
                "median_peak_allocated": 25 * cases.GIB}
    found, = guide._read_guidance({"rank": 0, "incidents": [incident]}, sanitize=str)
    assert contract_problems(found) == []
    assert wording_problems(guide._read_guidance({"rank": 0, "incidents": [incident]}, sanitize=marked)[0]) == []
    place = found["location"]
    assert (place["scope"], place["rank"], place["ranks"], place["attempt"]) == ("cross_rank", None, [], None)
    named, _ = case("COMPLETE", "memory_imbalance")
    assert (named["location"]["scope"], named["location"]["ranks"]) == ("cross_rank", [2])


def test_the_system_module_s_docstring_names_every_module_it_imports():
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(evidence_guidance_system))
    imported = [alias.name for node in tree.body if isinstance(node, ast.ImportFrom) and node.level == 1
                for alias in node.names]
    assert imported and all(f"`{name}" in evidence_guidance_system.__doc__ for name in imported), imported


def test_rank_lists_of_a_measurement_cut_to_ten_say_so():
    evidence = cases.imbalance_evidence({**dict.fromkeys(range(3), 20), 3: 30, **dict.fromkeys(range(4, 16), None)})
    guidance, _ = one(evidence, "memory_imbalance")
    shown = measured(guidance)["kind_checks.memory_imbalance.ranks"]
    assert shown["value"] == {"checked": [0, 1, 2, 3], "unavailable": list(range(4, 14))}
    assert shown["note"] == ("The run's reading of which ranks had a memory reading to compare. unavailable lists 12"
                             " ranks; the first 10 are shown.")
    few, _ = case("INCOMPLETE", "memory_imbalance")
    assert measured(few)["kind_checks.memory_imbalance.ranks"]["note"] == (
        "The run's reading of which ranks had a memory reading to compare.")
    for count, mark in ((10, ""), (11, " unavailable lists 11 ranks; the first 10 are shown.")):
        edge = cases.imbalance_evidence({**dict.fromkeys(range(3), 20), 3: 30, **dict.fromkeys(range(4, 4 + count), None)})
        shown = measured(one(edge, "memory_imbalance")[0])["kind_checks.memory_imbalance.ranks"]
        assert shown["value"] == {"checked": [0, 1, 2, 3], "unavailable": list(range(4, 4 + min(count, 10)))}
        assert shown["note"] == "The run's reading of which ranks had a memory reading to compare." + mark, count
    drift = cases.INCOMPLETE["replica_drift"]()
    coverage = drift["kind_checks"]["replica_drift"]["coverage"]
    plain_note = measured(one(copy.deepcopy(drift), "replica_drift")[0])["kind_checks.replica_drift.coverage"]["note"]
    assert plain_note == "The run's count of the steps with observations and of those compared."
    coverage["missing_ranks"] = list(range(12))
    shown = measured(one(drift, "replica_drift")[0])["kind_checks.replica_drift.coverage"]
    assert shown["value"]["missing_ranks"] == list(range(10))
    assert shown["note"] == plain_note + " missing_ranks lists 12 ranks; the first 10 are shown."
    for count, mark in ((10, ""), (11, " missing_ranks lists 11 ranks; the first 10 are shown.")):
        coverage["missing_ranks"] = list(range(count))
        shown = measured(one(copy.deepcopy(drift), "replica_drift")[0])["kind_checks.replica_drift.coverage"]
        assert shown["value"]["missing_ranks"] == list(range(min(count, 10)))
        assert shown["note"] == plain_note + mark, count
