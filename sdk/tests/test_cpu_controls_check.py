"""`examples/cpu_controls_check.py` on CPU: for `collective_desync`, `memory_imbalance` and `traincheck_violation`, the
planted input gives the one incident at the place the input itself shows, and the matched control reads the kind as
checked and reports nothing. What the incident must say is worked out here from the files the script wrote, read
with the standard library alone, and from the rule as `sdk/README.md` states it, never from a TensorQuill reader.

An arm whose kind was not checked, or not from every rank's input (a dump that is absent or cut short, a rank that is
missing or has no reading, a summary that is not TrainCheck's), is not proven and never a clean control. The three
kinds read "cpu" in `kind_support` and cite the script and its recorded run; `gpu_throttled` and `hardware_errors`,
which no check plants, stay "untested". The command line, the judge's report and the MCP tools say "CPU only" for each
planted incident.

The `collective_desync` cases need PyTorch's Flight Recorder analyzer (PyTorch 2.10 or later).
"""

from __future__ import annotations

import collections
import json
import pickle
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import cpu_controls_check as controls  # noqa: E402

from tensorquill import evidence as ev  # noqa: E402
from tensorquill import judge as jd  # noqa: E402
from tensorquill import kind_support as ks  # noqa: E402
from tensorquill import mcp_server  # noqa: E402

SDK = Path(__file__).resolve().parents[1]
ANALYZER = "torch.distributed.flight_recorder.components.builder"
KINDS = ("collective_desync", "memory_imbalance", "traincheck_violation")
SCRIPT = "sdk/examples/cpu_controls_check.py"
GIB = 1 << 30
CPU_ONLY = "Rule proven: caught a planted failure on CPU only."


def _needs(kind):
    if kind == "collective_desync":
        pytest.importorskip(ANALYZER)


def _arm(kind, folder, planted, spoil=None, **options):
    controls.plant(kind, folder, planted=planted, **options)
    if spoil is not None:
        spoil(folder)
    evidence = controls.read(kind, folder)
    return evidence, controls.verdict(kind, evidence, folder, planted=planted)


def _dumps_disagree(folder):
    """From the dumps alone: each collective the ranks do not all issue alike, as (sequence number, what most ranks
    issued, the ranks that issued another)."""
    issued = collections.defaultdict(dict)
    for path in sorted((folder / "dumps").iterdir()):
        for entry in pickle.loads(path.read_bytes())["entries"]:
            issued[entry["collective_seq_id"]][int(path.name.rsplit("_", 1)[1])] = entry["profiling_name"].split(":")[1]
    out = []
    for seq, names in sorted(issued.items()):
        most = statistics.mode(names.values())
        if set(names.values()) != {most}:
            out.append((seq, most, sorted(rank for rank, name in names.items() if name != most)))
    return out


def _peaks_uneven(folder):
    """From the records files alone, by the rule as the README states it (a rank's peak allocated memory is 1.25 times
    the median and 1 GiB above it): the ranks over, the median, and the last step with a reading."""
    last = {}
    for path in sorted(folder.glob("*.rank*.jsonl")):
        for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
            if "system" in row:
                last[row["rank"]] = (row["step"], row["system"]["cuda"]["peak_allocated"])
    median = statistics.median(peak for _, peak in last.values())
    over = sorted(rank for rank, (_, peak) in last.items() if peak >= 1.25 * median and peak - median >= GIB)
    return over, median, max(step for step, _ in last.values())


def _says(incident, expected):
    """The incident's own values for the keys of `expected`: other keys are not this file's."""
    return {key: incident.get(key) for key in expected} == expected


def _summary(folder):
    [path] = sorted(folder.glob("traincheck/*/violations_summary.json"))
    return path, json.loads(path.read_text(encoding="utf-8"))


def test_a_planted_desync_is_one_incident_at_the_collective_and_rank_the_dumps_show(tmp_path):
    _needs("collective_desync")
    evidence, said = _arm("collective_desync", tmp_path, True)
    assert [i["kind"] for i in evidence["incidents"]] == ["collective_desync"]
    assert _dumps_disagree(tmp_path) == [(6, "all_reduce", [2])]
    [incident] = evidence["incidents"]
    assert _says(incident, {"kind": "collective_desync", "class": "invariant", "step": 11, "type": "desync", "problems": 1,
                            "collective": "all_reduce", "collective_seq_id": 6,
                            "group": {"id": "0", "desc": "0:default_pg", "size": 4}, "expected_ranks": [0, 1, 2, 3],
                            "missing_ranks": [], "dumped_ranks": [0, 1, 2, 3], "incomplete_dumps": False}), incident
    assert "Culprit rank 2" in incident["mismatch"] and "'all_gather'" in incident["mismatch"]
    assert not any(f"Culprit rank {rank}" in incident["mismatch"] for rank in (0, 1, 3))
    assert said == (controls.PASS, [])


def test_the_desync_control_is_checked_from_all_four_dumps_and_reports_nothing(tmp_path):
    _needs("collective_desync")
    evidence, said = _arm("collective_desync", tmp_path, False)
    assert _dumps_disagree(tmp_path) == []
    assert evidence["kind_checks"]["collective_desync"]["value"] == "checked"
    assert evidence["flight_recorder"] == {"dumped_ranks": [0, 1, 2, 3], "collectives": 6, "problem_count": 0,
                                           "incomplete_dumps": False, "ignored_before_buffer_start": 0}
    assert evidence["incidents"] == [] and evidence.get("not_checked", []) == []
    assert said == (controls.PASS, [])


@pytest.mark.parametrize("planted", [True, False], ids=["planted", "control"])
def test_dumps_in_the_format_pytorch_2_6_writes_are_read_the_same(planted, tmp_path):
    _needs("collective_desync")
    evidence, said = _arm("collective_desync", tmp_path, planted, dump_version="2.4")
    assert {pickle.loads(p.read_bytes())["version"] for p in (tmp_path / "dumps").iterdir()} == {"2.4"}
    assert [i["kind"] for i in evidence["incidents"]] == (["collective_desync"] if planted else [])
    assert said == (controls.PASS, [])


def test_a_planted_memory_peak_is_one_incident_naming_the_rank_the_records_show(tmp_path):
    evidence, said = _arm("memory_imbalance", tmp_path, True)
    assert [i["kind"] for i in evidence["run_incidents"]] == ["memory_imbalance"]
    assert _peaks_uneven(tmp_path) == ([2], 22 * GIB, 39)
    [incident] = evidence["run_incidents"]
    assert _says(incident, {"kind": "memory_imbalance", "class": "observation", "step": 39, "ranks": [2],
                            "median_peak_allocated": 22 * GIB,
                            "peak_allocated": {"0": 20 * GIB, "1": 21 * GIB, "2": 30 * GIB, "3": 23 * GIB}}), incident
    assert evidence["incident_groups"] == [] and evidence["judged_ranks"] == [0, 1, 2, 3]
    assert said == (controls.PASS, [])


def test_the_memory_control_is_checked_on_all_four_ranks_and_reports_nothing(tmp_path):
    """The control is not a trivial one: rank 3 peaks 1.5 GiB above the median, past the rule's 1 GiB, and under 1.25
    times it."""
    evidence, said = _arm("memory_imbalance", tmp_path, False)
    assert _peaks_uneven(tmp_path) == ([], 21.5 * GIB, 39)
    assert evidence["kind_checks"]["memory_imbalance"]["value"] == "checked"
    assert (evidence["judged_ranks"], evidence["unknown_ranks"]) == ([0, 1, 2, 3], [])
    assert evidence["run_incidents"] == [] and evidence["incident_groups"] == []
    assert said == (controls.PASS, [])


def test_the_planted_memory_reading_is_what_the_capture_writes_from_those_allocator_counters(monkeypatch):
    import types

    import torch

    from tensorquill.system import CudaMemory

    peak = controls.MEMORY_PLANTED_GIB
    stats = {"allocated_bytes": {"all": {"current": (peak - 2) * GIB, "peak": peak * GIB}},
             "reserved_bytes": {"all": {"current": (peak + 2) * GIB}}, "num_alloc_retries": 0, "num_ooms": 0}
    monkeypatch.setattr(torch.cuda, "memory_stats_as_nested_dict", lambda index: stats)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: types.SimpleNamespace(total_memory=48 * GIB))
    assert CudaMemory(torch.device("cuda", 0)).read() == controls.cuda_reading(peak)


def test_a_planted_violation_is_one_incident_at_the_step_and_invariant_the_summary_shows(tmp_path):
    evidence, said = _arm("traincheck_violation", tmp_path, True)
    assert [i["kind"] for i in evidence["incidents"]] == ["traincheck_violation"]
    path, summary = _summary(tmp_path)
    [violation] = summary["violations"]
    assert (summary["distinct_invariants_violated"], summary["first_violation_step"]) == (1, 3)
    [incident] = evidence["incidents"]
    assert _says(incident, {"kind": "traincheck_violation", "class": "invariant", "step": 3, "distinct_invariants_violated": 1,
                            "violations": [violation], "source": [str(path)]}), incident
    assert violation["display_name"] == "Optimizer.zero_grad() changes Parameter.grad: non-zero --> None"
    assert said == (controls.PASS, [])


def test_the_traincheck_control_is_checked_and_reports_nothing(tmp_path):
    evidence, said = _arm("traincheck_violation", tmp_path, False)
    assert _summary(tmp_path)[1] == {"first_violation_step": None, "distinct_invariants_violated": 0, "violations": []}
    assert evidence["kind_checks"]["traincheck_violation"]["value"] == "checked"
    assert evidence["traincheck"] == {"distinct_invariants_violated": 0, "first_violation_step": None}
    assert evidence["incidents"] == [] and evidence.get("not_checked", []) == []
    assert said == (controls.PASS, [])


@pytest.mark.parametrize("kind", KINDS)
def test_the_script_exits_0_with_a_pass_line_for_the_kind(kind, tmp_path, capsys):
    _needs(kind)
    assert controls.main(["--case", kind, "--out", str(tmp_path)]) == 0
    assert capsys.readouterr().out.startswith(f"PASS {kind}: ")


def _drop_a_dump(folder):
    (folder / "dumps" / "nccl_trace_rank_3").unlink()


def _cut_a_dump_short(folder):
    path = folder / "dumps" / "nccl_trace_rank_3"
    path.write_bytes(path.read_bytes()[:200])


def _drop_every_dump(folder):
    for path in (folder / "dumps").iterdir():
        path.unlink()


def _rewrite_rank_3(system):
    def spoil(folder):
        controls.write_records(folder, 3, controls.step_records(3, controls.MEMORY_STEPS, system))
    return spoil


def _drop_a_rank(folder):
    (folder / f"{controls.RUN}.rank3.jsonl").unlink()


def _rewrite_summary(text):
    def spoil(folder):
        _summary(folder)[0].write_text(text, encoding="utf-8")
    return spoil


def _drop_the_summary(folder):
    _summary(folder)[0].unlink()


NAMELESS = json.dumps({"first_violation_step": 3, "distinct_invariants_violated": 1,
                       "violations": [{"relation_type": "APIContainRelation", "first_step": 3}]})
# What the reader says today of each input that is short of the plan: the kind's `kind_checks` value and, where the
# kind still reads checked, the other key of the evidence that says what is missing.
SHORT = {
    "a_rank_s_dump_absent": ("collective_desync", _drop_a_dump, "checked",
                             lambda e: e["flight_recorder"]["incomplete_dumps"] is True and e["flight_recorder"]["dumped_ranks"] == [0, 1, 2]),
    "a_dump_cut_short": ("collective_desync", _cut_a_dump_short, "unavailable",
                         lambda e: [n["check"] for n in e["not_checked"]] == ["flight_recorder"]),
    "no_dump": ("collective_desync", _drop_every_dump, "unavailable",
                lambda e: [n["check"] for n in e["not_checked"]] == ["flight_recorder"]),
    "a_rank_s_file_absent": ("memory_imbalance", _drop_a_rank, "checked",
                             lambda e: e["unknown_ranks"] == [3] and e["run_state"]["state"] == "unknown"),
    "a_rank_without_readings": ("memory_imbalance", _rewrite_rank_3(lambda step: None), "not_configured",
                                lambda e: e["kind_checks"]["memory_imbalance"]["ranks"] == {"checked": [0, 1, 2], "not_configured": [3]}),
    "a_rank_whose_cuda_is_unavailable": (
        "memory_imbalance", _rewrite_rank_3(lambda step: {"cuda": {"unavailable": "CUDA was lost"}} if step == 9 else None),
        "unavailable", lambda e: e["run_state"]["state"] == "degraded"),
    "a_summary_that_is_not_json": ("traincheck_violation", _rewrite_summary("{"), "unavailable",
                                   lambda e: [n["check"] for n in e["not_checked"]] == ["traincheck"]),
    "a_summary_of_another_shape": ("traincheck_violation", _rewrite_summary('{"violations": 3}'), "unavailable",
                                   lambda e: "is not a TrainCheck violations summary" in e["not_checked"][0]["reason"]),
    "a_violation_without_a_name": ("traincheck_violation", _rewrite_summary(NAMELESS), "unavailable",
                                   lambda e: "has a violation without a display_name" in e["not_checked"][0]["reason"]),
    "no_summary": ("traincheck_violation", _drop_the_summary, "unavailable",
                   lambda e: [n["check"] for n in e["not_checked"]] == ["traincheck"]),
}


@pytest.mark.parametrize("planted", [False, True], ids=["control", "planted"])
@pytest.mark.parametrize("case", list(SHORT))
def test_an_input_short_of_the_plan_reads_as_it_does_today_and_is_not_proven(case, planted, tmp_path):
    kind, spoil, value, says = SHORT[case]
    _needs(kind)
    evidence, (said, why) = _arm(kind, tmp_path, planted, spoil)
    assert evidence["kind_checks"][kind]["value"] == value and says(evidence), evidence["kind_checks"][kind]
    assert said == controls.NOT_PROVEN and why


@pytest.mark.parametrize("kind", KINDS)
def test_a_control_that_was_not_checked_makes_the_case_not_proven_and_the_script_exit_3(kind, tmp_path, capsys, monkeypatch):
    """The planted arm is whole and gives its incident; the control alone is short of the plan. The case is then not
    proven, however silent the control is."""
    _needs(kind)
    spoil = {"collective_desync": _drop_a_dump, "memory_imbalance": _drop_a_rank, "traincheck_violation": _drop_the_summary}[kind]
    plant = controls.plant

    def short_control(kind, folder, *, planted, **options):
        plant(kind, folder, planted=planted, **options)
        if not planted:
            spoil(folder)
        return folder

    monkeypatch.setattr(controls, "plant", short_control)
    said, why = controls.check(kind, tmp_path / "a")
    assert said == controls.NOT_PROVEN and [line.split(":")[0] for line in why] == ["control"]
    assert controls.main(["--case", kind, "--out", str(tmp_path / "b")]) == 3
    assert capsys.readouterr().out.startswith(f"NOT PROVEN {kind}: control: ")


def test_without_pytorch_s_analyzer_the_desync_case_is_not_proven(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, ANALYZER, None)
    evidence, (said, why) = _arm("collective_desync", tmp_path / "a", True)
    assert evidence["kind_checks"]["collective_desync"]["value"] == "unavailable" and evidence["incidents"] == []
    assert said == controls.NOT_PROVEN
    assert controls.main(["--case", "collective_desync", "--out", str(tmp_path / "b")]) == 3


def test_a_control_that_reports_the_kind_or_a_planted_arm_that_does_not_fails_the_case(tmp_path, monkeypatch):
    plant = controls.plant
    monkeypatch.setattr(controls, "plant", lambda kind, folder, *, planted, **options: plant(kind, folder, planted=True))
    said, why = controls.check("memory_imbalance", tmp_path / "a")
    assert said == controls.FAIL and why == ["control: the control, with nothing planted, reports memory_imbalance"]
    monkeypatch.setattr(controls, "plant", lambda kind, folder, *, planted, **options: plant(kind, folder, planted=False))
    said, why = controls.check("traincheck_violation", tmp_path / "b")
    assert said == controls.FAIL and why == ["planted: the planted arm reports [], expected one traincheck_violation"]
    assert controls.main(["--case", "traincheck_violation", "--out", str(tmp_path / "c")]) == 1


def test_the_three_kinds_read_cpu_and_cite_the_script_and_its_recorded_run():
    page = (SDK / "VERIFICATION.md").read_text(encoding="utf-8")
    assert "python sdk/examples/cpu_controls_check.py" in page
    for kind in KINDS:
        assert ks.KIND_PROVEN[kind] == "cpu", kind
        assert [path for path, _ in ks.KIND_EVIDENCE[kind]] == [SCRIPT, SCRIPT, "sdk/VERIFICATION.md"], kind
        assert "written by hand" in ks.KIND_SOURCE[kind], kind
        assert f"PASS {kind}: " in page, kind
    assert {kind for kind, quoted in ks.KIND_EVIDENCE.items() if any(path == SCRIPT for path, _ in quoted)} == set(KINDS)


def test_the_kinds_no_check_plants_stay_untested_and_the_other_rows_keep_their_value():
    assert {kind for kind, value in ks.KIND_PROVEN.items() if value == "untested"} == {"gpu_throttled", "hardware_errors"}
    assert collections.Counter(ks.KIND_PROVEN.values()) == {"gpu": 27, "cpu": 15, "untested": 2}
    tiers = collections.defaultdict(set)
    for kind, value in ks.KIND_PROVEN.items():
        tiers[value].add(kind)
    assert tiers == {
        "gpu": {"activation_drift", "activation_spike", "allocator_retries", "attention_collapse", "attention_logit_growth",
                "attention_uniform", "collective_hang", "data_stalled", "dead_activations", "frozen_weights_changed",
                "grad_spike", "input_starvation", "loss_mask_empty", "loss_scale_trouble", "memory_growth",
                "memory_pressure", "moe_imbalance", "non_finite", "repeated_steps", "replica_drift",
                "reply_terminator_masked", "resume_config_mismatch", "resume_lr_change", "routing_entropy_collapse",
                "stalled_weights", "starved_experts", "update_spike"},
        "cpu": {"batch_plan_mismatch", "collective_desync", "duplicate_batches", "epoch_order_repeated", "job_stalled",
                "loss_weighting_mismatch", "memory_imbalance", "packed_first_token_supervised",
                "packed_padding_supervised", "packed_position_mismatch", "rank_silent", "replica_activation_mismatch",
                "resume_data_mismatch", "resume_incomplete", "traincheck_violation"},
        "untested": {"gpu_throttled", "hardware_errors"}}
    assert "gpu_throttled" not in ks.KIND_EVIDENCE and "hardware_errors" not in ks.KIND_EVIDENCE
    loss = {"kind": "non_finite", "step": 4, "layers": [], "gradients": [], "training_loss": {"value": "nan"}}
    report = jd.report_from_evidence({"run_id": "r", "rank": 0, "incidents": [loss, {k: v for k, v in loss.items() if k != "training_loss"}]},
                                     attempt=1, last_step=4, steps=5)
    assert [i["proven"] for i in report["incidents"]] == ["cpu", ks.KIND_PROVEN["non_finite"]] == ["cpu", "gpu"]


def _proof_lines(summary, evidence):
    lines = summary.splitlines()
    return {i["kind"]: lines[lines.index(ev.incident_line(i)) + 1] for i in controls.incidents(evidence)}


def test_the_command_line_the_report_and_the_mcp_tools_say_cpu_only_for_the_two_kinds_read_from_files(tmp_path, capsys, monkeypatch):
    _needs("collective_desync")
    controls.plant("collective_desync", tmp_path, planted=True)
    controls.plant("traincheck_violation", tmp_path, planted=True)
    out = tmp_path / "one.evidence.json"
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(tmp_path / f"{controls.RUN}.rank0.jsonl"), "--flight-recorder",
                                      str(tmp_path / "dumps"), "--traincheck", str(tmp_path / "traincheck"), "-o", str(out)])
    ev.main()
    evidence = json.loads(out.read_text(encoding="utf-8"))
    assert _proof_lines(capsys.readouterr().out, evidence) == {
        "traincheck_violation": "  " + CPU_ONLY, "collective_desync": "  " + CPU_ONLY}
    report = json.loads(jd.report_body(jd.report_from_evidence(evidence, attempt=1, last_step=11, steps=12)))
    assert [(i["kind"], i["step"], i["proven"]) for i in report["incidents"]] == [
        ("traincheck_violation", 3, "cpu"), ("collective_desync", 11, "cpu")]
    source = mcp_server.Source(out)
    assert [(i["id"], i["proven"]) for i in mcp_server.list_incidents(source, {})["incidents"]] == [
        ("traincheck_violation@3", "cpu"), ("collective_desync@11", "cpu")]
    for name in ("traincheck_violation@3", "collective_desync@11"):
        got = mcp_server.get_incident(source, {"id": name})
        assert (got["proven"], got["proven_meaning"]) == ("cpu", CPU_ONLY)


def test_the_command_line_the_report_and_the_mcp_tools_say_cpu_only_for_a_planted_violation_without_the_analyzer(
        tmp_path, capsys, monkeypatch):
    """The TrainCheck proof text, held where PyTorch's Flight Recorder analyzer is missing too (PyTorch 2.6 to 2.9),
    where the test of the two kinds read from files skips."""
    monkeypatch.setitem(sys.modules, ANALYZER, None)
    controls.plant("traincheck_violation", tmp_path, planted=True)
    out = tmp_path / "one.evidence.json"
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(tmp_path / f"{controls.RUN}.rank0.jsonl"),
                                      "--traincheck", str(tmp_path / "traincheck"), "-o", str(out)])
    ev.main()
    evidence = json.loads(out.read_text(encoding="utf-8"))
    assert _proof_lines(capsys.readouterr().out, evidence) == {"traincheck_violation": "  " + CPU_ONLY}
    steps = controls.TRAINCHECK_STEPS
    report = json.loads(jd.report_body(jd.report_from_evidence(evidence, attempt=1, last_step=steps - 1, steps=steps)))
    assert [(i["kind"], i["step"], i["proven"]) for i in report["incidents"]] == [("traincheck_violation", 3, "cpu")]
    source = mcp_server.Source(out)
    assert [(i["id"], i["proven"]) for i in mcp_server.list_incidents(source, {})["incidents"]] == [
        ("traincheck_violation@3", "cpu")]
    got = mcp_server.get_incident(source, {"id": "traincheck_violation@3"})
    assert (got["proven"], got["proven_meaning"]) == ("cpu", CPU_ONLY)


def test_the_all_ranks_command_line_and_the_mcp_tools_say_cpu_only_for_a_planted_memory_peak(tmp_path, capsys, monkeypatch):
    folder = controls.plant("memory_imbalance", tmp_path / "run", planted=True)
    out = tmp_path / "all.evidence.json"
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(folder), "--rank", "all", "-o", str(out)])
    ev.main()
    evidence = json.loads(out.read_text(encoding="utf-8"))
    assert _proof_lines(capsys.readouterr().out, evidence) == {"memory_imbalance": "  " + CPU_ONLY}
    source = mcp_server.Source(out)
    assert [(i["id"], i["proven"]) for i in mcp_server.list_incidents(source, {})["incidents"]] == [("memory_imbalance@39", "cpu")]
    got = mcp_server.get_incident(source, {"id": "memory_imbalance@39"})
    assert (got["proven"], got["proven_meaning"], got["where"]) == ("cpu", CPU_ONLY, {"ranks": [2]})


def test_the_planted_inputs_read_through_a_real_server_give_the_same_three_incidents_as_cpu_only(tmp_path, capsys, monkeypatch):
    """The four ranks' records go through the server and its judge, whose reports carry each rank's last memory
    reading; the all-ranks reader of the store's run folder compares those, and reads the dumps and the summary."""
    import time

    from test_run_manifest import real_server

    server = real_server(tmp_path / "store")
    try:
        _needs("collective_desync")
        from tensorquill.flight import send_file

        folder = controls.plant("memory_imbalance", tmp_path / "run", planted=True)
        controls.plant("collective_desync", tmp_path / "sources", planted=True)
        controls.plant("traincheck_violation", tmp_path / "sources", planted=True)
        run = tmp_path / "store" / "runs" / controls.RUN
        for rank in controls.RANKS:
            assert send_file(folder / f"{controls.RUN}.rank{rank}.jsonl", server.endpoint, controls.RUN, rank, timeout=30.0)
        deadline = time.monotonic() + 30
        while not all(ev.read_server_report(run / f"rank={rank}")["state"] == "current" for rank in controls.RANKS):
            assert time.monotonic() < deadline, "the judge did not report on every rank"
            time.sleep(0.05)
        reports = [json.loads((run / f"rank={rank}" / "incidents.json").read_text(encoding="utf-8")) for rank in controls.RANKS]
        assert [r["incidents"] for r in reports] == [[], [], [], []]
        assert [r["memory"]["peak_allocated"] // GIB for r in reports] == [20, 21, 30, 23]
        out = tmp_path / "all.evidence.json"
        monkeypatch.setattr(sys, "argv", ["tensorquill", str(run), "--rank", "all", "--flight-recorder", str(tmp_path / "sources" / "dumps"),
                                          "--traincheck", str(tmp_path / "sources" / "traincheck"), "-o", str(out)])
        ev.main()
    finally:
        assert server.terminate() == 0
    evidence = json.loads(out.read_text(encoding="utf-8"))
    assert sorted((i["kind"], i["step"]) for i in evidence["run_incidents"]) == [
        ("collective_desync", 39), ("memory_imbalance", 39), ("traincheck_violation", 3)]
    assert evidence["judged_ranks"] == [0, 1, 2, 3] and evidence["incident_groups"] == []
    assert next(i for i in evidence["run_incidents"] if i["kind"] == "memory_imbalance")["ranks"] == [2]
    assert _proof_lines(capsys.readouterr().out, evidence) == {kind: "  " + CPU_ONLY for kind in KINDS}
    listed = mcp_server.list_incidents(mcp_server.Source(out), {})["incidents"]
    assert sorted((i["id"], i["proven"]) for i in listed) == [
        ("collective_desync@39", "cpu"), ("memory_imbalance@39", "cpu"), ("traincheck_violation@3", "cpu")]
