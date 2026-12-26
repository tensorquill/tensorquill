"""The overhead harness (`examples/overhead_harness.py`): its statistics, its round layout, its arms,
its check that the GPU is not shared, and a CPU dry run of the whole script.

The statistics are shown on synthetic timings shaped like the recorded A100 runs: a step of about
143 ms; the capture-off arm moving about 4 ms from one round to the next; and noise of each fresh
process of its own, at the paired standard deviation the six recorded three-round gate sets show
(0.4% to 1.6%). Rates are asserted over many seeded runs, never on one draw. The dry run shows only
that the script runs and writes its files: CPU timings say nothing about a GPU.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(EXAMPLES))
import overhead_harness as oh  # noqa: E402

BASE_MS = 143.0
DRIFT_MS = 4.0  # the capture-off arm alone: 146.3, 142.2, 143.1 ms


def memory_met(analysis: dict) -> dict:
    """A memory verdict of "met" for every arm of `analysis` but the baseline: these cases plant timings only."""
    return {name: {"verdict": "met"} for name in analysis["arms"] if name != "off"}


def arms_with(**factors: float) -> list[dict]:
    """The two capture-off arms the harness always has, then one arm per planted factor."""
    arms = [dict(spec) for spec in oh.BASELINE_ARMS]
    for name, _ in factors.items():
        arms.append(oh.normalize_arm({"name": name, "init": {"capture": "routers"}}, default_limit=0.01))
    return arms


def simulate(rounds: int, factors: dict[str, float], *, paired_sd: float, seed: int,
             drift_ms: float = DRIFT_MS, trend_ms_per_process: float = 0.0, order=None) -> dict:
    """Block times by round and arm. Each round moves every arm by a common amount (up to
    `drift_ms` apart from round to round); each process adds noise of its own with SD
    paired_sd / sqrt(2), so the paired difference of two arms has SD `paired_sd`; and a trend
    over the run's process sequence (a machine warming up) moves each process by its position."""
    rng = random.Random(seed)
    names = ["off", "off-again", *factors]
    orders = order or oh.round_orders(names, rounds, seed)
    process_sd = paired_sd / math.sqrt(2)
    times: dict[int, dict[str, float]] = {}
    position = 0
    for r in range(rounds):
        common = rng.uniform(-drift_ms / 2, drift_ms / 2)
        times[r] = {}
        for name in orders[r]:
            factor = factors.get(name, 1.0)
            times[r][name] = ((BASE_MS + common) * factor * (1 + rng.gauss(0, process_sd))
                              + trend_ms_per_process * position)
            position += 1
    return times


def analyzed(times, factors, **kw):
    return oh.analyze(times, arms_with(**factors), **kw)


# ---- the interval ----------------------------------------------------------------------------


def test_the_interval_for_the_median_comes_from_order_statistics_with_its_stated_coverage():
    values = [0.01 * i for i in range(10)]
    lo, hi, coverage = oh.median_interval(values, 0.95)
    # n = 10: [x_(2), x_(9)] covers 1 - 2 P(B <= 1) = 1 - 22/1024
    assert (lo, hi) == (values[1], values[8])
    assert coverage == pytest.approx(1 - 2 * 11 / 1024)
    assert coverage >= 0.95


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_below_six_rounds_there_is_no_95_percent_interval(n):
    assert oh.median_interval([0.1 * i for i in range(n)], 0.95) is None


def test_the_interval_holds_its_coverage_on_skewed_noise():
    """Distribution-free: on a skewed distribution its true median is covered at least 95% of the time."""
    rng = random.Random(3)
    covered = 0
    trials = 2000
    for _ in range(trials):
        values = [rng.expovariate(1.0) for _ in range(15)]
        lo, hi, _ = oh.median_interval(values, 0.95)
        covered += lo <= math.log(2) <= hi
    assert covered / trials >= 0.95


# ---- the verdicts ----------------------------------------------------------------------------


@pytest.mark.parametrize("interval, verdict", [
    ((0.001, 0.008), "met"),
    ((-0.004, 0.0099), "met"),
    ((0.011, 0.02), "not met"),
    ((0.004, 0.012), "cannot tell"),
    (None, "cannot tell"),
])
def test_met_only_below_the_interval_not_met_only_above_it(interval, verdict):
    assert oh.judge(interval, 0.01) == verdict


def test_an_arm_reported_only_has_no_verdict_against_a_limit():
    assert oh.judge((0.03, 0.05), None) == "reported"


# ---- the statistics on synthetic runs shaped like the record ---------------------------------


@pytest.mark.parametrize("paired_sd, rounds", [(0.004, 15), (0.011, 40), (0.016, 60)])
def test_a_planted_1_percent_is_found_under_the_recorded_noise_with_enough_rounds(paired_sd, rounds):
    found = 0
    trials = 200
    for seed in range(trials):
        result = analyzed(simulate(rounds, {"planted": 1.01}, paired_sd=paired_sd, seed=seed), {"planted": 1.01})
        arm = result["arms"]["planted"]
        found += arm["interval"] is not None and arm["interval"][0] > 0
        assert abs(arm["median"] - 0.01) < 4 * paired_sd  # the estimate is the planted 1%, not the drift
    assert found / trials >= 0.9, found


def test_the_drift_between_rounds_alone_would_hide_nothing_the_pairing_removes_it():
    """With no noise of each process, a 4 ms common drift leaves the paired 1% exact in every round."""
    times = simulate(8, {"planted": 1.01}, paired_sd=0.0, seed=1)
    result = analyzed(times, {"planted": 1.01})
    assert result["arms"]["planted"]["median"] == pytest.approx(0.01)
    assert result["arms"]["planted"]["interval"][1] - result["arms"]["planted"]["interval"][0] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("paired_sd", [0.004, 0.016])
def test_two_identical_arms_are_not_called_different(paired_sd):
    called = 0
    trials = 400
    for seed in range(trials):
        result = analyzed(simulate(30, {}, paired_sd=paired_sd, seed=seed), {})
        called += not result["noise"]["identical_arms_agree"]
    assert called / trials <= 0.06, called  # the interval's coverage is at least 95%


def test_a_baseline_drifting_through_the_run_does_not_create_a_difference():
    """A machine that slows by 0.1 ms with every process launched (over 4 ms a round of 5 arms, about
    18 ms over the run): with the harness's balanced orders an arm with no effect reads no
    difference, and the identical pair is not called different more often than its coverage allows."""
    called_zero = called_pair = 0
    trials = 300
    for seed in range(trials):
        factors = {"no-effect": 1.0, "other": 1.0, "third": 1.0}
        result = analyzed(simulate(36, factors, paired_sd=0.004, seed=seed, trend_ms_per_process=0.1), factors)
        called_zero += not (result["arms"]["no-effect"]["interval"][0] <= 0 <= result["arms"]["no-effect"]["interval"][1])
        called_pair += not result["noise"]["identical_arms_agree"]
    assert called_zero / trials <= 0.06, called_zero
    assert called_pair / trials <= 0.06, called_pair


def test_the_same_drift_with_the_baseline_always_first_would_create_one_so_the_order_matters():
    """The control for the test above: a fixed order lets the trend through as a false difference."""
    factors = {"no-effect": 1.0, "other": 1.0, "third": 1.0}
    names = ["off", "off-again", "other", "third", "no-effect"]  # the baseline first, this arm last
    fixed = [names for _ in range(36)]
    called = 0
    for seed in range(100):
        result = analyzed(simulate(36, factors, paired_sd=0.004, seed=seed, trend_ms_per_process=0.1, order=fixed),
                          factors)
        called += result["arms"]["no-effect"]["interval"][0] > 0
    assert called >= 90


@pytest.mark.parametrize("rounds", [2, 3, 5])
def test_too_few_rounds_give_cannot_tell_even_for_a_large_difference(rounds):
    result = analyzed(simulate(rounds, {"planted": 1.10}, paired_sd=0.004, seed=0), {"planted": 1.10})
    assert result["arms"]["planted"]["interval"] is None
    assert result["arms"]["planted"]["verdict"] == "cannot tell"
    assert "rounds" in result["arms"]["planted"]["why"]


def test_an_effect_at_the_limit_is_cannot_tell_not_a_verdict():
    result = analyzed(simulate(20, {"planted": 1.01}, paired_sd=0.011, seed=5), {"planted": 1.01})
    assert result["arms"]["planted"]["verdict"] == "cannot tell"


def test_clear_cases_get_their_verdicts():
    factors = {"cheap": 1.002, "dear": 1.03}
    result = analyzed(simulate(30, factors, paired_sd=0.004, seed=2), factors)
    assert result["arms"]["cheap"]["verdict"] == "met"
    assert result["arms"]["dear"]["verdict"] == "not met"


def test_identical_arms_called_different_make_every_verdict_cannot_tell():
    factors = {"cheap": 1.002}
    times = simulate(30, factors, paired_sd=0.004, seed=2)
    for r in times:
        times[r]["off-again"] *= 1.01  # the "identical" arm is 1% slower: the noise is not under control
    result = analyzed(times, factors)
    assert result["noise"]["identical_arms_agree"] is False
    assert result["arms"]["cheap"]["verdict"] == "cannot tell"
    assert "identical" in result["arms"]["cheap"]["why"]


def test_a_run_with_a_problem_gives_cannot_tell_with_the_problem_named():
    factors = {"cheap": 1.002}
    result = analyzed(simulate(30, factors, paired_sd=0.004, seed=2), factors,
                      problems=["the GPU was shared: 1 other process"])
    assert result["arms"]["cheap"]["verdict"] == "cannot tell"
    assert "shared" in result["arms"]["cheap"]["why"]


def test_an_arm_is_paired_with_its_own_baseline():
    arms = arms_with(routers=1.0)
    arms.append(oh.normalize_arm({"name": "k3", "init": {"capture": "routers"}, "baseline": "routers"},
                                 default_limit=0.005))
    times = {r: {"off": 100.0, "off-again": 100.0, "routers": 101.0, "k3": 101.0 * 1.002} for r in range(10)}
    result = oh.analyze(times, arms)
    assert result["arms"]["routers"]["median"] == pytest.approx(0.01)
    assert result["arms"]["k3"]["median"] == pytest.approx(0.002)
    assert result["arms"]["k3"]["baseline"] == "routers"


def test_the_smallest_difference_told_is_the_identical_pairs_half_width_and_rounds_needed_follow():
    result = analyzed(simulate(30, {}, paired_sd=0.011, seed=4), {})
    noise = result["noise"]
    lo, hi = result["arms"]["off-again"]["interval"]
    assert noise["smallest_difference_told"] == pytest.approx((hi - lo) / 2)
    assert noise["paired_sd"] == pytest.approx(0.011, rel=0.35)
    needed = oh.rounds_needed(noise["paired_sd"], 0.005)
    assert needed == noise["rounds_needed"]["0.01"]


def test_rounds_needed_by_formula_agree_with_a_simulation_of_the_harness_interval():
    """The planning formula and the harness's own interval, simulated, agree within about 25%."""
    sd, true, limit = 0.011, 0.005, 0.01
    n = oh.rounds_needed(sd, limit - true)
    rate = oh.simulate_power(n, sd, true, limit, trials=600, seed=0)
    assert 0.8 <= rate <= 0.97, (n, rate)


# ---- the round layout ------------------------------------------------------------------------


def test_every_round_holds_every_arm_once_and_each_block_puts_each_arm_in_each_position_once():
    names = ["off", "off-again", "a", "b"]
    orders = oh.round_orders(names, 12, seed=7)
    assert all(sorted(o) == sorted(names) for o in orders)
    for block in range(3):
        rows = orders[4 * block: 4 * block + 4]
        for position in range(4):
            assert sorted(row[position] for row in rows) == sorted(names)


def test_the_orders_follow_the_seed():
    names = ["off", "off-again", "a"]
    assert oh.round_orders(names, 9, seed=1) == oh.round_orders(names, 9, seed=1)
    assert oh.round_orders(names, 9, seed=1) != oh.round_orders(names, 9, seed=2)
    assert oh.round_orders(names, 9, seed=1)[:4] == oh.round_orders(names, 4, seed=1)  # a resume gets the same


def test_the_baseline_is_not_always_first():
    orders = oh.round_orders(["off", "off-again", "a"], 30, seed=0)
    assert len({o.index("off") for o in orders}) == 3


# ---- the arms --------------------------------------------------------------------------------


def test_every_run_has_two_capture_off_arms_and_the_ready_made_sets():
    arms = oh.resolve_arms("routers", [], None, default_limit=0.01)
    assert [a["name"] for a in arms] == ["off", "off-again", "routers"]
    assert arms[0]["init"] is None and arms[1]["init"] is None
    assert arms[2]["init"] == {"capture": "routers"} and arms[2]["limit"] == 0.01
    full = {a["name"]: a for a in oh.resolve_arms("capture", [], None, default_limit=0.005)}
    assert full["full"]["init"] == {"capture": "full"} and full["full"]["limit"] is None
    grads = [a["name"] for a in oh.resolve_arms("grads", [], None, default_limit=0.01)]
    assert grads[:3] == ["off", "off-again", "routers"] and all(g.startswith("grads-") for g in grads[3:])


def test_the_token_entropy_set_judges_it_over_the_same_capture_at_half_a_percent():
    arms = {a["name"]: a for a in oh.resolve_arms("token_entropy", [], None, default_limit=0.01)}
    assert list(arms) == ["off", "off-again", "routers-logits", "token-entropy"]
    assert arms["routers-logits"]["init"] == {"capture": "routers", "routers": "logits"}
    assert arms["token-entropy"]["init"] == {"capture": "routers", "routers": "logits", "token_entropy": True}
    assert (arms["token-entropy"]["baseline"], arms["token-entropy"]["limit"]) == ("routers-logits", 0.005)
    oh.check_routers(list(arms.values()), model_has_routers=True)


def test_routers_named_at_their_logits_supports_logits_extractor_registry_and_legacy_layer(monkeypatch):
    import tensorquill
    from tensorquill import router_registry
    from tensorquill.readers.huggingface import _AutoLogits
    from torch import nn

    class Gate(nn.Module):  # transformers 4.46 to 5.12: the router holds its logits Linear at .layer
        def __init__(self, inner: bool) -> None:
            super().__init__()
            if inner:
                self.layer = nn.Linear(4, 8)

    model = nn.Module()
    model.plain, model.old, model.new, model.reg = nn.Linear(4, 8), Gate(True), Gate(False), Gate(False)
    # Registry INDICES router (transformers 5.13+ Granite) gets _AutoLogits without needing .layer.
    entry = next(e for e in router_registry.ENTRIES if e.family == "Granite-MoE")
    monkeypatch.setattr(
        router_registry,
        "resolve",
        lambda m: router_registry.Resolution(model_class="Granite", entry=entry, layout=entry.layouts[0],
                                             routers={"reg": (8, 2, router_registry.INDICES)}),
    )
    explicit_logits = tensorquill.Router(8, 2, indices=lambda out: out[2], logits=lambda out: out[0])
    given = {
        "plain": tensorquill.Router(8, 2),
        "old": tensorquill.Router(8, 2, indices=lambda out: out[2]),
        "reg": tensorquill.Router(8, 2, indices=lambda out: out[2]),
        "explicit": explicit_logits,
    }
    resolved = oh.logits_routers(model, given)
    assert resolved["plain"] == given["plain"]
    assert resolved["old.layer"] == tensorquill.Router(8, 2)
    assert resolved["explicit"] == explicit_logits
    assert isinstance(resolved["reg"].logits, _AutoLogits)
    with pytest.raises(oh.ArmError, match="has no nn.Linear at .layer whose output is its logits"):
        oh.logits_routers(model, {"new": tensorquill.Router(8, 2, indices=lambda out: out[2])})


def test_the_registrys_routers_are_a_spec_its_logits_form_given_with_no_indices(monkeypatch):
    import tensorquill
    from tensorquill import router_registry
    from tensorquill.capture import _AutoIndices
    from tensorquill.readers.huggingface import _AutoLogits

    entry = next(e for e in router_registry.ENTRIES if e.family == "Granite-MoE")
    found = router_registry.Resolution(model_class="m", entry=entry, layout=entry.layouts[0], routers={
        "a.layer": (8, 2, router_registry.LOGITS), "b": (8, 2, router_registry.INDICES),
    })
    monkeypatch.setattr(router_registry, "resolve", lambda model: found)
    spec = oh.registry_routers(object())
    assert spec["a.layer"] == tensorquill.Router(8, 2)
    assert isinstance(spec["b"].indices, _AutoIndices) and isinstance(spec["b"].logits, _AutoLogits)


def test_an_arm_that_asked_for_token_entropy_and_read_none_is_an_error(tmp_path):
    import tensorquill

    path = tmp_path / "entropy.jsonl"
    sink = tensorquill.JsonlSink(path)
    sink.write([{"schema_version": 1, "run_id": "k", "rank": 0, "step": 0, "token_entropy_refused": {"r": "why"}},
                {"schema_version": 1, "run_id": "k", "rank": 0, "step": 1}])
    sink.close()
    assert oh.entropy_read(path) == "token_entropy was asked for and no record carries a router's token observations: r: why"

    # Zero tokens observed is not a valid token-entropy measurement.
    empty = tmp_path / "empty.jsonl"
    sink = tensorquill.JsonlSink(empty)
    sink.write([{"schema_version": 1, "run_id": "k", "rank": 0, "step": 0,
                 "token_entropy": {"r": {"mean": None, "tokens": 0, "called": False}}}])
    sink.close()
    assert "no record carries a router's token observations" in (oh.entropy_read(empty) or "")

    # Missing or non-finite max_abs_logit / z_loss fails validation.
    bad = tmp_path / "bad.jsonl"
    sink = tensorquill.JsonlSink(bad)
    sink.write([{"schema_version": 1, "run_id": "k", "rank": 0, "step": 0,
                 "token_entropy": {"r": {"mean": 1.0, "tokens": 4, "max_abs_logit": "nan", "z_loss": 2.0}}}])
    sink.close()
    assert "max_abs_logit" in (oh.entropy_read(bad) or "")

    read = tmp_path / "read.jsonl"
    sink = tensorquill.JsonlSink(read)
    sink.write([{"schema_version": 1, "run_id": "k", "rank": 0, "step": 0,
                 "token_entropy": {"r": {"mean": 1.0, "tokens": 4, "max_abs_logit": 2.5, "z_loss": 3.1}}}])
    sink.close()
    assert oh.entropy_read(read) is None


def test_an_arm_from_the_command_line_takes_any_init_settings_and_environment():
    arm = oh.parse_arm_option('pinned={"init": {"capture": "routers", "some_future_switch": 3}, '
                              '"env": {"TENSORQUILL_PINNED": "1"}, "limit": 0.005, "baseline": "routers"}')
    arms = oh.resolve_arms("routers", [arm], None, default_limit=0.01)
    pinned = arms[-1]
    assert pinned["name"] == "pinned"
    assert pinned["init"] == {"capture": "routers", "some_future_switch": 3}
    assert pinned["env"] == {"TENSORQUILL_PINNED": "1"}
    assert pinned["limit"] == 0.005 and pinned["baseline"] == "routers"


def test_arms_from_a_json_file(tmp_path):
    path = tmp_path / "arms.json"
    path.write_text(json.dumps([{"name": "g7", "init": {"capture": "routers", "grads": 7}}]))
    arms = oh.resolve_arms("none", [], path, default_limit=0.01)
    assert [a["name"] for a in arms] == ["off", "off-again", "g7"]


@pytest.mark.parametrize("arm, message", [
    ({"name": "off", "init": {}}, "reserved"),
    ({"name": "x", "init": {"sink": "y"}}, "sink"),
    ({"name": "x", "init": {"run_id": "y"}}, "run_id"),
    ({"name": "x", "init": {}, "baseline": "nowhere"}, "baseline"),
    ({"name": "x", "init": {}, "env": {"A": 1}}, "env"),
    ({"name": "x y", "init": {}}, "name"),
    ({"name": "x", "init": {}, "limit": "1%"}, "limit"),
    ({"name": "x", "init": {}, "colour": "red"}, "colour"),
])
def test_an_arm_the_harness_cannot_run_is_refused_before_anything_runs(arm, message):
    with pytest.raises(oh.ArmError, match=message):
        oh.resolve_arms("none", [arm], None, default_limit=0.01)


def test_an_arm_whose_flush_interval_does_not_divide_the_window_is_refused():
    arms = oh.resolve_arms("none", [{"name": "x", "init": {"capture": "routers", "every": 30}}], None,
                           default_limit=0.01)
    with pytest.raises(oh.ArmError, match="every"):
        oh.check_alignment(arms, warmup=50, steps=200, window=50)
    oh.check_alignment(arms[:2], warmup=50, steps=200, window=50)


def test_router_arms_on_a_model_without_a_router_spec_are_refused():
    arms = oh.resolve_arms("routers", [], None, default_limit=0.01)
    with pytest.raises(oh.ArmError, match="router"):
        oh.check_routers(arms, model_has_routers=False)
    oh.check_routers(arms, model_has_routers=True)
    opted_out = oh.resolve_arms("none", [{"name": "dense", "init": {"capture": "full", "routers": None}}], None,
                                default_limit=0.01)
    oh.check_routers(opted_out, model_has_routers=False)


def test_the_init_settings_an_arm_process_passes():
    routers = {"r": object()}
    assert oh.init_kwargs({"capture": "routers"}, routers, sink="S", run_id="R") == {
        "capture": "routers", "routers": routers, "sink": "S", "run_id": "R"}
    assert oh.init_kwargs({"capture": "full", "routers": None}, routers, sink="S", run_id="R") == {
        "capture": "full", "sink": "S", "run_id": "R"}


# ---- the GPU is not shared -------------------------------------------------------------------


def test_nvidia_smi_output_is_read():
    apps = oh.parse_smi_apps("1234, 1500\n5678, 300\n")
    assert apps == [{"pid": 1234, "used_mib": 1500.0}, {"pid": 5678, "used_mib": 300.0}]
    assert oh.parse_smi_apps("") == [] and oh.parse_smi_apps("No running processes found\n") == []
    gpu = oh.parse_smi_gpu("3, 512, 41, 1410, 65.3, Default\n")
    assert gpu == {"utilization_gpu": 3.0, "memory_used_mib": 512.0, "temperature_c": 41.0, "clock_sm_mhz": 1410.0,
                   "power_w": 65.3, "compute_mode": "Default"}


def idle(processes=0, util=0.0):
    return {"where": "between arms", "processes": [{"pid": 9}] * processes, "utilization_gpu": util}


def during(processes):
    return {"where": "arm before timing", "processes": [{"pid": 1}] * processes, "utilization_gpu": 90.0}


def test_a_gpu_with_only_this_runs_processes_is_exclusive():
    seen = oh.exclusivity([idle(), idle(), during(1), during(1), idle()], method="nvml", device_type="cuda")
    assert seen["status"] == "exclusive" and seen["usable"]


def test_a_process_on_the_gpu_between_arms_marks_the_run_not_usable():
    seen = oh.exclusivity([idle(), idle(processes=1), during(1)], method="nvml", device_type="cuda")
    assert seen["status"] == "shared" and not seen["usable"] and seen["reasons"]


def test_a_second_process_while_an_arm_runs_marks_the_run_not_usable():
    seen = oh.exclusivity([idle(), during(2), idle()], method="nvidia-smi", device_type="cuda")
    assert seen["status"] == "shared" and not seen["usable"]


def test_the_gpu_busy_while_this_run_is_idle_marks_it_not_usable():
    seen = oh.exclusivity([idle(util=40.0), during(1)], method="nvml", device_type="cuda")
    assert seen["status"] == "shared" and not seen["usable"]


def test_a_reader_that_cannot_see_processes_measures_but_scores_nothing():
    """In a container the process list may be empty even for this run's own arm: utilization is all
    that was checked. The run measures and reports, but a GPU not shown to be unshared scores no
    limit (the author, Nov 26, 2026: the plan's condition is a GPU that is not shared)."""
    seen = oh.exclusivity([idle(), during(0), during(0), idle()], method="nvidia-smi", device_type="cuda")
    assert seen["status"] == "utilization only" and not seen["usable"]
    assert any("not shown to be unshared" in r for r in seen["reasons"])


def test_a_run_on_a_gpu_not_shown_unshared_reports_its_figures_and_calls_every_limit_cannot_tell():
    factors = {"cheap": 1.002}
    seen = oh.exclusivity([idle(), during(0), idle()], method="nvidia-smi", device_type="cuda")
    result = analyzed(simulate(30, factors, paired_sd=0.004, seed=3), factors, problems=seen["reasons"])
    cheap = result["arms"]["cheap"]
    assert cheap["median"] is not None and cheap["interval"] is not None  # measured and reported
    assert cheap["verdict"] == "cannot tell" and "not shown to be unshared" in cheap["why"]
    assert oh.overall(result, errors={}, dry_run=False, memory=memory_met(result)) == ("not_proven", 3)


def test_no_reader_on_cuda_is_not_checked_and_not_usable():
    seen = oh.exclusivity([], method=None, device_type="cuda")
    assert seen["status"] == "not checked" and not seen["usable"]


def test_off_cuda_the_check_does_not_apply():
    seen = oh.exclusivity([], method=None, device_type="cpu")
    assert seen["status"] == "not applicable"


# ---- the status and exit code ----------------------------------------------------------------


def test_status_and_exit_follow_the_run_sheet():
    factors = {"cheap": 1.002}
    good = analyzed(simulate(30, factors, paired_sd=0.004, seed=3), factors)  # a seed whose identical pair agrees
    assert oh.overall(good, errors={}, dry_run=False, memory=memory_met(good)) == ("pass", 0)
    assert oh.overall(good, errors={}, dry_run=True, memory=memory_met(good)) == ("dry_run", 0)
    assert oh.overall(good, errors={"cheap": ["boom"]}, dry_run=False, memory=memory_met(good)) == ("fail", 1)
    dear = analyzed(simulate(30, {"dear": 1.03}, paired_sd=0.004, seed=3), {"dear": 1.03})
    assert oh.overall(dear, errors={}, dry_run=False, memory=memory_met(dear)) == ("fail", 1)
    few = analyzed(simulate(4, factors, paired_sd=0.004, seed=2), factors)
    assert oh.overall(few, errors={}, dry_run=False, memory=memory_met(few)) == ("not_proven", 3)


def table_of(arms: list[dict]) -> str:
    """The result table of a finished run of these arms, every arm measured on two rounds."""
    analysis = {"confidence": 0.95, "problems": [], "arms": {
        a["name"]: {"median_ms": 1.234, "rounds": 2, "baseline": a["baseline"], "interval": None, "median": 0.0175,
                    "limit": a["limit"], "verdict": "cannot tell", "why": "too few rounds"} for a in arms},
        "noise": {"smallest_difference_told": None, "identical_arms_agree": True, "paired_sd": None,
                  "rounds_needed": {}}}
    return oh.table({"device": {}, "analysis": analysis, "arms": arms, "rounds_done": 2, "seed": 1,
                     "settings": {"model": "toy", "compile": "none", "warmup": 50, "steps": 50, "window": 50},
                     "gpu_check": {"status": "not applicable", "method": None, "reasons": []}, "errors": {},
                     "status": "dry_run", "code": 0})


LONG = [{"name": "routers-with-a-name-longer-than-the-column", "init": {"capture": "routers"}},
        {"name": "grads-1", "init": {"capture": "routers", "grads": 1},
         "baseline": "routers-with-a-name-longer-than-the-column"}]


@pytest.mark.parametrize("arm_set,options", [*((s, []) for s in oh.ARM_SETS), ("none", LONG)])
def test_every_column_of_the_table_lines_up_whatever_the_arm_names(arm_set, options):
    """An arm or baseline name longer than its column (`routers-logits` in the token-entropy set) widens the
    column: the name is followed by at least one space and every later column starts where its heading does."""
    arms = oh.resolve_arms(arm_set, options, None, default_limit=0.01)
    lines = table_of(arms).splitlines()
    header = next(line for line in lines if line.startswith("arm "))
    rows = lines[lines.index(header) + 1:lines.index(header) + 1 + len(arms)]
    base_at, rounds_end = header.index("baseline"), header.index("rounds") + len("rounds")
    median_end = header.index("median ms") + len("median ms")
    for arm, row in zip(arms, rows):
        assert row[:base_at].rstrip() == arm["name"] and row[base_at - 1] == " ", row
        assert row[base_at:rounds_end].split() == [arm["baseline"] or "-", "2"], row
        assert row[:median_end].endswith(" 1.234"), row
        assert row.endswith("baseline" if arm["baseline"] is None else "cannot tell"), row


# ---- the whole script on CPU: it runs, nothing more ------------------------------------------


def run_harness(*args, timeout=900):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(SRC), str(EXAMPLES)]))
    return subprocess.run([sys.executable, str(EXAMPLES / "overhead_harness.py"), *args], env=env,
                          capture_output=True, text=True, timeout=timeout)


def test_the_cpu_dry_run_runs_every_arm_in_a_fresh_process_and_writes_its_files(tmp_path):
    out = tmp_path / "run"
    proc = run_harness("--out", str(out), "--model", "toy", "--device", "cpu", "--rounds", "2",
                       "--warmup", "50", "--steps", "50", "--window", "50", "--compile", "default",
                       "--arm", 'grads-1={"init": {"capture": "routers", "grads": 1}, "env": {"AQ3_MARK": "on"}}',
                       "--seed", "11")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    result = json.loads((out / "result.json").read_text())
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["status"] == "dry_run" and verdict["code"] == 0
    assert [a["name"] for a in result["arms"]] == ["off", "off-again", "routers", "grads-1"]
    assert result["seed"] == 11 and result["orders"] == oh.round_orders(["off", "off-again", "routers", "grads-1"], 2, 11)
    pids = set()
    for name in ("off", "off-again", "routers", "grads-1"):
        for r in range(2):
            arm = json.loads((out / "arms" / f"{name}-r{r}.json").read_text())
            assert arm["state"] == "measured", arm
            assert len(arm["window_ms"]) == 1 and arm["block_ms"] > 0
            pids.add(arm["pid"])
            if name == "grads-1":
                assert arm["env_applied"] == {"AQ3_MARK": "on"} and arm["records"] == 100
            if name.startswith("off"):
                assert arm["records"] is None
    assert len(pids) == 8  # a fresh process for every arm and round
    assert all(v["verdict"] == "cannot tell" for k, v in verdict["arms"].items() if k != "off")
    assert result["gpu_check"]["status"] == "not applicable"
    table = (out / "table.txt").read_text()
    assert "routers" in table and "cannot tell" in table and "dry run" in table


def test_the_cpu_dry_run_of_the_token_entropy_set_reads_the_token_entropy_it_measures(tmp_path):
    out = tmp_path / "run"
    proc = run_harness("--out", str(out), "--model", "toy", "--device", "cpu", "--rounds", "1", "--warmup", "50",
                       "--steps", "50", "--window", "50", "--compile", "default", "--arm-set", "token_entropy", "--seed", "5")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for name in ("routers-logits", "token-entropy"):
        arm = json.loads((out / "arms" / f"{name}-r0.json").read_text())
        assert arm["state"] == "measured" and arm["records"] == 100, arm
    import tensorquill

    read = tensorquill.load_records(out / "arms" / "capture" / "token-entropy-r0.jsonl")
    plain = tensorquill.load_records(out / "arms" / "capture" / "routers-logits-r0.jsonl")
    assert all(len(r["token_entropy"]) == 4 for r in read) and not any("token_entropy" in r for r in plain)


def test_a_resumed_run_completes_the_planned_rounds_and_refuses_more_without_saying_so(tmp_path):
    out = tmp_path / "run"
    common = ("--out", str(out), "--model", "toy", "--device", "cpu", "--warmup", "50", "--steps", "50",
              "--window", "50", "--compile", "none", "--arm-set", "none", "--seed", "3")
    first = run_harness(*common, "--rounds", "1")
    assert first.returncode == 0, first.stdout + first.stderr
    (out / "arms" / "off-again-r0.json").unlink()  # as if the session ended inside round 1
    again = run_harness(*common, "--rounds", "1", "--resume")
    assert again.returncode == 0, again.stdout + again.stderr
    assert "off-again round 1" in again.stdout and "off round 1" not in again.stdout.replace("off-again round 1", "")
    more = run_harness(*common, "--rounds", "2", "--resume")
    assert more.returncode == 2 and "--extend" in more.stdout + more.stderr
    extended = run_harness(*common, "--rounds", "2", "--resume", "--extend")
    assert extended.returncode == 0, extended.stdout + extended.stderr
    result = json.loads((out / "result.json").read_text())
    assert result["extended_after_a_look"] == [{"from": 1, "to": 2}]
    assert "added after a look" in (out / "table.txt").read_text()


def test_an_arm_the_harness_refuses_exits_2_before_any_process_starts(tmp_path):
    out = tmp_path / "run"
    proc = run_harness("--out", str(out), "--model", "toy", "--device", "cpu", "--rounds", "2",
                       "--arm", 'x={"init": {"capture": "routers", "every": 30}}')
    assert proc.returncode == 2
    assert not (out / "arms").exists()


def test_a_lora_rank_is_refused_for_a_model_that_is_not_from_hugging_face_and_below_zero(tmp_path):
    """`--lora` puts a peft adapter on a Hugging Face model; the toy and Granite are built by the harness itself, so
    the option would be dropped in silence there. Refused before any process starts (the overhead benchmark, Dec 10,
    2026)."""
    proc = run_harness("--out", str(tmp_path / "run"), "--model", "toy", "--device", "cpu", "--lora", "4")
    assert proc.returncode == 2 and "--lora goes with a Hugging Face model" in proc.stderr
    proc = run_harness("--out", str(tmp_path / "run"), "--model", "some/model", "--device", "cpu", "--lora", "-1")
    assert proc.returncode == 2 and "an adapter's rank" in proc.stderr
    assert not (tmp_path / "run").exists()


def test_a_baseline_that_cannot_run_stops_the_run_as_not_proven(tmp_path):
    """Capture off failing in the first round says this model cannot be measured in this mode; the
    harness stops there instead of running every other arm into the same failure."""
    out = tmp_path / "run"
    proc = run_harness("--out", str(out), "--model", "toy", "--device", "cpu", "--rounds", "3", "--warmup", "50",
                       "--steps", "50", "--window", "50", "--compile", "none", "--arm-set", "none",
                       "--fail-baseline-for-test")
    assert proc.returncode == 3, proc.stdout + proc.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["status"] == "not_proven"
    assert "capture off" in verdict["reasons"][0]
    assert json.loads((out / "arms" / "off-r0.json").read_text())["state"] == "error"
    assert not list((out / "arms").glob("*-r1.json"))  # stopped in round 1: no arm ran again


def test_a_failed_arm_baseline_stops_its_dependent_branch(tmp_path, monkeypatch):
    """When `routers-logits` fails in round 1, `token-entropy` (whose baseline is `routers-logits`)
    is skipped in that round and every subsequent round instead of wasting runs against a broken baseline."""
    out = tmp_path / "run"
    spawned: list[tuple[str, int]] = []

    def fake_run(cmd, **kwargs):
        if "--probe" in cmd:
            out_line = json.dumps({"device_type": "cpu", "device_name": "CPU", "torch": "2.15.0"})
            return subprocess.CompletedProcess(cmd, 0, stdout=out_line + "\n", stderr="")
        spec = json.loads(Path(cmd[cmd.index("--worker") + 1]).read_text())
        arm_name, rnd, result_path = spec["arm"]["name"], spec["round"], Path(spec["result"])
        spawned.append((arm_name, rnd))
        if arm_name == "routers-logits":
            payload = {"arm": arm_name, "round": rnd, "state": "error", "error": "planted routers-logits failure"}
            result_path.write_text(json.dumps(payload))
            return subprocess.CompletedProcess(cmd, 1)
        payload = {"arm": arm_name, "round": rnd, "state": "measured", "block_ms": 10.0, "records": 100}
        result_path.write_text(json.dumps(payload))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(oh.subprocess, "run", fake_run)
    code = oh.main(["--out", str(out), "--model", "toy", "--device", "cpu", "--rounds", "2",
                    "--warmup", "50", "--steps", "50", "--window", "50", "--compile", "none",
                    "--arm-set", "token_entropy", "--seed", "0"])
    assert code == oh.EXIT_FAIL
    assert not any(name == "token-entropy" for name, _ in spawned), spawned
    result = json.loads((out / "result.json").read_text())
    assert result["rounds"]["token-entropy-r0"]["state"] == "error"
    assert "skipped: baseline arm 'routers-logits' failed" in result["rounds"]["token-entropy-r0"]["error"]
    assert result["rounds"]["token-entropy-r1"]["state"] == "error"


# ---- memory: the readings every arm carries, and what the run's status makes of them ---------


def _level(rounds: int, off: float, arm: float) -> dict:
    return {r: {"off": off, "off-again": off, "cheap": arm} for r in range(rounds)}


def test_a_sleep_planted_in_the_capture_arm_is_not_met_and_the_limit_is_held_on_both_sides():
    """Planted block times, the same in each of six rounds, so the interval is one point. Capture off takes 4 ms a
    step. An arm at 5 ms is 25% over: at a limit of 25% that is met (the interval's top at the limit); an arm at
    5.0001 ms is over it and not met. A sleep of 1 ms a step against a 3% limit (25% over) is not met."""
    arms = arms_with(cheap=1.0)
    arms[2]["limit"] = 0.25
    assert oh.analyze(_level(6, 4.0, 5.0), arms)["arms"]["cheap"]["verdict"] == "met"
    assert oh.analyze(_level(6, 4.0, 5.0001), arms)["arms"]["cheap"]["verdict"] == "not met"
    arms[2]["limit"] = 0.03
    slept = oh.analyze(_level(6, 4.0, 5.0), arms)
    assert slept["arms"]["cheap"]["verdict"] == "not met"
    assert oh.overall(slept, errors={}, dry_run=False, memory=memory_met(slept)) == ("fail", 1)


def test_a_memory_rejection_fails_the_run_a_dry_run_too_and_memory_untold_is_not_proven():
    good = oh.analyze(_level(6, 4.0, 4.0), arms_with(cheap=1.0))
    assert good["arms"]["cheap"]["verdict"] == "met"
    met = memory_met(good)
    rejected = {**met, "cheap": {"verdict": "not met"}}
    untold = {**met, "cheap": {"verdict": "cannot tell"}}
    assert oh.overall(good, errors={}, dry_run=False, memory=met) == ("pass", 0)
    assert oh.overall(good, errors={}, dry_run=False, memory=rejected) == ("fail", 1)
    assert oh.overall(good, errors={}, dry_run=True, memory=rejected) == ("fail", 1)
    assert oh.overall(good, errors={}, dry_run=False, memory=untold) == ("not_proven", 3)
    assert oh.overall(good, errors={}, dry_run=True, memory=untold) == ("dry_run", 0)
    assert oh.overall(good, errors={}, dry_run=False, memory={}) == ("not_proven", 3)  # no verdict is not "met"
    assert oh.overall(good, errors={}, dry_run=False, memory={"off-again": {"verdict": "met"}}) == ("not_proven", 3)


def _with_a_reported_arm(*, judged: bool) -> dict:
    """Six level rounds of `off`, `off-again`, with `judged` the arm `cheap` under a limit, and `extra`, timed over
    `cheap` (or over `off`) with no limit, as the opt-in set's `updates` and `probe` are timed over `default`."""
    arms = arms_with(cheap=1.0) if judged else arms_with()
    arms.append(oh.normalize_arm({"name": "extra", "init": {"updates": True}, "baseline": "cheap" if judged else "off",
                                  "limit": None}, default_limit=0.01))
    times = {r: {"off": 4.0, "off-again": 4.0, "extra": 5.0, **({"cheap": 4.0} if judged else {})} for r in range(6)}
    analysis = oh.analyze(times, arms)
    assert analysis["arms"]["extra"]["verdict"] == "reported" and analysis["arms"]["off-again"]["verdict"] == "agrees"
    return analysis


@pytest.mark.parametrize("twin", ["not met", "cannot tell"], ids=["twin_not_met", "twin_cannot_tell"])
def test_the_identical_capture_off_arms_memory_verdict_never_fails_the_run_and_off_a_dry_run_leaves_it_not_proven(twin):
    """`off-again` against `off` measures the noise between two capture-off processes, not the capture: one retry
    more, or a peak over a ceiling, is a noisy control. Its memory verdict, other than met, leaves the run not proven
    (as its timing verdict other than "agrees" does) and never fails it; the twin rule has already made every other
    arm's met "cannot tell". An arm under a limit that is not met in memory still fails the run beside it."""
    good = oh.analyze(_level(6, 4.0, 4.0), arms_with(cheap=1.0))
    noisy = {**memory_met(good), "off-again": {"verdict": twin}, "cheap": {"verdict": "cannot tell"}}
    assert oh.overall(good, errors={}, dry_run=False, memory=noisy) == ("not_proven", 3)
    assert oh.overall(good, errors={}, dry_run=True, memory=noisy) == ("dry_run", 0)
    both = {**noisy, "cheap": {"verdict": "not met"}}
    assert oh.overall(good, errors={}, dry_run=False, memory=both) == ("fail", 1)
    assert oh.overall(good, errors={}, dry_run=True, memory=both) == ("fail", 1)
    measured = _with_a_reported_arm(judged=False)
    noisy = {"off-again": {"verdict": twin}, "extra": {"verdict": "cannot tell"}}
    assert oh.overall(measured, errors={}, dry_run=False, memory=noisy) == ("not_proven", 3)
    assert oh.overall(measured, errors={}, dry_run=True, memory=noisy) == ("dry_run", 0)


@pytest.mark.parametrize("extra", ["not met", "cannot tell", None], ids=["not_met", "cannot_tell", "none"])
def test_the_memory_verdict_of_an_arm_only_reported_does_not_move_the_runs_status(extra):
    """An arm with no limit (the opt-in set's `updates` and `probe`) is reported in time and in memory: its own memory
    verdict is printed for it, and the run's status is what the arms under a limit and the twin give."""
    said = {} if extra is None else {"extra": {"verdict": extra}}
    passed = _with_a_reported_arm(judged=True)
    memory = {"off-again": {"verdict": "met"}, "cheap": {"verdict": "met"}, **said}
    assert oh.overall(passed, errors={}, dry_run=False, memory=memory) == ("pass", 0)
    assert oh.overall(passed, errors={}, dry_run=True, memory=memory) == ("dry_run", 0)
    assert oh.overall(passed, errors={}, dry_run=False, memory={**memory, "cheap": {"verdict": "not met"}}) == ("fail", 1)
    assert oh.overall(passed, errors={}, dry_run=False, memory={**memory, "cheap": {"verdict": "cannot tell"}}) == (
        "not_proven", 3)
    measured = _with_a_reported_arm(judged=False)
    memory = {"off-again": {"verdict": "met"}, **said}
    assert oh.overall(measured, errors={}, dry_run=False, memory=memory) == ("measured", 0)
    assert oh.overall(measured, errors={}, dry_run=True, memory=memory) == ("dry_run", 0)


def _dry(tmp_path, *more, arm_set="none"):
    out = tmp_path / "run"
    proc = subprocess.run(
        [sys.executable, str(EXAMPLES / "overhead_harness.py"), "--out", str(out), "--model", "toy", "--device", "cpu",
         "--rounds", "1", "--warmup", "50", "--steps", "150", "--compile", "none", "--arm-set", arm_set,
         *(["--arm", 'default={"init": {}}'] if arm_set == "none" else []), *more],
        capture_output=True, text=True, timeout=900, env={**os.environ, "PYTHONPATH": str(SRC)})
    return proc, out


def test_the_cpu_dry_run_carries_every_memory_block_with_its_reason_and_tells_no_memory_verdict(tmp_path):
    """On a CPU nothing of a GPU's memory is read: every device and host counter is unavailable with its reason,
    the transfer is blocking from the request to the close, and the memory verdict is "cannot tell"."""
    proc, out = _dry(tmp_path)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads((out / "result.json").read_text())
    memory = result["rounds"]["default-r0"]["memory"]
    assert memory["device"] == {"available": False, "reason": "the device counters are CUDA's allocator's: this arm ran on cpu"}
    assert memory["host_pinned"]["available"] is False and "this arm ran on cpu" in memory["host_pinned"]["reason"]
    assert memory["supplementary_process_memory"]["note"].startswith("Supplementary OS process metric; NOT equated")
    assert memory["supplementary_host_heap"]["available"] is False and "--memray" in memory["supplementary_host_heap"]["reason"]
    assert memory["transfer"] == {"requested": "default", "resolved": False, "live_after_init": False,
                                  "live_after_timed": False, "live_after_close": False, "fallback": False}
    buffers = memory["capture_buffers"]
    assert buffers["worked_out"]["ring_bytes"] == buffers["allocated"]["ring_bytes"] > 0
    assert buffers["agree"] is None and "no pinned buffer" in buffers["why"]
    assert "transfer" not in result["rounds"]["off-r0"]["memory"]
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["status"] == "dry_run" and verdict["arms"]["default"]["memory"]["verdict"] == "cannot tell"
    assert verdict["arms"]["default"]["memory"]["ceilings"]["vram"] == {
        "verdict": "reported", "ceiling_mib": None, "worst_delta_mib": None}
    assert "Memory: default: cannot tell" in (out / "table.txt").read_text()


@pytest.mark.parametrize(("planted", "code", "said"), [
    ({}, 0, "met"),
    ({"default": {"ooms": 1}}, 1, "not met"),
    ({"default": {"retries": 1}}, 1, "not met"),
    ({"default": {"leak": 64}}, 1, "not met"),
], ids=["clean", "oom", "retry", "leak"])
def test_a_planted_oom_retry_or_leak_in_the_dry_run_is_rejected_by_the_memory_verdict(tmp_path, planted, code, said):
    """The dry run with its allocator's counters planted (three windows, so growth can be told): the clean plant is
    met by the memory verdict and the run stays a dry run; one OOM, one retry more than capture off, or 64 bytes
    more after every reading each make it "not met" and the run fail."""
    proc, out = _dry(tmp_path, "--memory-stand-in-for-test", json.dumps(planted))
    assert proc.returncode == code, proc.stdout[-3000:] + proc.stderr[-3000:]
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["arms"]["default"]["memory"]["verdict"] == said
    assert verdict["status"] == ("dry_run" if code == 0 else "fail")
    assert verdict["arms"]["default"]["verdict"] == "cannot tell"  # the timing of a dry run is never met


@pytest.mark.parametrize(("planted", "more", "arm_set", "own"), [
    ({"off-again": {"retries": 1}}, (), "none", {"off-again": "not met", "default": "cannot tell"}),
    ({"off-again": {"leak": 64}}, (), "none", {"off-again": "not met", "default": "cannot tell"}),
    ({"off-again": {"peak": 2 ** 21}}, ("--max-vram-delta-mib", "1"), "none",
     {"off-again": "not met", "default": "cannot tell"}),
    ({"updates": {"retries": 1}}, (), "opt_in", {"default": "met", "updates": "not met", "probe": "met"}),
], ids=["twin_retry", "twin_leak", "twin_peak_over_a_ceiling", "opt_in_updates_retry"])
def test_a_noisy_twin_or_an_arm_only_reported_not_met_in_memory_leaves_the_dry_run_a_dry_run(
        tmp_path, planted, more, arm_set, own):
    """The dry run with planted counters: one retry more in `off-again` than in `off`, allocated bytes of `off-again`
    that rise after every window, its peak 2 MiB over `off`'s against a 1 MiB ceiling, or one retry more in the
    opt-in set's `updates` than in `default`. Each arm's own memory verdict is printed for it, and the run is a dry
    run that exits 0: neither the twin nor an arm with no limit is the capture being judged."""
    proc, out = _dry(tmp_path, "--memory-stand-in-for-test", json.dumps(planted), *more, arm_set=arm_set)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    verdict = json.loads((out / "verdict.json").read_text())
    assert (verdict["status"], verdict["code"]) == ("dry_run", 0)
    assert {name: verdict["arms"][name]["memory"]["verdict"] for name in own} == own
    table = (out / "table.txt").read_text()
    for name, said in own.items():
        assert f"Memory: {name}: {said} (" in table, table
    assert "Status: dry_run (exit 0)" in table, table


def test_the_opt_in_set_puts_the_update_cost_and_the_probe_cost_each_over_the_default_capture():
    """Three arms after the two capture-off ones. Only `default` has a limit and is paired with capture off; `updates`
    turns on the update sizes alone and `probe` the probe alone, so neither figure holds the other's cost."""
    arms = {a["name"]: a for a in oh.resolve_arms("opt_in", [], None, default_limit=0.03)}
    assert list(arms) == ["off", "off-again", "default", "updates", "probe"]
    assert (arms["default"]["init"], arms["default"]["baseline"], arms["default"]["limit"]) == ({}, "off", 0.03)
    assert (arms["updates"]["init"], arms["updates"]["baseline"], arms["updates"]["limit"]) == ({"updates": True}, "default", None)
    assert arms["probe"]["init"] == {"probe": "batch", "probe_every": 50} and arms["probe"]["baseline"] == "default"
    assert arms["probe"]["limit"] is None
    oh.check_alignment(list(arms.values()), warmup=50, steps=200, window=50)
    odd = oh.normalize_arm({"name": "p", "init": {"probe": "batch", "probe_every": 40}}, default_limit=None)
    with pytest.raises(oh.ArmError, match="probe_every=40 must divide --window"):
        oh.check_alignment([odd], warmup=50, steps=200, window=50)
    with pytest.raises(oh.ArmError, match="probe names what the probe runs"):
        oh.normalize_arm({"name": "p", "init": {"probe": "everything"}}, default_limit=None)


def test_the_cpu_dry_run_of_the_opt_in_set_records_the_probe_and_the_update_sizes_in_their_own_arms(tmp_path):
    """150 timed steps after 50 of warm-up, a probe every 50: four probe records in the probe arm and none
    elsewhere; update sizes in every record of the updates arm and in none elsewhere."""
    out = tmp_path / "run"
    proc = subprocess.run(
        [sys.executable, str(EXAMPLES / "overhead_harness.py"), "--out", str(out), "--model", "toy", "--device", "cpu",
         "--rounds", "1", "--warmup", "50", "--steps", "150", "--compile", "none", "--arm-set", "opt_in"],
        capture_output=True, text=True, timeout=900, env={**os.environ, "PYTHONPATH": str(SRC)})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    rounds = json.loads((out / "result.json").read_text())["rounds"]
    seen = {name: (rounds[f"{name}-r0"]["probe_records"], rounds[f"{name}-r0"]["capture"]["with_update_rms"])
            for name in ("default", "updates", "probe")}
    assert seen == {"default": (0, 0), "updates": (0, 200), "probe": (4, 0)}
    verdict = json.loads((out / "verdict.json").read_text())["arms"]
    assert (verdict["updates"]["verdict"], verdict["probe"]["verdict"]) == ("reported", "reported")
    assert verdict["probe"]["memory"]["verdict"] == "cannot tell"
    assert "no device counter was read (the device counters are CUDA's allocator's: this arm ran on cpu)" in verdict["probe"]["memory"]["why"]


# ---- the ceilings, memray and an older plan, from the command line to the verdict ------------

MIB = 2 ** 20


def _finished(tmp_path, memory, *more, old_plan=False):
    """A one-round CPU run of `off`, `off-again` and `default` that is already measured: its plan and each arm's
    result, with the memory readings given, as the harness would have left them. Returns the arguments that resume
    it, which runs no arm and judges what is there."""
    argv = ["--out", str(tmp_path / "run"), "--model", "toy", "--device", "cpu", "--rounds", "1", "--arm-set", "none",
            "--arm", 'default={"init": {}}', *more]
    args = oh.build_parser().parse_args(argv)
    arms = oh.resolve_arms("none", [oh.parse_arm_option(text) for text in args.arm], None, default_limit=args.limit)
    settings = json.loads(json.dumps(oh._settings(args, arms)))
    if old_plan:
        settings = {key: value for key, value in settings.items() if key not in oh.SETTINGS_SINCE_MEMORY}
    (args.out / "arms").mkdir(parents=True)
    (args.out / "plan.json").write_text(json.dumps({"settings": settings, "rounds": 1, "extended_after_a_look": []}))
    for arm in arms:
        result = {"arm": arm["name"], "round": 0, "state": "measured", "block_ms": 4.0}
        if arm["name"] in memory:
            result["memory"] = memory[arm["name"]]
        (args.out / "arms" / f"{arm['name']}-r0.json").write_text(json.dumps(result))
    return [*argv, "--resume"], args.out


def _memory(**default):
    from test_overhead_memory import block

    return {"off": block(), "off-again": block(), "default": block(capture=True, **default)}


@pytest.mark.parametrize(("over", "said", "code"), [(0, "met", 0), (1, "not met", 1)], ids=["at", "one_byte_over"])
def test_max_vram_delta_mib_is_judged_from_the_command_line_on_both_sides_of_it(tmp_path, over, said, code):
    """Planted: the arm's allocated peak is 3 MiB (and then one byte more) over capture off's 5,000 bytes; the
    ceiling given is 3 MiB."""
    argv, out = _finished(tmp_path, _memory(peak=5000 + 3 * MIB + over), "--max-vram-delta-mib", "3")
    assert oh.main(argv) == code
    found = json.loads((out / "verdict.json").read_text())["arms"]["default"]["memory"]
    assert found["ceilings"]["vram"]["verdict"] == said and found["ceilings"]["vram"]["ceiling_mib"] == 3.0
    assert found["verdict"] == said and found["ceilings"]["host_pinned"]["verdict"] == "reported"
    assert f"against 3 MiB: {said}" in (out / "table.txt").read_text()


def test_a_delta_over_its_ceiling_by_less_than_the_table_shows_is_printed_in_bytes(tmp_path):
    """Planted: the arm's allocated peak one byte over a 3 MiB ceiling, which three decimals of a MiB would print as
    the ceiling itself; at the ceiling the MiB figure is printed."""
    argv, out = _finished(tmp_path / "over", _memory(peak=5000 + 3 * MIB + 1), "--max-vram-delta-mib", "3")
    assert oh.main(argv) == 1
    assert "; vram delta +3145729 bytes against 3 MiB: not met" in (out / "table.txt").read_text()
    argv, out = _finished(tmp_path / "at", _memory(peak=5000 + 3 * MIB), "--max-vram-delta-mib", "3")
    assert oh.main(argv) == 0
    assert "; vram delta +3.000 MiB against 3 MiB: met" in (out / "table.txt").read_text()


def test_a_delta_read_in_one_round_of_two_is_said_not_read_in_every_round_in_the_table(tmp_path):
    """Planted: the arm's peak read in the first of two rounds and not reset in the second, so no worst delta is
    given. The table says the delta was not read in every round, not that it was not read."""
    from test_overhead_memory import block, rounds

    argv, out = _finished(tmp_path, _memory(), "--max-vram-delta-mib", "3")
    assert oh.main(argv) == 0
    result = json.loads((out / "result.json").read_text())
    partial = rounds(block(capture=True))
    partial[1]["default"] = block(capture=True, peak_reset=False)
    result["memory"] = oh.om.judge_memory(partial, result["arms"], planned_rounds=2, max_vram_delta_mib=3.0)
    [line] = [text for text in oh.table(result).splitlines() if text.startswith("Memory: default:")]
    assert line.endswith("; vram delta not read in every round against 3 MiB: cannot tell; host_pinned delta +0.000 MiB")


@pytest.mark.parametrize(("planted", "said", "code"), [
    ({"host_peak": 2 * MIB}, "met", 0), ({"host_peak": 2 * MIB + 1}, "not met", 1), ({"host": False}, "cannot tell", 0),
], ids=["at", "one_byte_over", "no_host_counters"])
def test_max_host_pinned_delta_mib_is_judged_from_the_command_line_and_never_without_the_host_counters(
        tmp_path, planted, said, code):
    """Planted: 2 MiB of pinned host bytes over capture off's none, then one byte more, then a PyTorch with no host
    counters; the ceiling given is 2 MiB. A dry run that cannot tell stays a dry run."""
    argv, out = _finished(tmp_path, _memory(**planted), "--max-host-pinned-delta-mib", "2")
    assert oh.main(argv) == code
    verdict = json.loads((out / "verdict.json").read_text())
    found = verdict["arms"]["default"]["memory"]
    assert found["ceilings"]["host_pinned"]["verdict"] == said and found["verdict"] == said
    assert found["ceilings"]["vram"]["verdict"] == "reported"
    assert verdict["status"] == ("fail" if code else "dry_run")


def test_no_ceiling_is_judged_unless_its_flag_is_given(tmp_path):
    argv, out = _finished(tmp_path, _memory(peak=5000 + 900 * MIB, host_peak=900 * MIB))
    assert oh.main(argv) == 0
    found = json.loads((out / "verdict.json").read_text())["arms"]["default"]["memory"]
    assert found["verdict"] == "met"
    assert found["ceilings"] == {"vram": {"verdict": "reported", "ceiling_mib": None, "worst_delta_mib": 900.0},
                                 "host_pinned": {"verdict": "reported", "ceiling_mib": None, "worst_delta_mib": 900.0}}


@pytest.mark.parametrize("flag", ["--max-vram-delta-mib", "--max-host-pinned-delta-mib"])
@pytest.mark.parametrize("value", ["nan", "inf", "-1", "much"])
def test_a_ceiling_that_is_not_a_size_is_refused(capsys, flag, value):
    """Every delta would pass a comparison with NaN or infinity, so such a ceiling is no ceiling: argparse refuses
    it as it refuses a word, which is before anything runs."""
    with pytest.raises(SystemExit) as stopped:
        oh.build_parser().parse_args(["--out", "run", f"{flag}={value}"])
    assert stopped.value.code == 2 and f"argument {flag}: invalid mebibytes value: '{value}'" in capsys.readouterr().err
    assert vars(oh.build_parser().parse_args(["--out", "run", flag, "0"]))[flag[2:].replace("-", "_")] == 0.0


def test_a_run_planned_before_the_memory_readings_is_resumed_and_its_memory_cannot_be_told(tmp_path, capsys):
    """Its plan has none of the three settings added since and its arms hold no memory readings. Resumed with no new
    flag it goes on, and says of each arm that it has no readings; resumed with a ceiling it is refused, as any
    other change of a plan's settings is."""
    argv, out = _finished(tmp_path, {}, old_plan=True)
    assert "memray" not in json.loads((out / "plan.json").read_text())["settings"]
    assert oh.main(argv) == 0
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["status"] == "dry_run" and verdict["arms"]["default"]["memory"]["verdict"] == "cannot tell"
    assert verdict["arms"]["default"]["memory"]["why"] == "round 1: the arm has no memory readings"
    assert json.loads((out / "plan.json").read_text())["settings"]["memray"] is False
    capsys.readouterr()
    assert oh.main([*argv, "--max-vram-delta-mib", "1"]) == 2
    assert "--resume with other settings than the plan's (max_vram_delta_mib)" in capsys.readouterr().err


def test_memray_asked_for_where_it_is_not_installed_is_refused_before_anything_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "memray", None)  # an import of it fails
    out = tmp_path / "run"
    assert oh.main(["--out", str(out), "--model", "toy", "--device", "cpu", "--rounds", "1", "--warmup", "50",
                    "--steps", "50", "--compile", "none", "--memray"]) == 2
    assert "overhead_harness: --memray: memray is not installed in this environment" in capsys.readouterr().err
    assert not out.exists()


def test_a_memray_run_reads_the_heap_of_each_arm_and_judges_no_timing(tmp_path):
    """With a stand-in `memray` package on the arms' import path (a tracker that writes its file, a reader that gives
    a peak of 7 MiB over 3 allocations): every arm's result holds that reading under its own key, away from the
    pinned counters, and the run says its timings are not judged."""
    package = tmp_path / "stand_in" / "memray"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import types\n__version__ = '0.0-stand-in'\n"
        "class Tracker:\n"
        "    def __init__(self, path):\n        self.path = path\n"
        "    def __enter__(self):\n        open(self.path, 'w').close()\n        return self\n"
        "    def __exit__(self, *error):\n        return False\n"
        "class FileReader:\n"
        "    def __init__(self, path):\n"
        "        open(path).close()\n"
        "        self.metadata = types.SimpleNamespace(peak_memory=7 * 2 ** 20, total_allocations=3)\n")
    out = tmp_path / "run"
    proc = subprocess.run(
        [sys.executable, str(EXAMPLES / "overhead_harness.py"), "--out", str(out), "--model", "toy", "--device", "cpu",
         "--rounds", "1", "--warmup", "50", "--steps", "50", "--compile", "none", "--arm-set", "none",
         "--arm", 'default={"init": {}}', "--memray"],
        capture_output=True, text=True, timeout=900,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(SRC), str(package.parent)])})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads((out / "result.json").read_text())
    for name in ("off", "default"):
        memory = result["rounds"][f"{name}-r0"]["memory"]
        assert memory["supplementary_host_heap"] == {
            "available": True, "tool": "memray", "version": "0.0-stand-in", "note": memory["supplementary_host_heap"]["note"],
            "peak_bytes": 7 * MIB, "allocations": 3}
        assert "part of no ceiling" in memory["supplementary_host_heap"]["note"]
        assert memory["host_pinned"]["available"] is False and "peak_bytes" not in memory["host_pinned"]
    assert "memray was tracing every arm, which slows it: this run's timings are not judged" in result["analysis"]["problems"]
    assert result["analysis"]["arms"]["default"]["verdict"] == "cannot tell"


def _arm_here(tmp_path, monkeypatch, copies, name, init):
    """One arm of the toy model run in this process on the CPU, its session given `copies`, the tests' stand-in for the
    CUDA copier, so that the pinned transfer is live."""
    import warnings

    from tensorquill import capture

    monkeypatch.setattr(capture, "_pinned_backend", lambda device: copies)
    (tmp_path / name).mkdir()
    arm = oh.normalize_arm({"name": name, "init": init, "limit": None}, default_limit=None)
    spec = {"arm": arm, "round": 0, "device": "cpu", "model": "toy", "compile": "none", "backend": None, "warmup": 50,
            "steps": 150, "window": 50, "batch_size": 2, "seq_len": 32, "data_seed": 0, "lora": 0,
            "result": str(tmp_path / name / f"{name}-r0.json")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return oh.run_arm(spec)


def test_an_arm_with_the_pinned_transfer_live_reads_it_through_close_and_its_buffers_agree(tmp_path, monkeypatch):
    """With the stand-in copier the transfer is pinned from the request to the close, and the pool's kept buffers
    are the size worked out from the toy model's counts (at most two of them)."""
    from test_pinned_flush import FakeCopies

    copies = FakeCopies("late")
    memory = _arm_here(tmp_path, monkeypatch, copies, "pinned", {"pinned_flush": True})["memory"]
    assert copies.copies >= 4
    assert memory["transfer"] == {"requested": True, "resolved": True, "live_after_init": True,
                                  "live_after_timed": True, "live_after_close": True, "fallback": False}
    buffers = memory["capture_buffers"]
    assert (buffers["agree"], buffers["why"]) == (True, None), buffers
    assert 1 <= len(buffers["pinned_pool"]["buffers"]) <= 2
    assert set(buffers["pinned_pool"]["buffers"]) == {buffers["worked_out"]["pinned_buffer_bytes"]}


def test_a_transfer_that_falls_back_while_the_session_closes_is_seen_in_the_reading_after_close(tmp_path, monkeypatch):
    """A block of 30 steps leaves 20 of the 200 for `close()` to move. A first run counts the copies; in the second
    the wait for the last one, which only `close()` makes, fails. The session was pinned after `init` and after the
    timed steps and is not after the close, and the judge does not call such an arm met."""
    from test_pinned_flush import FakeCopies

    init = {"pinned_flush": True, "every": 30}
    counted = FakeCopies("late")
    clean = _arm_here(tmp_path, monkeypatch, counted, "counted", init)["memory"]["transfer"]
    assert clean["fallback"] is False and counted.waits == counted.copies >= 7
    failing = FakeCopies("late", fail_wait=lambda copies: copies.waits >= counted.copies)
    memory = _arm_here(tmp_path, monkeypatch, failing, "falls", init)["memory"]
    assert memory["transfer"] == {"requested": True, "resolved": True, "live_after_init": True,
                                  "live_after_timed": True, "live_after_close": False, "fallback": True}
    arms = [{"name": "off", "init": None, "baseline": None}, {"name": "falls", "init": init, "baseline": "off"}]
    found = oh.om.judge_memory({0: {"off": None, "falls": memory}}, arms, planned_rounds=1)["falls"]
    assert found["verdict"] == "cannot tell" and found["transfer_untold"] is True and "fell back" in found["why"]


def test_a_pinned_transfer_asked_for_on_a_cpu_is_reported_as_fallen_back_from_the_resolved_switch(tmp_path):
    """Asked for where there is no CUDA device, the session resolves the switch as asked and runs blocking copies
    from `init` on: the request, the resolved switch and the live mode are three values in the result, and neither
    of the arm's verdicts is met."""
    out = tmp_path / "run"
    proc = subprocess.run(
        [sys.executable, str(EXAMPLES / "overhead_harness.py"), "--out", str(out), "--model", "toy", "--device", "cpu",
         "--rounds", "1", "--warmup", "50", "--steps", "50", "--compile", "none", "--arm-set", "none",
         "--arm", 'pinned={"init": {"pinned_flush": true}}'],
        capture_output=True, text=True, timeout=900, env={**os.environ, "PYTHONPATH": str(SRC)})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads((out / "result.json").read_text())
    assert result["rounds"]["pinned-r0"]["memory"]["transfer"] == {
        "requested": True, "resolved": True, "live_after_init": False, "live_after_timed": False,
        "live_after_close": False, "fallback": True}
    found = result["memory"]["pinned"]
    assert found["transfer"] == {"requested": True, "resolved": True, "live": [False, False, False]}
    assert found["verdict"] == "cannot tell" and "fell back" in found["why"]
    assert result["analysis"]["arms"]["pinned"]["verdict"] == "cannot tell"


def test_a_timing_verdict_of_met_is_withheld_from_an_arm_whose_transfer_fell_back():
    """Planted timings that are met (the arm level with capture off). With the arm's transfer fallen back the timing
    verdict is "cannot tell" and gives the reason; with the transfer as resolved it stays met; a verdict of "not met"
    is left alone."""
    arms = arms_with(cheap=1.0)
    fell = {"off-again": {"transfer_untold": False, "why": ""}, "cheap": {"transfer_untold": True, "why": "round 1: the transfer fell back"}}
    met = oh.analyze(_level(6, 4.0, 4.0), arms)
    oh.withhold_for_transfer(met, {**fell, "cheap": {"transfer_untold": False, "why": ""}})
    assert met["arms"]["cheap"]["verdict"] == "met"
    oh.withhold_for_transfer(met, fell)
    assert (met["arms"]["cheap"]["verdict"], met["arms"]["cheap"]["why"]) == ("cannot tell", "round 1: the transfer fell back")
    assert oh.overall(met, errors={}, dry_run=False, memory=memory_met(met)) == ("not_proven", 3)
    slow = oh.analyze(_level(6, 4.0, 5.0), arms)
    oh.withhold_for_transfer(slow, fell)
    assert slow["arms"]["cheap"]["verdict"] == "not met"
