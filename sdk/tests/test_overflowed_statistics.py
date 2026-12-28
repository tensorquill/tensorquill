"""A statistic that overflowed float32 while summing finite values is never a `non_finite` value (FIX-overflow,
Dec 13, 2026, after the validation runs of Dec 12 found two false `non_finite` incidents).

The rule: `non_finite` fires only when a value of the tensor itself is NaN or infinite. For a layer that is read from
its `abs_max`, the largest magnitude of its output: an `abs_max` that is not finite (or not recorded) is a non-finite
value, and a `mean` or `std` that reads inf or NaN while the `abs_max` beside it is finite and large enough for a
float32 sum of at most 2**63 such values to overflow (`evidence_steps.OVERFLOW_PEAK`) overflowed in its sum and is
reported under `not_checked` as `layer_overflow` with the finite peak. A parameter's gradient norm is still summed
in float32, so a finite norm above about 1.8e19 is recorded as inf and raises `non_finite`: a documented limit, held
by the last test."""

from __future__ import annotations

import json
import math
import random

import pytest
import torch

import tensorquill
from tensorquill import evidence as ev
from tensorquill import evidence_activations as ev_activations
from tensorquill.evidence_steps import overflowed_stats
from tensorquill import judge as jd


def layer(mean, std, abs_max, zero_frac=0.0):
    return {"mean": mean, "std": std, "abs_max": abs_max, "zero_frac": zero_frac}


def records_with(stats_at: dict[int, dict], steps: int = 6) -> list[dict]:
    out = []
    for step in range(steps):
        stats = stats_at.get(step, layer(0.0, 1.0, 3.0))
        out.append({"run_id": "ovf", "rank": 0, "attempt": 1, "step": step, "grad_norm": 1.0,
                    "grad_norms": {"blk.weight": 1.0}, "layers": {"blk": stats, "other": layer(0.0, 1.0, 3.0)}})
    return out


def non_finite(evidence: dict) -> list[dict]:
    return [i for i in evidence["incidents"] if i["kind"] == "non_finite"]


def overflow_entry(evidence: dict) -> dict | None:
    return next((n for n in evidence.get("not_checked", []) if n.get("check") == "layer_overflow"), None)


@pytest.mark.parametrize("stats, names", [
    (layer(0.0, "inf", 1e18), ["std"]),
    (layer("inf", "inf", 3e37), ["mean", "std"]),
    (layer("nan", "nan", 3e38), ["mean", "std"]),
    (layer(0.0, math.inf, 1e18), ["std"]),
    (layer("inf", 0.0, 1e35), ["mean"]),
    (layer(0.0, "inf", 3.1e9), ["std"]),
    (layer("-inf", 1.0, 3.7e19), ["mean"]),
])
def test_a_mean_or_std_not_finite_beside_a_finite_abs_max_is_an_overflow_not_non_finite(stats, names):
    evidence = tensorquill.build_evidence(records_with({2: stats, 4: stats}))
    assert non_finite(evidence) == []
    entry = overflow_entry(evidence)
    assert entry is not None and entry["coverage"] == "partial" and "kinds" not in entry
    assert entry["modules"] == ["blk"] and entry["step"] == 2 and entry["steps"] == 2 and entry["last_step"] == 4
    peak = stats["abs_max"]
    assert entry["overflowed"] == {"blk": {"step": 2, "stats": names, "abs_max": peak}}
    assert "blk: " + " and ".join(names) + " at step 2" in entry["reason"]
    assert evidence["kind_checks"]["non_finite"]["value"] == "checked"


@pytest.mark.parametrize("stats", [
    layer("nan", "nan", "inf"),
    layer("nan", "nan", "-inf"),
    layer("nan", "nan", "nan"),
    layer(0.0, "inf", math.inf),
    {"mean": 0.0, "std": "inf"},
    layer(0.0, "inf", None),
    layer(0.0, "inf", "1e18"),
    layer(0.0, 1.0, 3.0, "nan"),
    layer("nan", 1.0, 1.0),
    layer(0.0, "inf", 1.0),
    layer(math.nan, 1.0, 1e18),
    layer("inf", 0.0, 3.6e19),
    layer(0.0, "inf", 3.0e9),
])
def test_a_layer_whose_statistic_cannot_have_overflowed_is_still_non_finite(stats):
    """No finite abs_max, or one too small for float32 sums of at most 2**63 such values to overflow the statistic
    (3.7e19 for a mean, 3.0e9 for a std: `OVERFLOW_PEAK`), and a statistic that is not finite is raised."""
    evidence = tensorquill.build_evidence(records_with({3: stats}))
    hits = non_finite(evidence)
    assert len(hits) == 1 and hits[0]["step"] == 3 and hits[0]["layers"] == ["blk"]
    assert overflow_entry(evidence) is None


def test_an_overflow_before_a_true_non_finite_value_leaves_the_incident_at_the_true_one():
    records = records_with({1: layer(0.0, "inf", 1e18), 4: layer("nan", "nan", "nan")}, steps=8)
    evidence = tensorquill.build_evidence(records)
    hits = non_finite(evidence)
    assert len(hits) == 1 and hits[0]["step"] == 4 and hits[0]["layers"] == ["blk"]
    entry = overflow_entry(evidence)
    assert entry["step"] == 1 and entry["steps"] == 1


def test_one_record_with_both_names_only_the_layer_that_held_a_non_finite_value():
    records = records_with({}, steps=4)
    records[2]["layers"] = {"blk": layer(0.0, "inf", 1e18), "other": layer("nan", "nan", "inf")}
    evidence = tensorquill.build_evidence(records)
    assert non_finite(evidence)[0]["layers"] == ["other"]
    assert overflow_entry(evidence)["modules"] == ["blk"]


def test_an_overflow_on_a_skipped_step_is_no_non_finite_either():
    records = records_with({2: layer(0.0, "inf", 1e18)})
    records[2]["step_skipped"] = True
    evidence = tensorquill.build_evidence(records)
    assert non_finite(evidence) == [] and overflow_entry(evidence)["step"] == 2


def test_the_rank_judge_fed_one_record_at_a_time_gives_the_same_entry():
    records = records_with({1: layer(0.0, "inf", 1e18), 3: layer("nan", "inf", 4e19), 5: layer("nan", "nan", "nan")},
                           steps=9)
    records[3]["layers"]["other"] = layer(0.0, "inf", 5e17)
    whole = tensorquill.build_evidence(records)
    judge = ev.RankJudge()
    for record in records:
        assert judge.feed([dict(record)]) == "ok"
    fed = judge.evidence()
    assert overflow_entry(fed) == overflow_entry(whole)
    assert non_finite(fed) == non_finite(whole)
    assert overflow_entry(whole)["overflowed"]["other"] == {"step": 3, "stats": ["std"], "abs_max": 5e17}
    assert overflow_entry(whole)["overflowed"]["blk"] == {"step": 1, "stats": ["std"], "abs_max": 1e18}


def test_the_judges_report_carries_the_entry():
    evidence = tensorquill.build_evidence(records_with({2: layer(0.0, "inf", 1e18)}))
    report = jd.report_from_evidence(evidence, attempt=1, last_step=5, steps=6)
    assert overflow_entry(report) == overflow_entry(evidence)


def one_layer(stats_at: dict[int, dict], steps: int = 60, usual: dict | None = None) -> list[dict]:
    """Records of one layer, `blk`: `usual` (std 1, abs_max 3) on every step but those `stats_at` names."""
    usual = usual or layer(0.0, 1.0, 3.0)
    return [{"run_id": "ovf", "rank": 0, "attempt": 1, "step": step, "grad_norm": 1.0,
             "layers": {"blk": stats_at.get(step, usual)}} for step in range(steps)]


def incidents_of(evidence: dict, kind: str) -> list[dict]:
    return [i for i in evidence["incidents"] if i["kind"] == kind]


# A layer whose std can overflow: abs_max 4e9 is above OVERFLOW_PEAK["std"] (3.0e9).
WIDE = layer(0.0, 1e9, 4e9)
WIDE_OVERFLOWED = layer(0.0, "inf", 4e9)


def test_a_peak_beside_a_std_that_overflowed_is_still_compared_with_its_baseline():
    """The std that overflowed is not judged; the finite abs_max beside it is. A peak of 1e18 against a baseline of 3
    is the same `activation_spike` beside an overflowed std as beside a finite std of 5e17, and the run is unhealthy,
    with `layer_overflow` still listed."""
    overflowed = tensorquill.build_evidence(one_layer({50: layer(0.0, "inf", 1e18)}))
    finite = tensorquill.build_evidence(one_layer({50: layer(0.0, 5e17, 1e18)}))
    spike = incidents_of(overflowed, "activation_spike")
    assert spike == incidents_of(finite, "activation_spike")
    assert len(spike) == 1 and spike[0]["step"] == 50 and spike[0]["affected_steps"] == 1
    assert spike[0]["modules"] == [{"module": "blk", "stat": "abs_max", "value": 1e18, "baseline": 3.0,
                                    "ratio": 1e18 / 3.0, "score": None, "score_note": "no_dispersion"}]
    assert overflowed["run_state"]["state"] == finite["run_state"]["state"] == "unhealthy"
    assert {"state": "degraded", "code": "not_checked", "checks": ["layer_overflow"],
            "detail": "not checked: layer_overflow"} in overflowed["run_state"]["reasons"]
    assert overflow_entry(overflowed)["modules"] == ["blk"] and non_finite(overflowed) == []
    assert overflowed["kind_checks"]["activation_spike"] == finite["kind_checks"]["activation_spike"]


@pytest.mark.parametrize("cuts", [[50], [51], list(range(1, 60))],
                         ids=["overflow_first_of_a_piece", "overflow_last_of_a_piece", "one_record_at_a_time"])
def test_the_rank_judge_fed_in_pieces_compares_that_peak_as_build_evidence_does(cuts):
    records = one_layer({50: layer(0.0, "inf", 1e18)})
    judge = ev.RankJudge()
    for start, end in zip([0, *cuts], [*cuts, len(records)]):
        assert judge.feed([dict(record) for record in records[start:end]]) == "ok"
        assert judge.evidence() == tensorquill.build_evidence(records[:end])
    assert [i["step"] for i in incidents_of(judge.evidence(), "activation_spike")] == [50]


def test_a_std_spike_and_a_drift_beside_overflowed_rows_are_judged_on_the_rows_read_whole():
    """Rows whose std overflowed are in no window: 60 rows at std 1e9, 45 overflowed, then 6e9 is a std spike at step
    105 against the 50 rows before the overflow; and 110 rows at 1e9, then rows at 4e9 with every fifth overflowed,
    drift at step 117, as if those rows were not there."""
    spike = one_layer({**{s: WIDE_OVERFLOWED for s in range(60, 105)}, 105: layer(0.0, 6e9, 4e9)}, steps=106,
                      usual=WIDE)
    found = incidents_of(tensorquill.build_evidence(spike), "activation_spike")
    assert [(i["step"], i["modules"][0]["stat"], i["modules"][0]["baseline"]) for i in found] == [(105, "std", 1e9)]
    drift = one_layer({s: WIDE_OVERFLOWED if (s - 110) % 5 == 0 else layer(0.0, 4e9, 4e9) for s in range(110, 170)},
                      steps=170, usual=WIDE)
    found = incidents_of(tensorquill.build_evidence(drift), "activation_drift")
    assert [(i["step"], i["modules"][0]["stat"]) for i in found] == [(117, "std")]


@pytest.mark.parametrize("kept, peak, spike", [
    (1, 4e9, None), (9, 2e10, None), (10, 2e10, ("abs_max", 2e10, 4e9)),
], ids=["one_std_read_then_a_large_std", "nine_rows_kept_then_a_peak", "ten_rows_kept_then_a_peak"])
def test_an_overflowed_row_is_compared_only_once_ten_rows_are_kept(kept, peak, spike):
    """Every std overflowed from step 0, then `kept` rows read whole from step 120, then a row with std 6e9 (the first
    case) or an overflowed std beside a peak: a layer is compared from its tenth kept row, whatever the row."""
    stats = {s: WIDE_OVERFLOWED for s in range(120)}
    last = 120 + kept
    stats[last] = layer(0.0, 6e9, peak) if kept == 1 else layer(0.0, "inf", peak)
    found = incidents_of(tensorquill.build_evidence(one_layer(stats, steps=last + 1, usual=WIDE)), "activation_spike")
    if spike is None:
        assert found == []
    else:
        hit = found[0]["modules"][0]
        assert found[0]["step"] == last and (hit["stat"], hit["value"], hit["baseline"]) == spike


def test_a_layer_whose_std_overflows_from_one_step_on_is_compared_with_its_last_rows_read_whole():
    """From step 50 on the peak is 1e18 and the std overflows: no such row is kept, so each is compared with the 50 rows
    before step 50 and each is a spike; with a finite std of 5e17 the peaks are kept and the spike stops after 25."""
    overflowed = tensorquill.build_evidence(one_layer({s: layer(0.0, "inf", 1e18) for s in range(50, 120)}, steps=120))
    finite = tensorquill.build_evidence(one_layer({s: layer(0.0, 5e17, 1e18) for s in range(50, 120)}, steps=120))
    assert [(i["step"], i["affected_steps"]) for i in incidents_of(overflowed, "activation_spike")] == [(50, 70)]
    assert [(i["step"], i["affected_steps"]) for i in incidents_of(finite, "activation_spike")] == [(50, 25)]


def test_the_zero_frac_of_an_overflowed_row_is_in_no_dead_output_baseline():
    """30 overflowed rows with zero_frac 0, then 40 at 0.3: those rows are not counted, so 40 rows are kept and the
    dead-output rule, which needs 60, judges nothing."""
    records = one_layer({**{s: layer(0.0, "inf", 4e9, 0.0) for s in range(30)},
                         **{s: layer(0.0, 1e9, 4e9, 0.3) for s in range(30, 70)}}, steps=70)
    assert incidents_of(tensorquill.build_evidence(records), "dead_activations") == []


def mixed_sequence(seed: int) -> tuple[list[dict], set[tuple[int, str]]]:
    """Two layers whose outputs can overflow a std sum, with seeded noise, std and peak spikes, a std drift, dead
    outputs, and rows whose std overflowed (singly, in runs, or from a step on), some beside a peak of 1e18."""
    rng = random.Random(seed)
    steps = rng.choice([90, 130, 170])
    plan = {name: [(rng.choice(["peak", "std", "drift", "dead"]), rng.randrange(steps)) for _ in range(rng.randint(0, 3))]
            for name in ("a", "b")}
    excused: set[tuple[int, str]] = set()
    for name in ("a", "b"):
        shape, at = rng.choice(["single", "run", "from_on", "scattered"]), rng.randrange(steps)
        rows = {"single": [at], "run": range(at, min(steps, at + rng.randint(2, 30))), "from_on": range(at, steps),
                "scattered": rng.sample(range(steps), rng.randint(2, 15))}[shape]
        excused.update((step, name) for step in rows)
    records = []
    for step in range(steps):
        layers = {}
        for name in ("a", "b"):
            noise = rng.uniform(0.9, 1.1)
            stats = layer(0.0, 1e9 * noise, 4e9 * noise, 0.05)
            for kind, at in plan[name]:
                if kind == "peak" and step == at:
                    stats["abs_max"] *= 8.0
                elif kind == "std" and step == at:
                    stats["std"] *= 7.0
                elif kind == "drift" and step >= at:
                    stats["std"] *= 4.0
                elif kind == "dead" and step >= at:
                    stats["zero_frac"] = 0.5
            if (step, name) in excused:
                stats["std"] = rng.choice(["inf", "nan", math.inf])
                if rng.random() < 0.3:
                    stats["abs_max"] = 1e18
            layers[name] = stats
        records.append({"run_id": "ovf", "rank": 0, "attempt": 1, "step": step, "grad_norm": 1.0, "layers": layers})
    return records, excused


def every_hit(records: list[dict], monkeypatch) -> list[tuple]:
    """Every hit the activation rules found, at every step (not only the first, which an incident keeps)."""
    seen: list[tuple] = []

    def report(self, kind, record, hits):
        seen.extend((kind, int(record["step"]), json.dumps(hit, sort_keys=True)) for hit in hits)

    with monkeypatch.context() as patch:
        patch.setattr(ev_activations._ActivationAnomalies, "_report", report)
        ev_activations.detect_activation_anomalies(records)
    return sorted(seen)


@pytest.mark.parametrize("seed", range(40))
def test_an_overflowed_row_changes_nothing_but_its_own_peak_hit(seed, monkeypatch):
    """The rule stated as a property: a sequence judges as the same sequence with every overflowed row's layer entry
    taken out, but for the abs_max hits at those rows. The drift and dead-output incidents are equal whole, and so is
    every hit at every step apart from those."""
    records, excused = mixed_sequence(seed)
    assert all("std" in overflowed_stats(records[step]["layers"][name]) for step, name in excused)
    stripped = [{**r, "layers": {n: s for n, s in r["layers"].items() if (r["step"], n) not in excused}} for r in records]
    whole, without = tensorquill.build_evidence(records), tensorquill.build_evidence(stripped)
    for kind in ("activation_drift", "dead_activations"):
        assert incidents_of(whole, kind) == incidents_of(without, kind)
    own = [hit for hit in every_hit(records, monkeypatch) if not (
        hit[0] == "activation_spike" and (hit[1], json.loads(hit[2])["module"]) in excused)]
    assert own == every_hit(stripped, monkeypatch)
    assert all(json.loads(hit[2])["stat"] == "abs_max" for hit in every_hit(records, monkeypatch)
               if hit[0] == "activation_spike" and (hit[1], json.loads(hit[2])["module"]) in excused)


@pytest.mark.parametrize("peak, steps", [(1.9e10, []), (2e10, [50])])
def test_a_peak_beside_an_overflowed_std_is_held_to_the_same_factor(peak, steps):
    """4.75 times the baseline of 4e9 is no spike, 5 times is one; the std beside it is not compared."""
    evidence = tensorquill.build_evidence(one_layer({50: layer(0.0, "inf", peak)}, usual=WIDE))
    assert [i["step"] for i in incidents_of(evidence, "activation_spike")] == steps
    assert evidence["run_state"]["state"] == ("unhealthy" if steps else "degraded")
    assert evidence["kind_checks"]["activation_spike"]["value"] == "checked"


@pytest.mark.parametrize("stats, raised", [
    (layer(0.0, "nan", 1e9), True),
    (layer(0.0, "inf", "inf"), True),
    (layer(0.0, 1.0, "inf"), True),
    (layer(0.0, "inf", 10**400), True),
    (layer(0.0, "inf", 1e18, "nan"), True),
    ({"mean": 0.0, "abs_max": 1e18, "zero_frac": 0.0}, False),
], ids=["nan_std_below_the_overflow_peak", "abs_max_inf", "abs_max_inf_beside_a_finite_std", "abs_max_unreadable",
        "zero_frac_nan", "no_std"])
def test_a_row_with_a_value_no_overflow_excuses_is_still_not_compared(stats, raised):
    """A std not finite beside a peak too small for it to have overflowed (a NaN in the output), an abs_max or
    zero_frac that is not a finite number, or no std: the row is passed over by the activation rules, and
    `non_finite` speaks for a value that is not finite."""
    evidence = tensorquill.build_evidence(one_layer({50: stats}))
    assert incidents_of(evidence, "activation_spike") == []
    assert [i["step"] for i in non_finite(evidence)] == ([50] if raised else [])


def test_a_row_whose_mean_alone_overflowed_is_compared_as_before():
    evidence = tensorquill.build_evidence(one_layer({50: layer("inf", 1.0, 1e20)}))
    spike = incidents_of(evidence, "activation_spike")
    assert len(spike) == 1 and spike[0]["step"] == 50
    assert spike[0]["modules"][0]["stat"] == "abs_max" and spike[0]["modules"][0]["value"] == 1e20
    assert overflow_entry(evidence)["overflowed"] == {"blk": {"step": 50, "stats": ["mean"], "abs_max": 1e20}}


def capture_grads(tmp_path, model, fill, steps=2, device="cpu", dtype=None):
    path = tmp_path / "run.jsonl"
    if dtype is not None:
        model = model.to(dtype)
    model = model.to(device)
    model.weight.register_hook(fill)
    session = tensorquill.init(model, run_id="ovf", sink=tensorquill.JsonlSink(path), every=1, capture="full",
                               heartbeat_seconds=None, stack_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with session:
        for _ in range(steps):
            optimizer.zero_grad()
            model(torch.randn(2, 64, device=device, dtype=dtype)).float().sum().backward()
            optimizer.step()
    records = tensorquill.load_records(path)
    return records, tensorquill.build_evidence(records)


def test_a_finite_gradient_whose_squares_overflow_float32_is_still_recorded_as_inf(tmp_path):
    """The documented limit (sdk/README.md, "`non_finite` and overflowed statistics"): a parameter's gradient norm is
    summed in float32 from its squares, so 4096 finite values of 1e18 (a norm of 6.4e19, squares of 1e36 summing past
    3.4e38) are recorded as inf and raise non_finite. A fix that summed in float64 on CUDA cost +0.75% of step time
    and was not taken (Dec 13, 2026); held here so a change is seen."""
    records, evidence = capture_grads(tmp_path, torch.nn.Linear(64, 64), lambda g: torch.full_like(g, 1e18))
    assert records[-1]["grad_norms"]["weight"] in ("inf", math.inf)
    assert non_finite(evidence)[0]["gradients"] == ["weight"]


@pytest.mark.parametrize("valid, lost", [(0, 3), (50, 80), (110, 10)])
def test_no_recent_usable_std_leaves_drift_unavailable_without_losing_the_peak(tmp_path, valid, lost):
    from test_judge_report import _j5

    records = one_layer({s: layer(0.0, "inf", 2e10) for s in range(valid, valid + lost)},
                        steps=valid + lost, usual=WIDE)
    evidence = tensorquill.build_evidence(records)
    check = evidence["kind_checks"]["activation_drift"]
    assert check["value"] == "unavailable" and check["check"] == "layer_overflow"
    assert check["modules_not_judged"] == ["blk"] and not check["enough_history"]
    assert overflow_entry(evidence)["kinds"] == ["activation_drift"]
    assert incidents_of(evidence, "activation_drift") == []
    assert evidence["kind_checks"]["activation_spike"]["value"] == "checked"
    assert evidence["kind_checks"]["dead_activations"]["value"] == "checked"
    if valid >= 10:
        assert incidents_of(evidence, "activation_spike")[0]["affected_steps"] == lost
    assert _j5(tmp_path, records) == []
    records[0]["layers_not_read"] = {"missing": "no tensor"}
    evidence = tensorquill.build_evidence(records)
    check = evidence["kind_checks"]["activation_drift"]
    assert check["value"] == "unavailable" and check["modules_not_judged"] == ["blk", "missing"]
    peer = tensorquill.build_evidence([dict(row, rank=1) for row in one_layer({}, steps=120, usual=WIDE)])
    combined = ev.combine_rank_evidence({0: evidence, 1: peer})["kind_checks"]["activation_drift"]
    assert combined["value"] == "unavailable" and combined["modules_not_judged"] == ["blk", "missing"]
    assert combined["modules_not_judged_by_rank"] == {"0": ["blk", "missing"]}


def test_recent_drift_coverage_is_per_module_and_tracks_the_retained_history():
    from test_rank_judge import _feed_all, _one_feed

    records = one_layer({s: WIDE_OVERFLOWED for s in range(110, 120)}, steps=121, usual=WIDE)
    judge = ev.RankJudge()
    for piece, expected in ((records[:119], "checked"), (records[119:120], "unavailable"), (records[120:], "checked")):
        assert judge.feed(piece) == "ok"
        evidence = judge.evidence()
        assert evidence["kind_checks"]["activation_drift"]["value"] == expected
        assert overflow_entry(evidence) is not None
    assert judge.evidence() == tensorquill.build_evidence(records)
    rollback = [*records[:120], dict(records[-1], attempt=2, step=110)]
    assert _feed_all(rollback, 3)[0] == _one_feed(rollback)
    assert overflow_entry(tensorquill.build_evidence(rollback)) is None
    short = tensorquill.build_evidence([*records[:109], records[110]])["kind_checks"]["activation_drift"]
    assert short["value"] == "checked" and short["records"] == 109 and not short["enough_history"]
    for extra in ({}, {"zero_frac": None}):
        stats = {"std": "inf", "abs_max": 1e18, **extra}
        lost = one_layer({s: stats for s in range(110, 120)}, steps=120, usual=WIDE)
        evidence = tensorquill.build_evidence(lost)
        drift = evidence["kind_checks"]["activation_drift"]
        assert drift["value"] == "unavailable" and not drift["enough_history"]
        assert drift["modules_not_judged"] == ["blk"] and not incidents_of(evidence, "activation_spike")
        assert _feed_all(lost, 7)[0] == _one_feed(lost)
    mixed = records[:120]
    mixed[0]["layers_not_read"] = {"missing": "no tensor"}
    for row in mixed:
        row["layers"]["peer"] = WIDE if row["step"] < 110 else layer(0.0, 4e9, 4e9)
    evidence = tensorquill.build_evidence(mixed)
    check = evidence["kind_checks"]["activation_drift"]
    assert check["value"] == "checked" and check["enough_history"] and "kinds" not in overflow_entry(evidence)
    assert check["modules_not_judged"] == ["blk", "missing"]
    assert evidence["kind_checks"]["activation_spike"]["modules_not_judged"] == ["missing"]
    assert incidents_of(evidence, "activation_drift")[0]["modules"][0]["module"] == "peer"
    other = tensorquill.build_evidence([dict(row, rank=1) for row in one_layer({}, steps=120, usual=WIDE)])
    combined = ev.combine_rank_evidence({0: evidence, 1: other})
    assert combined["kind_checks"]["activation_drift"]["modules_not_judged_by_rank"] == {"0": ["blk", "missing"]}
