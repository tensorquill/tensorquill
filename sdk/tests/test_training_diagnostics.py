"""Training summaries use only identified observations of an effective rank-local step."""

import copy
import json

from tensorquill import evidence_moe, evidence_training


def row(step, *, attempt=0, **facts):
    context = dict(v=1, budget=None, canary=None, warmup=None, routers={}, factors={},
                   timing="optimizer_pre", outcome="applied", omitted=0)
    context.update(facts)
    return dict(rank=2, step=step, attempt=attempt, diagnostic_context=context)


def read(*rows):
    state = evidence_training.TrainingDiagnostics()
    state.feed(rows, [])
    return state.result()


def factor(**changes):
    return dict(dict(adapter="default", role="q", factor="b", shape=[8, 2], scale=1., trainable=True), **changes)


def test_factor_comparison_excludes_the_subject_and_incompatible_or_unreadable_peers():
    names = ["small", "normal", "larger", "outlier", "absent"]
    factors = dict.fromkeys(names, factor())
    factors.update(frozen=factor(trainable=False), unknown=factor(scale=None), role=factor(role="k"),
                   adapter=factor(adapter="other"), shape=factor(shape=[2, 8]), a=factor(factor="a"),
                   scaled=factor(scale=2))
    record = row(0, factors=factors)
    record["grad_norms"] = dict.fromkeys(factors, 9)
    del record["grad_norms"]["absent"]
    record["grad_norms"].update(small=.03, normal=2, larger=3, outlier=10000)
    result = read(record)
    assert evidence_training.checked_training(result, 2) == result
    group = result["gradients"]
    assert (group["unit"], group["timing"]) == ("gradient_l2", "optimizer_pre")
    observed = {item["name"]: item for item in group["factors"]}
    small = observed["small"]
    assert (small["norm"], small["median"], small["peers"], small["missing"], small["relative"]) == (.03, 3, 3, 1, .01)
    assert observed["absent"]["reason"] == "missing_gradient"
    assert observed["unknown"]["reason"] == "unknown_scale"
    assert observed["frozen"]["reason"] == "frozen"
    assert observed["a"]["reason"] == "no_peers"
    assert all(observed[name]["relative"] is None for name in ("a", "role", "adapter", "shape", "scaled", "unknown"))
    record["diagnostic_context"]["timing"] = None
    assert {item["relative"] for item in read(record)["gradients"]["factors"]} == {None}


def test_a_measured_zero_is_a_subject_and_cannot_be_a_divisor():
    record = row(0, factors={"first": factor(), "second": factor()})
    record["grad_norms"] = {"first": 0., "second": 2.}
    observed = {item["name"]: item for item in read(record)["gradients"]["factors"]}
    assert observed["first"]["relative"] == 0
    assert observed["second"]["median"] == 0 and observed["second"]["relative"] is None
    assert observed["second"]["reason"] == "zero_reference"


def routed(step, counts, *, attempt=0):
    record = row(step, attempt=attempt, warmup=2, routers={"gate": ["experts"]})
    if counts:
        record["moe"] = {"gate": counts}
    if step == 0 or attempt != 0:
        record["moe_source"] = {"gate": {"form": "counts", "point": "requested"}}
    parameter = dict(source="explicit", layout="stacked", n_experts=2, expert_ids=[1, 0], elements=4,
                     grad_l2=[99., step + .5], weight_l2=[2., 3.], update_rms=[88., 0.], missing={})
    record["expert_parameters"] = dict(v=1, scope="rank", omitted=0, parameters={"experts": parameter})
    return record


def routing(*records):
    moe = evidence_moe._MoeSamples({"gate": 2}, {"gate": 1}, 2.)
    marks = evidence_moe._StarvedMarks(1, .2)
    state = evidence_training.TrainingDiagnostics()
    for record in records:
        effective = moe.inputs.feed([record])
        samples = moe.feed(effective)
        marks.feed(samples)
        state.feed(effective, samples)
    return state.result()


def test_flags_use_eligible_live_windows_and_join_last_flag_by_expert_id():
    result = routing(routed(0, [5, 995]), routed(1, [6, 994]), routed(2, [500, 500]))
    assert evidence_training.checked_training(result, 2) == result
    assert result["starvation"] == {
        "eligible": 3, "omitted": 0, "segments": [
            dict(router="gate", expert=1, attempt="0", first="0", last="1", consecutive=2, recovery="2",
                 warmup=True, point="requested", count=6,
                 parameters=[dict(name="experts", grad_l2=1.5, update_rms=0.)])
        ],
    }
    other = routed(2, [2, 998])
    other["expert_parameters"]["parameters"]["experts"]["n_experts"] = 3
    segment, = routing(other)["starvation"]["segments"]
    assert segment["parameters"] == [] and segment["warmup"] is False


def test_missing_dead_low_traffic_and_restarts_never_prove_recovery():
    for intervening in (routed(1, None), routed(1, [0, 1000]), routed(1, [1, 1]),
                        routed(1, [500, 500], attempt=1), routed(2, [500, 500])):
        result = routing(routed(0, [5, 995]), intervening, routed(3, [500, 500]))
        segment, = result["starvation"]["segments"]
        assert segment["recovery"] is None and segment["consecutive"] == 1
    result = routing(routed(0, [5, 995]), routed(1, [6, 994], attempt=1), routed(2, [500, 500], attempt=1))
    assert [(s["attempt"], s["recovery"]) for s in result["starvation"]["segments"]] == [("0", None), ("1", "2")]


def step(i, loss, norm, **facts):
    record = row(i, **facts)
    if loss is not None:
        record["training_loss"] = dict(name="train/loss", value=loss, contributions=2)
    return dict(record, scalars={"train/loss": 90}, clip_grad_norm=norm)


def test_initial_trajectory_uses_backward_sums_and_known_attempt_denominators():
    rows = [step(i, loss, norm, budget=16) for i, (loss, norm) in
            enumerate([(0, 1), (8, 4), ("nan", "inf"), (2, 3), (50, 50)])]
    rows[1]["diagnostic_context"]["outcome"] = "skipped"
    rows[1]["step_skipped"] = True
    rows[2]["diagnostic_context"]["outcome"] = "skipped"
    for record, coefficient in zip(rows[:2], [1., .5], strict=True):
        call = dict(ordinal=1, source="explicit", algorithm="norm", outcome="completed", scope="rank",
                    gradients="present", coefficient=coefficient)
        record["clipping"] = dict(version=1, calls=[call], omitted=0)
    result = read(*rows)
    assert evidence_training.checked_training(result, 2) == result
    early = result["early"]
    assert (early["kind"], early["start"], early["stop"], early["observed"], early["complete"]) == (
        "initial", "0", "4", 4, True)
    assert (early["clipped"], early["clip_checked"], early["skipped"], early["outcome_checked"]) == (1, 2, 1, 3)
    assert result["not_checked"]["outcome"] == 1
    assert early["loss"] == dict(first=dict(step="0", attempt="0", value=0), peak=dict(step="1", attempt="0", value=8),
                                 latest=dict(step="3", attempt="0", value=2), observed=4, change=-6,
                                 nonfinite=dict(step="2", attempt="0", value="nan"))
    assert early["gradient"]["peak"] == dict(step="1", attempt="0", value=4)
    assert early["gradient"]["nonfinite"]["value"] == "inf"
    assert early["gradient"]["timing"] == "pre_clip"


def test_explicit_canary_unknown_budget_and_sparse_or_resumed_range():
    rows = [step(i, i, i, canary=[1, 4]) for i in (0, 1, 3, 4)]
    early = read(*rows)["early"]
    assert (early["kind"], early["first"], early["last"], early["observed"]) == ("canary", "1", "3", 2)
    assert early["complete"] is False and early["loss"]["peak"]["value"] == 3
    for facts in ({}, {"budget": 100}):
        tail = read(step(80, None, 3, attempt=2, **facts), step(81, 5, 4, attempt=2, **facts))["early"]
        assert (tail["kind"], tail["complete"], tail["first"], tail["last"]) == ("observed", False, "80", "81")
        assert tail["loss"]["first"] is None and tail["loss"]["latest"] == dict(attempt="2", step="81", value=5)
        assert tail["loss"]["observed"] == 1


def test_invalid_context_and_untrusted_saved_summaries_cannot_publish_private_or_unbounded_fields():
    assert read({"rank": 2, "step": 0}) is None
    record = row(0, factors={"model.layer1": factor()})
    result = read(record)
    assert evidence_training.checked_training(json.loads(json.dumps(result)), 2) == result
    assert evidence_training.checked_training(result, 0) is None
    for key, value in (("name", "api_key"), ("role", "a/b"), ("token", "private"), ("norm", float("nan")),
                       ("shape", [True, 1]), ("relative", 1.)):
        bad = copy.deepcopy(result)
        bad["gradients"]["factors"][0][key] = value
        assert evidence_training.checked_training(bad, 2) is None
    record["diagnostic_context"]["extra"] = "private"
    assert read(record)["not_checked"]["invalid_context"] == 1


def test_more_than_32_simultaneous_flags_keep_bounded_contiguous_histories():
    moe = evidence_moe._MoeSamples({"gate": 41}, {"gate": 1}, 2.)
    marks = evidence_moe._StarvedMarks(1, .2)
    records = []
    for i, counts in enumerate(([1] * 40 + [10000], [2] * 40 + [10000], [300] * 41)):
        records.append(dict(row(i), moe={"gate": counts}))
    samples = moe.feed(moe.inputs.feed(records))
    marks.feed(samples)
    state = evidence_training.TrainingDiagnostics()
    state.feed(records, samples)
    result = state.result()
    assert result["not_checked"]["omitted"] > 0
    segments = result["starvation"]["segments"]
    assert len(segments) == 32 and len({s["expert"] for s in segments}) == 32
    assert all(s["consecutive"] == 2 and s["recovery"] == "2" for s in segments)
    assert evidence_training.checked_training(result, 2) == result


def test_late_and_nonfinite_readings_cannot_replace_the_baseline():
    initial = step(0, None, float("inf"), budget=10, outcome="applied")
    initial["step_skipped"] = True
    later = step(1, 5., 4., budget=10)
    early = read(initial, later)["early"]
    assert early["loss"]["first"] is None and early["loss"]["latest"]["value"] == 5.
    assert early["gradient"]["first"] is None and early["gradient"]["nonfinite"]["value"] == "inf"
    assert early["clipped"] == early["clip_checked"] == 0
    assert (early["skipped"], early["outcome_checked"]) == (1, 2)


def test_a_repeated_step_interrupts_persistence_even_if_it_first_looked_clear():
    result = routing(routed(0, [5, 995]), routed(1, [500, 500]), routed(1, [6, 994]), routed(2, [500, 500]))
    assert result["not_checked"]["duplicate"] == 1
    assert [s["recovery"] for s in result["starvation"]["segments"]] == [None, "2"]
