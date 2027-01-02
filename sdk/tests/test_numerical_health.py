"""Diagnostics on the updates that survive replay, with explicit gaps in each measurement."""

import copy
import json
import math
from collections import UserString
from enum import Enum, StrEnum

import tensorquill as tq
from tensorquill.flight_rows import record_to_row, row_to_record


def row(step, loss=1., *, attempt=0, **facts):
    boundary = dict(v=1, budget=None, canary=None, warmup=None, routers={}, factors={},
                    timing="optimizer_pre", outcome="applied", omitted=0)
    context = dict(v=1, loss_window=3, output_weights=[], dtypes={}, weights=None, pre_complete=True, post_complete=True)
    return dict(step=step, rank=0, attempt=attempt, diagnostic_context=boundary, numerical_context=context,
                training_loss=dict(name="train/loss", value=loss, contributions=1), **facts)


def read(rows):
    value = tq.build_evidence(rows)["numerical_health"]
    from tensorquill import evidence_health

    assert evidence_health.checked_health(json.loads(json.dumps(value, allow_nan=False)), 0) == value
    return value


def test_zero_norms_require_consecutive_applied_updates_of_one_scope_and_timing():
    rows = [row(i, clip_grad_norm=0., grad_norm=0., grad_norms={"p": 0.}) for i in range(13)]
    rows[2].update(step_skipped=True)
    rows[2]["diagnostic_context"]["outcome"] = "skipped"
    del rows[4]
    rows[4]["clip_grad_norm_whole"] = True
    rows[5]["diagnostic_context"]["timing"] = None
    rows[6]["clip_grad_norm"] = float("inf")
    rows[7].update(grad_norm=None, grads_not_read={"p": "partial"})
    rows[8]["attempt"] = 1
    rows[9].update(attempt=1, grad_norm=1., grad_norms={"p": 1.})
    rows[10].update(attempt=1, step_skipped_not_read="unavailable")
    rows[11]["attempt"] = 1
    value = read(rows)
    series = [(s["first"], s["last"], s["count"], s["scope"]) for s in value["streaks"]
              if s["timing"] == "pre_clip"]
    assert series == [("0", "1", 2, "rank"), ("3", "3", 1, "rank"), ("5", "5", 1, "job"),
                      ("6", "6", 1, "rank"), ("8", "8", 1, "rank"), ("9", "10", 2, "rank"),
                      ("12", "12", 1, "rank")]
    after = [(s["first"], s["count"]) for s in value["streaks"] if s["timing"] == "post_clip"]
    assert after == [("0", 2), ("3", 1), ("5", 1), ("7", 1), ("9", 1), ("12", 1)]
    assert value["not_checked"]["application"] == 2 and value["not_checked"]["gap"] == 1

    whole = row(0, clip_grad_norm_whole=True, clip_grad_norm=0., grad_norm=0., grad_norms={"p": None},
                grads_not_read={"p": "partial"})
    for total, norms in ((0., {"p": None}), (0., {"p": 1.}), (0., {"": 0.}), (0., {False: 0.}),
                         (1., {"p": 0.}), (1., {"p": -1.}), (1., {"p": True}), (1., {"p": float("inf")}),
                         (1., {"p": 1., "q": None})):
        bad = read([dict(whole, grad_norm=total, grad_norms=norms)])
        assert bad["streaks"] == []
        assert bad["not_checked"]["pre_clip"] == bad["not_checked"]["post_clip"] == 1
    mixed = read([dict(whole, grad_norm=5., grad_norms={"p": 0., "block.w": 3., "block.b": 4.})])
    assert [(s["timing"], s["scope"]) for s in mixed["streaks"]] == [("pre_clip", "job")]
    assert "post_clip" not in mixed["not_checked"]
    whole["numerical_context"]["post_complete"] = False
    whole["clipping"] = dict(version=1, omitted=0, calls=[
        dict(ordinal=1, algorithm="norm", outcome="completed", gradients="present", scope="whole")])
    assert [(s["timing"], s["scope"]) for s in read([whole])["streaks"]] == [("pre_clip", "job")]
    whole["numerical_context"]["pre_complete"] = False
    assert read([whole])["streaks"] == []

    for magnitude in (2**53 - 1, 2**53, 2**53 + 1, 10**100, math.nextafter(0., 1.)):
        current = row(0, run_id="probe", clip_grad_norm_whole=True, clip_grad_norm=0.,
                      grad_norm=float(magnitude), grad_norms={"p": magnitude})
        observed = read([current])
        assert [(s["timing"], s["scope"]) for s in observed["streaks"]] == [("pre_clip", "job")]
        assert observed == read([row_to_record(record_to_row(current))])
        current.update(clip_grad_norm=magnitude, grad_norm=magnitude)
        observed = read([current])
        assert not observed["streaks"] and not {"pre_clip", "post_clip"}.intersection(observed["not_checked"])
        assert observed == read([row_to_record(record_to_row(current))])
    for invalid in (-2**53, 10**400, True, None):
        current = row(0, run_id="probe", clip_grad_norm=invalid, grad_norm=invalid, grad_norms={"p": invalid})
        observed = read([current])
        assert observed["not_checked"]["pre_clip"] == observed["not_checked"]["post_clip"] == 1
        assert observed == read([row_to_record(record_to_row(current))])


def test_loss_windows_are_disjoint_at_the_comparison_and_recover():
    rows = [row(i, n) for i, n in enumerate([1, 2, 3, 3, 4, 5])]
    rows.insert(2, {"schema_version": 2, "record": "scalars", "step": 1, "rank": 0, "seq": 0, "scalars": {"eval/loss": -100.}})
    assert read(rows)["loss"] == dict(
        attempt="0", objective="train/loss", size=3, duration=1, change=2, ratio=2, reason=None,
        reference=dict(first="0", last="2", median=2), recent=dict(first="3", last="5", median=4))
    rows.append(row(6, 0))
    assert read(rows)["loss"]["duration"] == 2
    rows.append(row(7, 0))
    recovered = read(rows)["loss"]
    assert recovered["duration"] == 0 and recovered["change"] == -2 and recovered["ratio"] == 0
    rows.extend([row(i, 4) for i in range(8, 11)])
    no_ratio = read(rows)["loss"]
    assert no_ratio["reference"]["median"] == 0 and no_ratio["ratio"] is None
    assert no_ratio["reason"] == "zero_baseline" and no_ratio["change"] == 4


def test_missing_backward_loss_different_objective_sparse_and_rollback_reset_both_windows():
    rows = [row(i) for i in range(7)]
    clean = read(rows)
    assert clean["loss"]["ratio"] == 1
    assert clean["not_checked"] == {"pre_clip": 7, "post_clip": 7, "weights": 1, "experts": 1, "dtype": 1}
    for replacement in ({"training_loss": dict(name="train/loss", contributions=1, value="nan"),
                         "scalars": {"train/loss": 2.}},
                        {"training_loss": dict(name="other", value=1, contributions=1)},
                        {"training_loss": dict(name="train/loss", value=1, contributions=2)},
                        {"capture_stopped": True}, {"numerical_context": None}):
        changed = copy.deepcopy(rows)
        changed[3].update(replacement)
        assert read(changed)["loss"] is None
    assert read(rows[:3] + rows[4:])["loss"] is None
    assert read(rows + [row(3, attempt=1), row(4, attempt=1)])["loss"] is None
    assert "numerical_health" not in tq.build_evidence([{"step": 0, "rank": 0, "grad_norm": 0.}])


def expert(step, norms, ids, *, layout="stacked"):
    record = row(step)
    record["numerical_context"]["output_weights"] = ["out"]
    missing = {"weight_l2": "nonfinite"} if None in norms else {}
    sample = dict(source="explicit", layout=layout, expert_ids=ids, n_experts=3, elements=1,
                  weight_l2=norms, grad_l2=[1.] * len(ids), update_rms=[0.] * len(ids), missing=missing)
    record["expert_parameters"] = dict(v=1, scope="rank", omitted=0, parameters={"out": sample})
    return record


def test_expert_population_uses_current_ownership_and_no_factor_or_missing_slice():
    rows = [expert(0, [4, 1, 2], [2, 0, 1]), expert(1, [0, 1, 5], [2, 1, 0]),
            expert(2, [0, 0, 3], [2, 1, 0]), expert(3, [None, 1, 3], [1, 0, 2]),
            expert(4, [1, 2], [1, 2]), expert(5, [1, 2, 3], [0, 1, 2], layout="lora_b")]
    full, zero, tie, missing, shard, factor = read(rows)["experts"]
    assert full == dict(attempt="0", step="0", parameter="out", minimum_id=0, minimum=1, median=2,
                        observed=3, population=3, ratio=.5, reason=None)
    assert zero["minimum_id"] == 2 and zero["ratio"] == 0
    assert tie["minimum_id"] == 1 and tie["ratio"] is None and tie["reason"] == "zero_median"
    for item in (missing, shard):
        assert item["observed"] == 2 and item["minimum"] == 1 and item["ratio"] is None
        assert item["reason"] == "incomplete"
    assert factor["minimum"] is None and factor["reason"] == "unsupported"


def test_dtype_annotation_preserves_spike_and_does_not_replace_nonfinite_handling():
    rows = [row(i, layers={"out": dict(mean=0., std=1., abs_max=1., zero_frac=0.)}) for i in range(48)]
    for r in rows:
        r["numerical_context"]["dtypes"] = {"out": "float16"}
    rows[10]["layers"]["out"]["abs_max"] = 65504.
    rows[45]["numerical_context"]["dtypes"] = {}
    rows[46]["layers"]["out"]["abs_max"] = float("inf")
    rows[47]["layers"]["out"]["abs_max"] = float("nan")
    result = tq.build_evidence(rows)
    value = read(rows)
    assert len(value["peaks"]) == 32 and value["omitted"]["peaks"] == 13
    annotated, = [p for p in value["peaks"] if p["spike"]]
    assert annotated["step"] == "10" and annotated["limit"] == 65504 and annotated["at_limit"]
    assert value["not_checked"]["dtype"] == 1 and value["not_checked"]["nonfinite_peak"] == 2
    for r in rows:
        del r["numerical_context"]
    assert result["incidents"] == tq.build_evidence(rows)["incidents"]

    limit = (2 - 2**-23) * 2**127
    for peak, expected in ((2**53 + 1, False), (math.nextafter(limit, 0.), False), (int(limit), True),
                           (math.nextafter(limit, math.inf), None), (10**400, None)):
        source = row(0, run_id="probe", layers={"out": {"abs_max": peak}})
        source["numerical_context"]["dtypes"] = {"out": "float32"}
        value = read([source])
        assert value == read([row_to_record(record_to_row(source))])
        if expected is None:
            assert not value["peaks"]
        else:
            assert [(p["peak"], p["at_limit"]) for p in value["peaks"]] == [(float(peak), expected)]


def test_checked_projection_rejects_inconsistent_statistics_and_untrusted_names():
    value = read([expert(i, [1, 2, 4], [0, 1, 2]) for i in range(6)])
    from tensorquill import evidence_health

    assert evidence_health.checked_health(value, 1) is None
    for changes in (dict(parameter="<img>"), dict(ratio=0), dict(population=4), dict(observed=True),
                    dict(minimum=float("inf")), dict(secret="private")):
        bad = copy.deepcopy(value)
        bad["experts"][0].update(changes)
        assert evidence_health.checked_health(bad, 0) is None
    value["loss"]["reference"]["last"] = "3"
    assert evidence_health.checked_health(value, 0) is None

    class Key(StrEnum):
        ONE = "1"
        HALF = "float16"
        SIZE = "loss_window"
        COUNT = "comparable"

    class Fields(dict):
        pass

    class Names(list):
        pass

    class Count(int):
        pass

    source = row(0, run_id="probe", layers={"1": {"abs_max": 65504.}}, clip_grad_norm=0.,
                 clip_grad_norm_whole=True, grad_norm=0., grad_norms={"p": 0.})
    context = source["numerical_context"]
    context["dtypes"] = {"1": "float16"}
    for invalid in (Fields(context), dict(context, dtypes={1: "float16"}), dict(context, dtypes={Key.ONE: "float16"}),
                    dict(context, dtypes=Fields(context["dtypes"])), dict(context, v=Count(1)),
                    dict(context, output_weights=Names()), dict(context, output_weights=()),
                    dict(context, output_weights=[Key.ONE]), dict(context, dtypes={"1": UserString("float16")}),
                    dict(context, output_weights=[float("inf")]), dict(context, output_weights=["\ud801\udc00"])):
        item = dict(source, numerical_context=invalid)
        restored = row_to_record(record_to_row(item))
        assert restored["numerical_context"] is None and restored["grad_norm"] == 0.
        expected = read([item])
        assert expected["not_checked"]["invalid_context"] == 1
        assert read([restored]) == expected
    for native in (context, dict(context, dtypes={"1": "unknown"}), dict(context, v=True), None, []):
        item = dict(source, numerical_context=native)
        restored = row_to_record(record_to_row(item))
        assert restored["numerical_context"] == native
        assert read([restored]) == read([item])
    context[Key.SIZE] = context.pop("loss_window")
    context["dtypes"] = {"1": Key.HALF}
    context["weights"] = {Key.COUNT: 0, "unchanged": 0, "unreadable": 1, "excluded": 0}
    value = read([source])
    assert value["peaks"][0]["at_limit"] and len(value["streaks"]) == 2
    assert type(value["peaks"][0]["dtype"]) is str and all(type(k) is str for k in value["weights"][0])
    assert read([row_to_record(record_to_row(source))]) == value
    assert context["dtypes"]["1"] is Key.HALF


def test_active_zero_streak_survives_history_limits_and_unrelated_scope_changes():
    rows = [row(i, clip_grad_norm=float(i % 2), grad_norm=0., grad_norms={"p": 0.}) for i in range(100)]
    rows[99]["grad_norms"] = {"q": 0.}
    value = read(rows)
    assert value["omitted"]["streaks"] == 20 and len(value["streaks"]) == 32
    assert [(s["first"], s["count"]) for s in value["streaks"] if s["timing"] == "post_clip"] == [
        ("0", 99), ("99", 1)]


def test_loss_comparison_excludes_a_changed_declared_reduction_and_repeated_update():
    rows = [row(i, i) for i in range(6)]
    for r in rows:
        r["loss_weighting"] = dict(objective="token_mean", rank_reduction="local", precision="float32",
                                   terms=[dict(loss_sum=r["step"], target_count=1)])
    assert read(rows)["loss"]["change"] == 3
    rows[-1]["loss_weighting"]["rank_reduction"] = "global"
    assert read(rows)["loss"] is None
    del rows[-1]["loss_weighting"]
    assert read(rows)["loss"] is None
    rows[-1]["loss_weighting"] = rows[0]["loss_weighting"]
    assert read([*rows[:3], rows[2], *rows[3:]])["loss"] is None


def test_checkpoint_load_breaks_gradient_and_loss_history_and_restarts_the_next_weight_check():
    rows = [row(i, i, clip_grad_norm=0., grad_norm=0., grad_norms={"p": 0.}) for i in range(6)]
    rows[3]["checkpoint"] = {"load": {"after_step": 1}}
    for i in (0, 2, 4, 5):
        rows[i]["weight_norms"] = {"p": 1.}
        if i:
            rows[i]["weights_unchanged"] = ["p"]
        rows[i]["numerical_context"]["weights"] = dict(
            unchanged=int(i > 0), comparable=int(i > 0), unreadable=int(i == 0), excluded=0)
    result = read(rows)
    assert result["loss"] is None
    assert [p["share"] for p in result["weights"]] == [None, 1., None, 1.]
    assert [s["count"] for s in result["streaks"]] == [3, 3, 3, 3]
    del rows[-1]["weights_unchanged"]
    assert read(rows)["weights"][-1]["step"] == "4"
    rows[-1]["weights_unchanged"] = [True]
    assert read(rows)["weights"][-1]["step"] == "4"


def test_duplicate_step_cannot_attach_a_spike_to_a_different_activation():
    from tensorquill.evidence import RankJudge

    rows = [row(min(i, 10), layers={"out": dict(mean=0., std=1., abs_max=65504. if i == 11 else 1., zero_frac=0.)})
            for i in range(12)]
    for r in rows:
        r["numerical_context"]["dtypes"] = {"out": "float16"}
    summary = read(rows)
    judge = RankJudge()
    prefix = read(rows[:-1])
    assert judge.feed_all(lambda: [rows[:-1], rows[-1:]]) == "ok"
    assert judge.evidence()["numerical_health"] == summary
    assert summary["not_checked"]["duplicate"] == 1
    assert summary["peaks"] == prefix["peaks"] and not any(p["spike"] for p in summary["peaks"])


def test_unchanged_counts_allow_frozen_exclusions_but_not_a_contradictory_share():
    rows = [row(i, weight_norms={"w": 1.}) for i in range(2)]
    rows[0]["numerical_context"]["weights"] = dict(unchanged=0, comparable=0, excluded=0, unreadable=1)
    counts = dict(unchanged=0, comparable=1, excluded=0, unreadable=0)
    rows[1].update(weights_unchanged=["w"])
    rows[1]["numerical_context"]["weights"] = counts
    assert [w["step"] for w in read(rows)["weights"]] == ["0"]
    counts["excluded"] = 1
    assert [w["step"] for w in read(rows)["weights"]] == ["0"]
    rows[1]["weight_norms"]["moving"] = 2.
    assert [w["share"] for w in read(rows)["weights"]] == [None, 0.]


def test_legacy_or_rejected_row_still_counts_when_attributing_a_spike():
    from tensorquill.evidence import RankJudge

    rows = [row(min(i, 10), layers={"out": dict(mean=0., std=1., abs_max=65504. if i == 10 else 1., zero_frac=0.)})
            for i in range(12)]
    for r in rows:
        del r["numerical_context"]
    rows[-1]["numerical_context"] = dict(row(10)["numerical_context"], dtypes={"out": "float16"})
    for invalid in (False, True):
        if invalid:
            rows[-2]["numerical_context"] = None
        full = read(rows)
        judge = RankJudge()
        assert judge.feed_all(lambda: [rows[:-1], rows[-1:]]) == "ok"
        assert judge.evidence()["numerical_health"] == full
        peak, = full["peaks"]
        assert peak["peak"] == 1. and peak["spike"] is False

    class RepeatedModules(dict):
        def items(self):
            return [("out", self["out"])] * 40 + [("peer", self["peer"])]

    rows.pop()
    rows[-1]["numerical_context"] = dict(row(10)["numerical_context"], dtypes={"out": "float16", "peer": "float16"})
    rows[-1]["layers"] = RepeatedModules(out=rows[-1]["layers"]["out"], peer=rows[0]["layers"]["out"])
    for r in rows:
        del r["rank"]
    value = read(rows)
    assert value["rank"] == 0 and [p["module"] for p in value["peaks"]] == ["peer"]
    assert value["not_checked"]["duplicate"] == 1


def test_flight_duplicate_layers_keep_peer_peaks_and_do_not_reassign_a_spike():
    import pytest

    pytest.importorskip("pyarrow")
    from tensorquill.evidence import RankJudge
    from tensorquill.evidence_health import checked_health
    from tensorquill import jsontext
    from tensorquill.flight_rows import flight_schema, records_to_batch, rows_to_send

    class RepeatedModules(dict):
        def items(self):
            return [("out", first), ("out", last), ("peer", self["peer"])]

    rows = [row(i, run_id="probe", layers={"out": dict(mean=0., std=1., abs_max=1., zero_frac=0.)})
            for i in range(11)]
    rows[-1]["layers"] = RepeatedModules(out=dict(rows[0]["layers"]["out"], abs_max=65504.),
                                         peer=rows[0]["layers"]["out"])
    rows[-1]["numerical_context"]["dtypes"] = {"out": "float16", "peer": "float16"}
    first, last = rows[-1]["layers"]["peer"], rows[-1]["layers"]["out"]
    expected = read(rows)
    assert [p["module"] for p in expected["peaks"]] == ["peer"]
    assert expected["not_checked"]["duplicate"] == 1
    decoded = [row_to_record(r) for r in records_to_batch(rows).to_pylist()]
    assert decoded[-1]["layers"]["out"]["abs_max"] == 65504.
    assert read(decoded) == expected
    copied = copy.deepcopy(decoded)
    copied[-1]["layers"] = copied[-1]["layers"].copy()
    judge = RankJudge()
    assert judge.feed_all(lambda: [copied[:-1], copied[-1:]]) == "ok"
    result = judge.evidence()
    assert result["numerical_health"] == expected
    copied[-1]["layers"] = dict(copied[-1]["layers"])
    ordinary = tq.build_evidence(copied)
    assert ordinary["incidents"] == result["incidents"]
    assert [p["module"] for p in ordinary["numerical_health"]["peaks"] if p["spike"]] == ["out"]

    valid = last
    for dtypes in ({"out": "float16", "peer": "float16"}, {"peer": "float16"}):
        rows[-1]["numerical_context"]["dtypes"] = dtypes
        for first, last in ((valid, valid), (None, valid), (valid, None), (5, valid), (valid, 5)):
            assert read(rows) == expected
            restored = row_to_record(records_to_batch(rows[-1:]).to_pylist()[0])
            assert read([*decoded[:-1], restored]) == expected
    rows[-1]["numerical_context"]["dtypes"]["out"] = "unknown"
    rejected = read(rows)
    assert rejected["not_checked"]["invalid_context"] == 1
    assert read([*decoded[:-1], row_to_record(record_to_row(rows[-1]))]) == rejected
    with pytest.raises(ValueError):
        record_to_row(decoded[-1])
    del decoded[-1]["layers"]["out"]
    assert row_to_record(record_to_row(decoded[-1]))["layers"] == {"peer": rows[0]["layers"]["out"]}
    after = read(decoded)
    assert "duplicate" not in after["not_checked"] and after["peaks"] == expected["peaks"]

    class RepeatedGradients(dict):
        def items(self):
            return [("p", component), *super().items()]

    for component in (1., 0., None):
        gradients = row(0, run_id="probe", clip_grad_norm_whole=True, clip_grad_norm=0.,
                        grad_norm=0., grad_norms=RepeatedGradients(p=0., q=0.))
        replay = row_to_record(records_to_batch([gradients]).to_pylist()[0])
        assert read([gradients])["streaks"] == read([replay])["streaks"] == []
        gradients["grad_norms"]["refused"] = "unavailable"
        replay = row_to_record(records_to_batch([gradients]).to_pylist()[0])
        assert replay["grad_norms"].pop("refused") == "unavailable"
        assert read([replay])["streaks"] == []
        with pytest.raises(ValueError):
            record_to_row(replay)
        del replay["grad_norms"]["p"]
        assert [s["timing"] for s in read([replay])["streaks"]] == ["pre_clip", "post_clip"]

    for key, value, collision in (("layers", {"abs_max": 0.}, {"abs_max": 1.}), ("grad_norms", 0., 1.)):
        for name in (False, 1, None, 1.5):
            for entries in ({name: value}, {json.dumps(name): collision, name: value}, {name: None}):
                source = row(0, run_id="probe", **{key: entries})
                with pytest.raises(ValueError):
                    record_to_row(source)
                with pytest.raises(ValueError):
                    records_to_batch([source])
        valid = row(0, run_id="probe", **{key: {"false": value, "1": collision}})
        assert row_to_record(records_to_batch([valid]).to_pylist()[0])[key] == valid[key]

    class Name(StrEnum):
        WEIGHT = "weight"

    named = row(0, run_id="probe", grad_norm=0., grad_norms={Name.WEIGHT: 0.},
                layers={Name.WEIGHT: {"abs_max": 2.}}, clip_grad_norm_whole=True, clip_grad_norm=0.)
    named["numerical_context"]["dtypes"] = {"weight": "float32"}
    direct = read([named])
    assert checked_health(direct, 0) == direct
    assert [s["timing"] for s in direct["streaks"]] == ["pre_clip", "post_clip"]
    assert read([row_to_record(records_to_batch([named]).to_pylist()[0])]) == direct

    class Dtype(str, Enum):
        HALF = "float16"

    named["numerical_context"]["dtypes"]["weight"] = Dtype.HALF
    restored = row_to_record(records_to_batch([named]).to_pylist()[0])
    replay = read([restored])
    assert replay == read([named])
    assert replay["peaks"][0]["dtype"] == "float16"

    named["layers"] = {UserString("weight"): {"abs_max": 2.}}
    assert read([named])["peaks"] == []
    with pytest.raises(ValueError):
        record_to_row(named)

    paired, letter = "\ud801\udc00", "\U00010400"
    for key, entry in (("layers", {"abs_max": 65504.}), ("grad_norms", 0.)):
        source = row(0, run_id="probe", **{key: {letter: entry, paired: entry}})
        with pytest.raises(ValueError):
            records_to_batch([source])
        source[key] = {letter: entry, "\ud801": entry}
        assert row_to_record(records_to_batch([source]).to_pylist()[0])[key] == source[key]
    for bad in ({1: "float16"}, {Name.WEIGHT: "float16"}, {1: "float16", "1": "float32"}):
        current = row(0, run_id="probe", layers={"1": {"abs_max": 65504.}})
        current["numerical_context"]["dtypes"] = bad
        restored = row_to_record(records_to_batch([current]).to_pylist()[0])
        assert restored["numerical_context"] is None
        assert read([restored]) == read([current])

    steps = [row(i, run_id="probe", grad_norm=0., grad_norms={"p": 0.}) for i in range(3)]
    steps[1]["numerical_context"]["output_weights"] = jsontext.loads("[1e400]")
    batch, sent, skipped = rows_to_send(steps, flight_schema())
    assert sent == [0, 1, 2] and skipped == 0
    replay = [row_to_record(item) for item in batch.to_pylist()]
    assert [item["grad_norm"] for item in replay] == [0.] * 3
    observed = read(replay)
    assert observed == read(steps) and observed["not_checked"]["invalid_context"] == 1
    assert [s["first"] for s in observed["streaks"]] == ["0", "2"]
