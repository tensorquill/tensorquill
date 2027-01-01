"""Explicit, already summarized research results from a plain loop or a local reader."""

import hashlib
import json
import math

import pytest

from tensorquill import offline, offline_research as research
from test_offline import AT, _folder, _occurrence, _report


def ref(key):
    return hashlib.sha256(str(key).encode()).hexdigest()


def encoded(value):
    return json.dumps(value).encode()


def source(report, occurrence, rows):
    identity = json.loads(offline.export_summary(encoded(report), occurrence=occurrence))["identity"]
    ranks = [w.rank for w in occurrence.ranks]
    coverage = [{"rank": n, "state": "observed", "omitted": 0,
                 "records": sum(row["rank"] == n for row in rows)} for n in ranks]
    return dict(source_version=1, generated_at_utc=AT, identity=identity, scope=ranks,
                coverage=coverage, payload=rows)


def row(family, data, *, rank=0, step=7, status="complete", key=None):
    return dict(id=ref((family, key)), family=family, rank=rank, step=str(step), status=status, data=data)


def export(report, occurrence, supplied):
    return research.export_research(encoded(supplied), report=encoded(report), occurrence=occurrence)


def sample(tmp_path, rows):
    report = _report(tmp_path, bad=False)
    occurrence = _occurrence(report)
    return export(report, occurrence, source(report, occurrence, rows)), occurrence


def read(tmp_path, *rows):
    data, occurrence = sample(tmp_path, rows)
    return research.read_research(data, selected=occurrence)["payload"]


def save(name, ordinal, attempt=15):
    return dict(checkpoint=ref(name), ordinal=str(ordinal), attempt=str(attempt))


def score(value=76, **changes):
    return dict({key: ref(key) for key in
                 "source evaluator settings task dataset revision split scorer key reduction population".split()},
                unit="points", direction="higher", count=5, status="complete", value=value) | changes


def evaluation(checkpoint, **changes):
    return dict(checkpoint=checkpoint, verified=True, arrived_at_utc=AT, score=score(),
                baseline=score(80), target=75, interval=None) | changes


def test_late_score_matches_only_its_original_save_and_history(tmp_path):
    first, second = save("left", 1), save("right", 2)
    rows = [row("score", evaluation(first)), row("save", second, key=2), row("save", first, key=1),
            row("score", evaluation(save("left", 2)), key="wrong ordinal"),
            row("score", evaluation(save("right", 1)), key="wrong ID"),
            row("score", evaluation(save("left", 1, 99)), key="other attempt"),
            row("score", evaluation(None, verified=False), key="unknown")]
    data, old = sample(tmp_path, rows)
    assert b"trial" not in data and b"launch-A" not in data
    now = old._replace(ranks=(old.ranks[0]._replace(training_history="late part"),))
    with pytest.raises(ValueError, match="no_match"):
        research.read_research(data, selected=now)
    result = research.read_research(data, selected=now, earlier=(old,))
    assert result["match"] == "historical" and result["provenance"] == "user_supplied"
    scores = [item for item in result["payload"] if item["family"] == "score"]
    assert scores[0]["data"] == evaluation(first)
    assert scores[0]["result"] == {"linked": True, "eligible": True, "delta": -4, "favorable": False}
    for other in scores[1:]:
        assert other["result"] == {"linked": False, "eligible": False, "delta": None, "favorable": None}
    with pytest.raises(ValueError):
        research.read_research(data, selected=now._replace(run_id="foreign"), earlier=(old,))


def test_coverage_survives_narrowing_and_failed_or_skipped_records_stay_unknown(tmp_path):
    report, occurrence = _folder(tmp_path)
    rows = [row("score", evaluation(save("a", 1))), row("save", save("a", 1, 16), rank=1, step=8),
            row("representation", None, status="refused"), row("attention", None, status="skipped"),
            row("alignment", None, status="incompatible"), row("work", None, status="unavailable")]
    supplied = source(report, occurrence, rows)
    supplied["coverage"][0]["omitted"] = 11
    data = export(report, occurrence, supplied)
    smaller = research.scope_research(data, ranks=(0,))
    result = research.read_research(smaller, selected=occurrence)
    assert result["coverage"] == supplied["coverage"]
    assert result["scope"] == result["basis"]["scope"] == [0]
    assert result["payload"][0]["result"]["linked"] is False
    assert result["payload"][1:] == rows[2:]
    with pytest.raises(ValueError):
        research.scope_research(smaller, ranks=(1,))
    for state in ("not_configured", "missing", "read_error"):
        empty = source(report, occurrence, [])
        empty["coverage"][1]["state"] = state
        out = research.read_research(export(report, occurrence, empty), selected=occurrence)
        assert out["coverage"][1]["state"] == state
        supplied["coverage"][0]["state"] = state
        with pytest.raises(ValueError):
            export(report, occurrence, supplied)


def test_only_a_supported_metric_specific_population_can_establish_a_delta(tmp_path):
    a = save("a", 1)
    interval = dict(method=ref("bootstrap"), level=.95, unit="item", lower=71, upper=79)
    standard = score()
    mismatches = dict.fromkeys([k for k, v in standard.items() if v == ref(k)], ref("other"))
    mismatches.update(unit="percent", count=3, status="partial", direction="lower")
    rows = [row("save", a)]
    for field, value in mismatches.items():
        for replacement in (value, None):
            changed = score(80, **{field: replacement})
            rows.append(row("score", evaluation(a, baseline=changed), key=len(rows)))
    lower = evaluation(a, score=score(direction="lower"), baseline=score(80, direction="lower"), interval=interval)
    rows.extend([row("score", evaluation(a, baseline=None, score=score(direction=None)), key="unknown"),
                 row("score", evaluation(a, score=score(status="partial", count=3)), key="partial"),
                 row("score", evaluation(a, score=score(None, status="failed", count=0)), key="failed"),
                 row("score", lower, key="lower")])
    output = read(tmp_path, *rows)
    for observed in output[1:-1]:
        assert observed["result"]["delta"] is observed["result"]["favorable"] is None
    assert all(not item["result"]["eligible"] for item in output[-4:-1])
    assert output[-1]["result"] == dict(linked=True, eligible=True, delta=-4, favorable=True)
    assert output[-1]["data"]["interval"] == interval
    for field in interval:
        with pytest.raises(ValueError):
            read(tmp_path, row("score", lower | {"interval": interval | {field: None}}))


def test_seed_pairs_match_independent_identities_and_exclude_retries(tmp_path):
    def observation(arm, seed, value, **changes):
        return dict(variant=ref(arm), seed=ref(seed), score=score(value, **changes))

    runs = [observation("A", 1, 84), observation("B", 2, 70), observation("A", 2, 68),
            observation("B", 1, 80), observation("A", 3, 60)]
    series = dict(left=ref("A"), right=ref("B"), independent=True, metric={k: v for k, v in score().items() if k != "value"}, runs=runs)

    def result(**changes):
        return read(tmp_path, row("seeds", series | changes))[0]["result"]

    matched = result()
    assert matched["count"] == 2 and matched["mean"] == 1 and matched["sample_sd"] == math.sqrt(18)
    assert sorted(pair["delta"] for pair in matched["pairs"]) == [-2, 4]
    assert result(runs=runs[::-1]) == matched
    for changed in (runs + [observation("B", 2, 69)],
                    runs[:1] + [observation("B", 2, 70, split=ref("other"))] + runs[2:]):
        single = result(runs=changed)
        assert single["count"] == 1 and single["pairs"] == [dict(seed=ref(1), delta=4)]
        assert single["sample_sd"] is None
    assert result(independent=False)["sample_sd"] is None
    assert result(runs=runs[:2])["count"] == 0


def refs(names):
    return {name: ref(name) for name in names.split()}


def probe(**changes):
    return dict(**refs("input mask layer axes heads reader version sampling positions device stage"),
                mode="eval", dtype="float32", shape=[512, 160], rows=4, features=2, valid=4,
                first_step="7") | changes


def test_sampled_centered_energy_keeps_support_and_uncentered_pairs(tmp_path):
    axes = dict(probe=probe(), centered_energy=[2, 2], nonzero=4, mean_cosine=-1 / 3, mean_l2=1)
    constant = axes | dict(centered_energy=[0, 0], mean_cosine=1)
    sparse = axes | dict(probe=probe(valid=1), centered_energy=[0, 0], mean_cosine=None, nonzero=1)
    rows = read(tmp_path, *[row("representation", data, key=i)
                            for i, data in enumerate((axes, constant, sparse))])
    assert rows[0]["result"] == dict(sampled=True, effective_rank=2, variance=.5, pairs=6)
    assert rows[0]["data"] == axes
    assert rows[1]["result"]["effective_rank"] is None and rows[1]["result"]["variance"] == 0
    assert rows[2]["result"]["pairs"] == 0
    for changed in (probe(rows=257), probe(features=129), probe(valid=5), probe(positions=None),
                    probe(first_step="8"), probe(shape=[3, 2]), probe(dtype="private")):
        with pytest.raises(ValueError):
            read(tmp_path, row("representation", axes | dict(probe=changed)))
    for changed in (dict(centered_energy=[-1, 2]), dict(nonzero=1), dict(mean_cosine=2)):
        with pytest.raises(ValueError):
            read(tmp_path, row("representation", axes | changed))


def test_qk_scale_inactivity_and_reset_scoped_recurrent_change(tmp_path):
    qk = dict(probe=probe(), q_stage=ref("q"), k_stage=ref("k"), alpha=.5, dimension=4, q_rms=1, k_rms=1)
    zeros = dict(probe=probe(features=8), always_zero=2)
    state = dict(probe=probe(), sequence=ref("seq"), segment=ref(1), index="3", state_rms=2,
                 previous_segment=ref(1), previous_index="2", change_rms=math.sqrt(12.5))
    readings = read(tmp_path, row("attention", qk), row("attention", qk | dict(q_stage=None), key="unknown"),
                    row("inactivity", zeros), row("recurrent", state),
                    row("recurrent", state | dict(previous_segment=ref(0)), key="reset"),
                    row("recurrent", state | dict(previous_index="0"), key="gap"))
    assert readings[0]["result"] == dict(sampled=True, estimated_scale=1)
    assert readings[1]["result"]["estimated_scale"] is None
    scaled = qk | dict(alpha=1e-190, q_rms=1e-190, k_rms=1e280)
    value = read(tmp_path, row("attention", scaled))[0]["result"]["estimated_scale"]
    assert math.isclose(value, 2e-100)
    assert readings[2]["result"]["inactive_share"] == .25
    assert readings[3]["result"]["change_rms"] == math.sqrt(12.5)
    assert all(r["result"]["change_rms"] is None for r in readings[4:])
    with pytest.raises(ValueError):
        read(tmp_path, row("inactivity", zeros | dict(always_zero=9)))


def support(**changes):
    return dict(**refs("optimizer group aliases shard positions sampling boundary"),
                dtype="float32", elements=500, sampled=100, step="7", attempt="15") | changes


def test_replayed_alignment_and_block_ratio_need_identical_nonzero_support(tmp_path):
    alignment = dict(left=support(), right=support(), norm_a=5, norm_b=10, dot=50, pre_clip=True,
                     common_scale=True, decomposed=True, reduction="float32", microbatch_a=1, microbatch_b=2)
    ratio = dict(left=support(), right=support(), pre_l2=5, update_rms=.1, basis="measured", applied=True)
    rows = [row("alignment", alignment), row("update", ratio)]
    for key in support():
        other = {"dtype": "float16", "sampled": 99, "elements": 501, "attempt": "12", "step": "2"}.get(key, ref("different"))
        for family, data in (("alignment", alignment), ("update", ratio)):
            rows.append(row(family, data | dict(right=support(**{key: other})), key=key))
    for changed in (dict(norm_a=0, dot=0), dict(common_scale=False), dict(reduction="float16"),
                    dict(pre_clip=False), dict(decomposed=False)):
        rows.append(row("alignment", alignment | changed, key=len(rows)))
    for changed in (dict(applied=None), dict(applied=False), dict(pre_l2=0)):
        rows.append(row("update", ratio | changed, key=len(rows)))
    observed = read(tmp_path, *rows)
    assert observed[0]["result"] == {"sampled": True, "cosine": 1}
    assert observed[1]["result"] == {"sampled": True, "ratio": .2}
    for item in observed[2:]:
        assert item["result"]["ratio" if item["family"] == "update" else "cosine"] is None
    with pytest.raises(ValueError):
        read(tmp_path, row("alignment", alignment | dict(left=support(elements=5000, sampled=4097))))
    large = alignment | dict(norm_a=1e300, norm_b=1e-300, dot=.5)
    assert read(tmp_path, row("alignment", large))[0]["result"]["cosine"] == pytest.approx(.5)


def test_audits_separate_exclusions_historical_revisions_and_unknown_layout(tmp_path):
    base = dict(**refs("dataset split revision source window method"), audited_at_utc=AT,
                expected_revision=ref("revision"), checked=100, excluded=11, hits=2)
    corpus = base | dict(benchmark=ref("test"), benchmark_revision=ref("v2"), threshold=.9)
    boundary = base | dict(layout=ref("packed"), validated=True, observed="target")
    rows = read(tmp_path, row("contamination", corpus), row("leakage", boundary),
                row("contamination", corpus | dict(expected_revision=ref("new")), key="old"),
                row("leakage", boundary | dict(validated=False), key="reset"),
                row("leakage", boundary | dict(observed=None), key="unobserved"),
                row("contamination", corpus | dict(checked=0, hits=0), key="empty"))
    assert rows[0]["result"] == rows[1]["result"] == {"historical": False, "share": .02}
    assert rows[2]["result"]["historical"] is True
    assert all(r["result"]["share"] is None for r in rows[2:])
    for changed in (dict(checked=1), dict(excluded=-1), dict(threshold=None), dict(audited_at_utc="today")):
        with pytest.raises(ValueError):
            read(tmp_path, row("contamination", corpus | changed))


def test_resource_segments_preserve_device_identity_and_unknown_price_or_peak_independently(tmp_path):
    common = dict(**refs("model target phase window"), start_ns="0", end_ns="3600000000000",
                  precision="bfloat16")
    a = common | dict(device=ref("A"), hourly_price=2, currency="USD", peak_flops=200)
    b = a | dict(device=ref("B"), start_ns="1800000000000", hourly_price=4)
    work = common | dict(unit="valid_token", units="2000000000", partition=ref("partition"),
                         convention=ref("counting"), active_experts=2, flops_per_unit=5,
                         passes="forward_backward", recomputation=False)
    rows = [row("allocation", a), row("allocation", a, key="duplicate"), row("allocation", b, key="second"),
            row("work", work), row("allocation", a | dict(hourly_price=None, currency=None), key="no price"),
            row("allocation", b | dict(precision=None, peak_flops=None), key="no peak"),
            row("work", work | dict(flops_per_unit=None), key="no work")]
    assert read(tmp_path, *rows) == rows
    data, occurrence = sample(tmp_path, [*rows[:4], row("work", work, key="replica")])
    rate, = research.read_research(data, selected=occurrence)["resource_rates"]
    assert rate["devices"] == 2 and rate["partitions"] == 1 and rate["device_hours"] == 1.5
    assert rate["cost"] == 4 and rate["currency"] == "USD" and rate["cost_per_billion"] == 2
    assert rate["achieved_flops"] == 10**10 / 3600 and rate["peak_flops"] == 300
    assert rate["mfu"] == 10**12 / (3600 * 300) and rate["reasons"] == ["exceeds_capacity"]
    older = research.read_research(data, selected=occurrence._replace(revision="f" * 64), earlier=(occurrence,))
    assert older["resource_rates"] == [] and older["resource_reason"] == "historical"
    data, occurrence = sample(tmp_path, rows)
    partial, = research.read_research(data, selected=occurrence)["resource_rates"]
    assert partial["device_hours"] == 1.5 and partial["units"] == "2000000000"
    assert partial["achieved_flops"] is partial["peak_flops"] is partial["mfu"] is partial["cost"] is None
    assert {"missing_peak", "missing_price", "missing_flops_per_unit"} <= set(partial["reasons"])
    for changed in (dict(end_ns="0"), dict(start_ns=-1), dict(precision=None),
                    dict(peak_flops=0), dict(hourly_price=-1), dict(currency=None), dict(device=None)):
        with pytest.raises(ValueError):
            read(tmp_path, row("allocation", a | changed))
    for changed in (dict(unit="other"), dict(partition="other"), dict(active_experts=True),
                    dict(passes=None), dict(recomputation=None), dict(units=-1)):
        with pytest.raises(ValueError):
            read(tmp_path, row("work", work | changed))


def test_named_comparison_preserves_the_first_supported_divergence_and_missing_controls(tmp_path):
    from tensorquill import compare_runs
    from test_selected_run_report import _report as folder_report, _row, _write

    def basis(run):
        report = folder_report(tmp_path, run)
        occurrence = offline.Occurrence(run, report["snapshot"]["snapshot_sha256"],
                                        (offline.RankWindow(0, "start", 15, 0, 49, "parts"),))
        return report, occurrence, json.loads(offline.export_summary(encoded(report), occurrence=occurrence))

    for name in ("trial", "peer"):
        _write(tmp_path / f"{name}.rank0.jsonl",
               [_row(name, 0, i, 15) | dict(grad_norm=10.0 if name == "trial" and i >= 36 else 2.0)
                for i in range(50)])
    report, occurrence, primary = basis("trial")
    peer = basis("peer")[2]
    comparison = compare_runs("trial", "peer", source=tmp_path)
    divergence, checked = comparison["divergence"], comparison["checked"]
    first = divergence["divergence"]
    data = dict(primary=primary["identity"], peer=peer, reference=peer["identity"],
                same=checked["same"], differs=checked["differs"], not_said_by=checked["not_said_by"],
                config_changes=[ref(key) for key in comparison["setup"]["differs"]],
                state=divergence["state"], common=divergence["common_steps"]["count"],
                series=ref(first["series"]), unit=ref("norm"), first=str(first["step"]),
                points=[point | dict(step=str(point["step"])) for point in (first["before"], first["at"])])

    def imported(**changes):
        rows = [row("comparison", data | changes, step=49)]
        raw = export(report, occurrence, source(report, occurrence, rows))
        assert str(tmp_path).encode() not in raw
        return research.read_research(raw, selected=occurrence)["payload"][0]["data"]

    assert imported() == data and data["first"] == "36"
    missing = dict(peer=None, not_said_by=["B"], state="no_records", same=0, first=None, common=0, points=[])
    assert imported(**missing)["not_said_by"] == ["B"]
    assert imported(**missing, ranks_read={"A": 0, "B": None})["state"] == "no_records"
    with pytest.raises(ValueError):
        imported(**missing, ranks_read={"A": 0, "B": 0})
    assert imported(state="no_answer", first=None, common=2)["state"] == "no_answer"
    assert imported(state="not_read", first=None, common=0, points=[])["points"] == []
    assert imported(same=checked["same"] - 1, differs=[dict(kind="non_finite", a="checked", b="unavailable")],
                    config_changes=[ref("hidden")])["differs"][0]["b"] == "unavailable"
    for changed in (dict(common=2), dict(first="49", points=[dict(step="49", a=4, b=5)]),
                    dict(first="0", points=[dict(step="0", a=4, b=5)]),
                    dict(primary=peer["identity"]), dict(reference=primary["identity"]),
                    dict(peer=primary), dict(first="35"), dict(first="50"), dict(common=0),
                    dict(state="no_answer"), missing | dict(same=1), missing | dict(state="no_divergence"),
                    dict(not_said_by=["A"]), dict(points=[data["points"][1] | {"a": None}])):
        with pytest.raises(ValueError):
            imported(**changed)


@pytest.mark.parametrize("filename", ["trial.rank0.4242.jsonl", "trial.rank2.jsonl", "private.rank0.jsonl"])
def test_no_filename_or_competing_writer_can_supply_an_owner(tmp_path, filename):
    from test_selected_run_report import _report as folder_report, _row, _write

    original, selected = _folder(tmp_path)
    records = [row("score", evaluation(None, verified=False))]
    supplied = source(original, selected, records)
    _write(tmp_path / filename, [_row("trial", 0, 7, 15)])
    conflicting = folder_report(tmp_path, "trial")
    assert any(item["state"] == "rank_collision" for item in conflicting["scope"]["rank_states"])
    occurrence = selected._replace(revision=conflicting["snapshot"]["snapshot_sha256"], ranks=selected.ranks[1:])
    with pytest.raises(ValueError, match="^invalid_report$"):
        export(conflicting, occurrence, supplied)


def test_distinct_history_and_payload_limits_are_enforced_on_each_read_path(tmp_path):
    report = _report(tmp_path, bad=False)
    selected = _occurrence(report)
    supplied = source(report, selected, [row("score", evaluation(None, verified=False))])
    data = export(report, selected, supplied)
    changed = selected._replace(ranks=(selected.ranks[0]._replace(launch="other"),))
    for crossed in (selected._replace(run_id="different"), changed, selected._replace(revision=ref(1))):
        with pytest.raises(ValueError):
            research.read_research(data, selected=crossed)
        with pytest.raises(ValueError):
            export(report, crossed, supplied)
    supplied["identity"]["ranks"][0]["training_history"] = ref("later")
    with pytest.raises(ValueError, match="^invalid_research$"):
        export(report, selected, supplied)
    original = json.loads(data)
    row0 = original["payload"][0]

    def replace_row(**changes):
        return encoded(original | dict(payload=[row0 | changes]))

    wrong = original["identity"] | dict(revision=ref(2))
    cases = [encoded(original | dict(identity=wrong)), encoded(original | dict(source_version=True)),
             encoded(original | dict(scope=[False])), encoded(original | dict(scope=[1])),
             data.replace(b'"payload":', b'"payload":[],"payload":'),
             data + b" " * (8 * 1024 * 1024 - len(data) + 1),
             replace_row(id="private/path"), replace_row(rank=False), replace_row(step="07"),
             replace_row(step="8"), replace_row(family="unknown"), replace_row(data=1),
             replace_row(data=evaluation(None, score=score(math.inf))),
             replace_row(data=evaluation(None, score=score(4, count=True))),
             replace_row(data=evaluation(None, score=score(4, key="private/path"))),
             replace_row(data=evaluation(None, prompt="private/path"))]
    for bad in cases:
        with pytest.raises(ValueError, match="^invalid_research$"):
            research.read_research(bad, selected=selected)
        with pytest.raises(ValueError, match="^invalid_research$"):
            research.scope_research(bad, ranks=(0,))
    for invalid in ([None] * 10001, "[" * 4097, [[[[[[[[[[[[[[[[[]]]]]]]]]]]]]]]]]):
        with pytest.raises(ValueError, match="^invalid_research$"):
            export(report, selected, supplied | dict(payload=invalid))


def test_incomplete_metric_keys_keep_an_observation_without_authorizing_comparison(tmp_path):
    first = save("a", 1)
    rows = [row("save", first), row("score", evaluation(first, verified=False))]
    for key in score():
        baseline = score(80)
        del baseline[key]
        rows.append(row("score", evaluation(first, baseline=baseline), key=key))
    for item in read(tmp_path, *rows)[1:]:
        assert item["result"]["delta"] is item["result"]["favorable"] is None
    for duplicate in (row("save", save("other", 1), key=2), row("save", first, key=2), rows[1]):
        with pytest.raises(ValueError):
            read(tmp_path, *rows[:2], duplicate)


def test_same_support_from_another_update_is_not_a_matching_pre_update_norm(tmp_path):
    def pair(step, attempt):
        side = support(step=step, attempt=attempt)
        return dict(left=side, right=side, pre_l2=5, update_rms=.1, basis="measured", applied=True)

    values = read(tmp_path, row("update", pair("7", "15")), row("update", pair("6", "15"), key=2),
                  row("update", pair("7", "14"), key=3))
    assert [item["result"]["ratio"] for item in values] == [.2, None, None]


def test_the_budget_covers_the_reader_result_and_a_supplied_result_cannot_override_it(tmp_path):
    report = _report(tmp_path, bad=False)
    occurrence = _occurrence(report)
    rows = [row("score", evaluation(None, verified=False, score={}, baseline=None), key=i)
            for i in range(300)]
    supplied = source(report, occurrence, rows)
    with pytest.raises(ValueError):
        export(report, occurrence, supplied)
    clean = export(report, occurrence, source(report, occurrence, rows[:1]))
    changed = json.loads(clean)
    changed["payload"][0]["result"] = {"linked": True, "delta": 1}
    with pytest.raises(ValueError):
        research.read_research(encoded(changed), selected=occurrence)


def test_a_wide_matrix_can_supply_only_its_singular_values(tmp_path):
    matrix = dict(probe=probe(features=8), centered_energy=[2, 2, 0, 0], nonzero=4,
                  mean_cosine=-1 / 3, mean_l2=1)
    result = read(tmp_path, row("representation", matrix))[0]["result"]
    assert result["effective_rank"] == 2 and result["variance"] == .125
    with pytest.raises(ValueError):
        read(tmp_path, row("representation", matrix | dict(centered_energy=[2, 2])))


def test_centered_energy_keeps_numerical_residues_but_rejects_impossible_populations(tmp_path):
    simplex = dict(probe=probe(rows=4, features=4), centered_energy=[2, 2, 2, 1e-30], nonzero=4,
                   mean_cosine=-.3333333432674408, mean_l2=math.sqrt(1.5))
    zeros = simplex | dict(centered_energy=[0] * 4, nonzero=0, mean_cosine=None, mean_l2=0)
    single = simplex | dict(centered_energy=[3, 1e-17, 0, 0], nonzero=1, mean_cosine=None, mean_l2=.5)
    identical = simplex | dict(centered_energy=[0] * 4, mean_cosine=1.0000001)
    observed = read(tmp_path, *[row("representation", value, key=i)
                                for i, value in enumerate((simplex, zeros, single, identical))])
    assert observed[0]["result"]["effective_rank"] == pytest.approx(3)
    assert observed[0]["result"]["variance"] == .375
    assert observed[1]["result"]["effective_rank"] is None and observed[1]["result"]["pairs"] == 0
    assert observed[2]["result"]["effective_rank"] == pytest.approx(1)
    assert observed[3]["result"]["variance"] == 0
    for invalid in (simplex | dict(mean_cosine=-.4), simplex | dict(centered_energy=[2, 2, 2, 2]),
                    zeros | dict(centered_energy=[1, 0, 0, 0]), zeros | dict(mean_l2=1),
                    identical | dict(mean_cosine=-1), identical | dict(mean_cosine=.5),
                    identical | dict(nonzero=3), single | dict(centered_energy=[1, 1, 0, 0]),
                    single | dict(centered_energy=[1, 0, 0, 0]), single | dict(mean_l2=.25)):
        with pytest.raises(ValueError):
            read(tmp_path, row("representation", invalid))


def test_reduction_precision_limits_cosine_rounding_and_ratio_uses_the_final_range(tmp_path):
    pair = support(sampled=2, elements=2)
    alignment = dict(left=pair, right=pair, pre_clip=True, common_scale=True, decomposed=True,
                     reduction="float32", microbatch_a=1, microbatch_b=2,
                     norm_a=1.4142135381698608, norm_b=1.4142135381698608, dot=2)
    block = support(sampled=4, elements=4, dtype="float64")
    ratio = dict(left=block, right=block, basis="measured", applied=True, pre_l2=1e308, update_rms=1e308)
    values = read(tmp_path, row("alignment", alignment), row("alignment", alignment | dict(dot=-2), key=1),
                  row("update", ratio), row("update", ratio | dict(pre_l2=1e-308, update_rms=1e-308), key=1))
    assert [r["result"]["cosine"] for r in values[:2]] == [1, -1]
    assert [r["result"]["ratio"] for r in values[2:]] == [2, 2]
    for changed in (dict(dot=2.01), dict(dot=-2.01), dict(reduction="float64")):
        with pytest.raises(ValueError):
            read(tmp_path, row("alignment", alignment | changed))


def test_scoped_probe_refusals_keep_the_requested_layer_without_a_measurement(tmp_path):
    report, at = _folder(tmp_path)
    rows = [row(family, dict(probe=probe(layer=ref(i), valid=0), reason="not_exposed"), status=status, key=i)
            for i, (family, status) in enumerate((("attention", "unavailable"), ("attention", "refused"),
                                                  ("recurrent", "incompatible"), ("inactivity", "requested"),
                                                  ("representation", "skipped")))]
    rows.append(row("attention", dict(probe=probe(first_step="8", valid=None)), rank=1, step=8, status="refused"))
    data = export(report, at, source(report, at, rows))
    assert research.read_research(data, selected=at)["payload"] == rows
    narrowed = research.scope_research(data, ranks=(0,))
    newer = at._replace(revision=ref("changed"))
    past = research.read_research(narrowed, selected=newer, earlier=(at,))
    assert past["match"] == "historical" and past["payload"] == rows[:-1]
    invalid = [dict(probe=probe(), reason="no_valid_rows"), dict(probe=probe(), reason="private/file"), dict(probe=probe(), q_rms=10),
               dict(probe=probe(layer=None)), dict(probe=probe(rows=257)), dict(reason="unsupported")]
    for value in invalid:
        changed = json.loads(data)
        changed["payload"][0]["data"] = value
        with pytest.raises(ValueError):
            research.read_research(encoded(changed), selected=newer, earlier=(at,))
        with pytest.raises(ValueError):
            research.scope_research(encoded(changed), ranks=(1,))
    with pytest.raises(ValueError):
        read(tmp_path, row("work", dict(probe=probe()), status="refused"))
    reason = dict(probe=probe(valid=0), reason="no_valid_rows")
    assert read(tmp_path, row("attention", reason, status="unavailable"))[0]["data"] == reason
    for valid in (0, None):
        with pytest.raises(ValueError):
            read(tmp_path, row("inactivity", dict(probe=probe(valid=valid), always_zero=0)))


def paired(tmp_path, *, left=2., right=2., scalar=False, rank=0):
    from tensorquill import compare_runs
    from test_selected_run_report import _report as folder_report, _row, _write

    def run(name, n, value):
        records = []
        for step in range(99):
            point = value if step >= 70 else 2.
            if not scalar or step % 2 == 0:
                records.append(_row(name, n, step, 15) | dict(grad_norm=2. if scalar else point))
            if scalar:
                records.append(dict(schema_version=2, record="scalars", run_id=name, rank=n, attempt=15,
                                    step=step, seq=step, ts=1700000000. + step, scalars={"eval/loss": point}))
        _write(tmp_path / f"{name}.rank{n}.jsonl", records)
        report = folder_report(tmp_path, name)
        occurrence = offline.Occurrence(name, report["snapshot"]["snapshot_sha256"],
                                        (offline.RankWindow(n, "start", 15, 0, 98, "parts"),))
        return report, occurrence, json.loads(offline.export_summary(encoded(report), occurrence=occurrence))

    report, selected, primary = run("trial", 0, left)
    peer = run("peer", rank, right)[2]
    comparison = compare_runs("trial", "peer", source=tmp_path)
    verdict, checks = comparison["divergence"], comparison["checked"]
    first = verdict.get("divergence")
    points = [pt | dict(step=str(pt["step"])) for pt in (first["before"], first["at"])] if first else []
    data = dict(primary=primary["identity"], peer=peer, reference=peer["identity"],
                same=checks["same"], differs=checks["differs"], not_said_by=checks["not_said_by"],
                config_changes=[], state=verdict["state"], common=verdict.get("common_steps", {}).get("count", 0),
                series=ref("scalars/eval/loss" if scalar else "grad_norm"), unit=ref("score"),
                first=str(first["step"]) if first else None, points=points)

    def imported(**changes):
        rows = [row("comparison", data | changes, step=98)]
        wire = export(report, selected, source(report, selected, rows))
        return research.read_research(wire, selected=selected)["payload"][0]["data"]

    return data, imported


@pytest.mark.parametrize("token", ["nan", "inf", "-inf"])
def test_comparison_preserves_only_canonical_nonfinite_observations(tmp_path, token):
    original, imported = paired(tmp_path, left=token)
    assert original["state"] == "diverged" and original["first"] == "70"
    assert imported()["points"][-1] == dict(step="70", a=token, b=2.)
    for value in (token, None, "NaN", "+inf", "private", math.nan):
        with pytest.raises(ValueError):
            imported(points=[dict(step="70", a=token, b=value)])
    with pytest.raises(ValueError):
        read(tmp_path, row("score", evaluation(None, score=score(token))))


def test_scalar_alignment_is_independent_of_common_training_steps(tmp_path):
    original, imported = paired(tmp_path, scalar=True)
    assert original["state"] == "no_divergence" and original["common"] == 50
    points = [dict(step=str(i), a=2., b=2.) for i in range(99)]
    assert imported(points=points) == original | dict(points=points)
    with pytest.raises(ValueError):
        imported(state="ranks_differ", common=0)
    for changes in (dict(common=2), dict(points=points + [points[-1]]),
                    dict(points=points + [dict(step="99", a=2., b=2.)])):
        with pytest.raises(ValueError):
            imported(**changes)


def test_opposite_infinities_in_a_scalar_series_can_diverge(tmp_path):
    original, imported = paired(tmp_path, scalar=True, left="-inf", right="inf")
    assert original["state"] == "diverged"
    assert imported()["points"][-1] == dict(step="70", a="-inf", b="inf")


def test_rank_refusal_keeps_both_rank_identities_without_claiming_a_joint_window(tmp_path):
    original, imported = paired(tmp_path, rank=1)
    assert original["state"] == "ranks_differ" and imported() == original
    assert imported(state="not_read")["points"] == imported(state="no_records")["points"] == []
    for changed in (dict(common=1), dict(first="70"), dict(points=[dict(step="1", a=1, b=1)]),
                    dict(state="no_divergence", common=50), dict(state="no_answer"),
                    dict(peer=None), dict(reference=original["primary"])):
        with pytest.raises(ValueError):
            imported(**changed)


def test_centered_energy_uses_the_range_of_the_population_variance(tmp_path):
    axes = dict(probe=probe(dtype="float64"), centered_energy=[1e308, 1e308], nonzero=4,
                mean_cosine=-1 / 3, mean_l2=math.sqrt(5e307))
    result = read(tmp_path, row("representation", axes))[0]["result"]
    assert result["effective_rank"] == 2 and result["variance"] == 2.5e307


def rank_comparison(tmp_path, left, right, *, selected=None, short=False):
    from tensorquill import compare_runs
    from test_selected_run_report import _plant, _report as folder_report

    def basis(name, layout, steps):
        ranks, world = layout
        _plant(tmp_path, name, ranks, world=world, attempt=15, steps=steps)
        report = folder_report(tmp_path, name)
        windows = tuple(offline.RankWindow(n, "start", 15, 0, steps - 1, "parts") for n in ranks)
        at = offline.Occurrence(name, report["snapshot"]["snapshot_sha256"], windows)
        return report, at, json.loads(offline.export_summary(encoded(report), occurrence=at))

    report, at, primary = basis("trial", left, 35)
    peer = basis("peer", right, 1 if short else 35)[2]
    raw = compare_runs("trial", "peer", source=tmp_path, rank=selected)
    verdict, checks = raw["divergence"], raw["checked"]
    differences = [dict(kind=d["kind"], a=d["looked"]["A"], b=d["looked"]["B"]) for d in checks["differs"]]
    data = dict(primary=primary["identity"], peer=peer, reference=peer["identity"], same=checks["same"],
                differs=differences, not_said_by=checks["not_said_by"], state=verdict["state"],
                config_changes=[], common=verdict.get("common_steps", {}).get("count", 0),
                first=None, points=[], series=ref("grad_norm"), unit=ref("norm"))
    if selected is not None:
        data["ranks_read"] = checks["ranks_read"]
    chosen = verdict.get("rank", checks["ranks_read"]["A"])
    owner = left[0][0] if chosen is None else chosen

    def imported(*, rank=owner, narrow=True, **changes):
        rows = [row("comparison", data | changes, rank=rank, step=34)]
        wire = export(report, at, source(report, at, rows))
        if narrow:
            wire = research.scope_research(wire, ranks=(rank,))
        return research.read_research(wire, selected=at)["payload"][0]["data"]

    return data, imported


def test_comparison_membership_includes_declared_absences_and_survives_narrowing(tmp_path):
    single, missing, full = ([0], 1), ([0], 2), ([0, 1], 2)
    for i, (left, right) in enumerate(((single, missing), (missing, single), (single, full), (full, single))):
        path = tmp_path / str(i)
        path.mkdir()
        data, imported = rank_comparison(path, left, right, short=True)
        assert data["state"] == "ranks_differ" and imported() == data
        assert any(d["a"] == "checked" and d["b"] == "not_enough_history" for d in data["differs"])
        with pytest.raises(ValueError):
            imported(state="no_answer", common=1)
        with pytest.raises(ValueError):
            imported(ranks_read={"A": 0, "B": 0})
    for i, (left, right) in enumerate(((full, missing), (missing, full), (full, full))):
        path = tmp_path / f"equal{i}"
        path.mkdir()
        data, imported = rank_comparison(path, left, right)
        assert data["state"] == "no_divergence" and imported() == data
        assert imported(ranks_read={"A": None, "B": None})["state"] == "no_divergence"
        if left == missing or right == missing:
            with pytest.raises(ValueError):
                imported(rank=1, ranks_read={"A": 1, "B": 1})
        with pytest.raises(ValueError):
            imported(state="ranks_differ", common=0)
        if right == full:
            peer = json.loads(offline.scope_summary(encoded(data["peer"]), ranks=(0,)))
            assert imported(peer=peer)["state"] == "no_divergence"
            other = json.loads(offline.scope_summary(encoded(data["peer"]), ranks=(1,)))
            with pytest.raises(ValueError):
                imported(peer=other)
    data, imported = rank_comparison(tmp_path, missing, ([1], 2))
    assert data["state"] == "no_records" and imported() == data
    for state in ("ranks_differ", "no_answer"):
        with pytest.raises(ValueError):
            imported(state=state)


def test_selected_comparison_ranks_are_the_ones_each_run_actually_read(tmp_path):
    one, two = ([0], 1), ([0, 1], 2)
    for i, (left, right, requested, a, b) in enumerate(((one, two, 0, 0, 0), (one, two, 1, 0, 1),
                                                        (two, one, 1, 1, 0), (two, two, 1, 1, 1))):
        path = tmp_path / str(i)
        path.mkdir()
        data, imported = rank_comparison(path, left, right, selected=requested)
        assert data["ranks_read"] == {"A": a, "B": b}
        assert data["state"] == ("no_divergence" if a == b else "ranks_differ")
        assert imported() == data
        for bad in ({"A": a}, {"A": a, "B": False}, {"A": 77, "B": b}, {"A": a, "B": 77}):
            with pytest.raises(ValueError):
                imported(ranks_read=bad)
        if left == two:
            with pytest.raises(ValueError):
                imported(rank=0, narrow=False)
        if right == two:
            narrowed = json.loads(offline.scope_summary(encoded(data["peer"]), ranks=(b,)))
            assert imported(peer=narrowed)["state"] == data["state"]
            other = json.loads(offline.scope_summary(encoded(data["peer"]), ranks=(1 - b,)))
            with pytest.raises(ValueError):
                imported(peer=other)


def test_verified_progress_belongs_to_one_save_and_the_original_training_history(tmp_path):
    prefix = dict(launch=ref("launch-A"), training_history=ref("parts-1"), through_step="7",
                  verified_from_start=True, elapsed_ns="0", unique_valid_tokens=None)
    left = save("left", 1)
    rows = [row("save", left | dict(progress=prefix)), row("score", evaluation(left))]
    data, occurrence = sample(tmp_path, rows)
    scoped = research.scope_research(data, ranks=(0,))
    old = research.read_research(scoped, selected=occurrence._replace(
        ranks=(occurrence.ranks[0]._replace(training_history="changed"),)), earlier=(occurrence,))
    assert old["match"] == "historical"
    assert old["payload"][0]["data"]["progress"] == prefix
    assert old["payload"][1]["result"]["linked"]
    right, last = save("right", 2), save("last", 3)
    supplied = [row("score", evaluation(mark, score=score(value), target=80), key=i)
                for i, (mark, value) in enumerate([(last, 85), (right, 85), (left, 79), (None, 99)])]
    data, occurrence = sample(tmp_path, [rows[0], row("save", right | dict(progress=prefix), key=2),
                                         row("save", last, key=3), *supplied])
    series, = research.read_research(data, selected=occurrence)["evaluation_series"]
    assert series["window"] == dict(count=3, mean=83, median=85, min=79, max=85, change=6)
    assert series["best"] == [supplied[1]["id"], supplied[0]["id"]]
    assert series["crossings"] == [dict(target=80, first=supplied[1]["id"], elapsed_ns="0",
                                         unique_valid_tokens=None)]
    forged = json.loads(data) | {"evaluation_series": [series]}
    with pytest.raises(ValueError, match="invalid_research"):
        research.read_research(encoded(forged), selected=occurrence)
    for changes in (dict(launch=ref("B")), dict(training_history=ref("other")), dict(through_step="8"),
                    dict(verified_from_start=False), dict(verified_from_start=1), dict(elapsed_ns=0),
                    dict(unique_valid_tokens="01"), dict(unique_valid_tokens=str(2**63)), dict(extra=0)):
        with pytest.raises(ValueError, match="invalid_research"):
            sample(tmp_path, [row("save", left | dict(progress=prefix | changes))])
    with pytest.raises(ValueError, match="invalid_research"):
        sample(tmp_path, [row("score", evaluation(left | dict(progress=prefix)))])


def test_supplied_save_totals_cannot_decrease_across_a_gap_or_arrival_reordering(tmp_path):
    def saved(n, time, tokens):
        prefix = dict(launch=ref("launch-A"), training_history=ref("parts-1"), through_step="7",
                      verified_from_start=True, elapsed_ns=time, unique_valid_tokens=tokens)
        return row("save", save(n, n) | dict(progress=prefix), key=n)

    start = saved(1, "8", "9007199254740993")
    middle = saved(2, None, None)
    last = saved(3, "10", "9007199254740993")
    assert len(read(tmp_path, last, middle, start)) == 3
    for conflict in (saved(3, "7", None), saved(3, None, "9007199254740992")):
        with pytest.raises(ValueError, match="invalid_research"):
            sample(tmp_path, [conflict, middle, start])


def test_mixed_scores_subtract_before_rounding_and_keep_the_supplied_mean_type(tmp_path):
    mark = save("save", 1)
    wide = 2**53 + 1
    lower = float(2**53)
    metric = {k: v for k, v in score().items() if k != "value"}

    def pairs(a, b, c, d):
        runs = [dict(variant=ref(arm), seed=ref(seed), score=score(value))
                for arm, seed, value in [("a", 0, a), ("b", 0, b), ("a", 1, c), ("b", 1, d)]]
        return row("seeds", dict(left=ref("a"), right=ref("b"), independent=True, metric=metric, runs=runs))

    def result(a, b, c, d):
        return read(tmp_path, pairs(a, b, c, d))[0]["result"]

    values = read(tmp_path, row("save", mark), row("score", evaluation(
        mark, score=score(wide), baseline=score(lower))))
    assert values[1]["result"]["delta"] == 1.0 and values[1]["result"]["favorable"]
    mixed = result(wide, lower, lower, wide)
    assert sorted(p["delta"] for p in mixed["pairs"]) == [-1.0, 1.0]
    assert mixed["sample_sd"] == math.sqrt(2)
    integer = result(2 * wide, 0, 0, 0)
    rounded = result(2 * wide, 0, 0.0, 0)
    assert type(integer["mean"]) is int and integer["mean"] == wide
    assert type(rounded["mean"]) is float and rounded["mean"] == lower
    assert integer["sample_sd"] == rounded["sample_sd"]
