"""Localize recorded parameter norms only with a matching physical stack."""

import tensorquill as tq

from _gradient_boundary import case


def test_an_ordered_prefix_localizes_the_boundary_without_changing_a_verdict():
    row, manifest = case()
    evidence = tq.build_evidence([row], run_manifest=manifest)
    assert evidence.pop("gradient_boundary") == {
        "run_id": "boundary", "rank": 0, "attempt": 2, "step": 42,
        "value": {"status": "observed", "affected": [0, 17], "finite": [18, 35], "boundary": [17, 18],
                  "coverage": {"blocks": 36, "expected": 36, "observed": 36, "frozen": 0, "non_finite": 18},
                  "examples": ["blocks.0.weight", "blocks.1.weight", "blocks.2.weight"],
                  "timing": "unknown", "shared": False},
    }
    assert evidence == tq.build_evidence([row])


def test_saved_boundary_requires_exact_incident_and_unique_rank_and_checked_fields():
    import copy
    from tensorquill import evidence_gradient_boundary as boundary
    from tensorquill.evidence import combine_rank_evidence

    row, manifest = case()
    evidence = tq.build_evidence([row], run_manifest=manifest)
    incident, = evidence["incidents"]
    block = evidence["gradient_boundary"]
    assert boundary.read(evidence, incident, 0, 2) == block["value"]
    peer = tq.build_evidence([dict(row, rank=1, step=43)], run_manifest=manifest)
    by_rank = combine_rank_evidence({0: evidence, 1: peer})
    assert boundary.read(by_rank, incident, 0, 2) == block["value"]
    duplicate = dict(by_rank, incident_groups=by_rank["incident_groups"] * 2)
    assert boundary.read(duplicate, incident, 0, 2)["reason"] == "identity_mismatch"
    for ranks in ([False], [0, 0], [1]):
        invalid = copy.deepcopy(by_rank)
        invalid["incident_groups"][0]["ranks"] = ranks
        assert boundary.matching(invalid, incident, 0, 2) is None
    by_rank["gradient_boundary_by_rank"] *= 2
    assert boundary.read(by_rank, incident, 0, 2)["reason"] == "identity_mismatch"
    assert boundary.read({}, incident, 0, 2)["reason"] == "evidence_missing"
    for change in (dict(step=43), dict(rank=False), dict(run_id="other"), dict(attempt=3), dict(extra=1)):
        bad = dict(evidence, gradient_boundary=dict(block, **change))
        assert boundary.matching(bad, incident, 0, 2) is None
    for change in (dict(boundary=[17, 19]), dict(affected=[False, 17]), dict(finite=[20, 35]),
                   dict(timing="pre_clip"), dict(shared=1), dict(examples=["other.weight", "blocks.1.weight", "blocks.2.weight"]),
                   dict(examples=["prompt.secret"]), dict(extra=1),
                   dict(coverage=dict(block["value"]["coverage"], observed=35))):
        invalid = copy.deepcopy(evidence)
        invalid["gradient_boundary"]["value"].update(change)
        assert boundary.read(invalid, incident, 0, 2)["status"] == "unavailable"
    for bad in (dict(incident, attempt=1), dict(incident, step=43), dict(incident, step_skipped=True),
                dict(incident, layers=["blocks.2"]), dict(incident, batch=dict(incident["batch"], attempt=1))):
        assert boundary.matching(evidence, bad, 0, 2) is None


def test_block_order_and_ownership_need_a_matching_complete_declaration():
    from tensorquill.evidence_gradient_boundary import authorized

    row, manifest = case()
    layout = manifest["config"]["tensorquill_gradient_layout"]

    evidence = tq.build_evidence([row], run_manifest=manifest)
    incident, = evidence["incidents"]
    block = evidence["gradient_boundary"]
    value = block["value"]
    assert authorized(block, manifest, incident)
    assert not authorized(block, None, incident)
    assert not authorized(block, dict(manifest, run_id="other"), incident)
    for changed in (dict(attempt=3), dict(kind="branched"), dict(blocks=layout["blocks"][:-1])):
        other = dict(manifest, config={"tensorquill_gradient_layout": dict(layout, **changed)})
        assert not authorized(block, other, incident)
    for changed in (dict(examples=value["examples"][::-1]),
                    dict(finite=[18, 34], coverage=dict(value["coverage"], blocks=35)),
                    dict(coverage=dict(value["coverage"], expected=37)),
                    dict(coverage=dict(value["coverage"], frozen=1))):
        assert not authorized(dict(block, value=dict(value, **changed)), manifest, incident)
    for names in (incident["gradients"][:-1] + ["blocks.18.weight"],
                  incident["gradients"] + ["blocks.19.weight"],
                  incident["gradients"] + ["blocks.1.extra"]):
        assert not authorized(block, manifest, dict(incident, gradients=names))

    def check(**changes):
        current = dict(manifest, config={"tensorquill_gradient_layout": {**layout, **changes}})
        return tq.build_evidence([row], run_manifest=current)["gradient_boundary"]["value"]

    row["layers"] = dict(reversed(row["layers"].items()))
    row["grad_norms"] = dict(sorted(row["grad_norms"].items()))
    row["attempt"] = 700
    assert check()["reason"] == "identity_mismatch"
    assert check(attempt="all")["boundary"] == [17, 18]
    row["attempt"] = 2
    for invalid in (dict(kind="branched"), dict(scope="shard"), dict(v=True), dict(blocks=None),
                    dict(blocks=layout["blocks"][::-1]), dict(blocks=layout["blocks"] * 8)):
        assert check(**invalid)["reason"] == "layout_unavailable"
    first, *others = layout["blocks"]
    for invalid in (dict(index=False), dict(layer="blocks.1"), dict(trainable=["blocks.1.weight"]),
                    dict(frozen=first["trainable"]), dict(trainable=[]), dict(trainable=["secret.token"]),
                    dict(frozen=[".x"] * 1024), dict(shared="yes"), dict(aliases=["other"])):
        assert check(blocks=[dict(first, **invalid), *others])["reason"] == "layout_unavailable"
    first["shared"] = True
    assert not authorized(block, manifest, incident)
    first["frozen"] = ["blocks.0.bias"]
    assert check()["shared"] and check()["coverage"]["frozen"] == 1
    row["grad_norms"]["blocks.0.bias"] = 0.
    assert check()["reason"] == "incomplete_coverage"
    first["frozen"] = []
    assert check()["reason"] == "incomplete_coverage"


def test_each_finite_suffix_reading_and_comparable_forward_stat_is_required():
    row, manifest = case()

    def reason():
        return tq.build_evidence([row], run_manifest=manifest)["gradient_boundary"]["value"]["reason"]

    for name in ("blocks.18.weight", "blocks.35.weight"):
        value = row["grad_norms"].pop(name)
        assert reason() == "incomplete_coverage"
        row["grad_norms"][name] = value
    stats = row["layers"]["blocks.9"]
    for key in tuple(stats):
        value = stats.pop(key)
        assert reason() == "forward_unavailable"
        stats[key] = value
    for key, bad in (("std", -1.), ("zero_frac", 1.1), ("abs_max", None), ("mean", True)):
        value, stats[key] = stats[key], bad
        assert reason() == "forward_unavailable"
        stats[key] = value
    stats["mean"] = "inf"
    assert reason() == "non_finite_forward"
    stats["abs_max"] = "inf"
    assert reason() == "non_finite_forward"
    row["training_loss"] = dict(name="loss", contributions=1, value="nan")
    assert reason() == "non_finite_loss"


def test_only_a_single_prefix_of_observed_norms_can_give_a_boundary():
    from tensorquill.evidence_gradient_boundary import authorized

    row, manifest = case()

    def snapshot(**changes):
        source = dict(row, **changes)
        return tq.build_evidence([source], run_manifest=manifest)

    for failed in ([], [2], [0, 2], [0, 1, 3], list(range(36))):
        norms = {name: "inf" if i in failed else 0. for i, name in enumerate(row["grad_norms"])}
        assert snapshot(grad_norms=norms)["gradient_boundary"]["value"]["reason"] == "no_boundary"
    partial = dict(source="explicit", layout="stacked", expert_ids=[0], n_experts=2, elements=1,
                   weight_l2=[1.], grad_l2=[1.], update_rms=[0.], missing={})
    shards = dict(v=1, scope="rank", omitted=0, parameters={"blocks.26.weight": partial})
    for omitted in (0, 1):
        proof = snapshot(expert_parameters=dict(shards, omitted=omitted))["gradient_boundary"]
        assert proof["value"]["reason"] == "incomplete_coverage"
    shards["parameters"]["blocks.27.weight"] = {}
    assert snapshot(expert_parameters=shards)["gradient_boundary"]["value"]["reason"] == "incomplete_coverage"
    partial["n_experts"] = 1
    assert snapshot(expert_parameters=shards)["gradient_boundary"]["value"]["reason"] == "incomplete_coverage"
    shards["parameters"]["blocks.27.weight"] = {"reason": "unsupported"}
    for omitted in (0, 1):
        proof = snapshot(expert_parameters=dict(shards, omitted=omitted))["gradient_boundary"]
        assert proof["value"]["status"] == "observed"
    unsupported = dict(shards, parameters={}, omitted=0, reason="unsupported")
    assert snapshot(expert_parameters=unsupported)["gradient_boundary"]["value"]["status"] == "observed"
    assert "gradient_boundary" not in snapshot(step_skipped=True)
    assert "gradient_boundary" not in snapshot(grad_norm=0., grad_norms=dict.fromkeys(row["grad_norms"], 0.))
    assert snapshot(grad_norms={})["gradient_boundary"]["value"]["status"] == "unavailable"
    for changes in (dict(step_skipped=None), dict(step_skipped_not_read="unknown"), dict(capture_stopped=True),
                    dict(grads_not_read={"blocks.28.weight": "unreadable"}), dict(slices={"v": 1}),
                    dict(numerical_context={"post_complete": False})):
        assert snapshot(**changes)["gradient_boundary"]["value"]["reason"] == "incomplete_coverage"
    for changes in (dict(layers_selected=0), dict(layers_not_read={"blocks.2": "unsupported"}), dict(passes={})):
        assert snapshot(**changes)["gradient_boundary"]["value"]["reason"] == "forward_unavailable"
    layout = manifest["config"]["tensorquill_gradient_layout"]
    layout["blocks"][17]["trainable"].append("blocks.17.bias")
    evidence = snapshot()
    block, incident = evidence["gradient_boundary"], evidence["incidents"][0]
    value = block["value"]
    assert value["coverage"]["expected"] == 37 and value["coverage"]["observed"] == 36
    assert value["boundary"] == [17, 18] and authorized(block, manifest, incident)
    full = dict(value, coverage=dict(value["coverage"], observed=37))
    extra = dict(incident, gradients=[*incident["gradients"], "blocks.17.bias"])
    assert not authorized(dict(block, value=full), manifest, extra)
    layout["blocks"][17]["trainable"].pop()
    layout["blocks"][18]["trainable"].append("blocks.18.bias")
    assert not authorized(block, manifest, incident)


def test_effective_step_is_unique_per_attempt_and_shard_labels_follow_that_attempt():
    from tensorquill.evidence import RankJudge

    row, manifest = case()
    layout = manifest["config"]["tensorquill_gradient_layout"]
    layout["attempt"] = "all"
    prior = dict(row, step=41, grad_norm=0., grad_norms={}, slices={"v": 1, "params": {}})
    clean = dict(row, grad_norm=0., grad_norms={})
    for rows, reason in (([prior, row], "incomplete_coverage"), ([row, clean], "ambiguous_step"),
                         ([clean, row], "ambiguous_step")):
        judge = RankJudge()
        assert judge.feed_all(lambda: [rows[:1], rows[1:]]) == "ok"
        whole = tq.build_evidence(rows, run_manifest=manifest)["gradient_boundary"]
        assert judge._evidence(None, run_manifest=manifest)["gradient_boundary"] == whole
        assert whole["value"]["reason"] == reason
    retry = dict(row, attempt=3, diagnostic_context=dict(
        v=1, budget=None, canary=None, warmup=None, routers={}, factors={}, timing="optimizer_pre",
        outcome="applied", omitted=0))
    replay = tq.build_evidence([prior, row, retry], run_manifest=manifest)["gradient_boundary"]
    assert replay["attempt"] == 3 and replay["value"]["timing"] == "optimizer_pre"


def test_shared_physical_visit_and_duplicate_measurement_witnesses_survive_flight():
    from enum import StrEnum

    import pytest
    pytest.importorskip("pyarrow")
    from tensorquill.evidence_gradient_boundary import rank_block
    from tensorquill.flight import records_to_batch, row_to_record

    row, manifest = case()
    stats = dict(mean=0., std=1., amax=2., zero_fraction=0., l2=3., elements=9)
    row["passes"] = dict(block="blocks.5", expected=None, same_population=False, bypasses={}, forwards=[2],
                         not_checked=[], targets=[dict(name="blocks.5", kind="activation",
                                                      calls=[dict(stats, forward=1, ordinal=i) for i in (1, 2)])])

    class Label(StrEnum):
        LAYER = "blocks.1"
        WEIGHT = "blocks.0.weight"

    for field, name in (("layers", Label.LAYER), ("grad_norms", Label.WEIGHT)):
        row[field][name] = row[field].pop(name)

    named = rank_block(tq.build_evidence([row], run_manifest=manifest))
    assert named["value"]["examples"][0] == "blocks.0.weight"

    class Repeated(dict):
        def items(self):
            return [*super().items(), (next(iter(self)), None)]

    for field in (None, "layers", "grad_norms"):
        source = dict(row)
        if field:
            source[field] = Repeated(row[field])
        replay, = records_to_batch([source]).to_pylist()
        expected, restored = (tq.build_evidence([r], run_manifest=manifest)["gradient_boundary"]["value"]
                              for r in (source, row_to_record(replay)))
        assert restored == expected
        if field:
            assert expected["status"] == "unavailable"
        else:
            assert expected["shared"] and expected["boundary"] == [17, 18]


def test_rank_projection_refuses_untrusted_or_ambiguous_support():
    from tensorquill import evidence_gradient_boundary as boundary
    from tensorquill.judge import report_from_evidence

    row, manifest = case()
    evidence = tq.build_evidence([row], run_manifest=manifest)
    incident, = evidence["incidents"]
    block = evidence["gradient_boundary"]
    assert boundary.rank_block(evidence) == block
    duplicate = dict(evidence, incidents=[incident, incident])
    report = report_from_evidence(duplicate, attempt=2, last_step=42, steps=1)
    assert "gradient_boundary" not in report
    assert [item["guidance"]["supporting_measurements"][0]["status"]
            for item in report["incidents"]] == ["unavailable", "unavailable"]
    assert boundary.matching(duplicate, incident, 0, 2) is None
    names = incident["gradients"]
    marker = "<total before clipping>"
    limit = names + [f"outside.{i}" for i in range(1024 - len(row["grad_norms"]))]
    for extra, valid in (([], True), ([marker], True), (["overflow"], False), ([marker, marker], False)):
        saved = dict(incident, gradients=limit + extra)
        assert boundary.rank_block(dict(evidence, incidents=[saved])) == (block if valid else None)
        assert boundary.authorized(block, manifest, saved) is valid
    for invalid in ("<missing>", "", "<total>", marker, "x" * 129, "prompt.secret", "layer/weight"):
        bad = dict(incident, gradients=[*names[:-1], invalid])
        assert boundary.rank_block(dict(evidence, incidents=[bad])) is None
        extended = dict(incident, gradients=[*names, invalid])
        assert boundary.authorized(block, manifest, extended) is (invalid == marker)
    for changes in (dict(incidents=[]), dict(incidents=[incident, incident]),
                    dict(run={"run_id": "unrelated"}), dict(rank=1),
                    dict(incidents=[dict(incident, gradients=incident["gradients"][:3])]),
                    dict(incidents=[dict(incident, gradients=incident["gradients"] * 2)])):
        assert boundary.rank_block(dict(evidence, **changes)) is None
