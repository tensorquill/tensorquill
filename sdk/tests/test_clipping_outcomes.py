"""Clipping factors, changes to stored gradients and optimizer application are independent."""

import pytest

from tensorquill.evidence_clipping import clipping_update


def call(**facts):
    return dict({"source": "torch", "source_version": "2.6.0", "algorithm": "norm", "outcome": "completed",
                 "ordinal": 1, "scope": "rank", "gradients": "present", "norm": 2., "limit": 1.,
                 "dtype": "float32", "norm_type": 2.}, **facts)


def row(*calls, **fields):
    return dict({"run_id": "r", "rank": 3, "attempt": 7, "step": 11,
                 "clipping": {"version": 1, "calls": list(calls), "omitted": 0}}, **fields)


def test_a_completed_norm_clip_preserves_the_observation_and_calculates_only_the_factor():
    update = clipping_update(row(call(optimizer=0, group=2, parameters=[9, 6], unscale="after")))
    assert (update.run_id, update.rank, update.attempt, update.step) == ("r", 3, 7, 11)
    clip, = update.calls
    assert (clip.optimizer, clip.group, clip.parameters, clip.unscale, clip.scope) == (0, 2, (9, 6), "after", "rank")
    assert (clip.ordinal, clip.source, clip.source_version, clip.algorithm) == (1, "torch", "2.6.0", "norm")
    assert (clip.norm, clip.limit, clip.threshold) == (2., 1., "above")
    assert (clip.factor, clip.origin, clip.reason) == (0.4999997615814209, "calculated", None)
    assert clip.changed is clip.comparison is None
    assert update.result == "reduced"


@pytest.mark.parametrize("dtype,norm,limit,expected", [
    ("float16", 1., 1., 1.),
    ("float16", 1.75, 1.74999, 0.99951171875),
    ("bfloat16", 1.75, 1.74999, 0.99609375),
    ("float32", 1., 1., 0.9999990463256836),
    ("float32", 11.045360565185547, 10.99999, 0.995892345905304),
    ("float64", 1., 1., 0.9999990000010001),
    ("float64", 0., 0., 0.),
])
def test_operation_rounding_preserves_unit_and_reduced_factors(dtype, norm, limit, expected):
    update = clipping_update(row(call(dtype=dtype, norm=norm, limit=limit, norm_type="inf", source_version="2.16.0")))
    clip, = update.calls
    assert clip.factor == expected
    assert clip.threshold == ("equal" if norm == limit else "above")
    assert update.result == ("one" if expected == 1 else "reduced")
    assert clip.changed is None


@pytest.mark.parametrize("facts,threshold,factor,origin,reason,change", [
    (dict(source="explicit", coefficient=.5, changed=False, comparison="sample"), "above", .5, "observed", None, False),
    (dict(source="custom", algorithm="custom", coefficient=0.), None, 0., "observed", None, None),
    (dict(coefficient=0.4999997615814209), "above", 0.4999997615814209, "observed", None, None),
    (dict(coefficient=.5), "above", None, None, "conflict", None),
    (dict(coefficient=True), "above", None, None, "invalid", None),
    (dict(coefficient=1.1), "above", None, None, "invalid", None),
    (dict(coefficient=-.1), "above", None, None, "invalid", None),
    (dict(outcome="failed", coefficient=.5, changed=True, comparison="all"), "above", None, None, "failed", None),
    (dict(outcome="attempted", norm=.5), "below", None, None, "attempted", None),
    (dict(source="manual", outcome="norm_only"), "above", None, None, "norm_only", None),
    (dict(source="accelerate", outcome="norm_only"), "above", None, None, "norm_only", None),
    (dict(algorithm="value", changed=True, comparison="all", coefficient=.5), None, None, None, "value", True),
    (dict(gradients="none", norm=0., coefficient=1.), "below", None, None, "gradients", None),
    (dict(dtype="float16", norm=0.), "below", 1., "calculated", None, None),
    (dict(dtype="float16", norm=0., limit=0.), "equal", None, None, "nonfinite", None),
    (dict(limit="inf"), None, None, None, "nonfinite", None),
    (dict(norm="nan", coefficient=.5), None, None, None, "nonfinite", None),
    (dict(limit=-1.), None, None, None, "invalid", None),
    (dict(dtype="float16", norm=2.00001), "above", None, None, "inputs", None),
    (dict(dtype="float8"), "above", None, None, "unsupported", None),
    (dict(source_version="2.99.0"), "above", None, None, "unsupported", None),
    (dict(source="custom"), "above", None, None, "unsupported", None),
    (dict(scope="mesh", coefficient=.5), None, None, None, "scope", None),
    (dict(unscale="conflict"), "above", None, None, "invalid", None),
    (dict(changed=True, comparison="unverified"), "above", 0.4999997615814209, "calculated", None, None),
])
def test_only_direct_or_reconstructible_facts_survive(facts, threshold, factor, origin, reason, change):
    update = clipping_update(row(call(**facts)))
    clip, = update.calls
    assert clip.source == facts.get("source", "torch")
    assert (clip.threshold, clip.factor, clip.origin, clip.reason) == (threshold, factor, origin, reason)
    assert (clip.changed, clip.comparison) == (change, facts["comparison"] if change is not None else None)
    if factor is None:
        assert update.result == "unknown"


def test_only_a_complete_empty_capture_proves_no_call():
    assert clipping_update(row()).result == "no_call"
    assert clipping_update(row(seq=0)) is None
    assert clipping_update(row(schema_version=2, record="scalars", seq=0)) is None
    legacy = clipping_update({"clip_grad_norm": 16.005, "clip_calls": 2, "clip_grad_norm_whole": True})
    assert (legacy.clip_grad_norm, legacy.clip_calls, legacy.clip_grad_norm_whole) == (16.005, 2, True)
    assert (legacy.result, legacy.calls, legacy.omitted, legacy.incomplete) == ("unknown", (), None, "absent")
    assert clipping_update(row(clipping={"version": 2})).incomplete == "version"


@pytest.mark.parametrize("gap", [
    {"omitted": 1}, {"omitted": 0, "incomplete": "compiled"},
    {"incomplete": "buffer"}, {"incomplete": "unobserved"}, {"omitted": 5, "incomplete": "buffer"},
])
def test_known_calls_survive_gaps_but_gaps_prevent_a_negative(gap):
    for norm, result in [(2., "reduced"), (.25, "unknown")]:
        update = clipping_update(row(clipping={"version": 1, "calls": [call(norm=norm)], **gap}))
        assert (update.result, update.omitted, update.incomplete) == (result, gap.get("omitted"), gap.get("incomplete"))
        assert len(update.calls) == 1


@pytest.mark.parametrize("fields", [
    {"version": True}, {"calls": None}, {"omitted": False}, {"omitted": -1}, {"calls": [None]},
    {"calls": [call(), call()]}, {"calls": [call(ordinal=True)]}, {"calls": [call(ordinal=2)]},
    {"calls": [call(ordinal=n+1) for n in range(33)]}, {"incomplete": "private"},
])
def test_conflicting_or_unbounded_details_cannot_supply_a_denominator(fields):
    data = dict(row(call())["clipping"], **fields)
    update = clipping_update(row(clipping=data))
    assert update.incomplete and update.result == "unknown"
    assert not update.calls


def test_a_call_with_an_omitted_predecessor_and_untrusted_metadata_keeps_only_confirmed_facts():
    data = dict(row(call(ordinal=2, optimizer=True, group=-7, parameters=["private"]))["clipping"], omitted=1)
    update = clipping_update(row(clipping=data))
    clip, = update.calls
    assert (clip.ordinal, clip.optimizer, clip.group, clip.parameters) == (2, None, None, None)
    assert update.result == "reduced"
    for key in ("norm", "limit", "dtype", "norm_type", "source_version", "scope", "gradients"):
        missing = call()
        del missing[key]
        clip, = clipping_update(row(missing)).calls
        assert clip.factor is None and clip.reason
    for bad in (10**400, {}, [], -1., True):
        clip, = clipping_update(row(call(norm=bad))).calls
        assert clip.factor is None and clip.threshold is None


@pytest.mark.parametrize("step,application,reporter,skipped,of", [
    ({}, "unknown", None, None, None),
    (dict(grad_scale=128), "unknown", None, None, None),
    (dict(step_skipped=False), "applied", None, None, None),
    (dict(step_skipped=False, step_skipped_from="optimizer"), "applied", "optimizer", None, None),
    (dict(step_skipped=True, step_skipped_by="caller"), "skipped", "caller", None, None),
    (dict(step_skipped=True), "skipped", "scaler", None, None),
    (dict(step_skipped=True, step_skipped_by="optimizer", step_skipped_not_read="private"),
     "unknown", "optimizer", None, None),
    (dict(step_skipped=True, step_skipped_by="scaler", step_skipped_part={"skipped": 1, "of": 3}),
     "partial", "scaler", 1, 3),
    (dict(step_skipped=True, step_skipped_by="optimizer", step_skipped_part={"skipped": 1, "of": 2}),
     "partial", "optimizer", 1, 2),
    (dict(step_skipped=True, step_skipped_by="both", step_skipped_part={"skipped": 2, "of": 3}),
     "partial", "both", 2, 3),
    (dict(step_skipped=False, step_skipped_part={"skipped": 1, "of": 2}), "unknown", None, None, None),
    (dict(step_skipped=False, step_skipped_not_read="private"), "unknown", None, None, None),
    (dict(step_skipped=False, step_skipped_by="caller"), "unknown", None, None, None),
    (dict(step_skipped=True, step_skipped_by="optimizer", step_skipped_part={"skipped": True, "of": 2}),
     "unknown", "optimizer", None, None),
    (dict(step_skipped=0), "unknown", None, None, None),
])
def test_application_is_independent_of_the_clipping_call(step, application, reporter, skipped, of):
    update = clipping_update(row(call(optimizer=4), **step))
    assert update.result == "reduced"
    assert (update.application, update.reporter) == (application, reporter)
    assert (update.optimizers_skipped, update.optimizers) == (skipped, of)


def test_call_and_update_denominators_keep_unknown_no_call_and_skip_separate():
    from tensorquill.evidence_clipping import clipping_summary

    one = call(norm=.25, optimizer=0)
    failed = call(outcome="failed", ordinal=2, optimizer=0)
    reduced = call(optimizer=0)
    first = row(one, failed, step_skipped=False)
    summary = clipping_summary([first])
    assert (summary.attempted.call_fraction, summary.attempted.update_fraction) == (0., None)
    assert summary.attempted.unknown == 1
    assert summary.applied.unknown == 1
    summary = clipping_summary(iter([
        first,
        row(reduced, failed, step=12, step_skipped=True, step_skipped_by="caller"),
        row(reduced, dict(reduced, ordinal=2), step=13, step_skipped=True, step_skipped_by="scaler",
            step_skipped_part={"skipped": 1, "of": 2}),
        row(one, step=14, step_skipped=False),
        row(step=15),
        row(call(), step=16, step_skipped=False),
        row(reduced, step=17, step_skipped=False),
        row(reduced, step=88, seq=0),
        row(one, attempt=8, step=18),
    ]))
    assert (summary.skipped, summary.partial, summary.unknown, summary.unowned) == (1, 1, 2, 1)
    all_steps, applied = summary.attempted, summary.applied
    assert (all_steps.updates, all_steps.reduced, all_steps.one, all_steps.unknown, all_steps.no_call) == (8, 4, 2, 1, 1)
    assert (all_steps.reduced_calls, all_steps.known_calls, all_steps.unavailable_calls) == (5, 8, 2)
    assert (all_steps.call_fraction, all_steps.update_fraction) == (5/8, 4/6)
    assert (applied.updates, applied.reduced, applied.one, applied.unknown, applied.no_call) == (4, 1, 1, 2, 0)
    assert (applied.reduced_calls, applied.known_calls) == (1, 3)
    assert (applied.call_fraction, applied.update_fraction) == (1/3, 1/2)
    empty = clipping_summary([row(seq=0), row()])
    assert empty.attempted.call_fraction is empty.attempted.update_fraction is None
    assert empty.applied.call_fraction is empty.applied.update_fraction is None


def test_only_owned_reductions_survive_in_the_applied_population():
    from tensorquill.evidence_clipping import clipping_summary

    one = call(norm=.25, optimizer=2)
    unowned = call(ordinal=2)
    update = row(one, unowned, step_skipped=False)
    summary = clipping_summary([update])
    assert summary.attempted.update_fraction == 1
    assert summary.applied.update_fraction is None
    assert summary.applied.call_fraction == 0
    update = row(call(optimizer=2), unowned, step_skipped=False)
    update["clipping"]["omitted"] = 3
    summary = clipping_summary([update])
    assert summary.applied.update_fraction == 1
    assert summary.applied.known_calls == 1
    assert summary.attempted.omitted_calls == 3


def test_a_rank_counts_one_update_per_attempt_and_step_and_withholds_conflicting_replays():
    from tensorquill.evidence_clipping import clipping_summary

    first = row(call(optimizer=0), step_skipped=False)
    legacy = {"step": 1, "rank": 3, "run_id": "r"}
    assert clipping_update(legacy).attempt == 0
    records = [
        legacy, dict(legacy, attempt=0), first, dict(first, seq=0), dict(first), dict(first, step=12, attempt=2),
        dict(first, step=13, attempt=2), dict(first, step=13, attempt=2, step_skipped=True),
        dict(first, step=14, rank=1), dict(first, step=15, run_id="other"), dict(first, step=True),
        dict(first, schema_version=9), dict(first, rank=2**31), dict(first, attempt=-1),
    ]
    summary = clipping_summary(records)
    assert summary.attempted.updates == 4
    assert summary.attempted.reduced == summary.applied.updates == 2
    assert summary.attempted.unknown == 2
    assert summary.unknown == 2
    assert summary.excluded == 9
    assert (summary.run_id, summary.rank) == ("r", 3)


def test_real_plain_loop_keeps_completed_and_failed_calls_and_explicit_overflow(tmp_path):
    import json

    import torch

    import tensorquill as tq
    from tensorquill.evidence_clipping import clipping_summary
    from tensorquill.flight import record_to_row, row_to_record
    from tensorquill.sink import JsonlSink

    model = torch.nn.Linear(2, 1, bias=False)
    p = model.weight
    path = tmp_path / "r.rank0.jsonl"
    with tq.init(model, sink=JsonlSink(path), run_id="r", clip_details=True, auto_step=False,
                 weights=False, grads=False, quiet=True) as session:
        p.grad = torch.tensor([[2., 1.]])
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, norm_type=float("inf"))
        session.record_clip_call(norm, optimizer=0, group=0)
        expected = p.grad[0, 1].item()
        assert expected == 0.4999997615814209
        p.grad.fill_(float("inf"))
        with pytest.raises(RuntimeError, match="non-finite"):
            torch.nn.utils.clip_grad_norm_(p, 1, error_if_nonfinite=True)
        session.step(skipped=True)
        for _ in range(33):
            session.record_clip_call(0., limit=1., algorithm="norm", scope="whole", gradients="present",
                                     coefficient=1., changed=False, comparison="all", optimizer=0)
        session.step(skipped=False)
        session.log({"loss": 0.}, step=200)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    updates = [clipping_update(r) for r in records]
    assert [clipping_update(row_to_record(record_to_row(r))) for r in records] == updates
    first, second, scalar = updates
    assert scalar is None
    assert (first.calls[0].norm, first.calls[0].factor, first.calls[0].changed) == (2., expected, None)
    assert first.result == "reduced" and first.calls[1].reason == "failed"
    assert len(second.calls) == 32 and second.omitted == 1 and second.result == "unknown"
    assert second.calls[0].scope == "whole" and second.calls[0].changed is False
    summary = clipping_summary(records)
    assert summary.attempted.call_fraction == 1 / 33
    assert summary.applied.call_fraction == 0 and summary.applied.update_fraction is None
    assert summary.applied.incomplete == 1 and summary.applied.omitted_calls == 1


def test_malformed_observations_cannot_establish_a_factor_or_leak_labels():
    invalid = [
        call(source="manual", changed=True, comparison="all"),
        call(source="private", changed=True, comparison="all"),
        call(norm_type="nan", coefficient=.5), call(norm_type={}, coefficient=.5),
        call(source="explicit", dtype="private", coefficient=.5),
        call(source_version="private", coefficient=.5),
        call(gradients="present", parameters=[]),
    ]
    for data in invalid:
        clip, = clipping_update(row(data)).calls
        assert clip.factor is None and clip.changed is None and clip.reason
        assert "private" not in repr(clip)
    clip, = clipping_update(row(call(coefficient=.5))).calls
    assert clip.coefficient == .5 and clip.factor is None
    clip, = clipping_update(row(call(norm="inf", limit="-inf", norm_type="inf"))).calls
    assert (clip.norm, clip.limit, clip.norm_type, clip.factor) == ("inf", "-inf", "inf", None)


def test_an_old_aggregate_cannot_fill_or_contradict_missing_calls():
    from tensorquill.evidence_clipping import clipping_summary

    missing = row(clip_grad_norm=2.)
    conflicting = row(call(norm=.25), clip_calls=2, step=12)
    assert clipping_update(missing).result == "unknown"
    assert clipping_update(conflicting).result == "unknown"
    summary = clipping_summary([missing, conflicting])
    assert summary.attempted.update_fraction is None and summary.attempted.incomplete == 2


def test_a_late_copy_in_one_attempt_never_counts_as_another_update():
    from tensorquill.evidence_clipping import clipping_summary

    first = row(call())
    summary = clipping_summary([first, row(call(norm=.25), step=12), first])
    assert summary.attempted.updates == 2 and summary.excluded == 1


@pytest.mark.parametrize("dtype,norm,limit,observed", [
    ("float16", 0., 1e-38, 1.),
    ("float32", 1., 1e-38, 0.),
    ("float32", 3., 2.**-126, 3.918313568541982e-39),
    ("bfloat16", 3.3895313892515355e38, 3.3895313892515355e38, 0.99609375),
])
def test_a_subnormal_intermediate_needs_direct_evidence_when_the_device_is_unknown(dtype, norm, limit, observed):
    data = call(dtype=dtype, norm=norm, limit=limit, source_version="2.16.0")
    clip, = clipping_update(row(data)).calls
    assert clip.factor is None and clip.reason == "inputs"
    direct, = clipping_update(row(dict(data, coefficient=observed))).calls
    assert (direct.factor, direct.origin) == (observed, "observed")
    zero, = clipping_update(row(call(dtype=dtype, norm=2., limit=0.))).calls
    assert zero.factor == 0.


@pytest.mark.parametrize("dtype,norm,limit,observed", [
    ("float16", 1201 * 2.**-23, 1209 * 2.**-23, 1.),
    ("float16", 0.00014317035675048828, 0.00013809486854873926, 0.95703125),
    ("bfloat16", 2.1100277081131935e-09, 9.98377799987793e-07, 0.9921875),
])
def test_low_precision_scalar_rounding_must_agree_on_the_final_factor(dtype, norm, limit, observed):
    facts = call(dtype=dtype, norm=norm, limit=limit)
    update = clipping_update(row(facts))
    clip, = update.calls
    assert clip.factor is None and clip.reason == "inputs" and update.result == "unknown"
    direct, = clipping_update(row(dict(facts, coefficient=observed))).calls
    assert (direct.factor, direct.origin) == (observed, "observed")
    clamped, = clipping_update(row(dict(facts, limit=.01))).calls
    assert clamped.factor == 1 and clamped.origin == "calculated"


@pytest.mark.parametrize("skipped", [False, True])
def test_damaged_extra_json_withholds_application_and_preserves_the_typed_norm(skipped):
    from tensorquill.evidence_clipping import clipping_summary
    from tensorquill.flight_rows import COLUMNS_NOT_READ, record_to_row, row_to_record

    record = row(call(optimizer=0), schema_version=1, step_skipped=skipped, clip_grad_norm=2.)
    if skipped:
        record.update(step_skipped_by="optimizer", step_skipped_part={"skipped": 1, "of": 2})
    wire = record_to_row(record)
    damaged = row_to_record(dict(wire, extra_json="{"))
    update = clipping_update(damaged)
    assert update.clip_grad_norm == 2. and not update.calls
    assert (update.incomplete, update.application, update.reporter) == ("unreadable", "unknown", None)
    summary = clipping_summary([damaged])
    assert summary.unknown == 1 and summary.applied.updates == summary.skipped == 0
    intact = clipping_update(record)
    assert intact.application == ("partial" if skipped else "applied")
    assert clipping_update(row_to_record(dict(wire, data_json="{"))) == intact
    record[COLUMNS_NOT_READ] = {"extra_json": "not a typed refusal"}
    assert clipping_update(record) == intact


def test_only_a_scalar_record_or_a_non_null_sequence_excludes_the_step():
    from tensorquill.evidence_clipping import clipping_summary
    from tensorquill.flight_rows import record_to_row, row_to_record

    for version in (0, 1):
        step = row(call(), record="scalars", schema_version=version)
        assert clipping_update(row_to_record(record_to_row(step))).result == "reduced"
        assert clipping_summary([step]).attempted.updates == 1
    assert clipping_update(row(record="scalars", schema_version=2)) is None
    assert clipping_update(row(seq=0, schema_version=1)) is None


def test_an_unread_optimizer_flag_retains_the_valid_total_without_reporting_a_skip_count():
    from tensorquill.evidence_clipping import clipping_summary

    record = row(call(optimizer=1), step_skipped=True, step_skipped_by="optimizer",
                 step_skipped_not_read="unread flag", step_skipped_part={"skipped": 1, "of": 2})
    update = clipping_update(record)
    assert (update.application, update.reporter) == ("unknown", "optimizer")
    assert (update.optimizers_skipped, update.optimizers) == (None, 2)
    summary = clipping_summary([record])
    assert summary.unknown == 1 and summary.partial == summary.skipped == summary.applied.updates == 0
    assert clipping_update(dict(record, step_skipped_part={"skipped": 1, "of": True})).optimizers is None


def test_resolved_attempt_transitions_require_forward_progress_even_when_an_earlier_row_returns():
    from tensorquill.evidence_clipping import clipping_summary
    from tensorquill.evidence_records import resolve_attempts

    first = row(call(optimizer=0), attempt=7, step=11, step_skipped=False)
    later = dict(first, step=12, attempt=2)
    selected = resolve_attempts([first, later, first, later])
    assert len(selected) == 4
    summary = clipping_summary(selected)
    assert summary.applied.updates == summary.attempted.known_calls == 2
    assert summary.excluded == 2
    same_step = clipping_summary([first, dict(first, attempt=2)])
    assert same_step.attempted.updates == 1 and same_step.excluded == 1


def test_an_empty_set_contradicts_the_claim_of_compared_gradients():
    data = call(parameters=[], changed=True, comparison="sample")
    clip, = clipping_update(row(data)).calls
    assert clip.parameters == () and clip.threshold == "above"
    assert clip.factor is clip.changed is clip.comparison is None
    present, = clipping_update(row(dict(data, parameters=[0]))).calls
    assert present.changed is True and present.comparison == "sample"


@pytest.mark.parametrize("dtype,norm,limit,possible", [
    ("float16", 1201 * 2.**-23, 0.00013809486854873926, (0.95703125, 0.95849609375)),
    ("float16", 1201 * 2.**-23, 1209 * 2.**-23, (0.9990234375, 1.)),
    ("bfloat16", 2.1100277081131935e-09, 9.98377799987793e-07, (1., 0.9921875)),
], ids=["half-reduced", "half-boundary", "bfloat-boundary"])
def test_an_observed_factor_must_match_one_of_the_possible_results(dtype, norm, limit, possible):
    from tensorquill.evidence_clipping import clipping_summary

    for value in (*possible, 1., .75, .5, 0.):
        data = call(dtype=dtype, norm=norm, limit=limit, coefficient=value, optimizer=0)
        record = row(data, step_skipped=False)
        update = clipping_update(record)
        clip, = update.calls
        if value in possible:
            assert (clip.factor, clip.origin, clip.reason) == (value, "observed", None)
            assert update.result == ("one" if value == 1 else "reduced")
        else:
            assert (clip.factor, clip.origin, clip.reason) == (None, None, "conflict")
            assert update.result == "unknown"
        summary = clipping_summary([record])
        assert summary.attempted.known_calls == summary.applied.known_calls == int(value in possible)
