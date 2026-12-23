"""`update_spike`'s `records` in `kind_checks` counts the records its rule reads: those with update sizes and the
run's own gradient total. Once any record holds the pre-clipping `clip_grad_norm` that total is `clip_grad_norm` for
the whole run, and the rule passes over a record without it, so such a record is no history of the kind.
"""

from __future__ import annotations

import pytest

from tensorquill import evidence

NEEDS = "update_rms with grad_norm or clip_grad_norm (updates=True)"


def _run(clip_from: int | None) -> list[dict]:
    """Three hundred steps with a gradient norm and one update size, which jumps 500 times at step 200; the steps
    from `clip_from` on also hold `clip_grad_norm`."""
    rows = []
    for step in range(300):
        row = {"schema_version": 1, "run_id": "late", "rank": 0, "attempt": 0, "step": step, "ts": float(step),
               "grad_norm": 1.0, "update_rms": {"w": 0.5 if step == 200 else 1e-3 * (1 + 0.01 * (step % 3))}}
        if clip_from is not None and step >= clip_from:
            row["clip_grad_norm"] = 1.0
        rows.append(row)
    return rows


@pytest.mark.parametrize("clip_from,records", [(299, 1), (250, 50)])
def test_records_that_lack_the_runs_gradient_total_are_no_history_of_update_spike(clip_from, records):
    """Clipping seen from step 299 leaves the rule one record and no pair to compare; from step 250, fifty records
    and 49 pairs, under the hundred of its first baseline. Neither is a verdict on the jump at step 200."""
    found = evidence.build_evidence(_run(clip_from))
    assert found["kind_checks"]["update_spike"] == {
        "value": "checked", "records": records, "records_needed": 102, "enough_history": False, "needs": NEEDS}
    assert evidence.input_counts(_run(clip_from))["update"] == records


@pytest.mark.parametrize("clip_from", [None, 0])
def test_a_run_whose_every_record_holds_its_gradient_total_counts_each_and_finds_the_jump(clip_from):
    """Never clipped, or clipped from the first step: all three hundred records are the rule's history."""
    found = evidence.build_evidence(_run(clip_from))
    assert [(incident["kind"], incident["step"]) for incident in found["incidents"]] == [("update_spike", 200)]
    assert found["kind_checks"]["update_spike"] == {
        "value": "checked", "records": 300, "records_needed": 102, "enough_history": True, "needs": NEEDS}
