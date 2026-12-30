"""Run the shared detector cases and compare the requested fields."""

from __future__ import annotations

from tensorquill import divergence as dv
from tensorquill import evidence as ev


def answer(body: dict) -> dict:
    """What the tree's Python code answers on a case's input, under the keys the cases use."""
    given, expected = body["given"], body["expected"]
    if body["section"] == 5:
        result = dv.first_divergence(given["records_a"], given["records_b"])
        return {"answer": result["answer"], "several_run_ids": result.get("several_run_ids")}
    records = given["records"]
    if "skipped_updates" in expected:
        return {"skipped_updates": ev.skipped_updates(records)}
    if "stalled_weights_step" in expected:
        found = ev.detect_stalled_weights(sorted(ev.resolve_attempts(records), key=lambda r: int(r["step"])))
        return {"stalled_weights_step": None if found is None else found["step"]}
    if body["section"] == 1:
        window = given.get("window", ev.UPDATE_WINDOW)
        found = ev.detect_update_spikes(records, window=window)
        entries = [e for e in ev.build_evidence(records, update_window=window).get("not_checked", [])
                   if e.get("check") == "clip_groups"]
        built = ev.build_evidence(records, update_window=window)
        return {"update_spike_step": None if found is None else found["step"],
                "clip_groups_entry": entries[0] if entries else None,
                "update_spike_check": built["kind_checks"]["update_spike"]["value"],
                "not_checked_checks": [e.get("check") for e in built.get("not_checked", [])]}
    found, counters = ev._loss_scale_judged(records)
    out = {"loss_scale_trouble_step": None if found is None else found["step"],
           "reason": None if found is None else found["reason"],
           "consecutive_skips": None if found is None else found["consecutive_skips"],
           "counters_at_end": {**counters, "partial_steps": counters.get("partial_steps", 0)}}
    if found is not None and "partial_steps" in found:
        out["incident_partial_steps"] = found["partial_steps"]
    return out


def matches(found: dict, expected: dict) -> bool:
    """Every expected key holds. A `clip_groups_entry` is held to the keys the page fixes; its
    `reason` is words, which each engine's own test pins."""
    for key, value in expected.items():
        got = found.get(key)
        if key == "clip_groups_entry" and isinstance(value, dict):
            if not isinstance(got, dict) or {k: got.get(k) for k in value} != value:
                return False
        elif got != value:
            return False
    return True
