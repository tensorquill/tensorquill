"""Explicit host observations for completed training work."""

from __future__ import annotations

from typing import Callable

from . import evidence_inputs as _ev_inputs
from .capture_phases import _compiling, _from_signal_handler


def _summaries(sources, lengths):
    rows = []
    for summary, key, field in ((sources, "source_id", "non_padding"), (lengths, "length", "sequences")):
        if summary is not None:
            if type(summary) is not dict or len(summary) > 31:
                raise ValueError
            for code, count in summary.items():
                if len(rows) >= 31:
                    raise ValueError
                rows.append({key: code, field: count})
    return rows


class TrainingInputs:
    """Pass a session's nonblocking record_measurement callback, or None for off.

    Supply plain dicts outside compiled code, once per observation, only for
    confirmed work. Use opaque nonnegative integer coordinates, never example
    IDs or text. The session supplies rank and attempt. No tensor is read.
    Invalid facts return "invalid", callback failure returns "capture_failed".
    Check the recording for delivery and omissions.
    """

    def __init__(self, record_measurement: Callable[[str, dict], None] | None):
        self._record = record_measurement

    def microbatch(self, facts: dict, *, sources: dict | None = None, lengths: dict | None = None) -> str | None:
        """Use consumed=True for training, with observed_step, group and mb.

        mb is the zero-based ordinal in this update. Include data_mb to link
        a different ordinal in session.data. Give a carried draw its original
        loader, batch (draw sequence) and origin_pass, and carried=True. A
        pending, dropped or uncertain tail has those three coordinates and
        consumed=False. Use pending=True or dropped=True for a known state.
        Keep known provenance on the tail. Never include warm-up, evaluation
        or probes. Several pieces of one carried draw can have different mb
        values within the same observed_step and group.

        Optional facts include epoch, plan, dataset, split, revision, partition,
        shard, window, rows, examples, sequences, slots, padding, non_padding,
        eligible, supervised, masked and weight. Declare packed, boundaries
        (independent sequences), shifted (one next-token shift per sequence),
        caller_shifted (for shifted targets), loss_mask and ignore_index when
        known. The supervised and masked counts cover complementary subsets
        of eligible targets. Keep actual mask violations in session.data.
        Omit unknowns. The sources map holds non-padding counts by source.
        Include unknown_source even when zero. The lengths map holds
        frequencies by independent sequence length. Supply at most 31 entries
        across both summaries. Give totals for those same sequences and tokens.
        """
        return self._send("microbatch", facts, sources, lengths)

    def update(self, facts: dict, *, outcomes: list | None = None, rates: list | None = None) -> str | None:
        """Link an observed_step and group to the existing step measurements.

        Supply expected_contributions, expected_optimizers, flushed (short
        group) and scale_before (stage of grad_scale) when known. outcomes
        lists optimizer numbers with optional skipped, reporter (0 caller,
        1 optimizer, 2 scaler) and cause_id for a skip. rates links each
        zero-based rate_index in lr to an optimizer and stable group_id.
        Use a new group_id on replacement. Up to 31 detail rows in total.
        """
        return self._send("update", facts, outcomes, rates)

    def coverage(self, facts: dict) -> str | None:
        """Report an authorized count of unique examples in a sampler window.

        Set authorized and stable to True only for an approved count over
        stable opaque IDs. Give dataset, split, revision, window, unique,
        examples (including repeats), optional partition and known universe.
        Use shard for one namespace or equivalence_id for a count already
        deduplicated across shards by that rule. Include algorithm_id and
        absolute count uncertainty together for an estimate.
        """
        return self._send("coverage", facts, None, None)

    def _send(self, name, facts, first, second):
        if self._record is None:
            return None
        try:
            if _compiling():
                return None
            measurement = {"source": "training", "kind": "calls", "version": 1}
            try:
                if name == "update":
                    outcomes = [] if first is None else first
                    rates = [] if second is None else second
                    if type(outcomes) is not list or type(rates) is not list:
                        raise ValueError
                    rows = outcomes[:32] + rates[:32]
                    if len(rows) > 31:
                        raise ValueError
                    header, checked = _ev_inputs._update(facts, rows)
                    if len(checked["outcomes"]) != len(outcomes):
                        raise ValueError
                    rows = checked["outcomes"] + checked["rates"]
                else:
                    rows = _summaries(first, second)
                    header, _ = _ev_inputs._READ[name](facts, rows)
                measurement["value"] = [header, *rows]
            except (KeyError, ValueError, TypeError) as error:
                if _from_signal_handler(error):
                    raise
                measurement.update(value=None, reason="unavailable")
            self._record(name, measurement)
            return "invalid" if measurement["value"] is None else None
        except Exception as error:
            if _from_signal_handler(error):
                raise
            return "capture_failed"
