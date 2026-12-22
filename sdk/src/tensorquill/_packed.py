"""Reduce a packed training note while its independent host boundaries are available."""
from collections.abc import Mapping
from itertools import accumulate

import torch


_KEYS = {"position_policy", "padding_side", "lengths", "offsets", "offset_source"}
_INTEGER = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _choice(value, choices):
    return value if type(value) is str and value in choices else None


def _row(values, row, rows):
    if type(values) not in (list, tuple) or len(values) > rows:
        raise ValueError
    if row >= len(values) or values[row] is None:
        return None
    items = values[row]
    if type(items) not in (list, tuple) or any(type(i) is not int for i in items):
        raise ValueError
    return list(items)


def _spans(batch, layout, side, row, rows, width, from_signal):
    """Absolute start columns and the exclusive end. Never read a position value here."""
    lengths = layout.get("lengths")
    offsets = layout.get("offsets")
    independent = _choice(layout.get("offset_source"), ("independent",))
    if "offsets" not in layout and "lengths" not in layout:
        lengths = batch.get("seq_lengths")
    try:
        if side is None or not _KEYS.issuperset(layout):
            raise ValueError
        sizes = _row(lengths, row, rows) if lengths is not None else None
        ends = _row(offsets, row, rows) if independent and offsets is not None else None
        source = "offsets"
        if sizes is not None:
            boundaries = list(accumulate(sizes, initial=0))
            if ends is not None and ends != boundaries:
                raise ValueError
            source = "both" if ends is not None else "lengths"
            ends = boundaries
        if ends is None:
            if offsets is not None and not independent or "cu_seq_lens_q" in batch or "cu_seq_lens_k" in batch:
                return None, "packed_layout_untrusted"
            return None, "packed_layout_missing"
        if not ends or ends[0] != 0 or any(a >= b for a, b in zip(ends, ends[1:])):
            raise ValueError
        if ends[-1] > width or side == "none" and ends[-1] != width:
            raise ValueError
        origin = width - ends[-1] if side == "left" else 0
        return [origin + i for i in ends], source
    except ValueError as exc:
        if from_signal(exc):
            raise
        return None, "packed_layout_invalid"


_FIELDS = ("position", "first_token", "padding")


def _counts():
    return {"checked": 0, "violations": 0}


def _gap(counts, code, flag=1):
    counts[code] = counts.get(code, 0) + flag


def deferred(notes):
    for note in notes:
        for field in _FIELDS:
            for key, value in note[field].items():
                if isinstance(value, torch.Tensor) and value.device.type != "cpu":
                    yield note["mb"], f"packed.{field}.{key}", value


def settle(note, resolved):
    from .data_checks import _CAPTURE_GAPS

    result = note.copy()
    for field in _FIELDS:
        values = note[field].copy()
        for key, value in values.items():
            if isinstance(value, torch.Tensor):
                if value.device.type == "cpu":
                    values[key] = int(value)
                else:
                    saved = resolved.get((note["mb"], f"packed.{field}.{key}"))
                    if saved is None:
                        values = dict(_counts(), packed_capture_unavailable=1)
                        break
                    values[key] = saved
        result[field] = dict(checked=values["checked"], violations=values["violations"],
                             reasons=[code for code in _CAPTURE_GAPS[field] if values.get(code)])
    return result


def _positions(counts, positions, shape, row, spans, policy, device):
    if policy is None:
        _gap(counts, "packed_policy_unknown")
    if positions is None:
        return _gap(counts, "packed_positions_missing")
    if not isinstance(positions, torch.Tensor) or positions.shape != shape or positions.dtype not in _INTEGER:
        return _gap(counts, "packed_positions_invalid")
    if positions.device.type != "cpu" and positions.device != device:
        return _gap(counts, "packed_capture_unavailable")
    if policy is None or spans is None:
        return
    for start, end in zip(spans, spans[1:]):
        base = start if policy == "reset" else spans[0]
        expected = torch.arange(start - base, end - base, device=positions.device)
        counts["violations"] += (positions[row, start:end] != expected).sum()
        counts["checked"] += end - start


def _eligibility(batch, shape, row, caller, ignore_index, device):
    labels = batch.get("shift_labels") if "shift_labels" in batch else batch.get("labels")
    if caller is None or "shift_labels" in batch and labels is None:
        return None, "packed_targets_invalid"
    mask = batch.get("loss_mask")
    if labels is None and mask is None:
        return None, "packed_targets_missing"
    rows, width = shape
    ref = labels if labels is not None else mask
    if (not isinstance(ref, torch.Tensor) or ref.ndim != 2 or ref.shape[0] != rows
            or ref.shape[1] not in ((width, width - 1) if caller else (width,))
            or type(ignore_index) is not int
            or labels is not None and labels.dtype not in _INTEGER):
        return None, "packed_targets_invalid"
    if ref.device.type != "cpu" and ref.device != device:
        return None, "packed_capture_unavailable"
    if mask is not None and (not isinstance(mask, torch.Tensor) or mask.shape != ref.shape
                             or mask.is_complex()):
        return None, "packed_targets_invalid"
    if mask is not None and mask.device != ref.device:
        return None, "packed_capture_unavailable"
    # Slot zero now predicts physical column one, for either convention.
    start = 0 if caller else 1
    kept = labels[row, start:].long() != ignore_index if labels is not None else mask[row, start:] == 1
    invalid = conflict = torch.zeros_like(kept)
    if mask is not None:
        bits = mask[row, start:]
        invalid = (bits != 0) & (bits != 1)
        conflict = ~invalid & (kept != (bits == 1))
    return (kept, invalid, conflict), None


def _check_targets(counts, sites, targets):
    kept, invalid, conflict = targets
    _gap(counts, "packed_targets_invalid", (sites & invalid).sum())
    _gap(counts, "packed_target_conflict", (sites & conflict).sum())
    checked = sites & ~invalid & ~conflict
    counts["checked"] += checked.sum()
    counts["violations"] += (checked & kept).sum()


def _padding(counts, attention, shape, row, spans, columns):
    width = shape[1]
    terminal = columns == width
    declared = None if spans is None else (columns < spans[0]) | (columns >= spans[-1])
    if attention is None:
        if declared is not None:
            return declared
        _gap(counts, "packed_padding_unknown")
        return terminal
    if (not isinstance(attention, torch.Tensor) or attention.shape != shape
            or attention.dtype not in (*_INTEGER, torch.bool)):
        _gap(counts, "packed_attention_invalid")
        return terminal
    if attention.device != columns.device:
        _gap(counts, "packed_capture_unavailable")
        return terminal
    occupancy = attention[row]
    real = occupancy != 0
    invalid = (occupancy < 0).any() | ((real[1:] != real[:-1]).sum() > 1)
    _gap(counts, "packed_attention_invalid", invalid.long())
    if declared is not None:
        expected = torch.zeros_like(real)
        expected[spans[0]:spans[-1]].fill_(True)
        _gap(counts, "packed_padding_conflict", ((expected != real).any() & ~invalid).long())
    pads = terminal.clone()
    pads[:width - 1] = ~real[1:] & ~invalid
    return pads if declared is None else pads & declared


def _targets(result, batch, shape, row, spans, caller, ignore_index, device, from_signal):
    first, padding = result["first_token"], result["padding"]
    try:
        targets, error = _eligibility(batch, shape, row, caller, ignore_index, device)
    except Exception as exc:
        if from_signal(exc):
            raise
        targets, error = None, "packed_capture_unavailable"
    if error:
        _gap(first, error)
        _gap(padding, error)
    elif spans is not None:
        starts = torch.zeros_like(targets[0])
        for start in spans[:-1]:
            if start:
                starts[start - 1:start].fill_(True)
        _check_targets(first, starts, targets)
    try:
        attention = batch.get("attention_mask")
        if targets is None:
            # Occupancy can disagree with the layout even without labels.
            if isinstance(attention, torch.Tensor):
                if attention.device.type != "cpu" and attention.device != device:
                    return _gap(padding, "packed_capture_unavailable")
                at = attention.device
            else:
                at = "cpu"
            columns = torch.arange(1, shape[1], device=at)
        else:
            columns = torch.arange(1, targets[0].numel() + 1, device=targets[0].device)
        pads = _padding(padding, attention, shape, row, spans, columns)
    except Exception as exc:
        if from_signal(exc):
            raise
        _gap(padding, "packed_capture_unavailable")
        if targets is None or targets[0].numel() != shape[1]:
            return
        # A full-width caller target has a terminal slot even without occupancy.
        pads = torch.zeros_like(targets[0])
        pads[-1:].fill_(True)
    if targets is not None:
        _check_targets(padding, pads, targets)


@torch.no_grad()
def measure(batch, layout, shift_labels, ignore_index, mb, train_mb, device, from_signal):
    result = dict(mb=mb, train_mb=train_mb, source="unknown", position_policy=None,
                  padding_side=None, alignment="model", position=_counts(), first_token=_counts(), padding=_counts())
    try:
        ids = batch.get("input_ids")
        if not isinstance(ids, torch.Tensor):
            ids = batch.get("tokens")
        rows, width = ids.shape
        if not rows or not width:
            raise ValueError
        if not isinstance(layout, Mapping):
            layout = {"padding_side": None}
        policy = result["position_policy"] = _choice(layout.get("position_policy"), ("reset", "continuous"))
        side = result["padding_side"] = _choice(layout.get("padding_side", "none"), ("none", "left", "right"))
        caller = True if "shift_labels" in batch else not shift_labels if type(shift_labels) is bool else None
        result["alignment"] = None if caller is None else "caller" if caller else "model"
        for row in range(rows):
            try:
                spans, source_or_gap = _spans(batch, layout, side, row, rows, width, from_signal)
            except Exception as exc:
                if from_signal(exc):
                    raise
                spans, source_or_gap = None, "packed_capture_unavailable"
            if spans is None:
                _gap(result["position"], source_or_gap)
                _gap(result["first_token"], source_or_gap)
            elif result["source"] in ("unknown", source_or_gap):
                result["source"] = source_or_gap
            else:
                result["source"] = "both"
            try:
                _positions(result["position"], batch.get("position_ids"), ids.shape, row, spans, policy, device)
            except Exception as exc:
                if from_signal(exc):
                    raise
                _gap(result["position"], "packed_capture_unavailable")
            try:
                _targets(result, batch, ids.shape, row, spans, caller, ignore_index, device, from_signal)
            except Exception as exc:
                if from_signal(exc):
                    raise
                _gap(result["first_token"], "packed_capture_unavailable")
                _gap(result["padding"], "packed_capture_unavailable")
    except Exception as exc:
        if from_signal(exc):
            raise
        for field in _FIELDS:
            _gap(result[field], "packed_capture_unavailable")
    return result
