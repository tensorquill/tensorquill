"""Bounded, host-only declarations for one session's next training step."""

from __future__ import annotations

import contextlib
import threading

import torch

from . import evidence_integrity as _ev_integrity
from .capture_phases import _compiling, _from_signal_handler
from .readers import adam


def _sequence(limit, lengths):
    if limit is None or lengths is None:
        return "missing"
    if type(limit) not in (tuple, list) or type(lengths) not in (tuple, list) or len(limit) != 3 or len(lengths) != 3:
        return "invalid"
    unit, stage, maximum = limit
    other_unit, other_stage, observed = lengths
    if not all(type(item) is str for item in (unit, stage, other_unit, other_stage)):
        return "invalid"
    if unit != other_unit or stage != other_stage:
        return "incompatible"
    if unit not in _ev_integrity.UNITS or stage not in _ev_integrity.STAGES:
        return "unsupported"
    if (type(observed) not in (list, tuple) or not observed or not _ev_integrity.count(maximum)
            or maximum == 0):
        return "invalid"
    if len(observed) > _ev_integrity.LENGTHS:
        return "capture_limit"
    if not all(map(_ev_integrity.count, observed)):
        return "invalid"
    return dict(unit=unit, stage=stage, limit=maximum, maximum=max(observed),
                over=sum(n > maximum for n in observed), count=len(observed))


def _padding(padding, attention):
    if padding is None or attention is None:
        return "missing"
    if type(padding) not in (tuple, list) or type(attention) not in (tuple, list) or len(attention) != 2:
        return "unsupported"
    convention, mask = attention
    if (type(convention) is not str or convention not in ("binary", "additive")
            or type(mask) not in (list, tuple)):
        return "unsupported"
    if not padding or len(mask) != len(padding):
        return "incompatible"
    if len(mask) > _ev_integrity.POSITIONS:
        return "capture_limit"
    admitted = 1 if convention == "binary" else 0
    values = (1, 0) if convention == "binary" else (0, -float("inf"))
    padded = visible = 0
    for pad, key in zip(padding, mask, strict=True):
        if (type(pad) is not bool or type(key) not in (int, float, bool) or key not in values
                or (convention == "additive" and type(key) is bool)):
            return "invalid"
        if pad:
            padded += 1
            visible += key == admitted
    return dict(convention=convention, padded=padded, visible=visible)


def _active(session):
    if session._closed or session._stopped or session._phase != "train" or session._not_a_step is not None:
        return False
    account = session._step_account
    if account.step_depth:
        account.drop_raised()
    return not account.step_depth or account.raised_dropped


class _Forward:
    def __init__(self, owner, session, sequence, padding):
        self.owner = owner
        self.row = owner.row
        self.session = session
        self.sequence, self.padding = sequence, padding

    def __enter__(self):
        try:
            self.mode = vars(self.session._model).get("training")
            if not _active(self.session):
                self.row = None
        except Exception as error:  # noqa: BLE001
            if _from_signal_handler(error):
                raise
            self.row = None

    def __exit__(self, exc_type, *_):
        if exc_type is not None or self.row is not self.owner.row:
            return
        index = self.owner.calls
        gaps = self.row["not_checked"]
        if index == _ev_integrity.LIMIT:
            gaps.update(dict.fromkeys(("mode", "sequence", "padding"), "capture_limit"))
            return
        self.owner.calls += 1
        if type(self.mode) is not bool:
            gaps["mode"] = "unsupported"
            self.row["mode"] = None
        elif "mode" not in gaps:
            if not index:
                self.row["mode"] = dict(eligible=0, unexpected=0, first=None)
            mode = self.row["mode"]
            mode["eligible"] += 1
            if not self.mode:
                if not mode["unexpected"]:
                    mode["first"] = index
                mode["unexpected"] += 1
        for key, observation in (("sequence", self.sequence), ("padding", self.padding)):
            if type(observation) is str:
                gaps.setdefault(key, observation)
            else:
                self.row[key].append(dict(microbatch=index, **observation))


def _beta(group):
    pair = group.get("betas")
    if type(pair) in (tuple, list) and len(pair) == 2 and type(pair[1]) is float and 0 <= pair[1] < 1:
        return pair[1]
    return None


class Integrity:
    def __init__(self):
        self.clear()

    def clear(self):
        self.row = dict(sequence=[], padding=[], mode=None, schedule=[], adam=[], not_checked={})
        self.calls = 0
        self.expected = self.snapshot = self.thread = None
        self.declared = {}

    def forward(self, session, limit, lengths, padding, attention):
        try:
            if (_compiling() or torch._C._current_graph_task_id() != -1
                    or not _active(session)):
                return contextlib.nullcontext()
            return _Forward(self, session, _sequence(limit, lengths), _padding(padding, attention))
        except Exception as error:  # noqa: BLE001
            if _from_signal_handler(error):
                raise
            return contextlib.nullcontext()

    def schedule(self, session, advances, rates, atol):
        try:
            if _compiling() or not _active(session):
                return
            gaps = self.row["not_checked"]
            if self.expected is not None or "schedule" in gaps:
                self.expected = None
                gaps["schedule"] = "conflict"
            elif (not _ev_integrity.count(advances) or not _ev_integrity.number(atol)
                  or type(rates) not in (list, tuple) or not rates):
                gaps["schedule"] = "invalid"
            elif len(rates) > _ev_integrity.LIMIT:
                gaps["schedule"] = "capture_limit"
            elif not all(map(_ev_integrity.number, rates)):
                gaps["schedule"] = "invalid"
            else:
                self.expected = advances, list(rates), atol
        except Exception as error:  # noqa: BLE001
            if _from_signal_handler(error):
                raise
            self.row["not_checked"]["schedule"] = "invalid"

    def before(self, optimizer, reliable):
        try:
            groups = optimizer.param_groups
            if not reliable or self.snapshot is not None or type(groups) is not list or not groups:
                self.snapshot = None
                return
            if len(groups) > _ev_integrity.LIMIT:
                self.row["not_checked"].update(schedule="capture_limit", adam="capture_limit")
                return
            self.snapshot = [(id(g), adam.rate(optimizer, g) if self.expected is not None else None, _beta(g))
                             for g in groups]
            self.thread = threading.get_ident()
        except Exception as error:  # noqa: BLE001
            if _from_signal_handler(error):
                raise
            self.snapshot = None

    def adam(self, group, configured, arithmetic, effective, complement, complement_from):
        try:
            if _compiling() or self.thread != threading.get_ident():
                return
            if not _ev_integrity.count(group) or group >= len(self.snapshot):
                self.row["not_checked"]["adam"] = "invalid"
                return
            if group in self.declared:
                self.declared[group] = None
                return
            self.declared[group] = None
            if (type(configured) is not float or configured != self.snapshot[group][2]
                    or type(arithmetic) is not str or arithmetic not in ("bf16", "fp32", "fp64")
                    or type(complement_from) is not str or complement_from not in ("configured", "effective")
                    or not _ev_integrity.number(effective) or not _ev_integrity.number(complement)):
                return
            observation = _ev_integrity.coefficients(group, configured, arithmetic, complement_from, "declared")
            if effective == observation["effective"] and complement == observation["complement"]:
                self.declared[group] = observation
        except Exception as error:  # noqa: BLE001
            if _from_signal_handler(error):
                raise
            self.row["not_checked"]["adam"] = "invalid"

    def after(self, optimizer, rates):
        try:
            self.thread = None
            if self.snapshot is None or len(optimizer.param_groups) != len(self.snapshot):
                return
            gaps = self.row["not_checked"]
            for i, (identity, rate, beta) in enumerate(self.snapshot):
                group = optimizer.param_groups[i]
                if id(group) != identity:
                    gaps["schedule"] = gaps["adam"] = "conflict"
                    continue
                if self.expected is not None:
                    advances, expected, atol = self.expected
                    if rates is None or rate is None:
                        gaps["schedule"] = "unsupported"
                    elif len(expected) != len(self.snapshot) or rate != rates[i]:
                        gaps["schedule"] = "conflict"
                    else:
                        self.row["schedule"].append(dict(group=i, advances=advances, expected=expected[i],
                                                         observed=rate, atol=atol, mismatch=abs(rate-expected[i]) > atol))
                if beta is None or beta != _beta(group):
                    gaps.setdefault("adam", "unsupported")
                    continue
                precision = adam.arithmetic(optimizer, group)
                if i in self.declared and (precision or self.declared[i] is None):
                    gaps["adam"] = "conflict"
                elif precision:
                    self.row["adam"].append(_ev_integrity.coefficients(i, beta, precision, "configured", "optimizer"))
                elif i in self.declared:
                    self.row["adam"].append(self.declared[i])
                else:
                    gaps.setdefault("adam", "unsupported")
            if "schedule" in gaps:
                self.row["schedule"] = []
        except Exception as error:  # noqa: BLE001
            if _from_signal_handler(error):
                raise
            self.row["schedule"], self.row["adam"] = [], []
            self.row["not_checked"].update(schedule="unsupported", adam="unsupported")

    def take(self):
        row = self.row
        for key in ("mode", "sequence", "padding", "schedule", "adam"):
            if not row[key]:
                reason = "unsupported" if key == "schedule" and self.expected is not None else "missing"
                row["not_checked"].setdefault(key, reason)
        self.clear()
        return row
