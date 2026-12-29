"""Host-only observations for a selected parameter, outside compiled computation."""

from __future__ import annotations

import inspect
import math
from fractions import Fraction

from . import evidence_optimizer as _ev_optimizer
from .capture_phases import _compiling, _from_signal_handler
from .measurements import _label


def _job_exception(error):
    """On Python 3.11 a suspended generator can lose its caller on unwind."""
    start = current = BaseException.__traceback__.__get__(error)
    caller = None
    while current is not None:
        frame = current.tb_frame
        if caller is not None and frame.f_back is not caller:
            if frame.f_back is not None or not frame.f_code.co_flags & inspect.CO_GENERATOR:
                break
            start = current
        caller = frame
        current = current.tb_next
    return _from_signal_handler(Exception().with_traceback(start))


def _rms(values):
    largest = max(map(abs, values))
    if not largest:
        return 0.0
    result = largest * math.sqrt(math.fsum((v / largest) ** 2 for v in values) / len(values))
    if not 0 < result < math.inf:
        raise ValueError
    return result


def _boundary(raw):
    if type(raw) is not dict or len(raw) != len(_ev_optimizer._BOUNDARY) + 1:
        raise ValueError
    facts = {k: v for k, v in raw.items() if type(k) is str and len(k) <= 32}
    values = facts.pop("values")
    data = _ev_optimizer._fields(facts, _ev_optimizer._BOUNDARY)
    if data.keys() != _ev_optimizer._BOUNDARY or type(values) is not list:
        raise ValueError
    values = values[:4097]
    if not 0 < len(values) == data["count"] <= 4096:
        raise ValueError
    if not all(type(v) is float and math.isfinite(v) or type(v) is int and -(2**63) <= v < 2**63 for v in values):
        raise ValueError
    return data, values


def _change(left, right, scale=1):
    """Exact mean and a binary significand and exponent for RMS before rounding."""
    total = squares = Fraction(0)
    for a, b in zip(left, right):
        delta = Fraction(b) - Fraction(a)
        total += delta
        squares += delta * delta
    mean = total / (len(left) * scale)
    # Take the square root near one to avoid overflow or losing a small RMS.
    square = squares / (len(left) * scale * scale)
    exponent = (square.numerator.bit_length() - square.denominator.bit_length()) // 2
    return mean, math.sqrt(square * Fraction(2) ** (-2 * exponent)), exponent


def _increment(before, after):
    first, left = _boundary(before)
    last, right = _boundary(after)
    if dict(first, mb=first["mb"] + 1) != last or last["scale"] <= 0:
        raise ValueError
    total, significand, exponent = _change(left, right, Fraction(last["scale"]))
    mean = float(total)
    rms = math.ldexp(significand, exponent)
    if total and not mean or significand and not rms:
        raise ValueError
    last.update(increment_mean=mean, increment_rms=rms)
    return _ev_optimizer._increment(last)


class OptimizerInputs:
    """Pass session.record_measurement or None when disabled.

    Use a safe entity label and stable nonnegative integer aliases for all
    names of one storage. Report the storage once. The session supplies rank
    and attempt. Check the recording for transport omissions.
    """

    def __init__(self, record_measurement):
        self._record = record_measurement

    def parameter(self, entity: str, facts: dict, *, aliases: list[int]) -> str | None:
        """Submit one matched local pre/post observation. All norms and RMS
        cover the same positions. count is sampled support, size the local
        population. dtype is 16 (half), 17 (bfloat16), 32 or 64. Change
        revision with ownership, parameter, alias, shape or trainability.
        Include positions_id for a sample. Supply optimizer and group_id
        together. Omit unknown application. pre_l2 and post_l2 bracket
        this update. displacement_rms measures the applied weight change.
        predicted_rms is an estimate. For raw post-state moments supply
        first_rms, second_rms, bias1 and bias2 (1 minus beta to state_step),
        state_step and moment_dtype on that same support.
        """
        return self._send("parameter", entity, facts, None, aliases)

    def increment(self, entity: str, before: dict, after: dict, *, aliases: list[int]) -> str | None:
        """Compare explicit replay accumulators. mb counts completed microbatches.
        Each pre_clip boundary supplies values in identical deterministic order
        (positions_id), scale, reduction_id and decomposed=True confirming that
        subtraction isolates this contribution through all reductions.
        """
        return self._send("increment", entity, before, after, aliases)

    def _send(self, name, entity, facts, after, aliases):
        if self._record is None:
            return None
        try:
            if _compiling():
                return None
            measurement = {"source": "optimizer", "kind": "calls", "version": 1}
            try:
                if not _label(entity):
                    raise ValueError
                header = _ev_optimizer._parameter(facts) if name == "parameter" else _increment(facts, after)
                rows = [{"alias_id": i} for i in _ev_optimizer._aliases(aliases)]
                measurement.update(entity=entity, value=[header, *rows])
            except (KeyError, TypeError, ValueError, ArithmeticError) as error:
                if _job_exception(error):
                    raise
                measurement.update(value=None, reason="unavailable")
            self._record(name, measurement)
            return "invalid" if measurement["value"] is None else None
        except Exception as error:
            if _job_exception(error):
                raise
            return "capture_failed"
