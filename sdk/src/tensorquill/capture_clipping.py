"""Bounded eager clipping observations. Only the writer turns device snapshots into numbers."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any

import torch

from .capture_stats import _from_signal_handler
from .readers import _CLIP_SOURCES


_MAX_CALLS = 32
_MAX_PENDING = 2048
_MAX_STATUSES = 256
_MAX_PARAMETERS = 64


def _number(value: Any) -> float | None:
    if type(value) in (int, float, str):
        if type(value) is str and len(value) > 32:
            return None
        try:
            return float(value)
        except (OverflowError, ValueError) as error:
            if _from_signal_handler(error):
                raise
    return None


@dataclass(slots=True)
class _Snapshot:
    tensor: torch.Tensor
    stream: Any

    def read(self) -> float | bool:
        if self.stream is None:
            return self.tensor.item()
        with torch.get_device_module(self.tensor.device).stream(self.stream):
            return self.tensor.item()


def _snapshot(value: Any, *, boolean: bool = False) -> Any:
    """Copy even a view of a reusable buffer. Keep at most one element, on its producer stream."""
    if type(value) is not torch.Tensor:
        if boolean:
            return value if type(value) is bool else None
        return _number(value)
    try:
        if (value.device.type not in ("cpu", "cuda", "mps") or value.layout != torch.strided
                or value.is_nested or value.numel() != 1):
            return None
        if not (value.dtype == torch.bool if boolean else value.is_floating_point()):
            return None
        stream = None
        if value.is_cuda:
            stream = torch.cuda.current_stream(value.device)
        elif value.is_mps and hasattr(torch.mps, "current_stream"):
            stream = torch.mps.current_stream()
        scalar = value.detach()
        if hasattr(torch.Tensor, "has_names") and scalar.has_names():
            scalar = scalar.rename(None)
        return _Snapshot(scalar.reshape(()).clone(), stream)
    except Exception as error:
        if _from_signal_handler(error):
            raise
        return None


def _norm(norm: Any) -> dict[str, Any]:
    value = _snapshot(norm)
    if value is None:
        return {}
    dtype = str(value.tensor.dtype).removeprefix("torch.") if isinstance(value, _Snapshot) else "float64"
    return {"norm": value, "dtype": dtype}


@dataclass(slots=True, weakref_slot=True, eq=False)
class _Call:
    facts: dict[str, Any]
    returned: Any = None

    def finish(self, norm: Any, outcome: str = "completed") -> None:
        if self.facts:
            self.facts = {**self.facts, "outcome": outcome, **_norm(norm)}
        if type(norm) is torch.Tensor:
            self.returned = weakref.ref(norm)

    def observed(self, norm, failed):
        if failed is True:
            self.failed()
        elif norm is not None:
            self.finish(norm, "norm_only")

    def failed(self) -> None:
        self.facts = {**self.facts, "outcome": "failed"}


@dataclass(slots=True)
class _Delegation:
    """All enclosing markers share a single chance to report recovery of a failed attempt."""
    attempt: _Call | None

    def recover(self):
        if self.attempt is None or self.attempt.facts.get("outcome") != "failed":
            return False
        self.attempt = None
        return True


class ClipDetails:
    """An attempted update. Charge each call against a shared limit until its row leaves the queue."""

    def __init__(self, previous: ClipDetails | None = None):
        self.pending = previous.pending if previous is not None else weakref.WeakSet()
        self.statuses = previous.statuses if previous is not None else weakref.WeakValueDictionary()
        self.calls: list[_Call] = []
        self.unknown_parameters = False
        self.markers = {}
        # Current and immediately preceding trace tokens, first slot and singleton proof.
        self.compiled = (None, None, None, False)
        self.unavailable = previous.unavailable if previous is not None else None
        self.omitted = 0
        self.incomplete = None
        self.latest = None

    def next_step(self) -> ClipDetails:
        return ClipDetails(self)

    def unobserved_parameters(self) -> None:
        """The source cannot be inspected, so even the number of matching calls is unknown."""
        self.unknown_parameters = True
        self.latest = None

    def unobserved(self) -> None:
        """Count one known call whose facts could not be observed."""
        self.incomplete = self.incomplete or "unobserved"
        self.omitted += 1

    def _reserve(self, source: str, outcome: str) -> _Call | None:
        if len(self.calls) >= _MAX_CALLS or self.incomplete == "buffer" or len(self.pending) >= _MAX_PENDING:
            if len(self.calls) < _MAX_CALLS:
                self.incomplete = "buffer"
            self.omitted += 1
            return None
        call = _Call({"ordinal": len(self.calls) + self.omitted + 1, "source": source, "outcome": outcome})
        self.pending.add(call)
        self.calls.append(call)
        return call

    def register(self, marker, group, algorithm, limit, order, source, version, unscale, *, l2, value):
        """Reserve one bounded slot. Only a ready marker can receive a nested observation."""
        active = self.markers

        def pending():
            return None

        def release(ref):
            if active.get(slot) is ref:
                del active[slot]

        for slot in range(_MAX_CALLS):
            if active.setdefault(slot, pending) is pending:
                try:
                    call = self._outer(group, algorithm, limit, order, source, version, unscale,
                                       defer=not value and l2 is None)
                    marker._slot = slot
                    marker._observation = (self, call, l2, value, self.compiled[0])
                    active[slot] = weakref.ref(marker, release)
                    return True
                finally:
                    release(pending)
        return False

    def _begin(self, source, parameters, index, *, defer=False):
        """Reuse the innermost reservation once, then charge each new attempt separately."""
        enclosing = [m for ref in tuple(self.markers.values())
                     if (m := ref()) is not None and m._matches(parameters, index)] if self.markers else []
        call = None
        if enclosing and enclosing[-1]._delegated is None:
            call = enclosing[-1]._observation[1]
        if call is not None:
            if call.facts:
                facts = {"ordinal": call.facts["ordinal"], "source": source, "outcome": "attempted"}
                if "unscale" in call.facts:
                    facts["unscale"] = call.facts["unscale"]
                call.facts = facts
        elif not defer:
            call = self._reserve(source, "attempted") or _Call({})
        if enclosing:
            delegation = _Delegation(call)
            for marker in enclosing:
                marker._delegated = delegation
        self.latest = call
        return call

    def begin(self, parameters, index, known, limit, norm_type, *, streamed=False) -> _Call:
        """Reserve in entry order, including calls that raise. Never run a user's conversion twice."""
        call = self._begin("torch" if known else "custom", parameters, index)
        # Even an omitted return can be annotated. Keep only its weak reference for that check.
        if not call.facts:
            return call
        call.facts["algorithm"] = "norm" if known else "custom"
        try:
            call.facts = self._inputs(call, parameters, index, known, limit, norm_type, streamed)
        except Exception as error:
            if _from_signal_handler(error):
                raise
        return call

    @staticmethod
    def _inputs(call, parameters, index, known, limit, norm_type, streamed=False):
        params = (parameters,) if isinstance(parameters, torch.Tensor) else parameters
        facts = dict(call.facts)
        if streamed:
            if parameters.indices is not None:
                facts["parameters"] = list(parameters.indices)
        elif len(params) <= _MAX_PARAMETERS and all(id(p) in index for p in params):
            facts["parameters"] = [index[id(p)] for p in params]
        if known:
            version = torch.__version__.split("+", 1)[0]
            if len(version) <= 32 and all(part.isdecimal() for part in version.split(".")):
                facts["source_version"] = version
            facts["norm_type"] = _number(norm_type)
            facts["limit"] = _number(limit)
            if streamed:
                if parameters.gradients is not None:
                    facts["scope"] = "rank"
                    facts["gradients"] = parameters.gradients
            elif all(type(p) in (torch.Tensor, torch.nn.Parameter) and p.is_leaf for p in params):
                facts["scope"] = "rank"
                facts["gradients"] = "present" if any(p.grad is not None for p in params) else "none"
        return facts

    def _outer(self, group, algorithm, limit, order, source, version, unscale, *, defer):
        named = type(source) is str and source in _CLIP_SOURCES
        call = self._begin(source if named else "custom", group, None, defer=defer)
        if call is not None and call.facts:
            facts = self._inputs(call, group, None, False, None, None, streamed=True)
            if named and type(version) is str and len(version) <= 32 and version.isascii() and all(
                    part.isdecimal() for part in version.split(".")):
                facts["source_version"] = version
            facts["algorithm"] = algorithm if type(algorithm) is str and algorithm in ("norm", "value") else "custom"
            facts["limit"] = _number(limit)
            if facts["algorithm"] != "value":
                facts["norm_type"] = _number(order)
            if type(unscale) is str and unscale in ("after", "before", "not_scaled"):
                facts["unscale"] = unscale
            call.facts = facts
        return call

    def manual(self, norm, whole):
        call = self._reserve("manual", "norm_only")
        if call is not None:
            call.facts = dict(call.facts, algorithm="norm", norm_type=2.0,
                              scope="whole" if whole is True else "rank", **_norm(norm))

    def explicit(self, norm, algorithm, outcome, limit, norm_type, gradients, scope, unscale, optimizer,
                 group, coefficient, changed, comparison):
        """Only a live returned tensor identifies a watched call. Its original snapshot takes precedence."""
        previous = self.latest
        if previous is not None and previous.returned is not None and previous.returned() is norm and norm is not None:
            if not previous.facts:
                return
            call = previous
            outcome = call.facts["outcome"]
            algorithm = call.facts["algorithm"]
        else:
            if type(outcome) is not str or outcome not in ("attempted", "failed", "completed", "norm_only"):
                outcome = "attempted"
            call = self._reserve("explicit", outcome)
            if call is None:
                return
            if type(algorithm) is not str or algorithm not in ("norm", "value", "custom"):
                algorithm = "custom"
            call.facts = dict(call.facts, algorithm=algorithm, **_norm(norm))
        facts = dict(call.facts)
        for key, value in (("limit", limit), ("norm_type", norm_type)):
            if facts.get(key) is None:
                facts[key] = _number(value)
        for key, slot in (("optimizer", optimizer), ("group", group)):
            if type(slot) is int and 0 <= slot < 2**31:
                facts[key] = slot
        for key, value, choices in (("gradients", gradients, ("present", "none")),
                                    ("scope", scope, ("rank", "whole")),
                                    ("unscale", unscale, ("before", "after", "not_scaled"))):
            if type(value) is str and value in choices:
                if key == "scope" or key not in facts:
                    facts[key] = value
        if outcome == "completed" and facts.get("gradients") != "none":
            if algorithm != "value" and coefficient is not None:
                facts["coefficient"] = _snapshot(coefficient)
            if type(comparison) is str and comparison in ("all", "sample"):
                facts["changed"] = _snapshot(changed, boolean=True)
                if facts["changed"] is not None:
                    facts["comparison"] = comparison
        call.facts = facts

    def seal(self, compiled: bool, recorded: bool) -> _ClipRow:
        """Freeze observations on the same boundary as their aggregate."""
        if self.unavailable:
            self.unknown_parameters = True
        if self.unknown_parameters and not self.calls:
            return _UNOBSERVED[recorded, compiled]
        if self.calls:
            omitted = None if self.unknown_parameters else self.omitted
            incomplete = "unobserved" if self.unknown_parameters else self.incomplete
            return _ClipRow(recorded, omitted, "compiled" if compiled else incomplete,
                            tuple((call, call.facts) for call in self.calls))
        if not self.omitted:
            return _EMPTY[recorded, compiled]
        key = recorded, self.omitted, self.incomplete
        row = self.statuses.get(key)
        if row is None:
            if len(self.statuses) >= _MAX_STATUSES:
                return _UNKNOWN[recorded]
            row = _ClipRow(recorded, self.omitted, self.incomplete)
            self.statuses[key] = row
        return row


@dataclass(slots=True, weakref_slot=True)
class _ClipRow:
    """The existing clip-seen slot. Only populated rows hold snapshots and pending reservations."""

    recorded: bool
    omitted: int | None
    incomplete: str | None
    rows: tuple = ()

    def __bool__(self):
        return self.recorded

    def record(self, finite_or_text):
        calls = []
        for _, facts in self.rows:
            row = {}
            for key, value in facts.items():
                if isinstance(value, _Snapshot):
                    try:
                        value = value.read()
                    except Exception:
                        continue
                if value is not None:
                    row[key] = finite_or_text(value) if type(value) is float else value
            calls.append(row)
        if self.rows:
            self.rows = ()  # a retained writer block no longer owns the decoded calls
        result = {"version": 1, "calls": calls}
        if self.omitted is not None:
            result["omitted"] = self.omitted
        if self.incomplete:
            result["incomplete"] = self.incomplete
        return result

_EMPTY = {
    (recorded, compiled): _ClipRow(recorded, 0, "compiled" if compiled else None)
    for recorded in (False, True) for compiled in (False, True)
}
_UNOBSERVED = {
    (recorded, compiled): _ClipRow(recorded, None, "compiled" if compiled else "unobserved")
    for recorded in (False, True) for compiled in (False, True)
}
_UNKNOWN = {recorded: _ClipRow(recorded, None, "buffer") for recorded in (False, True)}
