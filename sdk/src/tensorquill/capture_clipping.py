"""Bounded eager clipping observations. Only the writer turns device snapshots into numbers."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any

import torch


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
        except (OverflowError, ValueError):
            pass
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
        return _Snapshot(value.detach().reshape(()).clone(), stream)
    except Exception:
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

    def finish(self, norm: Any) -> None:
        if self.facts:
            self.facts = {**self.facts, "outcome": "completed", **_norm(norm)}
        if type(norm) is torch.Tensor:
            self.returned = weakref.ref(norm)

    def failed(self) -> None:
        self.facts = {**self.facts, "outcome": "failed"}


class ClipDetails:
    """An attempted update. Charge each call against a shared limit until its row leaves the queue."""

    def __init__(self, previous: ClipDetails | None = None):
        self.pending = previous.pending if previous is not None else weakref.WeakSet()
        self.statuses = previous.statuses if previous is not None else weakref.WeakValueDictionary()
        self.calls: list[_Call] = []
        self.unknown_parameters = False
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

    def begin(self, parameters, index, known, limit, norm_type) -> _Call:
        """Reserve in entry order, including calls that raise. Never run a user's conversion twice."""
        call = self._reserve("torch" if known else "custom", "attempted")
        # Even an omitted return can be annotated. Keep only its weak reference for that check.
        self.latest = call if call is not None else _Call({})
        if call is None:
            return self.latest
        call.facts["algorithm"] = "norm" if known else "custom"
        try:
            call.facts = self._inputs(call, parameters, index, known, limit, norm_type)
        except Exception:
            pass  # the entry is already counted and can still be marked completed or failed
        return call

    @staticmethod
    def _inputs(call, parameters, index, known, limit, norm_type):
        params = (parameters,) if isinstance(parameters, torch.Tensor) else parameters
        facts = dict(call.facts)
        if len(params) <= _MAX_PARAMETERS and all(id(p) in index for p in params):
            facts["parameters"] = [index[id(p)] for p in params]
        if known:
            version = torch.__version__.split("+", 1)[0]
            if len(version) <= 32 and all(part.isdecimal() for part in version.split(".")):
                facts["source_version"] = version
            facts["norm_type"] = _number(norm_type)
            facts["limit"] = _number(limit)
            if all(type(p) in (torch.Tensor, torch.nn.Parameter) and p.is_leaf for p in params):
                facts["scope"] = "rank"
                facts["gradients"] = "present" if any(p.grad is not None for p in params) else "none"
        return facts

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
