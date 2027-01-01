"""Shared results and application-level continuation for measurement and output tools.

Readers supply authorized, privacy-filtered JSON, preserving the recorded precision
and occurrence order. The session owns opaque handles, private reader tokens and
expiry. No token from a reader belongs in an item, a query or a public handle.
"""

from __future__ import annotations

import json
import re
from dataclasses import InitVar, dataclass, field, replace
from typing import Any, Callable, Literal, Mapping, TypedDict

from .manifest import _safe_text
from .mcp_source import ToolError


Tool = Literal["list_measurements", "get_measurement", "list_outputs", "get_output"]
Fits = Callable[[dict[str, Any]], bool]

_INVALID = "invalid_selection: Use the selectors returned by discovery."
_STALE = "stale_continuation: Rediscover and restart the query."
_SIZE = "reply_too_large: The exact reply cannot fit. No progress was made."

STALE_SELECTION = "stale_selection: Rediscover this source and generation."
RESTART = "restart_required: Discard the partial scan and start again."
NO_READER = "unavailable: Measurements need the packaged reader and a saved run. Restart the MCP session."
UNAVAILABLE = "unavailable: Could not read this selection."
LIVE_RESTART = "unavailable: Restart the live MCP session to verify the selected source."
LIVE_UNAVAILABLE = "unavailable: Could not verify the live run. Retry the call or check the loopback reader."
PUBLIC_ERRORS = frozenset((LIVE_RESTART, LIVE_UNAVAILABLE,
                           _INVALID, _STALE, _SIZE, STALE_SELECTION, RESTART, NO_READER))

_SCOPE = {"rank", "attempt", "limit"}
_READ = _SCOPE | {"id", "generation", "from_step", "to_step"}
FORECAST = ("work_unit", "remaining", "assume_stable")
WORK_UNITS = ("non_padding", "slots", "padding", "supervised", "rows", "examples",
              "attempted_updates", "applied_updates", "applied_valid_tokens")
_DISCOVERY = {"list_measurements": "get_measurement", "list_outputs": "get_output"}
_ALLOWED = {
    "list_measurements": _SCOPE | {"q", "training", "recovery"},
    "list_outputs": _SCOPE | {"q", "calculations"},
    "get_measurement": _READ | {"mode", "step", "seq", "ordinal", "field", "index", "resolution", "buckets"},
    "get_output": _READ.union(FORECAST),
}


CALCULATION = "calc_"


def calculation(tool: Tool, arguments: Mapping[str, Any]) -> bool:
    identity = arguments.get("id")
    if tool == "list_outputs":
        return arguments.get("calculations") is True
    return tool == "get_output" and isinstance(identity, str) and identity.startswith(CALCULATION)


def _safe(value: Any, limit: int) -> bool:
    return (isinstance(value, str) and len(value) <= limit
            and all(c.isprintable() for c in value) and _safe_text(value, ()) == value)


def _identity(value: str) -> None:
    if not _safe(value, 128) or not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
        raise ToolError(_INVALID)


@dataclass(frozen=True)
class Snapshot:
    """The configured source's public label and the generation used by its reader."""

    source: str
    generation: str

    def __post_init__(self):
        _identity(self.source)
        _identity(self.generation)
        if not _safe(self.version, 257):
            raise ToolError(_INVALID)

    @property
    def version(self) -> str:
        return f"{self.source}.{self.generation}"


@dataclass(frozen=True)
class Query:
    """Original scalar selectors. A reader checks its descriptor and valid combinations."""

    tool: Tool
    snapshot: Snapshot
    arguments: InitVar[Mapping[str, Any]]
    _selectors: tuple[tuple[str, str | int | bool], ...] = field(init=False)

    def __post_init__(self, arguments):
        if self.tool not in _ALLOWED or not arguments.keys() <= _ALLOWED[self.tool]:
            raise ToolError(_INVALID)
        if self.tool == "get_measurement" and not {"rank", "mode"} <= arguments.keys():
            raise ToolError(_INVALID)
        if not arguments.keys().isdisjoint(FORECAST) and (
                arguments.get("id") != CALCULATION + "work_rates" or not all(k in arguments for k in FORECAST)):
            raise ToolError(_INVALID)
        if self.tool not in _DISCOVERY:
            _identity(arguments.get("id"))
            if arguments.get("generation") != self.snapshot.version:
                raise ToolError(STALE_SELECTION)
        for name, value in arguments.items():
            if name in ("id", "generation"):
                continue
            if name in ("q", "field"):
                valid = _safe(value, 160 if name == "q" else 64)
            elif name == "mode":
                valid = value in ("rows", "point", "overview", "tile")
            elif name == "resolution":
                valid = value in ("exact", "latest_scalar")
            elif name == "work_unit":
                valid = value in WORK_UNITS
            elif name == "assume_stable":
                valid = value is True
            elif name in ("training", "recovery", "calculations"):
                valid = type(value) is bool
            elif type(value) is not int:
                valid = False
            elif name == "rank":
                valid = 0 <= value <= 99999
            elif name == "limit":
                valid = 1 <= value <= (100 if self.tool in _DISCOVERY else 256)
            elif name == "buckets":
                valid = 1 <= value <= 1024
            else:
                minimum = 0 if name in ("seq", "index", "ordinal", "remaining") else -(2**63)
                valid = minimum <= value < 2**63
            if not valid:
                raise ToolError(_INVALID)
        object.__setattr__(self, "_selectors", tuple(sorted(arguments.items())))

    @property
    def selectors(self) -> dict[str, Any]:
        return dict(self._selectors)

    @property
    def single_use(self) -> bool:
        args = self.selectors
        return args.get("mode") in ("point", "overview") or (
            self.tool == "get_output" and calculation(self.tool, args))

    def header(self) -> dict[str, Any]:
        return {"tool": self.tool, "source": self.snapshot.source, "generation": self.snapshot.version,
                "selectors": self.selectors}


class Occurrence(TypedDict, total=False):
    rank: int
    attempt: str | int
    step: str | int
    seq: str | int | None
    ordinal: str | int | None


@dataclass(frozen=True)
class Item:
    """One descriptor or result. An occurrence retains the reader's exact coordinates."""

    id: str
    kind: Literal["recorded", "derived", "judgment"]
    precision: str | None
    payload: dict[str, Any]
    selectors: tuple[str, ...] = ()
    occurrence: Occurrence = field(default_factory=dict)

    def __post_init__(self):
        _identity(self.id)
        if self.kind not in ("recorded", "derived", "judgment"):
            raise ValueError("Unknown evidence kind.")


@dataclass(frozen=True)
class Coverage:
    """Coverage of the query so far. Carry gaps forward and charge omissions once per page."""

    status: Literal["complete", "scanning", "partial", "missing"]
    reasons: tuple[str, ...] = ()
    not_checked: tuple[dict, ...] = ()
    missing_ranges: tuple[dict, ...] = ()
    omissions: tuple[dict, ...] = ()

    def __post_init__(self):
        if self.status in ("partial", "missing"):
            if not self.reasons or not all(self.reasons):
                raise ValueError("Incomplete coverage needs a reason on every part.")
        elif (self.status not in ("complete", "scanning") or self.reasons or self.not_checked
              or self.missing_ranges or self.omissions):
            raise ValueError("Coverage must agree with the recorded gaps.")


@dataclass(frozen=True)
class Position:
    """Zero-based upstream page, reply part, first item and byte offset within a fragment."""

    page: int = 0
    part: int = 0
    item: int = 0
    offset: int = 0

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in vars(self).values()):
            raise ValueError("Positions must be nonnegative integers.")


_FIRST = Position()


@dataclass(frozen=True)
class Fragment:
    """A character-aligned chunk of one sanitized UTF-8 JSON value, with its total byte length."""

    target: Literal["header", "item"]
    id: str
    total: int
    chunk: str


def _same(actual: Mapping[str, Any], expected: dict[str, Any]) -> bool:
    """Flat JSON selectors and coordinates distinguish zero from false."""
    return actual == expected and all(type(actual[k]) is type(v) for k, v in expected.items())


@dataclass(frozen=True)
class Continuation:
    """Session record for one input handle. Cache the complete logical part before sending."""

    query: Query
    handle: str
    position: Position
    _cached: bytes | None = field(default=None, repr=False)

    def __post_init__(self):
        if not self.handle or not _safe(self.handle, 256):
            raise ToolError(_STALE)

    def call(self) -> dict[str, Any]:
        return {"tool": self.query.tool, "arguments": {**self.query.selectors, "cursor": self.handle}}

    def check_call(self, tool: Tool, arguments: Mapping[str, Any]) -> None:
        if self.query.tool != tool or not _same(arguments, self.call()["arguments"]):
            raise ToolError(_STALE)

    def completed(self, answer: dict[str, Any]) -> Continuation:
        coordinates = {k: answer["pagination"][k] for k in vars(self.position)}
        if (any(answer[k] != v for k, v in self.query.header().items())
                or not _same(answer["selectors"], self.query.selectors)
                or not _same(coordinates, vars(self.position))):
            raise ValueError("A cached reply must match the request and position.")
        data = json.dumps(answer, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
        return replace(self, _cached=data.encode("utf-8"))


def _bounded(answer: dict[str, Any], fits: Fits) -> dict[str, Any]:
    if not fits(answer):
        raise ToolError(_SIZE)
    return answer


def resume(snapshot: Snapshot, record: Continuation | None, fits: Fits, tool: Tool,
           arguments: Mapping[str, Any], *, interrupted: bool = False) -> Position | dict[str, Any]:
    """After pinning the source, replay a cached part or return the exact position to read.

    Pass None for an expired, evicted or invalidated handle. On an interrupted
    upstream read, a point or overview token may have been consumed already.
    """
    if record is None or record.query.snapshot != snapshot:
        raise ToolError(_STALE)
    record.check_call(tool, arguments)
    if record._cached is not None:
        return _bounded(json.loads(record._cached), fits)
    if interrupted and record.query.single_use:
        raise ToolError(RESTART)
    return record.position


def validate_items(query: Query, items: tuple[Item, ...] | list[Item]) -> None:
    if query.tool in _DISCOVERY:
        allowed = _ALLOWED[_DISCOVERY[query.tool]] - {"id", "generation"}
        if any(not set(item.selectors) <= allowed for item in items):
            raise ValueError("Unsupported descriptor selectors.")
    elif any(item.id != query.selectors["id"] for item in items):
        raise ValueError("Unexpected descriptor in a read.")


def part(query: Query, coverage: Coverage, *, provenance: dict, freshness: dict, fits: Fits,
         items: tuple[Item, ...] | list[Item] = (), position: Position = _FIRST,
         following: Continuation | None = None, fragment: Fragment | None = None) -> dict[str, Any]:
    """One exact reply. Measure the final escaped envelope including ID, newline and transport margin.

    A null next call ends the stream. An empty scan may advance to another page.
    The caller must never thin, trim or otherwise change a fitted reply.
    """
    header = query.header()
    validate_items(query, items)
    if coverage.status == "missing" and (items or fragment and fragment.target == "item"):
        raise ValueError("A missing result has no value.")
    if coverage.status != "partial" and (coverage.status == "scanning") != (following is not None):
        raise ValueError("Coverage disagrees with continuation.")
    next_page = Position(page=position.page + 1)
    within = replace(position, part=position.part + 1, item=position.item + len(items), offset=0)
    if fragment:
        _identity(fragment.id)
        if not fragment.chunk:
            raise ToolError(_SIZE)
        end = position.offset + len(fragment.chunk.encode("utf-8"))
        if fragment.target not in ("item", "header") or items or end > fragment.total:
            raise ValueError("Invalid fragment extent.")
        if end < fragment.total:
            within = replace(within, offset=end)
            if following is None or following.position != within:
                raise ValueError("A fragment must continue at the next byte.")
        elif fragment.target == "item":
            within = replace(within, item=position.item + 1)
    elif position.offset:
        raise ValueError("A fragment offset requires a fragment.")
    if following:
        if following.query != query or following.position not in (next_page, within):
            raise ValueError("Continuation must follow the same query in order.")
        if following.position == within and not (items or fragment):
            raise ValueError("An empty scan must advance to the next page.")
    return _bounded({
        **header,
        "provenance": provenance, "freshness": freshness,
        "coverage": {"status": coverage.status, "reasons": list(coverage.reasons),
                     "not_checked": list(coverage.not_checked), "missing_ranges": list(coverage.missing_ranges),
                     "omissions": [] if position.part else list(coverage.omissions)},
        "items": [{**vars(item), "selectors": list(item.selectors)} for item in items],
        "fragment": vars(fragment).copy() if fragment else None,
        "pagination": {**vars(position), "next_call": following.call() if following else None},
    }, fits)
