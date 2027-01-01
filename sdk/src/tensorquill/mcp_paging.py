"""One in-memory session for exact measurement and output continuations.

Only the newest cursor of a stream holds its page or private reader token.
Completed cursors retain immutable replies. A lock covers consuming a token,
fitting a part and publishing both the reply and its successor before sending.
"""

from __future__ import annotations

import codecs
import json
import secrets
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from time import monotonic
from typing import Callable, Iterable

from . import mcp_access as access
from .mcp_access import Continuation, Coverage, Fits, Fragment, Item, Position, Query, Snapshot, Tool, part
from .mcp_source import ToolError


_BUDGET = 16 * 1024 * 1024
_IDLE = 300


@dataclass(frozen=True)
class Page:
    """One observed, sanitized reader page. The token selects the following page."""

    snapshot: Snapshot
    coverage: Coverage
    provenance: dict
    freshness: dict
    items: Iterable[Item]
    token: str | None = None
    cumulative_omissions: tuple[str, ...] = ()


def _encode(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _merge(previous, current):
    return tuple({_encode(value): value for value in (*previous, *current)}.values())


@dataclass(frozen=True)
class _Buffer:
    header: bytes
    status: str
    items: tuple[tuple[str, bytes], ...]
    counters: dict
    had_items: bool
    size: int

    def history(self) -> bytes:
        coverage = json.loads(self.header)["coverage"]
        return _encode({key: coverage[key] for key in ("reasons", "missing_ranges", "not_checked")}
                       | {"counters": self.counters, "had_items": self.had_items})


def _buffer(query, page, history):
    items = tuple(page.items)
    access.validate_items(query, items)
    coverage = page.coverage
    if coverage.status == "missing" and (items or page.token is not None):
        raise ValueError("Missing data cannot advance or include values.")
    if coverage.status == "scanning" and page.token is None:
        raise ValueError("A scan needs a continuation.")
    prior = json.loads(history)
    counters = prior.get("counters", {})
    omissions = []
    for omission in coverage.omissions:
        name = omission.get("reason")
        if name in page.cumulative_omissions:
            total = int(omission["count"])
            delta = total - counters.get(name, 0)
            if delta < 0:
                raise ValueError("Decreasing omission counter.")
            counters[name] = total
            if not delta:
                continue
            omission = {**omission, "count": type(omission["count"])(delta)}
        omissions.append(omission)
    reasons = _merge(prior.get("reasons", ()), coverage.reasons)
    had_items = bool(items) or prior.get("had_items", False)
    status = coverage.status
    if reasons and (status != "missing" or had_items):
        status = "partial"
    coverage = Coverage(status, reasons, _merge(prior.get("not_checked", ()), coverage.not_checked),
                        _merge(prior.get("missing_ranges", ()), coverage.missing_ranges), tuple(omissions))
    header = _encode({"provenance": page.provenance, "freshness": page.freshness, "coverage": vars(coverage)})
    values = tuple((item.id, _encode(vars(item))) for item in items)
    size = len(header) + len(coverage.status) + len(_encode((counters, had_items)))
    size += sum(len(key) + len(data) + 8 for key, data in values)
    return _Buffer(header, coverage.status, values, counters, had_items, size)


def _longest(limit, candidate, fits):
    """The last part can drop next_call. Only proper prefixes are monotone."""
    low, high = 1, limit
    best = None
    while low <= high:
        count = high if high == limit else (low + high) // 2
        attempt = candidate(count)
        if fits(attempt[0]):
            low, best = count + 1, attempt
        else:
            high = count - 1
    return best


def _fit(query, position, buffer, token, split, fits):
    from .mcp_protocol import MAX_ANSWER_BYTES

    handle = secrets.token_hex(16)
    if not split and len(buffer.header) > MAX_ANSWER_BYTES:
        split = "header"
    if not split:
        header = json.loads(buffer.header)
        coverage = Coverage(**header.pop("coverage"))
    index = position.item

    def candidate(items=(), fragment=None):
        end = index + len(items)
        offset = 0
        if fragment:
            offset = position.offset + len(fragment.chunk.encode())
            if offset == fragment.total:
                offset = 0
                end += fragment.target == "item"
        following = None
        if offset or end < len(buffer.items):
            following = Continuation(query, handle, Position(position.page, position.part + 1, end, offset))
        elif token is not None:
            following = Continuation(query, handle, Position(page=position.page + 1))
        status = buffer.status
        if status != "partial" and following:
            status = "scanning"
        if split:
            ref = {"header_page": position.page}
            info = {"provenance": ref, "freshness": ref}
            shown = Coverage(status, ("fragmented_header",) if status in ("partial", "missing") else ())
        else:
            info = header
            shown = replace(coverage, status=status)
        answer = part(query, shown, **info, items=items, position=position, following=following,
                      fragment=fragment, fits=lambda _: True)
        return answer, following, split and ("header" if split == "header" and offset else "items")

    def fragment(target, identity, data):
        block = data[position.offset:position.offset + MAX_ANSWER_BYTES]
        text, _ = codecs.utf_8_decode(block)
        return _longest(len(text), lambda n: candidate(fragment=Fragment(target, identity, len(data), text[:n])), fits)

    if split != "header":
        if index == len(buffer.items):
            empty = candidate()
            if fits(empty[0]):
                return empty
        else:
            if not position.offset:
                whole = []
                remaining = MAX_ANSWER_BYTES
                for _, data in buffer.items[index:]:
                    remaining -= len(data)
                    if remaining < 0:
                        break
                    whole.append(Item(**json.loads(data)))
                result = _longest(len(whole), lambda n: candidate(whole[:n]), fits)
                if result:
                    return result
            result = fragment("item", *buffer.items[index])
            if result:
                return result
    if split == "header" or not position.part:
        split = "header"
        result = fragment("header", "header", buffer.header)
        if result:
            return result
    raise ToolError(access._SIZE)


@dataclass(frozen=True)
class _Entry:
    record: Continuation
    chain: str
    token: str | None = None
    history: bytes = b"{}"
    buffer: _Buffer | None = None
    split: str | None = None

    def size(self):
        record = self.record
        metadata = (record.call(), record.query.header(), vars(record.position), self.chain, self.token, self.split)
        return (len(_encode(metadata)) + 32 + len(self.history) + len(record._cached or b"")
                + (self.buffer.size if self.buffer else 0))


class Pager:
    """Recover lost parts for five idle minutes within 16 MiB of serialized state."""

    def __init__(self):
        self._lock = threading.RLock()
        self._entries = OrderedDict()
        self._bytes = 0

    def clear(self, source=None, *, reports_only=False):
        with self._lock:
            for key, (_, entry, _) in list(self._entries.items()):
                query = entry.record.query
                if reports_only and (query.tool not in ("list_outputs", "get_output")
                                     or access.calculation(query.tool, query.selectors)):
                    continue
                if source is None or query.snapshot.source == source:
                    self._drop(key)

    def _drop(self, key):
        if key in self._entries:
            self._bytes -= self._entries.pop(key)[2]

    def _invalidate(self, chain):
        for key, (_, entry, _) in list(self._entries.items()):
            if entry.chain == chain:
                self._drop(key)

    def _store(self, *entries):
        sizes = [entry.size() for entry in entries]
        if sum(sizes) > _BUDGET:
            raise ToolError(access._SIZE)
        now = monotonic()
        for entry, size in zip(entries, sizes, strict=True):
            key = entry.record.handle
            self._drop(key)
            self._entries[key] = (now, entry, size)
            self._bytes += size
        while self._bytes > _BUDGET:
            self._drop(next(iter(self._entries)))

    def _observe(self, snapshot):
        for key, (_, entry, _) in list(self._entries.items()):
            held = entry.record.query.snapshot
            if held.source == snapshot.source and held != snapshot:
                self._drop(key)

    def _expire(self, now):
        while self._entries and now - next(iter(self._entries.values()))[0] >= _IDLE:
            self._drop(next(iter(self._entries)))

    def _lookup(self, handle):
        if not isinstance(handle, str) or handle not in self._entries:
            raise ToolError(access._STALE)
        return self._entries[handle]

    def check_call(self, tool: Tool, arguments: dict) -> None:
        """Reject unrelated cursors before observing files. Only read() refreshes the idle timer."""
        if "cursor" in arguments:
            with self._lock:
                self._expire(monotonic())
                _, entry, _ = self._lookup(arguments["cursor"])
                entry.record.check_call(tool, arguments)

    def read(self, snapshot: Snapshot, tool: Tool, arguments: dict, fits: Fits,
             fetch: Callable[[Query, str | None], Page]) -> dict:
        """Pin before dispatch. The adapter supplies the latest observed snapshot."""
        with self._lock:
            self._observe(snapshot)
            now = monotonic()
            self._expire(now)
            entry = None
            if "cursor" in arguments:
                handle = arguments["cursor"]
                _, entry, size = self._lookup(handle)
                result = access.resume(snapshot, entry.record, fits, tool, arguments)
                self._entries[handle] = (now, entry, size)
                self._entries.move_to_end(handle)
                if isinstance(result, dict):
                    return result
                query = entry.record.query
                position = result
                chain = entry.chain
            else:
                query = Query(tool, snapshot, arguments)
                position = Position()
                chain = secrets.token_hex(16)

            if entry and entry.buffer:
                buffer, token, split = entry.buffer, entry.token, entry.split
            else:
                query, buffer, token = self._fetch(query, entry, fetch)
                split = None
            answer, following, split = _fit(query, position, buffer, token, split, fits)
            pending = []
            if entry:
                pending.append(_Entry(entry.record.completed(answer), chain))
            if following:
                if following.position.page == position.page:
                    pending.append(_Entry(following, chain, token, buffer=buffer, split=split))
                else:
                    pending.append(_Entry(following, chain, token, history=buffer.history()))
            self._store(*pending)
            return answer

    def _fetch(self, query, entry, fetch):
        try:
            page = fetch(query, entry.token if entry else None)
            if page.snapshot != query.snapshot:
                self._observe(page.snapshot)
                if entry or page.snapshot.source != query.snapshot.source:
                    raise ToolError(access._STALE)
                query = Query(query.tool, page.snapshot, query.selectors)
            buffer = _buffer(query, page, entry.history if entry else b"{}")
            if entry:
                # A size refusal must leave the consumed page available for a shorter ID.
                self._store(_Entry(entry.record, entry.chain, page.token, buffer=buffer))
            return query, buffer, page.token
        except BaseException as error:
            if isinstance(error, ToolError) and str(error) == access.STALE_SELECTION:
                self.clear(source=query.snapshot.source)
                if entry:
                    raise ToolError(access._STALE) from None
            if entry:
                if isinstance(error, ToolError) and str(error) in (access._STALE, access._INVALID):
                    self._invalidate(entry.chain)
                    raise ToolError(access._STALE) from None
                if query.single_use:
                    self._invalidate(entry.chain)
                    if isinstance(error, Exception):
                        raise ToolError(access.RESTART) from None
            raise


_assignment = threading.Lock()


def for_source(source) -> Pager:
    """Share a single budget even when no measurement reader is available."""
    with _assignment:
        if source.pager is None:
            source.pager = Pager()
        return source.pager
