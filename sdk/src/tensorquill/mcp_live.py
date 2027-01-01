"""Point-in-time operational evidence from the session's loopback reader."""

from __future__ import annotations

import secrets
import time
from contextlib import contextmanager
from dataclasses import dataclass

from . import mcp_access as access
from .mcp_access import Coverage, Item
from .mcp_paging import Page, for_source
from .mcp_source import ToolError


_COUNTERS = {"listings", "ranks", "caught_up", "bytes_present", "bytes_read", "bytes_stored", "lines_skipped",
             "lines_left_out", "behind_more", "listed"}
_STATES = {None, "active", "starting", "paused", "silent", "unresponsive", "reconnecting", "lost", "finished",
           "capture_stopped"}
_RUN_STATES = {None, "active", "finished", "capture_stopped", "degraded", "stalled", "server_stopped", "unknown"}
_STATUS = "live_status"
_PROGRESS = "live_progress"


@contextmanager
def connected(source, args):
    """A permanent helper failure retires operational and measurement cursors together."""
    reader = source.reader
    if reader is None or not reader.live:
        raise ToolError(access._STALE if "cursor" in args else access.LIVE_RESTART)
    with reader.lock:
        try:
            if reader.store_changed or reader.failed:
                raise ToolError(access.LIVE_RESTART)
            yield reader
        except ToolError as error:
            if reader.store_changed or reader.failed:
                for_source(source).clear()
                reader.operations = reader.generation = None
                raise ToolError(access._STALE if "cursor" in args else access.LIVE_RESTART) from None
            if str(error) == access.NO_READER:
                raise ToolError(access.LIVE_UNAVAILABLE) from None
            raise


def _count(n):
    return type(n) is int and 0 <= n < 2**64


def _validate(value, selected):
    status, rows, omitted = value["status"], value["ranks"], value["omitted"]
    counters = status.get("records", {})
    written = value["status_written_ms"]
    if (value.keys() != {"status", "ranks", "omitted", "run_state", "status_written_ms"}
            or value["run_state"] not in _RUN_STATES
            or written is not None and (type(written) is not int or not -(2**63) <= written < 2**63)
            or status.keys() - {"read_api", "protocol", "judge_intake", "records"}
            or type(status["read_api"]) is not int or status["read_api"] != 1 or not _count(status["protocol"])
            or type(status["judge_intake"]) is not bool or counters.keys() - _COUNTERS
            or not all(map(_count, counters.values())) or not _count(omitted) or not isinstance(rows, list)
            or len(rows) > 1000 or omitted + len(rows) > 100000 or omitted and not rows
            or selected is not None and (len(rows) != 1 or omitted or rows[0]["rank"] != selected)):
        raise ValueError
    previous = -1
    for row in rows:
        rank = row["rank"]
        if (row.keys() != {"rank", "attempt", "last_step", "state", "severity", "end_state"}
                or type(rank) is not int or not previous < rank <= 99999 or row["state"] not in _STATES
                or row["severity"] not in (None, "critical", "warning")
                or row["end_state"] not in (None, "closed", "capture_stopped", "without_notice")
                or any(n is not None and (type(n) is not int or not -(2**63) <= n < 2**63)
                       for n in (row["attempt"], row["last_step"]))):
            raise ValueError
        previous = rank


@dataclass(frozen=True)
class _Sample:
    snapshot: access.Snapshot
    observed_ns: int
    scope: dict
    data: dict

    def page(self, query, token):
        args = query.selectors
        if args.get("rank") != self.scope.get("rank") or "attempt" in args:
            raise ToolError(access._INVALID)
        rows, omitted = self.data["ranks"], self.data["omitted"]
        coverage = Coverage("complete")
        freshness = {"state": "snapshot", "observed_ns": str(self.observed_ns), "generation": self.snapshot.version}
        if query.tool == "list_outputs":
            names = [name for name in (_STATUS, _PROGRESS) if args.get("q", "").casefold() in name]
            items = [Item(name, "recorded", None, {"scope": self.scope, "name": name},
                          selectors=(*self.scope, "limit")) for name in names]
        elif "from_step" in args or "to_step" in args:
            raise ToolError(access._INVALID)
        elif args["id"] == _STATUS:
            items = [Item(_STATUS, "recorded", None, self.data["status"])]
        elif args["id"] == _PROGRESS:
            items = [Item(_PROGRESS, "recorded", None, row, occurrence={"rank": row["rank"]}) for row in rows]
            state, written = self.data["run_state"], self.data["status_written_ms"]
            gaps = []
            if state == "server_stopped":
                gaps.append("server_stopped")
            elif state in (None, "unknown") or written is None:
                gaps.append("unknown_freshness")
            freshness.update(run_state=state, status_written_ms=None if written is None else str(written),
                             progress="last_known" if gaps else "reported")
            if omitted:
                gaps.append("ranks_omitted")
            if any(row["last_step"] is None or row["attempt"] is None for row in rows):
                gaps.append("missing_progress")
            if not items:
                coverage = Coverage("missing", ("no_rank_progress", *gaps))
            elif gaps:
                omissions = ({"reason": "ranks_omitted", "count": omitted},) if omitted else ()
                coverage = Coverage("partial", tuple(gaps), omissions=omissions)
        else:
            raise ToolError(access._INVALID)
        start = int(token) if token is not None else 0
        end = start + args.get("limit", 100)
        more = str(end) if end < len(items) else None
        if more and coverage.status == "complete":
            coverage = Coverage("scanning")
        scope = "server" if args.get("id") == _STATUS else self.scope
        return Page(self.snapshot, coverage, {"reader": "live", "scope": scope}, freshness, items[start:end],
                    more, cumulative_omissions=("ranks_omitted",))


def outputs(source, tool, arguments, fits, clean):
    with connected(source, arguments) as reader:
        pager = for_source(source)
        pager.check_call(tool, arguments)
        held = getattr(reader, "operations", None)
        if tool == "list_outputs" and "cursor" not in arguments:
            snapshot = access.Snapshot(reader.source + "_live", secrets.token_hex(16))
            args = access.Query(tool, snapshot, arguments).selectors
            if "attempt" in args:
                raise ToolError(access._INVALID)
            scope = {"rank": args["rank"]} if "rank" in args else {}
            value = reader.request("live_progress", scope)
            try:
                _validate(value, scope.get("rank"))
            except (ValueError, AttributeError, TypeError, KeyError):
                raise ToolError(access.LIVE_UNAVAILABLE) from None
            held = reader.operations = _Sample(snapshot, time.time_ns(), scope, clean(value))
        if held is None:
            raise ToolError(access.STALE_SELECTION)
        return pager.read(held.snapshot, tool, arguments, fits, held.page)
