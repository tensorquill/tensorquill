"""Point-in-time operational evidence from the session's loopback reader."""

from __future__ import annotations

import math
import secrets
import time
from contextlib import contextmanager
from dataclasses import dataclass

from . import evidence_status, mcp_access as access
from .mcp_access import Coverage, Item
from .mcp_paging import Page, for_source
from .mcp_source import ToolError


_COUNTERS = {"listings", "ranks", "caught_up", "bytes_present", "bytes_read", "bytes_stored", "lines_skipped",
             "lines_left_out", "behind_more", "listed"}
_STATES = {None, "active", "starting", "paused", "silent", "unresponsive", "reconnecting", "lost", "finished",
           "capture_stopped"}
_RUN_STATES = {None, "active", "finished", "capture_stopped", "degraded", "stalled", "server_stopped", "unknown"}
_PHASES = {"train", "eval", "checkpoint", "probe", "not_a_step", "other"}
_INGEST = {"refused_batches", "dropped_rows", "rows_not_newer", "scalars_not_newer", "late_steps_confirmed",
           "superseded_rows", "lines_skipped", "lines_left_out"}
_TIMES = {"heartbeat_age_seconds", "seconds_since_progress", "phase_seconds", "silence_threshold_seconds",
          "critical_after_seconds"}
_LIMITS = {"refresh_seconds", "silent_floor_seconds", "critical_seconds", "start_seconds", "pause_seconds",
           "recommended_silent_seconds", "silent_factor"}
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


def _duration(n):
    return type(n) in (float, int) and n >= 0 and math.isfinite(n)


def _watchdog(watch, selected):
    membership = {"world_size", "missing_ranks", "missing_ranks_omitted"} if selected is None else set()
    missing = watch.get("missing_ranks", [])
    omitted = watch.get("missing_ranks_omitted", 0)
    if (not isinstance(missing, list) or len(missing) > 1000 or not _count(omitted) or omitted + len(missing) > 100000
            or any(not _count(n) or n > 99999 for n in missing) or sorted(set(missing)) != missing
            or "world_size" in watch and (not _count(watch["world_size"]) or not 1 <= watch["world_size"] <= 100000)):
        raise ValueError
    if (watch.keys() - _LIMITS - membership - {"server_running", "comparison", "pauses"}
            or "server_running" in watch and type(watch["server_running"]) is not bool
            or watch["comparison"] not in ("absent", "cross_rank_unread", "unverified")
            or any(not _duration(watch[k]) for k in _LIMITS & watch.keys())):
        raise ValueError
    pauses = watch.get("pauses", [])
    if not isinstance(pauses, list) or len(pauses) > 17:
        raise ValueError
    for pause in pauses:
        if (pause.keys() != {"phase", "count", "total_seconds", "max_seconds", "last_seconds"}
                or pause["phase"] not in _PHASES or not _count(pause["count"])
                or any(not _duration(pause[k]) for k in ("total_seconds", "max_seconds", "last_seconds"))):
            raise ValueError


def _observation(row):
    data = row["watchdog"]
    if data.keys() == {"previous_job"} and data["previous_job"] is True:
        row.update(attempt=None, last_step=None, state=None, severity=None, end_state=None)
        return
    if (data.keys() - _INGEST - _TIMES - {"phase", "stream", "liveness", "stop_step", "capture_stopped",
                                        "attempt_without_steps", "outcome"}
            or any(not _count(data[k]) for k in _INGEST & data.keys())
            or any(not _duration(data[k]) for k in _TIMES & data.keys())
            or "phase" in data and data["phase"] not in _PHASES
            or data.get("stream") not in (None, "open", "finished", "dropped")
            or data.get("liveness") not in (None, "not_checked", row["state"])
            or data.get("outcome") not in (None, "closed", "raised")
            or "stop_step" in data and not _count(data["stop_step"])
            or any(type(data[k]) is not bool for k in {"attempt_without_steps", "capture_stopped"} & data.keys())):
        raise ValueError
    if data.get("attempt_without_steps"):
        row["last_step"] = None


def _validate(value, selected):
    status, rows, omitted = value["status"], value["ranks"], value["omitted"]
    counters = status.get("records", {})
    written = value["status_written_ms"]
    if "catalog" in status:
        catalog = status["catalog"]
        if (catalog.keys() != {"state", "stale", "built_at_ms"} or not _count(catalog["stale"])
                or catalog["state"] not in ("ready", "building", "off")
                or catalog["built_at_ms"] is not None and not _count(catalog["built_at_ms"])):
            raise ValueError
    if "watchdog" in value:
        _watchdog(value["watchdog"], selected)
        if "watchdog_gap" in value or written is None:
            raise ValueError
    if (value.keys() - {"watchdog", "watchdog_gap"} != {"status", "ranks", "omitted", "run_state", "status_written_ms"}
            or "watchdog_gap" in value and value["watchdog_gap"] not in ("watchdog_changed", "watchdog_too_large")
            or value["run_state"] not in _RUN_STATES
            or written is not None and (type(written) is not int or not -(2**63) <= written < 2**63)
            or status.keys() - {"read_api", "protocol", "judge_intake", "records", "catalog"}
            or type(status["read_api"]) is not int or status["read_api"] != 1 or not _count(status["protocol"])
            or type(status["judge_intake"]) is not bool or counters.keys() - _COUNTERS
            or not all(map(_count, counters.values())) or not _count(omitted) or not isinstance(rows, list)
            or len(rows) > 1000 or omitted + len(rows) > 100000 or omitted and not rows
            or selected is not None and (len(rows) != 1 or omitted or rows[0]["rank"] != selected)):
        raise ValueError
    previous = -1
    for row in rows:
        rank = row["rank"]
        if (row.keys() - {"watchdog"} != {"rank", "attempt", "last_step", "state", "severity", "end_state"}
                or type(rank) is not int or not previous < rank <= 99999 or row["state"] not in _STATES
                or row["severity"] not in (None, "critical", "warning")
                or row["end_state"] not in (None, "closed", "capture_stopped", "without_notice")
                or any(n is not None and (type(n) is not int or not -(2**63) <= n < 2**63)
                       for n in (row["attempt"], row["last_step"]))):
            raise ValueError
        if "watchdog" in row:
            if "watchdog" not in value:
                raise ValueError
            _observation(row)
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
        scope = "server" if args.get("id") == _STATUS else self.scope
        provenance = {"reader": "live", "scope": scope}
        if query.tool == "list_outputs":
            names = [name for name in (_STATUS, _PROGRESS) if args.get("q", "").casefold() in name]
            items = [Item(name, "recorded", None, {"scope": self.scope, "name": name},
                          selectors=(*self.scope, "limit")) for name in names]
        elif "from_step" in args or "to_step" in args:
            raise ToolError(access._INVALID)
        elif args["id"] == _STATUS:
            items = [Item(_STATUS, "recorded", None, self.data["status"])]
            catalog = self.data["status"].get("catalog")
            if not catalog:
                coverage = Coverage("partial", ("catalog_unavailable",))
            elif catalog["stale"]:
                coverage = Coverage("partial", ("catalog_stale",))
        elif args["id"] == _PROGRESS:
            items = [Item(_PROGRESS, "recorded", None, row, occurrence={"rank": row["rank"]}) for row in rows]
            state, written = self.data["run_state"], self.data["status_written_ms"]
            watch = dict(self.data.get("watchdog", {}))
            current = [row for row in rows if not row.get("watchdog", {}).get("previous_job")]
            provenance.update(last_step="watchdog_observation", ingest="rank_across_attempts", watchdog=watch,
                              watchdog_scope="run")
            gaps = []
            if state == "server_stopped" or watch.get("server_running") is False:
                gaps.append("server_stopped")
            elif (state in (None, "unknown") or not self.data["valid_time"] or watch.get("server_running") is not True
                  or state != "finished" and not watch.get("refresh_seconds")):
                gaps.append("unknown_freshness")
            elif self.data.get("clock_off"):
                gaps.append("stale_watchdog" if self.data["clock_off"] > 0 else "unknown_freshness")
            if not watch:
                gaps.append(self.data.get("watchdog_gap", "watchdog_unavailable"))
            if len(current) != len(rows):
                gaps.append("previous_job")
            if state == "capture_stopped" or any(
                    row["state"] == "capture_stopped" or row["end_state"] == "capture_stopped"
                    or row.get("watchdog", {}).get("capture_stopped") for row in current):
                gaps.append("capture_stopped")
            freshness.update(run_state=state, status_written_ms=None if written is None else str(written),
                             progress="last_known" if gaps else "reported")
            if watch:
                if watch["comparison"] != "absent":
                    gaps.append("cross_rank_unread" if watch["comparison"] == "cross_rank_unread" else "comparison_unverified")
                if "pauses" not in watch:
                    gaps.append("pauses_unavailable")
                if "rank" not in self.scope:
                    world, missing = watch.get("world_size"), watch.get("missing_ranks")
                    if missing or watch.get("missing_ranks_omitted"):
                        gaps.append("missing_ranks")
                    if world is None or missing is None or omitted or watch.get("missing_ranks_omitted"):
                        gaps.append("membership_unavailable")
                    else:
                        seen = {row["rank"] for row in current if "watchdog" in row}
                        waiting = world - sum(rank < world for rank in seen.union(missing))
                        if waiting:
                            watch["unobserved_ranks"] = waiting
                            gaps.append("unobserved_ranks")
                if any(not row.get("watchdog", {}).get("stream") for row in current):
                    gaps.append("rank_status_unavailable")
                live = [row.get("watchdog", {}) for row in current if row["state"] not in ("finished", "capture_stopped")]
                if any(obs.get("liveness") == "not_checked" for obs in live):
                    gaps.append("liveness_not_checked")
                if any(not obs.get("liveness") for obs in live):
                    gaps.append("liveness_unknown")
                if any("heartbeat_age_seconds" not in obs for obs in live):
                    gaps.append("heartbeat_unavailable")
            if omitted:
                gaps.append("ranks_omitted")
            if any(row["last_step"] is None or row["attempt"] is None for row in current):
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
        return Page(self.snapshot, coverage, provenance, freshness, items[start:end],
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
                observed = time.time_ns()
                value["valid_time"] = evidence_status.status_time_ms(value["status_written_ms"]) is not None
                value["clock_off"] = evidence_status._status_clock_off(
                    dict(value.get("watchdog", {}), summary=value["run_state"], written_at_ms=value["status_written_ms"]),
                    now=observed / 1e9)
            except (ValueError, AttributeError, TypeError, KeyError, OverflowError):
                raise ToolError(access.LIVE_UNAVAILABLE) from None
            held = reader.operations = _Sample(snapshot, observed, scope, clean(value))
        if held is None:
            raise ToolError(access.STALE_SELECTION)
        return pager.read(held.snapshot, tool, arguments, fits, held.page)
