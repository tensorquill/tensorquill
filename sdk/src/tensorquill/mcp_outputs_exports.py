"""Operator-selected offline exports. Identity never comes from a tool argument."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

from . import mcp_access as access
from . import offline, offline_devices, offline_operations, offline_research, offline_traces
from .mcp_paging import Page
from .mcp_source import ToolError
from .sink import _file_version


_READERS = {
    "summary": ("summary_export", offline.read_summary, offline.scope_summary),
    "operations": ("operations_export", offline_operations.read_operations, offline_operations.scope_operations),
    "research": ("research_export", offline_research.read_research, offline_research.scope_research),
    "traces": ("trace_export", offline_traces.read_traces, offline_traces.scope_traces),
    "devices": ("device_export", offline_devices.read_devices, offline_devices.scope_devices),
}


class ExportSelection(NamedTuple):
    family: str
    selected: offline.Occurrence
    earlier: tuple[offline.Occurrence, ...]
    origins: tuple[offline.FileOrigin, ...]
    training: offline.Occurrence | None


def _occurrence(value):
    offline._keys(value, "run_id revision ranks")
    offline._require(isinstance(value["ranks"], list))
    rows = tuple(offline.RankWindow(**row) for row in value["ranks"])
    result = offline.Occurrence(value["run_id"], value["revision"], rows)
    offline._identity(result)
    return result


def _origin(value):
    offline._keys(value, "source version occurrence observed_ns latest_training_ns")
    offline._require(isinstance(value["observed_ns"], list))
    return offline.FileOrigin(value["source"], value["version"], _occurrence(value["occurrence"]),
                              tuple(value["observed_ns"]), value["latest_training_ns"])


def load_selection(path) -> ExportSelection:
    """Load independent rank windows and optional external origins once at startup."""
    with Path(path).open("rb") as stream:
        raw = stream.read(offline._MAX_BYTES + 1)
    try:
        doc = offline._load(raw, watchdog=True)
        family = doc["family"]
        allowed = {"family", "selected", "earlier"}
        if family == "summary":
            allowed.update(("origins", "training"))
        offline._require(family in _READERS and doc.keys() <= allowed)
        selected = _occurrence(doc["selected"])
        offline._require(isinstance(doc.get("earlier", []), list) and isinstance(doc.get("origins", []), list))
        earlier = tuple(_occurrence(item) for item in doc.get("earlier", []))
        offline._require(len(selected.ranks) + sum(len(item.ranks) for item in earlier) <= offline._MAX_ENTRIES
                         and all(item.run_id == selected.run_id for item in earlier)
                         and len({selected, *earlier}) == 1 + len(earlier))
        origins = tuple(_origin(item) for item in doc.get("origins", []))
        offline._origins(origins)
        training = _occurrence(doc["training"]) if "training" in doc else None
        return ExportSelection(family, selected, earlier, origins, training)
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid_selection") from None


def _result_gaps(doc, family, omissions):
    """Retain positions in the authorized reader result, including repeated windows."""
    payload = doc["payload"]
    if family == "devices":
        for index, window in enumerate(payload):
            for name, metric in window["result"].items():
                if metric["reason"]:
                    yield {"check": window["tool"], "rank": window["rank"], "window": index,
                           "metric": name, "reason": metric["reason"]}
    elif family == "traces":
        for index, window in enumerate(payload):
            where = {"rank": window["rank"], "window": index}
            if window["omitted"]:
                omissions.append({**where, "reason": "events", "count": window["omitted"]})
            for gap in window["result"]["gaps"]:
                yield {**where, "check": "trace", "reason": gap}
    elif family == "research":
        if "resource_reason" in doc:
            yield {"check": "resource_rates", "reason": doc["resource_reason"]}
        for key in ("resource_rates", "evaluation_series"):
            for index, group in enumerate(doc.get(key, ())):
                for reason in group["reasons"]:
                    yield {"check": key, "group": index, "reason": reason}
        for index, row in enumerate(payload):
            where = {"check": row["family"], "record": index, "rank": row["rank"]}
            if row["status"] != "complete":
                yield {**where, "reason": row["status"]}
                if reason := (row["data"] or {}).get("reason"):
                    yield {**where, "reason": reason}
            elif row["family"] == "comparison" and row["data"]["state"] not in ("diverged", "no_divergence"):
                yield {**where, "reason": row["data"]["state"]}
            elif row["family"] == "score":
                for key in ("score", "baseline"):
                    status = (row["data"].get(key) or {}).get("status")
                    if status in ("partial", "failed", "unscored"):
                        yield {**where, "metric": key, "reason": status}
    elif family == "operations":
        history = payload["history"]
        if history and history["incomplete"]:
            yield {"check": "history", "reason": "incomplete_history"}
        if history and history["overflow"]:
            yield {"check": "history", "reason": "overflow"}
        for row in payload["progress"]:
            for index, event in enumerate(row["observations"]):
                if event.get("read_error"):
                    yield {"check": event["source"], "rank": row["rank"], "record": index, "reason": "read_error"}
        risk = payload["risk"]
        if risk["state"] in ("unavailable", "narrowed") or risk.get("reason"):
            yield {"check": "risk", "reason": risk.get("reason") or risk["state"]}
        for rank, reason in risk.get("unavailable", {}).items():
            yield {"check": "risk", "rank": int(rank), "reason": reason}
        for rank in risk.get("ranks_unknown", ()):
            yield {"check": "risk", "rank": rank, "reason": "unknown"}


def _coverage(doc, family):
    reasons = []
    checks = []
    if doc["match"] == "historical":
        reasons.append("historical")
    basis = doc.get("basis", doc)
    if isinstance(basis["coverage"], dict):
        coverage = basis["coverage"]
        checks.extend({"check": key} for key in coverage["degraded"])
        if coverage["records"] != "read":
            checks.append({"check": "records", "reason": coverage["records"]})
        for key in ("pending", "missing", "unjudged", "stopped", "lines_left_out", "records_unreadable",
                    "stale_or_unjudged_stored", "unread_incidents", "offline_waiting"):
            if coverage.get(key):
                reasons.append(key)
    for kind, result in doc.get("offline", {}).items():
        if result["state"] not in ("checked", "not_configured"):
            checks.append({"check": kind, **result})
    if isinstance(doc["coverage"], list):
        for row in doc["coverage"]:
            if any(row.get(key) not in (None, "observed", "not_configured") for key in ("state", "dcgm", "ncu")):
                checks.append(row)
    omitted = basis.get("omissions", {})
    omissions = ([{"reason": k, "count": n} for k, n in omitted.items() if n] if isinstance(omitted, dict)
                 else list(omitted))
    if "basis" in doc:
        omissions.extend({"reason": "records", "rank": row["rank"], "count": row["omitted"]}
                         for row in doc["coverage"] if row["omitted"])
    checks.extend(_result_gaps(doc, family, omissions))
    if checks:
        reasons.append("not_checked")
        reasons.extend(row["reason"] for row in checks if row.get("reason"))
    if omissions:
        reasons.append("omissions")
    return access.Coverage("partial" if reasons else "complete", tuple(dict.fromkeys(reasons)), tuple(checks),
                           omissions=tuple(omissions))


def export_reader(source, selection, rank, clean):
    """Pin the authorized bytes before allowing a page replay or a new interpretation."""
    path = source.path
    before = _file_version(path.stat())

    def verify():
        try:
            current = _file_version(path.stat())
        except OSError:
            current = None
        if current != before:
            raise ToolError(access.STALE_SELECTION)

    with path.open("rb") as stream:
        data = stream.read(offline._MAX_BYTES + 1)
    verify()
    if len(data) > offline._MAX_BYTES:
        raise ToolError(access._INVALID)
    origin = json.dumps([str(path.absolute()), selection, rank], separators=(",", ":")).encode()
    snapshot = access.Snapshot(hashlib.sha256(origin).hexdigest(),
                               hashlib.sha256(json.dumps(before).encode() + data).hexdigest())
    name, reader, narrow = _READERS[selection.family]
    key = f"{name}_{snapshot.source[:24]}"

    def fetch(query, token):
        args = query.selectors
        if set(args).intersection(("attempt", "from_step", "to_step")) or args.get("id", key) != key:
            raise ToolError(access._INVALID)
        options = {}
        if selection.family == "summary":
            options.update(origins=selection.origins, training=selection.training)
        try:
            scoped = data if rank is None else narrow(data, ranks=(rank,))
            doc = reader(scoped, selected=selection.selected, earlier=selection.earlier, **options)
        except ValueError:
            raise ToolError(access._INVALID) from None
        verify()
        doc = clean(doc)
        origin = {k: doc[k] for k in ("source_kind", "provenance", "scope", "identity")}
        freshness = {"match": doc["match"], "generated_at_utc": doc["generated_at_utc"], "claims_verified": False}
        items = []
        if query.tool == "get_output":
            items.append(access.Item(key, "derived", None, {"export": doc}))
        elif args.get("q", "").casefold() in name:
            selectors = ("rank", "limit") if rank is not None else ("limit",)
            payload = {"name": name, "available": True, "scope": {} if rank is None else {"rank": rank}}
            items.append(access.Item(key, "derived", None, payload, selectors=selectors))
        return Page(snapshot, _coverage(doc, selection.family), origin, freshness, items)

    return snapshot, fetch
