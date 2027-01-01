"""Exact investigation and recovery projections of the selected report."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict

from . import compare, data_checks, evidence_clipping
from . import evidence_provenance as _ev_provenance
from . import evidence_records as _ev_records
from . import evidence_report as _ev_report
from . import evidence_report_store as _ev_store
from . import mcp_access as access
from .identity import is_scalar_record
from .flight_rows import COLUMNS_NOT_READ, ColumnsNotRead
from .mcp_context import STEP_METRICS
from .mcp_source import ToolError
from .mcp_observations import label, observations, opaque, private_name, scalar_reading


KINDS = {"detectors": "judgment", "incidents": "judgment", "guidance": "derived", "support": "recorded",
         "attempts": "derived", "history": "recorded", "checkpoints": "recorded", "clipping_summary": "derived"}


_METRICS = STEP_METRICS + ("grad_norms", "weight_norms", "update_rms", "layers", "moe", "moe_top_k",
                           "moe_counts", "probe", "replica_spread")


_ENTITIES = {"parameter", "parameters", "gradients", "module", "modules", "router", "routers",
             "layer", "layers", "entity", "not_held", "unheld"}
_NAMED = _ENTITIES | {"training_loss", "record", "last", "highest", "lowest", "largest", "facts"}
_PROSE = {"sentence", "summary", "action", "note", "detail", "description", "incomplete_evidence_notes",
          "scope_limit", "cannot_conclude", "what_it_separates", "interval_note"}


def _is_entity(slot, parent):
    return slot in _ENTITIES or slot == "name" and parent in _NAMED


def _incident_prose(entry):
    """Only this incident's entity slots establish names in its generated explanations."""
    aliases = {}

    def collect(value, slot=None, parent=None):
        if isinstance(value, dict):
            for key, child in value.items():
                collect(child, key, slot)
        elif isinstance(value, (list, tuple)):
            for child in value:
                collect(child, slot, parent)
        elif isinstance(value, str) and value and _is_entity(slot, parent) and private_name(value):
            aliases[value] = opaque(value)

    collect(entry["record"], "record")
    collect((entry.get("guidance") or {}).get("location"))
    if not aliases:
        return None
    choices = "|".join(map(re.escape, sorted(aliases, key=len, reverse=True)))
    pattern = re.compile(r"(?<!\w)(?:" + choices + r")(?!\w)")

    def redact(text, *, exact=False):
        return aliases.get(text, text) if exact else pattern.sub(lambda hit: aliases[hit[0]], text)

    return redact


def report_cleaner(report, clean):
    """Protect references by their declared source, preserving typed fields and enums."""
    prose = {entry.get("index"): _incident_prose(entry) for entry in report["incidents"]}

    def replace(value, slot=None, parent=None, redact=None):
        if isinstance(value, str):
            if _is_entity(slot, parent) or slot == "names":
                return label(value)
            if redact and slot in _PROSE:
                return redact(value)
            return value
        if isinstance(value, dict):
            if slot == "incident" or "guidance" in value:
                redact = prose.get(value.get("index"))
            elif slot == "next_checks":
                redact = prose.get(value.get("incident"))
            if slot == "supporting_measurements" and str(value.get("name", "")).startswith("scalars."):
                name = value["name"].removeprefix("scalars.")
                return {**value, "name": "scalars." + label(name), "value": scalar_reading(value.get("value"))}
            result = {}
            for key, child in value.items():
                field = key
                if parent == "where" and (key in compare._WHERE_LISTS or key in ("collective", "group")):
                    field = "entity"
                elif slot == "facts" and key == "value" and isinstance(value.get("source_field"), str):
                    # Guidance facts use the type of the incident field they cite.
                    field = value["source_field"].rsplit(".", 1)[-1]
                if slot == "routers" and parent == "expert_load":
                    key = label(key)
                elif slot == "evidence" and parent in ("record", "facts") and redact:
                    key = redact(key, exact=True)
                result[key] = replace(child, field, slot, redact)
            if slot in ("record", "carried", "facts"):
                return observations(result, field=slot)
            if slot == "guidance" and value.get("guidance_status") == "unknown_kind_fallback":
                # Here both the source field and its display label come from the raw record.
                observed = result["observed"]
                observed["facts"] = [f for f in observed["facts"] if not private_name(f["source_field"])]
            return result
        if isinstance(value, (list, tuple)):
            return [replace(child, slot, parent, redact) for child in value]
        return value

    return lambda value: clean(replace(value))


def report_source(source, kind, path, run, rank):
    origin = [source.path.absolute(), path.resolve(), source.runs_path and source.runs_path.resolve(), kind, run, rank]
    return hashlib.sha256(json.dumps(origin, default=str).encode()).hexdigest()


def _evidence(source, rank):
    kind, where, _ = source.locate()
    if kind == "store":
        return _ev_store._store_look(where, rank)["view"]
    if kind == "evidence":
        return source.document(where)
    return _ev_report._rank_file_read(where, rank, {})[0]


def _rows(source, report, query, issues):
    kind, path, _ = source.locate()
    rank = report["scope"]["rank"]
    if kind == "capture":
        rows, _ = source.capture(path)
        held = source._kept.get(("summary", kind, str(path), query.selectors.get("rank")))
        if held is None or held[1] is not report or getattr(source._capture_stamp(path), "digest", None) != held[0][path]:
            raise ToolError(access.STALE_SELECTION)
        if rank is not None:
            yield rank, "first_seen", [r for r in rows if r.get("rank", 0) == rank and not is_scalar_record(r)]
        return
    if kind != "store":
        return
    reading = _ev_store._store_look(path, rank)
    for number, folder in sorted(reading["folders"].items()):
        look = reading["looks"][number]
        if number in reading["unreadable"]:
            issues.append({"rank": number, "reason": "attempt_order_unreadable"})
            continue
        try:
            rows = _ev_records._ordered_records(path, number, look["selection"])
            if _ev_records._other_run(rows, path.name, folder):
                issues.append({"rank": number, "reason": "history_owner_mismatch"})
                continue
        except _ev_records._SelectionChanged:
            raise ToolError(access.STALE_SELECTION) from None
        except (OSError, ImportError, ValueError):
            issues.append({"rank": number, "reason": "records_unreadable"})
            continue
        if any(isinstance(row.get(COLUMNS_NOT_READ), ColumnsNotRead) for row in rows):
            issues.append({"rank": number, "reason": "columns_not_read"})
        yield number, look["attempt_order"], rows


def _windows(groups, query, timeline):
    args = query.selectors
    start, end = args.get("from_step"), args.get("to_step")
    if start is not None and end is not None and end < start:
        raise ToolError(access._INVALID)
    for rank, order, rows in groups:
        # The capture's sealed order includes scalar-only starts. The
        # server already supplied its stored order when selecting parts.
        spans = timeline if timeline is not None else _ev_records._attempt_timeline(rows)[0]
        cutoffs = {s["attempt"]: s["superseded_from_step"] for s in spans if "superseded_from_step" in s}
        window = (row for row in rows
                  if ("attempt" not in args or row.get("attempt", 0) == args["attempt"])
                  and (start is None or row["step"] >= start) and (end is None or row["step"] < end))
        yield rank, order, window, cutoffs


def _clipping(windows, args, reasons):
    for rank, order, rows, cutoffs in windows:
        if "attempt" not in args:
            rows = (row for row in rows if row["step"] < cutoffs.get(row.get("attempt", 0), float("inf")))
        result = evidence_clipping.clipping_summary(rows)
        if result.rank is None:
            continue
        payload = asdict(result)
        del payload["run_id"]
        payload["attempt_order"] = order
        for key in ("attempted", "applied"):
            rates = getattr(result, key)
            payload[key].update(updates=rates.updates, call_fraction=rates.call_fraction,
                                update_fraction=rates.update_fraction)
        if (result.attempted.incomplete or result.attempted.unavailable_calls or result.excluded
                or result.applied.incomplete or result.unknown or result.partial):
            if "incomplete_clipping" not in reasons:
                reasons.append("incomplete_clipping")
        yield access.Item(args["id"], "derived", None, payload, occurrence={"rank": rank})


def _history(windows, args, clean):
    """Each ordinal counts the writes of one attempt at one step on one rank."""
    for rank, order, rows, cutoffs in windows:
        seen = {}
        for row in rows:
            attempt, step = row.get("attempt", 0), row["step"]
            ordinal = seen.get((attempt, step), 0)
            seen[attempt, step] = ordinal + 1
            position = {"rank": rank, "attempt": attempt, "step": step}
            metrics = observations({key: row[key] for key in _METRICS if key in row})
            payload = {"metrics": metrics, "attempt_order": order,
                       "superseded": attempt in cutoffs and step >= cutoffs[attempt]}
            if "clipping" in row or "clip_grad_norm" in row:
                update = evidence_clipping.clipping_update(row)
                if update is not None:
                    payload["clipping"] = {"kind": "derived", "result": update.result, "omitted": update.omitted,
                                           "incomplete": update.incomplete}
            if "checkpoint" in row:
                payload["saves"] = [_ev_provenance._checkpoint(note, "save", position)
                                    for note in data_checks.record_saves(row)]
                load = data_checks._load(row)
                if load is not None:
                    payload["load"] = _ev_provenance._checkpoint(load, "load", position)
            if "resume_position" in row:
                payload["resume_position"] = _ev_records.resume_position(row)
            yield access.Item(args["id"], "recorded", None, clean(payload),
                              occurrence={**position, "ordinal": ordinal})


def _stored_attempts(groups):
    for rank, order, rows in groups:
        spans, _ = _ev_records._attempt_timeline(rows)
        by_attempt = {}
        for row in rows:
            by_attempt.setdefault(row.get("attempt", 0), []).append(row)
        for n, span in enumerate(spans):
            restart = _ev_report._resume_keys(by_attempt[span["attempt"]], n == 0)
            yield {**span, **restart, "rank": rank, "attempt_order": order}


def _history_links(source, report, query, reasons, gaps):
    """Check the exact training coordinates. A part's bounds cannot prove a row exists."""
    wanted = {(i["rank"], i["attempt"], i["step"]) for i in report["incidents"]
              if all(type(i[k]) is int for k in ("rank", "attempt", "step"))}
    if not wanted or "attempts" not in report:
        return set(), {}
    issues = []
    found = set()
    for rank, _, rows in _rows(source, report, query, issues):
        for row in rows:
            key = rank, row.get("attempt", 0), row["step"]
            if key in wanted:
                found.add(key)
    gaps.extend({"check": "history", **issue} for issue in issues)
    reasons.extend(dict.fromkeys(issue["reason"] for issue in issues))
    return found, {issue["rank"]: issue["reason"] for issue in issues}


def _findings(source, report, query, name, reasons, gaps, clean):
    args = query.selectors
    rank = report["scope"]["rank"]
    if name == "incidents":
        found, unread = _history_links(source, report, query, reasons, gaps)
    for entry in report["incidents"]:
        position = {k: entry[k] for k in ("rank", "attempt", "step") if type(entry[k]) is int}
        index = entry["index"]
        if name == "guidance":
            payload = {k: entry[k] for k in ("index", "guidance", "guidance_note")}
            payload["next_checks"] = [c for c in report["next_checks"] if c.get("incident") == index]
            kind = "derived"
        else:
            payload = {"incident": {k: v for k, v in entry.items() if k not in ("guidance", "guidance_note")}}
            kind = "recorded" if entry["class"] == "observation" else "judgment"
            if (len(position) == 3 and (entry["rank"], entry["attempt"], entry["step"]) in found
                    and (rank is not None or 0 <= entry["rank"] <= 99999)
                    and any(a["attempt"] == entry["attempt"] and a.get("rank", rank) == entry["rank"]
                            for a in report.get("attempts", ()))):
                snapshot = query.snapshot
                selectors = {"rank": args["rank"]} if "rank" in args else {}
                if rank is None:
                    kind_on_disk, path, _ = source.locate()
                    origin = report_source(source, kind_on_disk, path, report["scope"]["run_id"], entry["rank"])
                    snapshot = access.Snapshot(origin, snapshot.generation)
                    selectors["rank"] = entry["rank"]
                if entry["step"] < 2**63 - 1:
                    selectors["to_step"] = entry["step"] + 1
                payload["history_call"] = {"tool": "get_output", "arguments": {
                    "id": f"history_{snapshot.source[:24]}", "generation": snapshot.version,
                    **selectors, "attempt": entry["attempt"], "from_step": entry["step"]}}
            elif "step" in position:
                if "attempts" not in report:
                    payload["history_unavailable"] = "not_in_saved_evidence"
                elif len(position) != 3:
                    payload["history_unavailable"] = "incomplete_coordinates"
                else:
                    payload["history_unavailable"] = unread.get(entry["rank"], "no_observations")
                if payload["history_unavailable"] not in reasons:
                    reasons.append(payload["history_unavailable"])
        yield access.Item(args["id"], kind, None, clean(payload), occurrence=position)


def investigation(source, report, query, name, reasons, gaps, omissions, clean):
    args = query.selectors
    rank = report["scope"]["rank"]
    if name in ("detectors", "incidents", "guidance") and report["coverage"]["warming_up_or_pending"]:
        reasons.append("warming_up_or_pending")
    if name in ("incidents", "guidance"):
        return _findings(source, report, query, name, reasons, gaps, clean), False
    stored = source.locate()[0] == "store"
    if name in ("history", "clipping_summary") or stored and name in ("attempts", "checkpoints"):
        issues = []
        groups = list(_rows(source, report, query, issues))
        gaps.extend({"check": "history", **issue} for issue in issues)
        reasons.extend(dict.fromkeys(issue["reason"] for issue in issues))
        if issues and not groups:
            return [], True
    if name == "attempts":
        rows = _stored_attempts(groups) if stored else report["attempts"]
        return (access.Item(args["id"], "derived", None, clean({"attempt": row}),
                            occurrence={"rank": row.get("rank", rank), "attempt": row["attempt"]})
                for row in rows if args.get("attempt", row["attempt"]) == row["attempt"]), False
    if name in ("history", "clipping_summary"):
        windows = _windows(groups, query, None if stored else report["attempts"])
        if name == "clipping_summary":
            return list(_clipping(windows, args, reasons)), False
        return _history(windows, args, clean), False
    if name == "detectors":
        evidence = _evidence(source, rank)
        if not evidence.get("kind_checks"):
            reasons.append("kind_checks_not_stated")
            return [], True
        checks = {kind: observations(check, field="check") for kind, check in evidence["kind_checks"].items()}
        payload = {"kind_checks": checks, "coverage": report["coverage"]}
    elif name == "support":
        payload = {section: report[section] for section in _ev_report._CARRIED}
        payload.update(next_checks=report["next_checks"], co_occurring_steps=report["co_occurring_steps"])
        if source.locate()[0] == "evidence":
            evidence = source.document(source.path)
            payload.update({k: evidence[k] for k in ("samples", "compact") if k in evidence})
            if "samples" in payload:
                payload["samples"] = observations(payload["samples"], field="samples")
            marker = evidence.get("compact")
            if isinstance(marker, dict):
                for field in ("steps", "samples", "replica_steps", "replica_not_compared"):
                    stats = marker.get(field)
                    if isinstance(stats, dict) and type(stats.get("omitted")) is int and stats["omitted"] > 0:
                        omissions.append({"reason": "compact", "field": field, "count": stats["omitted"]})
    else:
        facts = report["provenance"]
        if stored:
            facts = _ev_provenance.provenance_summary(
                None, (row for _, _, rows in groups for row in rows), source_kind="store",
                ranks=[number for number, _, _ in groups], unread={issue["rank"] for issue in issues})
        payload = {k: facts[k] for k in ("checkpoints", "resume_position")}
        if stored:
            payload["read_from"] = "stored_parts"
        payload["carried"] = report["checkpoints_and_evaluations"]["carried"]
        for field in ("checkpoints", "resume_position"):
            why = payload[field].get("reason_code")
            if payload[field].get("omitted"):
                omissions.append({"reason": why, "field": field, "count": payload[field]["omitted"]})
            if why and why not in reasons:
                reasons.append(why)
    return [access.Item(args["id"], KINDS[name], None, clean(payload),
                        occurrence={"rank": rank} if rank is not None else {})], False
