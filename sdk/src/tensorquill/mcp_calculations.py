"""Expose the shared measurement reader's derived results without recomputing them."""

from __future__ import annotations

import re

from .mcp_access import CALCULATION, FORECAST, Coverage, Item, Snapshot, STALE_SELECTION
from .mcp_paging import Page
from .mcp_reader import INVALID
from .mcp_source import ToolError


_FAMILIES = ("host", "device", "phases", "batches", "work_rates", "clipping", "optimizer",
             "model", "probes", "experts", "replicas", "recovery")
_CATALOG = {"calculation_reads", "calculations", "membership", "scan_complete", "scan_in_progress", "scanned_documents",
            "scanned_parts", "total_parts", "run_id", "spans", "spans_omitted", "setup_state", "setup"}
_RESULT = {"calculation", "rank", "attempt", "history", "status", "reason", "complete"}


def selectors(query, rank):
    args = query.selectors
    if rank is not None and args.setdefault("rank", rank) != rank:
        raise ToolError(INVALID)
    if "attempt" in args and "rank" not in args:
        raise ToolError(INVALID)
    if query.tool == "get_output":
        family = args.pop("id").removeprefix(CALCULATION)
        if family not in _FAMILIES or ("from_step" in args and "to_step" in args
                                      and args["from_step"] > args["to_step"]):
            raise ToolError(INVALID)
        args.update(calculation=family, generation=query.snapshot.generation)
    args["fragments"] = True
    return args


def _descriptor(value):
    name = value["id"]
    if (name not in _FAMILIES or value["kind"] != "derived"
            or value["status"] not in ("available", "unavailable") or type(value["complete"]) is not bool):
        raise ValueError
    selectors = ("rank", "attempt", "from_step", "to_step", "limit")
    return Item(CALCULATION + name, "derived", None, {**value, "name": name},
                selectors=selectors + FORECAST if name == "work_rates" else selectors)


def _position(value, args):
    rank = value["rank"]
    if type(rank) is not int or not 0 <= rank <= 99999 or rank != args.get("rank", rank):
        raise ValueError
    if "attempt" in args and value["attempt"] != str(args["attempt"]):
        raise ValueError
    for key in ("attempt", "step", "ordinal"):
        if key == "ordinal" and value[key] is None:
            continue
        if not isinstance(value[key], str) or str(int(value[key])) != value[key]:
            raise ValueError


def _source_omissions(value):
    gaps = value.get("source_omissions", [])
    if not isinstance(gaps, list):
        raise ValueError
    if not gaps:
        return
    fields = ("id", "rank", "attempt", "step")
    support = {tuple(ref[k] for k in fields) for ref in value["inputs"]}
    for gap in gaps:
        if (gap.keys() != {*fields, "reason", "count"} or type(gap["rank"]) is not int
                or tuple(gap[k] for k in fields) not in support or not isinstance(gap["reason"], str)
                or not gap["reason"]):
            raise ValueError
        count = gap["count"]
        if count is not None:
            if isinstance(count, str) and re.fullmatch("[1-9][0-9]{0,19}", count):
                count = int(count)
            if type(count) is not int or not 0 < count < 2**64:
                raise ValueError
        yield gap


def _result(value, args):
    _position(value, args)
    if (value["kind"] != "derived" or value["status"] not in ("available", "partial", "unavailable")
            or not isinstance(value["type"], str) or not isinstance(value["units"], dict)
            or not isinstance(value["inputs"], list)):
        raise ValueError
    if value["status"] == "unavailable":
        if value["value"] is not None or not value["reason"]:
            raise ValueError
    elif not isinstance(value["value"], dict):
        raise ValueError
    elif value["type"] == "work_rates":
        forecast = value["value"].get("forecast")
        if "remaining" in args:
            if (not isinstance(forecast, dict) or forecast.get("work_unit") != args["work_unit"]
                    or forecast.get("remaining") != str(args["remaining"]) or forecast.get("assume_stable") is not True):
                raise ValueError
            seconds = forecast["seconds"]
            if forecast["status"] == "conditional":
                if type(seconds) not in (int, float) or not 0 <= seconds < float("inf") or forecast["reason"] is not None:
                    raise ValueError
            elif forecast["status"] != "unavailable" or seconds is not None or not forecast["reason"]:
                raise ValueError
        elif forecast is not None:
            raise ValueError
    # Input references can be attached later than the step being measured.
    recovery = args["calculation"] == "recovery" and value["type"] == "recovery_component"
    parent = value["value"].get("parent") if recovery and value["value"] else None
    for ref in value["inputs"]:
        if recovery:
            _position(ref, {})
            owner = ref["rank"], ref["attempt"]
            if owner != (value["rank"], value["attempt"]) and (
                    not isinstance(parent, dict) or type(parent["rank"]) is not int
                    or value["value"]["kind"] != "load" or owner != (parent["rank"], parent["attempt"])):
                raise ValueError
        else:
            _position(ref, args)
        if not re.fullmatch("[0-9a-f]{64}", ref["id"]):
            raise ValueError
    step = int(value["step"])
    if ("from_step" in args and step < args["from_step"]
            or "to_step" in args and step >= args["to_step"]):
        raise ValueError
    return Item(CALCULATION + args["calculation"], "derived", None, value,
                occurrence={k: value[k] for k in ("rank", "attempt", "step", "ordinal")})


def fetch(reader, query, token, clean):
    args = selectors(query, reader.rank)
    listing = query.tool == "list_outputs"
    op = "list_measurements" if listing else "get_measurement"
    raw = reader.request(op, args if token is None else {**args, "page_token": token})
    snapshot = Snapshot(reader.source, raw.pop("generation"))
    if snapshot != query.snapshot and (not listing or token is not None):
        raise ToolError(STALE_SELECTION)
    following = raw.pop("next_page_token")
    if following is not None and not re.fullmatch("[a-zA-Z0-9_-]{1,256}", following):
        raise ValueError
    page = clean(raw)
    values = page.pop("items")
    gaps = page.pop("missing_ranges")
    omitted = page.pop("missing_omitted")
    if (not isinstance(values, list) or not isinstance(gaps, list)
            or len(values) > args.get("limit", 100 if listing else 256)):
        raise ValueError
    if listing:
        if (page.keys() - _CATALOG or page["calculations"] is not True
                or page["scan_in_progress"] and not following):
            raise ValueError
        items = [_descriptor(value) for value in values]
        complete = page["scan_complete"]
    else:
        historical = "attempt" in args or args["calculation"] == "recovery"
        if (page.keys() != _RESULT or page["calculation"] != args["calculation"]
                or page["rank"] is not None and type(page["rank"]) is not int
                or page["status"] == "available" and not values
                or page["rank"] != args.get("rank")
                or page["attempt"] != (str(args["attempt"]) if "attempt" in args else None)
                or page["history"] != ("historical" if historical else "resolved")
                or page["status"] not in ("available", "scanning", "unavailable", "no_sample")
                or page["status"] == "scanning" and (not following or values)):
            raise ValueError
        items = [_result(value, args) for value in values]
        complete = page["complete"]

    if type(complete) is not bool:
        raise ValueError
    reasons = [gap["reason"] for gap in gaps]
    for value in values:
        if value["status"] != "available" or value.get("reason"):
            reasons.append(value.get("reason") or value["status"])
        if value.get("complete") is False:
            reasons.append("incomplete")
    if not listing and (page["reason"] or page["status"] in ("unavailable", "no_sample")):
        reasons.append(page["reason"] or page["status"])
    if not following and not complete and not reasons:
        reasons.append("incomplete")
    skipped = reader.capture.skipped if reader.capture else 0
    omissions = [] if listing else [gap for value in values for gap in _source_omissions(value)]
    reasons.extend(gap["reason"] for gap in omissions)
    for reason, count in (("missing_omitted", omitted), ("lines_left_out", skipped)):
        if count not in (0, "0"):
            omissions.append({"reason": reason, "count": count})
            reasons.append(reason)
    state = "partial" if reasons else "scanning" if following else "complete"
    if not listing and not items and not following and reasons:
        state = "missing"
    coverage = Coverage(state, tuple(dict.fromkeys(reasons)), missing_ranges=tuple(gaps), omissions=tuple(omissions))
    reader.generation = snapshot.generation
    origin = "capture" if reader.capture else "live" if getattr(reader, "live", False) else "saved"
    return Page(snapshot, coverage, {"reader": origin, **page},
                {"state": "snapshot", "generation": snapshot.version}, items, following,
                cumulative_omissions=("missing_omitted", "lines_left_out"))
