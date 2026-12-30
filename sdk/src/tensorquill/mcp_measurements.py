"""Saved measurement discovery and point reads. Rust owns all data selection."""

from __future__ import annotations

import secrets

from .mcp_access import Continuation, Coverage, Item, Position, Query, Snapshot, part, resume
from .mcp_reader import INVALID, TOO_LARGE, UNAVAILABLE
from .mcp_source import ToolError


_CATALOG = {"membership", "scan_complete", "scan_in_progress", "scanned_documents", "scanned_parts",
            "total_parts", "run_id", "spans", "spans_omitted", "setup_state", "setup"}
_POINT = {"id", "rank", "descriptor", "mode", "resolution", "history", "requested", "actual", "status",
          "complete", "thinned", "omitted", "projection_omitted"}
_STALE = "stale_continuation: Rediscover and restart the query."


def _selectors(query, rank):
    args = query.selectors
    if rank is not None:
        if args.setdefault("rank", rank) != rank:
            raise ToolError(INVALID)
    if query.tool == "list_measurements":
        args.setdefault("limit", 10)
        args = {key: value for key, value in args.items() if value is not False}
        if ("attempt" in args and "rank" not in args
                or args.get("recovery") and args.keys() - {"recovery", "limit"}):
            raise ToolError(INVALID)
    else:
        if (args["mode"] != "point" or "step" not in args or {"limit", "buckets", "from_step", "to_step"} & args.keys()
                or "index" in args and "field" in args
                or args.get("resolution") == "latest_scalar" and {"seq", "ordinal", "field", "index"} & args.keys()):
            raise ToolError(INVALID)
        args["generation"] = query.snapshot.generation
    return args


def _descriptor(item, rank):
    keys = []
    if rank is not None and item["rank"] != rank:
        raise ValueError
    if item["reader"] == "record":
        keys = ["rank", "mode", "step", "attempt", "ordinal", "resolution"]
        if item["attachment"] == "scalar":
            keys.append("seq")
        if item["kind"] in ("vector", "matrix"):
            keys.append("index")
        elif (item["kind"] in ("summary", "distribution") or item["family"] == "clipping"
              or item["family"] == "measurement" and item["kind"] in ("sample", "span", "event")):
            if (item["family"], item["name"]) not in (("training", "boundary"), ("system", "device_snapshot")):
                keys.append("field")
    return Item(item["id"], "recorded", item.get("dtype"), {**item, "modes": ["point"] if keys else []},
                selectors=tuple(keys))


def _point(query, page, values):
    args = query.selectors
    resolution = args.get("resolution", "exact")
    if (page["mode"] != "point" or page["rank"] != args["rank"] or page["thinned"]
            or page["id"] != args["id"] or page["resolution"] != resolution
            or page["history"] != ("historical" if "attempt" in args else "resolved")
            or page["descriptor"]["rank"] != args["rank"]
            or resolution == "exact" and page["descriptor"]["id"] != args["id"]):
        raise ValueError
    if len(values) > 1 or not values and page["status"] == "available":
        raise ValueError
    items = []
    for value in values:
        if value.get("reason") == "byte_limit":
            raise ToolError(TOO_LARGE)
        occurrence = {key: value[key] for key in ("attempt", "step", "seq", "ordinal")}
        if (occurrence["attempt"] != page["descriptor"]["attempt"]
                or value["status"] != page["status"]
                or value["status"] == "available" and not {"precision", "value"} <= value.keys()
                or any(occurrence[k] != str(args[k]) for k in occurrence.keys() & args.keys())):
            raise ValueError
        items.append(Item(args["id"], "recorded", value.get("precision"), value,
                          occurrence={"rank": page["rank"], **occurrence}))
    return items


def _coverage(page, descriptors, gaps, omitted, more, reasons):
    """A finished scan may contain refusals, lost samples or unrecorded attempt order."""
    omissions = []
    reasons = list(reasons)
    reasons.extend(gap["reason"] for gap in gaps)

    def omission(reason, count, **scope):
        if count not in (0, "0"):
            omissions.append({**scope, "reason": reason, "count": count})
            reasons.append(reason)

    omission("missing_omitted", omitted)
    for key in ("spans_omitted", "omitted", "projection_omitted"):
        omission(key, page.get(key, 0))
    for descriptor in descriptors:
        status = descriptor["status"]
        reason = descriptor.get("reason")
        if status != "available":
            reasons.append(status)
        if reason:
            reasons.append(reason)
        elif status == "available" and not descriptor["complete"] and not gaps:
            reasons.append("incomplete")
        if descriptor.get("label_omitted"):
            reasons.append("label_omitted")
        scope = {"id": descriptor["id"], "family": descriptor["family"]}
        omission("omitted", descriptor.get("omitted", 0), **scope)
        if descriptor["kind"] == "omission":
            omission(reason or "omitted", descriptor["count"], **scope)
    for span in page.get("spans", ()):
        state = span["order_state"]
        if state != "recorded":
            reasons.append("order_" + state)
        elif type(span.get("order")) is not int or span["order"] < 0:
            reasons.append("order_not_checked")
    status = page.get("status")
    if status and status != "available":
        reasons.append(status)
    if page.get("setup_state", "available") != "available":
        reasons.append("setup_" + page["setup_state"])
    if not reasons and (page.get("complete") is False or (
            page.get("scan_complete") is False and not page["scan_in_progress"])):
        reasons.append("incomplete")
    state = "partial" if reasons else "scanning" if more else "complete"
    return Coverage(state, tuple(dict.fromkeys(reasons)), missing_ranges=tuple(gaps), omissions=tuple(omissions))


def _answer(reader, query, position, raw, fits, clean, reasons):
    token = raw.pop("next_page_token")
    raw.pop("generation")
    page = clean(raw)
    values = page.pop("items")
    gaps = page.pop("missing_ranges")
    omitted = page.pop("missing_omitted")
    if not isinstance(values, list) or not isinstance(gaps, list):
        raise ValueError
    if query.tool == "list_measurements":
        if page.keys() - _CATALOG or page["scan_in_progress"] and not token:
            raise ValueError
        items = [_descriptor(value, query.selectors.get("rank", reader.rank)) for value in values]
    else:
        if token:
            raise ToolError(TOO_LARGE)
        if page.keys() - _POINT:
            raise ValueError
        items = _point(query, page, values)
    following = None
    if token is not None:
        if not isinstance(token, str) or len(token) != 72:
            raise ValueError
        following = Continuation(query, secrets.token_hex(16), Position(page=position.page + 1))
    coverage = _coverage(page, values if query.tool == "list_measurements" else (), gaps, omitted, following, reasons)
    if not items and query.tool == "get_measurement":
        coverage = Coverage("missing", coverage.reasons, missing_ranges=coverage.missing_ranges,
                            omissions=coverage.omissions)
    answer = part(query, coverage, provenance={"reader": "saved", **page},
                  freshness={"state": "snapshot", "generation": query.snapshot.version}, fits=fits,
                  items=items, position=position, following=following)
    if following:
        if len(reader.tokens) >= 32:
            del reader.tokens[next(iter(reader.tokens))]
        reader.tokens[following.handle] = (following, token, coverage.reasons)
    return answer


def _read(reader, tool, arguments, fits, clean):
    snapshot = Snapshot(reader.source, reader.generation or "pending")
    position = Position()
    reasons = ()
    if "cursor" in arguments:
        cursor = arguments["cursor"]
        held = reader.tokens.get(cursor) if isinstance(cursor, str) else None
        position = resume(snapshot, held[0] if held else None, fits, tool, arguments)
        record, token, reasons = held
        query = record.query
        selectors = _selectors(query, reader.rank) | {"page_token": token}
    else:
        query = Query(tool, snapshot, arguments)
        selectors = _selectors(query, reader.rank)
    try:
        raw = reader.request(tool, selectors)
    except ToolError as error:
        if str(error).startswith("stale_selection:"):
            reader.tokens.clear()
            reader.generation = None
            if position.page:
                raise ToolError(_STALE) from None
        raise
    observed = Snapshot(reader.source, raw["generation"])
    if observed != snapshot:
        reader.tokens.clear()
        reader.generation = observed.generation
        if position.page:
            raise ToolError(_STALE)
        if tool == "get_measurement":
            raise ToolError("stale_selection: Rediscover this source and generation.")
        query = Query(tool, observed, arguments)
    return _answer(reader, query, position, raw, fits, clean, reasons)


def _measurements(source, tool, arguments, fits, clean):
    reader = source.reader
    if reader is None:
        raise ToolError(_STALE if "cursor" in arguments else UNAVAILABLE)
    with reader.lock:
        try:
            return _read(reader, tool, arguments, fits, clean)
        except (ValueError, TypeError, KeyError, AttributeError):
            raise ToolError(UNAVAILABLE) from None


def list_measurements(source, arguments, fits, clean):
    return _measurements(source, "list_measurements", arguments, fits, clean)


def get_measurement(source, arguments, fits, clean):
    return _measurements(source, "get_measurement", arguments, fits, clean)
