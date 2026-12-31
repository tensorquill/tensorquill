"""Saved measurement discovery, point reads and exact rows. Rust owns all data selection."""

from __future__ import annotations

import re

from .jsontext import loads
from .mcp_access import Coverage, Item, Query, Snapshot, STALE_SELECTION, _STALE
from .mcp_paging import Page, for_source
from .mcp_reader import INVALID, TOO_LARGE, UNAVAILABLE
from .mcp_source import ToolError


_CATALOG = {"membership", "scan_complete", "scan_in_progress", "scanned_documents", "scanned_parts",
            "total_parts", "run_id", "spans", "spans_omitted", "setup_state", "setup"}
_PROJECTION = {"id", "rank", "descriptor", "mode", "resolution", "history", "requested", "actual", "status",
          "complete", "thinned", "omitted", "projection_omitted"}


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
        if "buckets" in args or "index" in args and "field" in args:
            raise ToolError(INVALID)
        if args["mode"] == "point":
            if ("step" not in args or {"limit", "from_step", "to_step"} & args.keys()
                    or args.get("resolution") == "latest_scalar" and {"seq", "ordinal", "field", "index"} & args.keys()):
                raise ToolError(INVALID)
        elif (args["mode"] != "rows" or "step" in args or args.get("resolution") == "latest_scalar"
              or "from_step" in args and "to_step" in args and args["from_step"] > args["to_step"]):
            raise ToolError(INVALID)
        args["generation"] = query.snapshot.generation
    args["fragments"] = True
    return args


def _descriptor(item, rank):
    keys = []
    if rank is not None and item["rank"] != rank:
        raise ValueError
    if item["reader"] == "record":
        keys = ["rank", "mode", "step", "from_step", "to_step", "limit", "attempt", "ordinal", "resolution"]
        if item["attachment"] == "scalar":
            keys.append("seq")
        if item["kind"] in ("vector", "matrix"):
            keys.append("index")
        elif (item["kind"] in ("summary", "distribution") or item["family"] == "clipping"
              or item["family"] == "measurement" and item["kind"] in ("sample", "span", "event")):
            if (item["family"], item["name"]) not in (("training", "boundary"), ("system", "device_snapshot")):
                keys.append("field")
    return Item(item["id"], "recorded", item.get("dtype"), {**item, "modes": ["point", "rows"] if keys else []},
                selectors=tuple(keys))


def _samples(query, page, values):
    args = query.selectors
    resolution = args.get("resolution", "exact")
    if (page["mode"] != args["mode"] or page["rank"] != args["rank"] or page["thinned"]
            or page["id"] != args["id"] or page["resolution"] != resolution
            or page["history"] != ("historical" if "attempt" in args else "resolved")
            or page["descriptor"]["rank"] != args["rank"]
            or resolution == "exact" and page["descriptor"]["id"] != args["id"]):
        raise ValueError
    point = args["mode"] == "point"
    if len(values) > (1 if point else args.get("limit", 256)) or not values and page["status"] == "available":
        raise ValueError
    items = []
    for value in values:
        if value.get("reason") == "byte_limit" and value.get("projection_omitted"):
            raise ToolError(TOO_LARGE)
        occurrence = {key: value[key] for key in ("attempt", "step", "seq", "ordinal")}
        if (occurrence["attempt"] != page["descriptor"]["attempt"]
                or point and value["status"] != page["status"]
                or "from_step" in args and int(value["step"]) < args["from_step"]
                or "to_step" in args and int(value["step"]) >= args["to_step"]
                or value["status"] == "available" and not {"precision", "value"} <= value.keys()
                or any(occurrence[k] != str(args[k]) for k in occurrence.keys() & args.keys())):
            raise ValueError
        items.append(Item(args["id"], "recorded", value.get("precision"), value,
                          occurrence={"rank": page["rank"], **occurrence}))
    return items


def _coverage(page, values, gaps, omitted, more, skipped):
    """A finished scan may contain refusals, lost samples or unrecorded attempt order."""
    omissions = []
    reasons = [gap["reason"] for gap in gaps]

    def omission(reason, count, **scope):
        if count not in (0, "0"):
            omissions.append({**scope, "reason": reason, "count": count})
            reasons.append(reason)

    omission("missing_omitted", omitted)
    omission("lines_left_out", skipped)
    for key in ("spans_omitted", "omitted", "projection_omitted"):
        # Empty, unfinished point scans have no projection count yet.
        if not (key == "omitted" and page.get("status") == "scanning" and page[key] is None):
            omission(key, page.get(key, 0))
    projection = "mode" in page
    if projection:
        reasons.extend(value["status"] for value in values if value["status"] != "available")
    descriptors = (page["descriptor"],) if projection else values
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
        if projection:
            # Projection totals are already scoped to this page.
            continue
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
    empty_range = page.get("mode") == "rows" and status == "no_sample" and not values
    if status and status not in ("available", "scanning") and not empty_range:
        reasons.append(status)
    if page.get("setup_state", "available") != "available":
        reasons.append("setup_" + page["setup_state"])
    if not reasons and (page.get("complete") is False and not more or (
            page.get("scan_complete") is False and not page["scan_in_progress"])):
        reasons.append("incomplete")
    state = "partial" if reasons else "scanning" if more else "complete"
    if projection and not values and not more and not empty_range:
        state = "missing"
    return Coverage(state, tuple(dict.fromkeys(reasons)), missing_ranges=tuple(gaps), omissions=tuple(omissions))


def _assembled(reader, selectors, generation, fragment):
    """Read a single exact JSON projection before sanitizing or emitting any of it."""
    data = bytearray()
    identity = fragment["identity"]
    total = fragment["total"]
    if not re.fullmatch("[a-f0-9]{64}", identity) or type(total) is not int:
        raise ValueError
    if total > 8 * 1024 * 1024:
        raise ToolError(TOO_LARGE)
    while True:
        if (fragment.keys() != {"identity", "offset", "total", "text", "next_token"}
                or fragment["identity"] != identity or type(fragment["total"]) is not int or fragment["total"] != total
                or type(fragment["offset"]) is not int or fragment["offset"] != len(data) or not fragment["text"]):
            raise ValueError
        data.extend(fragment["text"].encode())
        token = fragment["next_token"]
        if token is None:
            if len(data) != total:
                raise ValueError
            return loads(data)
        if len(data) >= total or not re.fullmatch("[a-f0-9]{1,512}", token):
            raise ValueError
        reply = reader.request("get_measurement", selectors | {"fragment_token": token})
        if reply.keys() != {"generation", "fragment"}:
            raise ValueError
        if reply["generation"] != generation:
            raise ToolError(STALE_SELECTION)
        fragment = reply["fragment"]


def _fetch(reader, query, token, clean):
    selectors = _selectors(query, reader.rank)
    raw = reader.request(query.tool, selectors if token is None else selectors | {"page_token": token})
    snapshot = Snapshot(reader.source, raw.pop("generation"))
    listing = query.tool == "list_measurements"
    if snapshot != query.snapshot and (not listing or token is not None):
        raise ToolError(STALE_SELECTION)
    reader.generation = snapshot.generation
    following = raw.pop("next_page_token")
    if following is not None and not re.fullmatch("[a-f0-9]{72}" if listing else "[a-f0-9]{66,512}", following):
        raise ValueError
    if "fragment" in raw:
        if listing or raw["items"] != []:
            raise ValueError
        raw["items"] = [_assembled(reader, selectors, snapshot.generation, raw.pop("fragment"))]
    page = clean(raw)
    values = page.pop("items")
    gaps = page.pop("missing_ranges")
    omitted = page.pop("missing_omitted")
    if not isinstance(values, list) or not isinstance(gaps, list):
        raise ValueError
    if listing:
        if page.keys() - _CATALOG or page["scan_in_progress"] and not following:
            raise ValueError
        items = [_descriptor(value, query.selectors.get("rank", reader.rank)) for value in values]
    else:
        if page.keys() - _PROJECTION or page["status"] == "scanning" and (not following or values):
            raise ValueError
        items = _samples(query, page, values)
    skipped = reader.capture.skipped if reader.capture else 0
    coverage = _coverage(page, values, gaps, omitted, following, skipped)
    provenance = {"reader": "capture", "lines_left_out": skipped} if reader.capture else {"reader": "saved"}
    return Page(snapshot, coverage, {**provenance, **page},
                {"state": "snapshot", "generation": snapshot.version}, items, following,
                cumulative_omissions=("missing_omitted", "lines_left_out"))


def _refresh(source, reader, tool, arguments):
    capture = reader.capture
    if not capture or capture.current():
        return
    capture.stamps = reader.generation = reader.rank = None
    for_source(source).clear(source=reader.source)
    if "cursor" in arguments:
        raise ToolError(_STALE)
    if tool != "list_measurements":
        raise ToolError(STALE_SELECTION)
    _selectors(Query(tool, Snapshot(reader.source, "pending"), arguments), None)
    try:
        capture.upload(reader)
    except (ValueError, RuntimeError, OSError, TypeError, KeyError):
        raise ToolError(UNAVAILABLE) from None


def _measurements(source, tool, arguments, fits, clean):
    reader = source.reader
    if reader is None:
        raise ToolError(_STALE if "cursor" in arguments else UNAVAILABLE)

    def fetch(query, token):
        try:
            return _fetch(reader, query, token, clean)
        except ToolError as error:
            if str(error).startswith("stale_selection:"):
                reader.generation = None
                raise ToolError(STALE_SELECTION) from None
            raise
        except (ValueError, TypeError, KeyError, AttributeError):
            raise ToolError(UNAVAILABLE) from None

    with reader.lock:
        for_source(source).check_call(tool, arguments)
        _refresh(source, reader, tool, arguments)
        snapshot = Snapshot(reader.source, reader.generation or "pending")
        answer = for_source(source).read(snapshot, tool, arguments, fits, fetch)
        if reader.capture and not reader.capture.current():
            for_source(source).clear(source=reader.source)
            reader.generation = None
            raise ToolError(_STALE if "cursor" in arguments else STALE_SELECTION)
        return answer


def list_measurements(source, arguments, fits, clean):
    return _measurements(source, "list_measurements", arguments, fits, clean)


def get_measurement(source, arguments, fits, clean):
    return _measurements(source, "get_measurement", arguments, fits, clean)


def _scalar_pages(reader, tool, selectors):
    """Legacy summaries consume every matching observation before choosing display points."""
    token = None
    while True:
        query = Query(tool, Snapshot(reader.source, reader.generation or "pending"), selectors)
        page = _fetch(reader, query, token, lambda value: value)
        if page.coverage.status not in ("complete", "scanning"):
            raise ToolError(UNAVAILABLE)
        yield from page.items
        token = page.token
        if token is None:
            return


def scalar_window(source, name, origin, start, end, attempt):
    """Training-attached capture scalars only. Legacy bounds include the last step."""
    reader = getattr(source, "reader", None)
    if reader is None or not reader.capture or str(reader.capture.path) != origin["records"]:
        return None
    scope = {"rank": origin["rank"]}
    if attempt is not None:
        scope["attempt"] = attempt
    catalog = {**scope, "q": name, "limit": 100}
    bounds = {}
    if start is not None:
        bounds["from_step"] = start
    if end is not None and end != 2**63 - 1:
        bounds["to_step"] = end + 1
    try:
        with reader.lock:
            stamp = source._capture_stamp(reader.capture.path)
            _refresh(source, reader, "list_measurements", catalog)
            if not reader.capture.matches(stamp) or reader.capture.skipped:
                return None
            matches = [d.payload for d in _scalar_pages(reader, "list_measurements", catalog)
                       if d.payload["family"] == "scalar" and d.payload["name"] == name]
            if (not matches or any(d["attachment"] != "training" for d in matches)
                    or len({d["attempt"] for d in matches}) != len(matches)):
                return None
            recorded = {"first_step": min(int(d["first"]["step"]) for d in matches),
                        "last_step": max(int(d["last"]["step"]) for d in matches),
                        "steps": sum(int(d["count"]) for d in matches)}
            rows = []
            for descriptor in matches:
                selectors = {**scope, **bounds, "mode": "rows", "id": descriptor["id"],
                             "generation": Snapshot(reader.source, reader.generation).version}
                for item in _scalar_pages(reader, "get_measurement", selectors):
                    value = item.payload["value"]
                    if type(value) not in (int, float):
                        return None
                    rows.append((int(item.occurrence["step"]), {"value": value}))
            if rows and reader.capture.current():
                rows.sort(key=lambda row: row[0])
                return rows, recorded
    except (ToolError, ValueError, TypeError, KeyError, AttributeError, OverflowError, OSError, RuntimeError):
        return None
