"""Saved measurement discovery, exact reads, overview buckets and expert tiles. Rust owns all data selection."""

from __future__ import annotations

import re

from . import mcp_calculations
from .jsontext import loads
from .mcp_access import Coverage, Item, Query, Snapshot, STALE_SELECTION, _STALE
from .mcp_paging import Page, for_source
from .mcp_reader import INVALID, TOO_LARGE, UNAVAILABLE
from .mcp_source import ToolError


_CATALOG = {"membership", "scan_complete", "scan_in_progress", "scanned_documents", "scanned_parts",
            "total_parts", "run_id", "spans", "spans_omitted", "setup_state", "setup", "calculation_reads"}
_PROJECTION = {"id", "rank", "descriptor", "mode", "resolution", "history", "requested", "actual", "status",
               "complete", "thinned", "omitted", "projection_omitted"}
_OVERVIEW = {"requested_buckets", "effective_buckets", "support_gap"}
_TILE = {"total_experts", "expert_from", "expert_to"}
_EXACT_ONLY = {("training", "boundary"), ("system", "device_snapshot"), ("router", "moe_source")}
_EXACT_ONLY.update(("diagnostic", name) for name in ("passes", "expert_parameters", "evaluation", "integrity", "numerical_context"))
_NO_OVERVIEW = _EXACT_ONLY | {("training", "weights_unchanged")}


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
        mode = args["mode"]
        if ("buckets" in args and mode != "overview" or "limit" in args and mode == "overview"
                or "index" in args and "field" in args or mode == "tile" and {"field", "index"} & args.keys()):
            raise ToolError(INVALID)
        if mode == "point":
            if ("step" not in args or {"limit", "from_step", "to_step"} & args.keys()
                    or args.get("resolution") == "latest_scalar" and {"seq", "ordinal", "field", "index"} & args.keys()):
                raise ToolError(INVALID)
        elif ("step" in args or args.get("resolution") == "latest_scalar"
              or "from_step" in args and "to_step" in args and args["from_step"] > args["to_step"]):
            raise ToolError(INVALID)
        args["generation"] = query.snapshot.generation
    args["fragments"] = True
    return args


def _tile_width(item):
    shape = item.get("shape")
    if (item["status"] == "available" and isinstance(shape, list)
            and all(type(n) is int and n > 0 for n in shape)):
        if (item["kind"] == "vector" and item["family"] in ("measurement", "router")
                and item.get("axes") == ["expert"] and len(shape) == 1):
            return 1
        if (item["kind"] == "matrix" and item["family"] == "measurement" and item.get("source") == "routing"
                and item.get("population") == "assignments" and item.get("axes") == ["expert", "field"]
                and len(shape) == 2):
            return shape[1]
    return None


def _descriptor(item, rank):
    keys = []
    modes = []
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
            if (item["family"], item["name"]) not in _EXACT_ONLY:
                keys.append("field")
        modes = ["point", "rows"]
        if (item["family"], item["name"]) not in _NO_OVERVIEW:
            keys.append("buckets")
            modes.append("overview")
        if _tile_width(item) is not None:
            modes.append("tile")
    return Item(item["id"], "recorded", item.get("dtype"), {**item, "modes": modes},
                selectors=tuple(keys))


def _decimal(text):
    if not isinstance(text, str) or not re.fullmatch("-?[0-9]{1,20}", text):
        raise ValueError
    return int(text)


def _drill_down(args, start, end, position=None):
    """Exact rows retain every occurrence. An open upper bound includes the last signed step."""
    if not -(2**63) <= start < end <= 2**63:
        raise ValueError
    selection = {k: v for k, v in args.items() if k not in ("buckets", "from_step", "to_step")}
    selection.update(mode="rows", from_step=start)
    if end < 2**63:
        selection["to_step"] = end
    if position:
        for key in ("seq", "ordinal"):
            if position[key] is not None:
                selection[key] = _decimal(position[key])
                if not 0 <= selection[key] < 2**63:
                    raise ValueError
    return {"tool": "get_measurement", "arguments": selection}


def _interval(extent):
    start, end = _decimal(extent["from_step"]), _decimal(extent["to_step"])
    if not -(2**63) <= start < end <= 2**63:
        raise ValueError
    return start, end


def _buckets(args, page, values):
    descriptor = page["descriptor"]
    requested = page["requested_buckets"]
    if (type(requested) is not int or requested != args.get("buckets", 1024)
            or (descriptor["family"], descriptor["name"]) in _NO_OVERVIEW):
        raise ValueError
    if page["status"] == "scanning":
        return []
    effective = page["effective_buckets"]
    if type(effective) is not int or not 1 <= effective <= requested or len(values) > effective:
        raise ValueError
    scope = {"rank": page["rank"], "attempt": descriptor["attempt"]}
    previous = args.get("from_step", -(2**63))
    items = []
    for bucket in values:
        start, end = _interval(bucket["range"])
        lo, hi = _interval(bucket["actual"])
        counts = [n if type(n) is int else _decimal(n) for n in
                  (bucket["count"], bucket["masked"], bucket["nan"], bucket["posinf"], bucket["neginf"])]
        if any(n < 0 for n in counts):
            raise ValueError
        count, missing = counts[0], sum(counts[1:])
        if (not previous <= start <= lo < hi <= end <= args.get("to_step", 2**63)
                or count < 1 or not 0 <= missing <= count):
            raise ValueError
        for extreme in (bucket["min"], bucket["max"]):
            if (extreme is None) != (missing == count):
                raise ValueError
            if extreme is not None and (not lo <= _decimal(extreme["step"]) < hi
                                        or not {"value", "precision"} <= extreme.keys()
                                        or any(extreme[k] != str(args[k]) for k in ("seq", "ordinal") if k in args)):
                raise ValueError
        items.append(Item(args["id"], "derived", None, {**bucket, "drill_down": _drill_down(args, start, end)},
                          occurrence=scope))
        previous = end
    return items


def _band(page, following):
    descriptor = page["descriptor"]
    width = _tile_width(descriptor)
    start, end, total = page["expert_from"], page["expert_to"], page["total_experts"]
    if (width is None or type(total) is not int or total != descriptor["shape"][0]
            or type(start) is not int or type(end) is not int or not 0 <= start < end <= total
            or end - start > 128 or end < total and not following):
        raise ValueError
    return (end - start) * width


def _samples(query, page, values, following):
    args = query.selectors
    resolution = args.get("resolution", "exact")
    mode = args["mode"]
    extra = _OVERVIEW if mode == "overview" else _TILE if mode == "tile" else set()
    if (page.keys() - _PROJECTION - extra or page["mode"] != mode or page["rank"] != args["rank"]
            or mode != "overview" and page["thinned"]
            or "attempt" in args and page["descriptor"]["attempt"] != str(args["attempt"])
            or page["id"] != args["id"] or page["resolution"] != resolution
            or page["history"] != ("historical" if "attempt" in args else "resolved")
            or page["descriptor"]["rank"] != args["rank"]
            or resolution == "exact" and page["descriptor"]["id"] != args["id"]):
        raise ValueError
    if not values and page["status"] == "available":
        raise ValueError
    if mode == "overview":
        if bool(following) != (page["status"] == "scanning"):
            raise ValueError
        return _buckets(args, page, values)
    cells = _band(page, following) if mode == "tile" else None
    point = mode == "point"
    if len(values) > (1 if point else args.get("limit", 256)):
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
        if page["descriptor"]["family"] == "diagnostic" and value["status"] == "available":
            from . import evidence_diagnostics as _ev_diagnostics

            name = page["descriptor"]["name"]
            try:
                valid = ((name == "evaluation") == (value["seq"] is not None)
                         and _ev_diagnostics.checked_measurement(name, value["value"], int(value["step"])))
            except (ValueError, TypeError, AttributeError, KeyError, OverflowError):
                valid = False
            if not valid:
                value.clear()
                value.update(occurrence, status="unreadable", reason="invalid")
                page["complete"] = False
                if point:
                    page["status"] = "unreadable"
        if cells is not None:
            if value["status"] == "available":
                data, mask = value["value"], value.get("mask")
                if (not isinstance(data, list) or len(data) != cells
                        or (mask is not None or page["descriptor"]["family"] == "measurement")
                        and (not isinstance(mask, list) or len(mask) != cells
                             or any(flag is not (x is not None) for flag, x in zip(mask, data)))):
                    raise ValueError
            step = _decimal(value["step"])
            value = {**value, "drill_down": _drill_down(args, step, step + 1, occurrence)}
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
        # Empty, unfinished point and overview scans have no projection count yet.
        if not (key == "omitted" and page.get("status") == "scanning" and page[key] is None):
            omission(key, page.get(key, 0))
    projection = "mode" in page
    if page.get("mode") == "overview":
        if page["support_gap"] is not None:
            reasons.append(page["support_gap"]["status"])
            if page["support_gap"].get("reason"):
                reasons.append(page["support_gap"]["reason"])
    elif projection:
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
    empty_range = page.get("mode") in ("rows", "tile", "overview") and status == "no_sample" and not values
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
        if listing or selectors["mode"] in ("tile", "overview") or raw["items"] != []:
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
        if page["status"] == "scanning" and (not following or values):
            raise ValueError
        items = _samples(query, page, values, following)
    skipped = reader.capture.skipped if reader.capture else 0
    coverage = _coverage(page, values, gaps, omitted, following, skipped)
    provenance = {"reader": "capture", "lines_left_out": skipped} if reader.capture else {
        "reader": "live" if getattr(reader, "live", False) else "saved"}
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
    if tool not in ("list_measurements", "list_outputs"):
        raise ToolError(STALE_SELECTION)
    validate = mcp_calculations.selectors if tool == "list_outputs" else _selectors
    validate(Query(tool, Snapshot(reader.source, "pending"), arguments), None)
    try:
        capture.upload(reader)
    except (ValueError, RuntimeError, OSError, TypeError, KeyError):
        raise ToolError(UNAVAILABLE) from None


def _measurements(source, tool, arguments, fits, clean):
    if getattr(source, "live", None) is not None:
        from . import mcp_live

        with mcp_live.connected(source, arguments) as reader:
            return _read(source, reader, tool, arguments, fits, clean)
    return _read(source, source.reader, tool, arguments, fits, clean)


def _read(source, reader, tool, arguments, fits, clean):
    if reader is None:
        raise ToolError(_STALE if "cursor" in arguments else UNAVAILABLE)

    def fetch(query, token):
        try:
            if tool in ("list_outputs", "get_output"):
                return mcp_calculations.fetch(reader, query, token, clean)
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
