"""Exact projections of a saved report and configured run comparison.

Discovery and reading use the same rank selection. The report reader owns
judgment, freshness, gaps and setup history. Scalar values come only from
the very capture used to make its evaluation timeline.
"""

from __future__ import annotations

import hashlib
import json
import stat
from itertools import islice

from . import evidence_report as _ev_report
from . import evidence_report_store as _ev_store
from . import mcp_access as _access
from . import compare, manifest, mcp_summary, runs_find, sink
from .identity import is_scalar_record
from .mcp_access import Coverage, Item, Snapshot
from .mcp_paging import Page, for_source
from .mcp_observations import observations, private_name
from . import mcp_outputs_evidence as _investigation
from .mcp_source import ToolError, _judged_rank


_KINDS = {
    "progress": "judgment", "setup": "recorded", "provenance": "recorded",
    "config": "recorded", "evaluations": "recorded", "comparison": "derived",
    "comparison_setup_config": "derived", **_investigation.KINDS,
}
_SETUP = ("identity", "versions", "hardware", "automatic_seeds", "numerical_settings", "setup_provenance")
_WINDOW = ("attempt", "from_step", "to_step")
_STALE = _access.STALE_SELECTION


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _pair(source, run_id):
    """Never choose two out of a larger set. Only compare_runs takes a run selector."""
    try:
        folder = source.runs_folder()
        runs = runs_find.discover_runs(folder)
        ids = sorted(run["run_id"] for run in runs)
        if len(ids) < 2:
            return (), "insufficient_runs", None
        if len(ids) != 2 or ids[0] == ids[1]:
            return (), "choose_runs_with_compare_runs", None
        if run_id in ids:
            ids.sort(key=lambda name: name != run_id)
        elif source.runs_path is None:
            return (), "run_not_in_comparison", None
        versions = {p.name: _ev_report._stamp(p) for p in folder.iterdir()
                    if p.name.endswith((sink.RECORDS_SUFFIX, sink.GZIP_SUFFIX, sink.END_SUFFIX, sink.STOP_SUFFIX,
                                        manifest.MANIFEST_SUFFIX, manifest.RANK_SETTINGS_SUFFIX))}
        stores = {r["run_id"]: _ev_store._store_stamps(r["path"]) for r in runs if r["source"] == "store"}
        return tuple(ids), None, _digest([versions, stores])
    except (OSError, ValueError, RuntimeError, ToolError):
        return (), "runs_unavailable", None


def _report(source, selected):
    kind, path, own = source.locate()
    rank = selected if selected is not None else own
    if kind == "evidence":
        document = source.document(path)
        if rank is not None and _judged_rank(document) != rank:
            raise ToolError(_access._INVALID)
    observed = {}
    report = mcp_summary._sealed(source, rank, observed=observed)
    if report["snapshot"]["concurrent_modification_detected"]:
        raise ToolError(_STALE)
    if kind == "store":
        version = observed

        def current():
            return observed == _ev_store._store_stamps(path)
    else:
        held = source._kept.get(("summary", kind, str(path), rank))
        if held is None or held[1] is not report:
            raise ToolError(_STALE)
        inputs = held[0]
        if kind == "evidence" and getattr(source._kept["document", path][0], "digest", None) != inputs[path]:
            raise ToolError(_STALE)
        files = sorted((str(p), str(proof), inputs.versions[p].version if p in inputs.versions else None)
                       for p, proof in inputs.items())
        version = [files, inputs.peers, inputs.writers, inputs.settings]

        def current():
            return inputs.current(source, path)

    run = report["scope"]["run_id"]
    pair = _pair(source, run)
    origin = _investigation.report_source(source, kind, path, run, rank)
    # Use the reader's inputs. Both the seal and explanations of status
    # age can change with the clock while the stored evidence stays fixed.
    snapshot = Snapshot(origin, _digest([version, pair]))

    def verify(comparing):
        if (not current() or source.locate() != (kind, path, own)
                or comparing and _pair(source, run) != pair):
            raise ToolError(_STALE)

    return snapshot, report, pair, verify


def _evaluations(source, report, query, clean):
    args = query.selectors
    attempt, start, end = (args.get(k) for k in _WINDOW)
    if start is not None and end is not None and end < start:
        raise ToolError(_access._INVALID)
    rank = report["scope"]["rank"]
    timeline = report["checkpoints_and_evaluations"]["evaluations"]
    path = source.path
    rows, _ = source.capture(path)
    held = source._kept.get(("summary", "capture", str(path), args.get("rank")))
    if held is None or held[1] is not report or getattr(source._capture_stamp(path), "digest", None) != held[0][path]:
        raise ToolError(_STALE)
    scalars = [r for r in rows if is_scalar_record(r) and (rank is None or r.get("rank", 0) == rank)
               and ("evaluation" not in r or r.get("scalars"))]
    if len(scalars) != len(timeline):
        raise ToolError(_STALE)
    items = []
    for ordinal, (event, row) in enumerate(zip(timeline, scalars, strict=True)):
        step = event["step"]
        if (attempt is not None and event["attempt"] != attempt or start is not None and step < start
                or end is not None and step >= end):
            continue
        occurrence = {"rank": row.get("rank", 0), "attempt": event["attempt"], "step": step,
                      "seq": event["seq"], "ordinal": ordinal}
        payload = observations({**event, "scalars": row.get("scalars")})
        items.append(Item(args["id"], "recorded", None, clean(payload), occurrence=clean(occurrence)))
    return items


def _comparison_order(order):
    public = {key: order[key] for key in ("attempt_order", "attempts_by_number") if key in order}
    if "attempt_order_reason" in order:
        public["attempt_order_reason"] = "conflicting_attempt_order"
        public["attempt_order_files"] = [manifest._PRIVATE_PATH] * len(order["attempt_order_files"])
    return public


def _comparison_read(read):
    """Keep the reader's facts. File names can also occur inside its diagnostic sentences."""
    keys = ("kind", "rank", "ranks", "all_ranks", "judged_ranks", "unknown_ranks", "ranks_not_counted",
            "ranks_not_counted_why", "capture_stopped", "judged_to_stop", "judged_here", "unfinished_lines_left_out")
    public = {key: read[key] for key in keys if key in read}
    if read.get("judged_ranks") != []:
        public["judged_by"] = read["judged_by"]
    if "unfinished_in" in read:
        public["unfinished_in"] = [manifest._PRIVATE_PATH] * len(read["unfinished_in"])
    if "unknown_why" in read:
        stopped = read.get("capture_stopped", {})
        public["unknown_why"] = {n: "capture_stopped" if str(n) in stopped else "rank_not_judged"
                                 for n in read["unknown_why"]}
    public.update(_comparison_order(read))
    if "attempt_orders" in read:
        public["attempt_orders"] = {n: _comparison_order(order) for n, order in read["attempt_orders"].items()}
    return public


def _comparison_projection(result):
    """The sole input of both projections and their summary. Never forward reader exceptions."""
    run_keys = ("label", "asked_for", "project", "name", "run_id", "has_manifest", "run_state", "last_step",
                "incidents", "rank_count", "dropped_rows", "refused_batches", "rows_not_newer", "status_clock")
    runs = [{**{k: run[k] for k in run_keys if k in run}, "read_from": _comparison_read(run["read_from"])}
            for run in result["runs"]]
    raw = result["divergence"]
    fields = ("state", "ranks", "ranks_compared", "ranks_without_records", "unfinished_lines_left_out")
    divergence = {k: raw[k] for k in fields if k in raw}
    if "schema_version" in raw:
        measured = ("schema_version", "rank", "runs", "common_steps", "thresholds", "early", "agreement",
                    "first_exact_difference", "divergence", "diverged_series", "series", "not_comparable",
                    "left_out", "provenance_differs", "several_run_ids", "series_agreeing", "by_rank", "labels", "lines")
        divergence.update((k, raw[k]) for k in measured if k in raw)
    if raw.get("ranks_not_read"):
        divergence["ranks_not_read"] = {n: "records_unreadable" for n in raw["ranks_not_read"]}
        divergence["detail"] = f"{raw['state']}. Some ranks' records could not be read."
    elif "schema_version" in raw or raw["state"] in ("not_read", "ranks_differ"):
        divergence["detail"] = raw["detail"]
    else:
        divergence["detail"] = f"{raw['state']}. The records for comparison are unavailable."
    return {**{key: result[key] for key in ("view", "view_version", "written_at_ms", "checked", "incidents")},
            "runs": runs, "divergence": divergence}


def _evidence_facts(facts):
    return {key: value for key, value in facts.items() if key not in ("config", "git")}


def _comparison(source, query, ids, name, clean, protect):
    rank = mcp_summary._readings(source, query.selectors.get("rank"))[0]
    try:
        result = compare.compare_runs(*ids, source=source.runs_folder(), rank=rank, paths=False, read_parts=False)
    except (ToolError, ValueError, OSError, RuntimeError):
        return [], ["comparison_unavailable"], {}
    if tuple(run["run_id"] for run in result["runs"]) != ids:
        raise ToolError(_STALE)
    if rank is not None and any(run["read_from"].get("rank") != rank for run in result["runs"]):
        return [], ["comparison_rank_unavailable"], {}
    setup = result["setup"]
    result = protect(_comparison_projection(result))
    reads = [run["read_from"] for run in result["runs"]]
    reasons = []
    if name == "comparison_setup_config":
        # Per-run provenance can carry detector facts alongside arbitrary user configuration.
        provenance = {side: {**facts, **protect(_evidence_facts(facts))}
                      for side, facts in setup["provenance"].items()}
        setup = {**setup, "provenance": provenance}
        runs = [{**run, "read_from": {**run["read_from"], "path": manifest._PRIVATE_PATH}} for run in result["runs"]]
        payload = {"setup": setup, "summary": compare.summary_text({**result, "runs": runs, "setup": setup})}
        if setup["not_comparable"] or setup["no_manifest"]:
            reasons.append("setup_not_comparable")
    else:
        payload = result
    if result["checked"]["not_said_by"]:
        reasons.append("checks_not_stated")
    divergence = result["divergence"]
    if divergence["state"] not in ("diverged", "no_divergence"):
        reasons.append(divergence["state"])
    if (any(divergence.get(key) for key in ("ranks_without_records", "ranks_not_read", "unfinished_lines_left_out"))
            or any(r.get("unfinished_lines_left_out") for r in reads)):
        reasons.append("incomplete_records")
    if any(r.get("unknown_ranks") or r.get("ranks_not_counted") for r in reads):
        reasons.append("unknown_ranks")
    if any("attempt_order_reason" in order for r in reads for order in (r, *r.get("attempt_orders", {}).values())):
        reasons.append("conflicting_attempt_order")
    scope = {"runs": result["runs"], "written_at_ms": result["written_at_ms"]}
    if divergence.get("ranks_not_read"):
        scope["divergence"] = {k: divergence[k] for k in ("state", "ranks_not_read", "ranks_compared",
                                                          "ranks_without_records") if k in divergence}
    return [Item(query.selectors["id"], "derived", None, clean(payload))], reasons, scope


_DETAILS = {"passes": "learning_and_numerics", "expert_parameters": "learning_and_numerics",
            "integrity": "learning_and_numerics", "numerical_health": "learning_and_numerics",
            "retention": "checkpoints_and_evaluations", "training_diagnostics": "learning_and_numerics"}


def _blocks(report, name):
    fields = report[_DETAILS[name]]["carried"]
    if name in fields:
        yield report["scope"].get("rank"), fields[name]
    for item in fields.get(name + "_by_rank", ()):
        if isinstance(item, dict):
            yield item.get("rank"), item.get(name)


def _detail_items(report, name, args, reasons, clean):
    from . import evaluation
    from . import evidence_diagnostics as _ev_diagnostics
    from . import evidence_training as _ev_training

    items = []
    for rank, block in _blocks(report, name):
        if type(rank) is not int or not 0 <= rank < 2**31 or rank != args.get("rank", rank):
            reasons.append("unreadable")
            continue
        if name in ("training_diagnostics", "numerical_health"):
            from . import evidence_health as _ev_health

            verified = (_ev_training.checked_training(block, rank) if name == "training_diagnostics"
                        else _ev_health.checked_health(block, rank))
            if verified is None:
                reasons.append("unreadable")
                continue
            reasons.extend(verified["not_checked"])
            if verified.get("omitted"):
                reasons.append("detail_limit")
            items.append(Item(args["id"], "derived", None, clean(verified)))
            continue
        if name == "retention":
            verified = evaluation._checked_evaluations(block)
            if verified is None or any(row["rank"] != rank for row in verified["observations"]):
                reasons.append("unreadable")
                continue
            reasons.extend(verified["omissions"])
            for row in verified["observations"]:
                if private_name(row["score"]["domain"]):
                    reasons.append("private_label")
                    continue
                if row["reason"]:
                    reasons.append(row["reason"])
                items.append(Item(args["id"], "derived", None, clean(row)))
            continue
        if not _ev_diagnostics.checked_history(name, block, rank):
            reasons.append("unreadable")
            continue
        if block["omitted"]:
            reasons.append("detail_limit")
        if block["not_checked"]:
            reasons.append("not_checked")
        for row in block["rows"]:
            attempt, step = int(row["attempt"]), int(row["step"])
            if (attempt != args.get("attempt", attempt) or step < args.get("from_step", 0)
                    or step >= args.get("to_step", 2**63)):
                continue
            value = row["value"]
            place = {"rank": row["rank"], "attempt": attempt, "step": step}
            items.append(Item(args["id"], "derived", None, clean(value), occurrence=place))
    return items


def _catalog(source, report, pair, query, clean):
    """Resolve only descriptors discoverable in this scope."""
    snapshot, tool, args = query.snapshot, query.tool, query.selectors
    selected = args.get("rank")
    facts = report["provenance"]
    ids, unavailable, _ = pair
    missing = {}
    if unavailable:
        missing.update(comparison=unavailable, comparison_setup_config=unavailable)
    if "value" not in facts["config"]:
        missing["config"] = facts["config"]["reason_code"]
    if report["checkpoints_and_evaluations"]["evaluations"] is None:
        missing["evaluations"] = next(x["reason"] for x in report["source_limitations"] if x["field"] == "evaluations")
    if "attempts" not in report:
        missing.update(attempts="not_in_saved_evidence", history="not_in_saved_evidence",
                       clipping_summary="not_in_saved_evidence")
        if not source.document(source.path).get("kind_checks"):
            missing["detectors"] = "kind_checks_not_stated"
    scope = report["scope"]
    if (scope.get("rank") in scope.get("ranks_stale_or_unjudged", ())
            or scope.get("ranks_stale_or_unjudged") and not scope["ranks_covered"]):
        missing["detectors"] = "no_current_report"
    ranks = report["progress"].get("ranks", ())
    if ranks and all(row.get("order_unreadable") for row in ranks):
        for label in ("attempts", "history", "checkpoints", "clipping_summary"):
            missing[label] = "attempt_order_unreadable"
    kinds = dict(_KINDS)
    for name in _DETAILS:
        if any(True for _ in _blocks(report, name)):
            kinds[name] = "derived"
    descriptors = {f"{key}_{snapshot.source[:24]}": key for key in kinds}
    filters = {"history": _WINDOW, "evaluations": _WINDOW, "clipping_summary": _WINDOW, "attempts": ("attempt",)}
    filters.update({key: _WINDOW for key in ("passes", "expert_parameters", "integrity") if key in kinds})
    if "attempt" in args:
        attempt = args["attempt"]
        if not any(r["attempt"] == attempt for r in report.get("attempts", ())):
            raise ToolError(_access._INVALID)
        if tool == "list_outputs":
            descriptors.clear()
        for label in filters:
            if label not in missing:
                descriptors[f"{label}_{snapshot.source[:24]}_{attempt}"] = label
    rank = ("rank",) if selected is not None else ()
    if tool == "list_outputs":
        items = []
        for key, label in descriptors.items():
            if args.get("q", "").casefold() not in label:
                continue
            payload = {"name": label, "available": label not in missing}
            payload["scope"] = {k: args[k] for k in ("rank", "attempt") if k in args}
            if label in missing:
                payload["reason"] = missing[label]
            elif label.startswith("comparison"):
                payload["runs"] = list(ids)
            window = filters.get(label, ()) if label not in missing else ()
            items.append(Item(key, kinds[label], None, clean(payload), selectors=rank + window + ("limit",)))
        return None, None, items
    name = descriptors.get(args["id"])
    if not name or not set(args).intersection(_WINDOW).issubset(filters.get(name, ()) if name not in missing else ()):
        raise ToolError(_access._INVALID)
    return name, missing.get(name), []


def _observe(source, pager, stamp):
    """Replace every old rank view together, retaining unrelated measurement calls."""
    if getattr(source, "_output_stamp", stamp) != stamp:
        pager.clear(reports_only=True)
    source._output_stamp = stamp


def _answer(source, arguments, fits, clean, tool):
    if _access.calculation(tool, arguments):
        from .mcp_measurements import _measurements

        return _measurements(source, tool, arguments, fits, clean)
    if getattr(source, "live", None) is not None:
        from . import mcp_live

        return mcp_live.outputs(source, tool, arguments, fits, clean)
    pager = for_source(source)
    with pager._lock:
        pager.check_call(tool, arguments)
        selected = arguments.get("rank")
        if "rank" in arguments and (type(selected) is not int or not 0 <= selected <= 99999):
            raise ToolError(_access._STALE if "cursor" in arguments else _access._INVALID)
        selection = getattr(source, "export_selection", None)
        try:
            version = _ev_report._stamp(source.path)
            target = (source.path.resolve(), version.identity if version and stat.S_ISDIR(version.mode) else version,
                      source.runs_path and source.runs_path.resolve(), selection)
        except (OSError, RuntimeError, ValueError):
            _observe(source, pager, None)
            raise ToolError(_access._STALE if "cursor" in arguments else _access.UNAVAILABLE) from None
        held = getattr(source, "_output_stamp", None)
        if held and held[0] != target:
            _observe(source, pager, (target, None))
        try:
            if selection is not None:
                from .mcp_outputs_exports import export_reader

                snapshot, read_page = export_reader(source, selection, selected, clean)
            else:
                snapshot, report, pair, verify = _report(source, selected)

                def read_page(query, token):
                    return _report_page(source, report, pair, verify, query, token, clean)
        except (OSError, RuntimeError, ToolError, ValueError) as error:
            if str(error) == _STALE:
                _observe(source, pager, None)
            if "cursor" in arguments:
                raise ToolError(_access._STALE) from None
            if isinstance(error, (OSError, RuntimeError)):
                raise ToolError(_access.UNAVAILABLE) from None
            raise

        def fetch(query, token):
            try:
                return read_page(query, token)
            except ToolError as error:
                # Only the reader observed a change. A mismatched request
                # never reaches this point and cannot retire another view.
                if str(error) == _STALE:
                    _observe(source, pager, None)
                raise

        _observe(source, pager, (target, snapshot.generation))
        return pager.read(snapshot, tool, arguments, fits, fetch)


def _report_page(source, report, pair, verify, query, token, clean):
    protect = _investigation.report_cleaner(report, lambda value: value)

    def clean_evidence(value):
        return clean(protect(value))

    args = query.selectors
    scope = report["scope"]
    facts = report["provenance"]
    progress = report["progress"]
    freshness = progress["freshness"]
    provenance = {k: report[k] for k in ("scope", "snapshot", "source_limitations")}
    name, unavailable, items = _catalog(source, report, pair, query, clean)
    comparing = name in ("comparison", "comparison_setup_config")
    gaps = clean_evidence(report["coverage"]["degraded_required_checks"])
    reasons = []
    if gaps:
        reasons.append("not_checked")
    if freshness["current"] is not True:
        reasons.append(freshness["why"] or "freshness_unknown")
    if scope.get("ranks_stale_or_unjudged"):
        reasons.append("stale_or_unjudged_ranks")
    if scope.get("ranks_missing"):
        reasons.append("missing_ranks")
    if progress.get("capture_stopped"):
        reasons.append("capture_stopped")
    if progress.get("lines_left_out") or progress.get("unfinished_lines_left_out"):
        reasons.append("incomplete_records")
    omissions = []
    if unavailable:
        reasons.append(unavailable)
        if unavailable == "attempt_order_unreadable":
            gaps.extend({"check": "history", "rank": row["rank"], "reason": unavailable}
                        for row in progress["ranks"])
    elif name in _investigation.KINDS:
        items, unavailable = _investigation.investigation(
            source, report, query, name, reasons, gaps, omissions, clean_evidence)
        if omissions:
            reasons.append("omissions")
    elif name in _DETAILS:
        items = _detail_items(report, name, args, reasons, clean)
        reasons = list(dict.fromkeys(reasons))
        if not items:
            unavailable = True
            reasons.append("no_observations")
    elif name == "evaluations":
        items = _evaluations(source, report, query, clean_evidence)
    elif comparing:
        items, issues, provenance["comparison"] = _comparison(source, query, pair[0], name, clean, protect)
        reasons.extend(issues)
        freshness = {"report": freshness, "comparison_written_at_ms": provenance["comparison"].get("written_at_ms")}
    elif name:
        if name == "progress":
            payload = protect({"progress": progress, "coverage": report["coverage"]})
            if report["coverage"]["warming_up_or_pending"]:
                reasons.append("warming_up_or_pending")
        elif name == "setup":
            payload = {k: facts[k] for k in _SETUP}
            payload["capture"] = {k: v for k, v in facts["capture"].items() if v.get("observed_at") == "init"}
        elif name == "config":
            payload = {"config": facts["config"], "git": facts["git"]}
        else:
            payload = protect({"provenance": _evidence_facts(facts)})
        if name != "progress":
            omissions = [entry for entry in facts["omissions_and_redactions"]
                         if entry["source"].startswith("manifest.config") == (name == "config")]
            if omissions:
                reasons.append("omissions_and_redactions")
        items = [Item(args["id"], _KINDS[name], None, clean(payload))]
    # A temporary loss of a rank can shift every subsequent offset, even
    # without a file change. Never apply an old offset to a different scan.
    start = int(token.partition(":")[0]) if token else 0
    limit = args.get("limit", 100 if query.tool == "list_outputs" else 256)
    page = []
    size = 0
    more = False
    for item in islice(items, start, start + limit + 1):
        # A large probe can occupy many wire replies by itself. Keep the
        # serialized page small enough to leave space for retries.
        size += len(json.dumps(item.payload, ensure_ascii=False, separators=(",", ":")).encode())
        if len(page) == limit or page and size > 2 * 1024 * 1024:
            more = True
            break
        page.append(item)
    if not page and name in ("history", "attempts", "clipping_summary"):
        unavailable = True
        if not any(gap.get("check") == "history" for gap in gaps) and "not_in_saved_evidence" not in reasons:
            reasons.append("no_observations")
    following = None
    if token or more:
        signature = _digest([gaps, report.get("attempts"), scope.get("ranks_covered")])
        if token and (not page or token.partition(":")[2] != signature):
            raise ToolError(_access._STALE)
        if more:
            following = f"{start + len(page)}:{signature}"
    status = "partial" if reasons else "complete"
    if unavailable or comparing and not items:
        status = "missing"
    coverage = Coverage(status, tuple(clean(reasons)), tuple(gaps), omissions=tuple(clean(omissions)) if not start else ())
    verify(comparing)
    return Page(query.snapshot, coverage, clean_evidence(provenance), clean_evidence(freshness), page, following)


def list_outputs(source, arguments, fits, clean):
    """Discover saved outputs or sample the selected live run's status and rank progress."""
    return _answer(source, arguments, fits, clean, "list_outputs")


def get_output(source, arguments, fits, clean):
    """Read an exact projection without thinning or changing any verdict."""
    return _answer(source, arguments, fits, clean, "get_output")
