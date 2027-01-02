"""The MCP tool `get_run_summary`: the run's report, as `tensorquill report` makes it for the same path, given as a
projection that is never sealed again.

The document is made by the command's own builder for the kind of path the server reads (`Source.locate`): saved
evidence by `evidence_report._read_sources` and `evidence_report._summary`, one rank's records file by
`evidence_report._rank_file_report`, a run's folder or one rank's folder of a server's store by
`evidence_report_store._store_document` (its default reading, which opens no part and needs no pyarrow). The time it
is as of is taken as the command takes it, to the second. A folder of records files is refused: the list of
incidents cannot read one, so its incidents could not be followed here.

A document of saved evidence or of a records file is kept in the `Source` while every file of the folder it was read
from keeps its stamp (device, inode, size and modification time), and is given again with its own, earlier as-of: two
clocks an hour apart over the same files change nothing in it but the as-of and what is made of it. The list's sequence
read for it is kept beside it by the same stamps. A store's document and sequence are read again at every call, since
what it says of a status that has grown old depends on the clock.

The incidents are listed in the list's own sequence, taken by calling `mcp_incidents.list_incidents` itself (order
`priority`, the limit 200, with `rank` when asked, page after page by its own cursor): each entry of that sequence is
paired with the report's incident of the same kind and step (the n-th of a kind and step with the n-th of the list's
ids for them), and is listed with the report's values and the list's id. When the reply holds the first k of them,
`incidents_continuation` is the list's own block for k (its offset, cursor and call). One rule, `_readings`, says
which rank the report and the list are of (the `rank` asked, else a store's rank folder's own rank, else the whole
run) and which list holds the run's own incidents (the store's run folder, also from a rank's folder). Of one rank, an
incident of the run as a whole that the report holds and the rank's list does not is given apart
(`run_incidents_apart`), paired with the run's own list, each with the get_incident call that finds it. When the
report and the list do not pair otherwise (the source changed between the two readings), the reply says so and the continuation starts the list as it is then from its beginning: an incident
listed here may come again there, and every incident that list holds is reached. An incident of the run as a whole
still has the list's id and its lookup there: apart for one rank, among the incidents listed for the whole run.

`incident_count` and `by_class` count the report's incidents (with one rank, the run's incidents it holds too, which
the rank's list does not count) and `provenance.config.key_count` the keys the report's value holds; every other value
is the report's own. The default keeps notes and limits on checks from provenance. `include_config` adds the
configuration with its values independently of `include_provenance`, which adds the remaining facts. The sections'
expert-load blocks and the incidents' guidance and records are left out, each named under `projection.left_out`.

A reply too long for one message is cut on its own deep copy, as it is sent (through the `fits` and the cleaning the
protocol gives). Routine provenance goes first. Each later stage keeps the longest start that fits
(`mcp_context._least_cut`) of the steps with other incidents, the configuration's values, the blocks of sections 5
to 8, the next checks, the attempts, the ranks' states, the incidents listed, the ranks' places, then whole parts
of the report. Never cut by these stages:
`projection`, the identity and `snapshot`, the counts, `scope.single_rank_disclaimer`, `source_limitations`,
`incidents_continuation`, `run_incidents_apart` and each listed incident's id, kind, class, step and lookup. Where even
the last stage does not fit (a request id of tens of kilobytes at a large margin), the cut every reply has shortens
what is left and says so under `truncated`.

Imports the standard library and the package's own modules that import no optional package.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Callable, Mapping

from . import evidence_report as _ev_report
from . import evidence_report_store as _ev_report_store
from . import mcp_context as _mcp_context
from . import mcp_incidents as _mcp_incidents
from . import sink as _sink
from .evidence_all_ranks import _discover_rank_folders
from .evidence_common import ALL_RANKS_VIEW
from .mcp_expert_load import get_expert_load
from .mcp_render import _base_id, _class_of
from .mcp_source import Source, ToolError, _integer, _judged_rank

LIMIT = _mcp_incidents.MAX_INCIDENTS

PROJECTION_SENTENCE = (
    "`snapshot` names this path's sealed `tensorquill report` at `snapshot.generated_at_utc`."
    " This unsealed projection adds counts and lists cuts. Later snapshots may differ."
)
_RECORDS_FOLDER = (
    " A folder of records files is read whole by `tensorquill report <folder>` on the command line and by"
    " get_all_ranks_status here; this tool reads one rank's records file, saved evidence, or a run's folder in a"
    " server's store."
)
_FALLBACK = (
    "The report and list_incidents do not list the same incidents (the source changed between the two readings),"
    " so this goes on from the start of the list as it is now: an incident listed"
    " here may come again there, and every incident the list holds is reached from there. An incident of the run as"
    " a whole has its id: listed here for the whole run, under `run_incidents_apart` for one rank."
)
_APART = ("Incidents of the run as a whole that the report of this rank holds and list_incidents of this rank does not"
          " list; get_incident with each `get_incident` finds it.")
_SECTIONS = ("learning_and_numerics", "data_and_batch", "performance_and_system", "checkpoints_and_evaluations")
_NOT_ANSWERED = ("expert_load", "expert_load_by_rank")
_TOO_LONG = "size limit"
_LAST_RESORT = ("co_occurring_steps", *_SECTIONS, "next_checks", "attempts", "coverage", "provenance",
                "incidents_note", "recompute", "progress")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class _Inputs(_sink._FileInputs):
    """The inputs of a local report or all pages of its incident list."""

    def clear(self):
        super().clear()
        self.versions = {}
        self.peers = self.writers = self.settings = None

    def current(self, source, path):
        from . import mcp_source as _mcp_source

        if path not in self:
            return False
        try:
            for file, proof in self.items():
                stat = _ev_report._stamp(file)
                if stat is None:
                    if proof is not None:
                        return False
                    continue
                previous = self.versions.get(file)
                seen = (source._file_stamp(file, stat) if file == path else _mcp_source._stamp(file, previous, stat))
                if not self.matches(file, seen) or previous is not None and seen is not previous:
                    return False
                self.versions[file] = seen
            if self.settings is not None and _ev_report._stamp(self.settings[0]) != self.settings[1]:
                return False
            if self.peers is not None:
                return (self.writers == _sink.writers_block(path)
                        and self.peers == _ev_report._rank_file_peers(path, _sink.records_file_parts(path)))
            return True
        except (OSError, ToolError):
            return False


def _keep_reading(source, key, path, make, receipt):
    held = source._kept.get(key)
    if held is not None and held[0].current(source, path):
        return held[1]
    value = make()
    if receipt.current(source, path):
        source._kept[key] = (receipt, value)
    else:
        source._kept.pop(key, None)
    return value


def _readings(source: Source, rank: int | None) -> tuple[int | None, Source | None]:
    """The one rule that tells the rank's reading from the run's: the rank whose report and list this is (the `rank`
    asked, else the rank of a store's rank folder, else none: the whole run), and the source whose list holds the
    run's own incidents (a store's run folder, also when the path is one rank's folder; the path itself otherwise). A
    rank's folder with another `rank` reads that rank, as list_incidents and get_incident do there."""
    kind, where, own = source.locate()
    if kind != "store" or own is None:
        return rank, source
    return (rank if rank is not None else own), Source(where)


def _sealed(source: Source, rank: int | None, *, observed=None) -> dict[str, Any]:
    """The sealed report of the path `source` reads, of `rank` when given, by the command's own builder."""
    kind, where, own = source.locate()
    if kind == "store":
        if not _discover_rank_folders(where) and not (where / "watchdog.json").is_file():
            try:
                source.open(None)
            except ToolError as error:
                raise ToolError(f"{error}{_RECORDS_FOLDER}") from None
        chosen = _readings(source, rank)[0]
        folder = where if chosen is None else where / f"rank={chosen}"
        try:
            return _ev_report_store._store_document(folder, generated_at_utc=_now(), said=str(folder),
                                                    observed=observed)[0]
        except _ev_report._Refused as error:
            raise ToolError(str(error)) from None
        except (OSError, ValueError) as error:
            raise ToolError(f"{folder} cannot be read as a folder of a server's store: {error}") from None
    receipt = _Inputs()
    if kind == "capture":
        def made() -> dict[str, Any]:
            try:
                return _ev_report._rank_file_report(where, generated_at_utc=_now(), rank=rank, receipt=receipt)[0]
            except _ev_report._Refused as error:
                raise ToolError(str(error).replace("--rank N", "`rank`")) from None
            except (OSError, ValueError) as error:
                raise ToolError(f"{where} cannot be read as a rank's records file: {error}") from None
    else:
        def made() -> dict[str, Any]:
            try:
                evidence, manifest, _, changed = _ev_report._read_sources(where, receipt=receipt)
                if isinstance(evidence, Mapping) and evidence.get("view") == ALL_RANKS_VIEW and rank is not None:
                    raise ToolError(f"{where} is saved evidence of every rank, reported whole: leave `rank` out.")
                mine = _judged_rank(evidence) if isinstance(evidence, Mapping) else None
                if rank is not None and isinstance(mine, int) and mine != rank:
                    raise ToolError(f"{where} is rank {mine}'s evidence; it says nothing about rank {rank}.")
                return _ev_report._summary(evidence, generated_at_utc=_now(), manifest=manifest,
                                           changed_sources=tuple(changed), concurrent_modification_detected=bool(changed))
            except (OSError, ValueError, AttributeError) as error:
                raise ToolError(f"{where} cannot be read as a saved evidence file: {error}") from None
    return _keep_reading(source, ("summary", kind, str(where), rank), where, made, receipt)


def _kept_sequence(source: Source, rank: int | None) -> tuple[list[dict[str, Any]], Callable[[int], dict[str, Any]], bool]:
    """`_sequence`, kept beside the report for a records file and saved evidence, by the same stamps; a store's is read
    at every call, as its report is."""
    kind, where, _ = source.locate()
    if kind == "store":
        return _sequence(source, rank)
    receipt = _Inputs()

    def read():
        pages = copy.copy(source)
        pages._inputs = receipt
        return _sequence(pages, rank)

    return _keep_reading(source, ("summary-sequence", kind, str(where), rank), where, read, receipt)


def _sequence(source: Source, rank: int | None) -> tuple[list[dict[str, Any]], Callable[[int], dict[str, Any]], bool]:
    """The list's own sequence for `rank` in the order `priority`, read from `list_incidents` page after page by its
    own cursor; the first page's `pagination` (the list's block for any count from the start); whether a later page
    found the list changed since the first."""
    held: list[Callable[[int], dict[str, Any]]] = []

    def keep(made: dict[str, Any], pagination: Callable[[int], dict[str, Any]]) -> dict[str, Any]:
        held.append(pagination)
        return made

    page = _mcp_incidents.list_incidents(
        source, {"order": "priority", "limit": LIMIT, **({"rank": rank} if rank is not None else {})}, keep)
    entries, changed = list(page["incidents"]), False
    while page["pagination"]["has_more"]:
        page = _mcp_incidents.list_incidents(source, {"cursor": page["pagination"]["next_cursor"], "limit": LIMIT},
                                             lambda made, _: made)
        changed = changed or bool(page["pagination"].get("snapshot_changed_since_cursor"))
        entries += page["incidents"]
    return entries, held[0], changed


def _pair(incidents: list[Mapping[str, Any]], entries: list[Mapping[str, Any]]) -> tuple[dict[int, int], list[int]]:
    """Entry index -> report index for every pair, and the report's incidents left without one."""
    ids: dict[str, list[tuple[int, int]]] = {}
    for at, entry in enumerate(entries):
        base, _, nth = str(entry.get("id")).partition("#")
        ids.setdefault(base, []).append((int(nth) if nth.isdecimal() else 1, at))
    for found in ids.values():
        found.sort()
    taken: dict[str, int] = {}
    pairs, alone = {}, []
    for index, incident in enumerate(incidents):
        base = _base_id(incident.get("kind"), incident.get("step"))
        found, n = ids.get(base, []), taken.get(base, 0)
        own = incident.get("class")
        if n < len(found) and (not isinstance(own, str) or own == entries[found[n][1]].get("class")):
            pairs[found[n][1]] = index
            taken[base] = n + 1
        else:
            alone.append(index)
    return pairs, alone


def _compact(incident: Mapping[str, Any], list_id: Any, lookup_rank: Any) -> dict[str, Any]:
    out = {"id": list_id, "index": incident.get("index"), "kind": incident.get("kind"), "class": incident.get("class"),
           "rank": incident.get("rank"), "attempt": incident.get("attempt"), "step": incident.get("step"),
           "proven": incident.get("proven"), "sentence": incident.get("sentence"),
           "guidance_available": incident.get("guidance") is not None}
    if "occurrences" in incident:
        out["occurrences"] = incident["occurrences"]
    if list_id is not None:
        rank = lookup_rank if isinstance(lookup_rank, int) and not isinstance(lookup_rank, bool) else None
        out["get_incident"] = {"id": list_id, **({"rank": rank} if rank is not None else {})}
    return out


def _config(fact: Mapping[str, Any], include: bool) -> dict[str, Any]:
    value = fact.get("value")
    out = {key: item for key, item in fact.items() if include or key != "value"}
    out.update(included=bool(include) and "value" in fact,
               key_count=len(value) if isinstance(value, Mapping) else None)
    return out


def _provenance_limits(value: Any) -> Any:
    """Keep the affected fact with its source, rank, step and reason. Missing setup metadata alone is routine."""
    if isinstance(value, list):
        return [row for row in value if _provenance_limits(row)]
    if not isinstance(value, dict):
        return None
    if (value.get("current") is False or value.get("not_checked") or value.get("not_current")
            or value.get("state") in ("not_checked", "not_current", "stale")
            or value.get("recorded_state") == "not_checked"
            or (value.get("source") == "step.weights_not_read" and (value.get("value") or value.get("omitted")))
            or value.get("reason_code") in ("read_error", "not_checked", "not_current", "streamed_rank_settings_unavailable")
            or value.get("rank_settings_coverage") in ("partial", "rank_0_only")
            or value.get("history_incomplete") or value.get("not_comparable")
            or any(key == "note" or key.endswith("_note") for key in value)):
        return value
    kept = {}
    for key, item in value.items():
        if key == "value" and value.get("source") == "manifest.config.git":
            continue
        if key == "records_unreadable" or (key in ("contents", "tensors", "resume_config")
                                           and isinstance(item, dict) and item.get("state") == "unavailable"):
            kept[key] = item
        elif part := _provenance_limits(item):
            kept[key] = part
    return {**value, **kept} if kept and "observed_at" in value else kept


def _omit_provenance(reply: dict[str, Any], include_config: bool, reason: str) -> None:
    provenance = reply.pop("provenance", {})
    config = provenance.pop("config", None) if include_config else None
    limits = _provenance_limits(provenance)
    if config is not None:
        limits["config"] = config
    if limits:
        reply["provenance"] = limits
    reply["projection"]["left_out"].append({"path": "provenance", "reason": reason})


def _expert_load_call(source: Source, rank: int | None, all_ranks: Any) -> dict[str, Any]:
    """Where the report's expert-load block is read instead: get_expert_load for the same rank, or the routers pooled
    over every rank when the report is of every rank. That call is made here: when it refuses or gives no router, its
    own words are given and nothing is promised."""
    arguments: dict[str, Any] = {"rank": rank} if rank is not None else {"all_ranks": True} if all_ranks else {}
    asked = ", ".join(f"{key}={str(value).lower()}" for key, value in arguments.items()) or "without arguments"
    try:
        answer = get_expert_load(source, arguments)
    except ToolError as error:
        return {"reason": f"get_expert_load {asked} refuses: {error}", "call": None}
    if not (answer.get("expert_load") or {}).get("routers"):
        said = answer.get("note") or (answer.get("rank") or {}).get("note") or "it gives no router"
        return {"reason": f"get_expert_load {asked} gives no router here: {said}", "call": None}
    return {"reason": "get_expert_load gives it, a page of whole routers a call",
            "call": {"tool": "get_expert_load", "arguments": arguments}}


def _projected(source: Source, report: Mapping[str, Any], rank: int | None, include: bool) -> dict[str, Any]:
    """The whole reply before any cut, made from a deep copy of `report`; `rank` is the rank `_readings` gives."""
    body = copy.deepcopy(dict(report))
    incidents = body.pop("incidents")
    body.pop("evidence_pointers", None)
    left_out = [
        {"path": "evidence_pointers", "reason": "get_incident per entry",
         "count": len(report.get("evidence_pointers") or ())},
        {"path": "incidents[].guidance", "reason": "via get_incident",
         "count": sum(1 for i in incidents if i.get("guidance") is not None)},
        {"path": "incidents[].record", "reason": "via get_incident", "count": len(incidents)}]
    for section in _SECTIONS:
        carried = (body.get(section) or {}).get("carried")
        if isinstance(carried, dict):
            for name in ("passes", "expert_parameters", "retention", "training_diagnostics", "integrity", "numerical_health"):
                for key in (name, name + "_by_rank"):
                    if key in carried:
                        del carried[key]
                        args = {"q": name, **({"rank": rank} if rank is not None else {})}
                        left_out.append({"path": f"{section}.carried.{key}", "count": 1,
                                         "reason": "Scoped detail is available through list_outputs and get_output.",
                                         "call": {"tool": "list_outputs", "arguments": args}})
        for key in [key for key in _NOT_ANSWERED if isinstance(carried, dict) and key in carried]:
            del carried[key]
            left_out.append({"path": f"{section}.carried.{key}", "count": 1,
                             **_expert_load_call(source, rank, (body.get("scope") or {}).get("all_ranks"))})
    provenance = body.get("provenance")
    if isinstance(provenance, dict) and isinstance(provenance.get("config"), Mapping):
        provenance["config"] = _config(provenance["config"], include)
    run_source = _readings(source, rank)[1]
    entries, pagination, changed = _kept_sequence(source, rank)
    kind, where, _ = source.locate()
    linked = True
    if kind != "store":
        sealed = source._kept.get(("summary", kind, str(where), rank))
        pages = source._kept.get(("summary-sequence", kind, str(where), rank))
        # A valid transient report may outlive the bytes whose incidents it described.
        linked = (sealed is not None and pages is not None and sealed[0].get(where) == pages[0].get(where)
                  and sealed[0].current(source, where) and pages[0].current(source, where))
    pairs, alone = _pair(incidents, entries) if linked else ({}, [])
    apart: list[dict[str, Any]] = []
    gone: set[int] = set()
    ids: dict[int, Any] = {}
    matched = linked and not changed and len(pairs) == len(entries)
    if alone:
        run_entries = [e for e in _sequence(run_source, None)[0] if e.get("on_ranks") == "the run as a whole"]
        found, still = _pair([incidents[i] for i in alone], run_entries)
        ids = {alone[i]: run_entries[at]["id"] for at, i in found.items()}
        if rank is not None:
            matched = matched and not still
            apart = [_compact(incidents[alone[i]], run_entries[at]["id"], None) for at, i in sorted(found.items())]
            gone = set(ids)
        else:
            matched = False
    if not matched and rank is None:
        ids.update({i: entries[at]["id"] for at, i in pairs.items()
                    if entries[at].get("on_ranks") == "the run as a whole" and i not in ids})
    by_class: dict[str, list[Any]] = {}
    for incident in incidents:
        kinds = by_class.setdefault(_class_of(incident.get("record") or incident), [])
        if incident.get("kind") not in kinds:
            kinds.append(incident.get("kind"))
    if matched:
        listed = [_compact(incidents[pairs[at]], entry["id"], rank if rank is not None else incidents[pairs[at]]["rank"])
                  for at, entry in enumerate(entries)]
    else:
        listed = [_compact(i, ids.get(at, i.get("id")) if linked else None, rank if rank is not None else i.get("rank"))
                  for at, i in enumerate(incidents) if at not in gone]
    reply: dict[str, Any] = {
        "projection": {"of": body.get("artifact_kind"), "sentence": PROJECTION_SENTENCE, "cut": [],
                       "left_out": left_out},
        **body,
        "incident_count": len(incidents), "by_class": by_class,
        "incidents_returned": 0, "incidents_omitted": 0, "incidents": [],
        "incidents_continuation": None,
        "incidents_sequence": {"matches_list_incidents": matched, "listed_now": len(entries)},
        "run_incidents_apart": ({"count": len(apart), "note": _APART, "incidents": apart} if apart else None),
    }
    state = {"listed": listed[:LIMIT], "matched": matched, "pagination": pagination, "rank": rank,
             "listed_now": len(entries), "total": len(listed)}
    _show(reply, state, len(state["listed"]))
    reply["_state"] = state
    return reply


def _show(reply: dict[str, Any], state: Mapping[str, Any], count: int) -> None:
    """The first `count` incidents listed, the counts and the continuation that goes on after them."""
    listed = state["listed"]
    reply["incidents"] = listed[:count]
    reply["incidents_returned"] = count
    reply["incidents_omitted"] = state["total"] - count
    if not state["matched"]:
        reply["incidents_continuation"] = None if not state["listed_now"] else {
            "order": "priority", "rank": state["rank"], "offset": 0, "limit": LIMIT, "cursor": None,
            "remaining": state["listed_now"], "note": _FALLBACK,
            "next_call": {"tool": "list_incidents", "arguments": {
                "order": "priority", "offset": 0, "limit": LIMIT,
                **({"rank": state["rank"]} if state["rank"] is not None else {})}}}
        return
    if count >= state["listed_now"]:
        reply["incidents_continuation"] = None
        return
    block = state["pagination"](count)
    reply["incidents_continuation"] = {
        "order": block["order"], "rank": state["rank"], "offset": block["next_offset"], "limit": LIMIT,
        "cursor": block["next_cursor"], "remaining": block["remaining"], "next_call": block["next_call"]}


def _noted(reply: dict[str, Any], path: str, kept: int, total: int, reason: str) -> None:
    cuts = [c for c in reply["projection"]["cut"] if c["path"] != path]
    if kept < total:
        cuts.append({"path": path, "kept": kept, "total": total, "reason": reason})
    reply["projection"]["cut"] = cuts


def _list_stage(reply: dict[str, Any], path: tuple[str, ...], reason: str) -> tuple[int, Callable[[int], None]]:
    parent: Any = reply
    for name in path[:-1]:
        parent = parent.get(name) if isinstance(parent, dict) else None
    whole = parent.get(path[-1]) if isinstance(parent, dict) else None
    if not isinstance(whole, list) or not whole:
        return 1, lambda cut: None
    original = list(whole)

    def apply(cut: int) -> None:
        parent[path[-1]] = original[:len(original) - cut]
        _noted(reply, ".".join(path), len(original) - cut, len(original), reason)
    return len(original) + 1, apply


def _config_stage(reply: dict[str, Any]) -> tuple[int, Callable[[int], None]]:
    config = (reply.get("provenance") or {}).get("config")
    if not isinstance(config, dict) or not isinstance(config.get("value"), dict) or not config["value"]:
        return 1, lambda cut: None
    original = list(config["value"].items())

    def apply(cut: int) -> None:
        config["value"] = dict(original[:len(original) - cut])
        _noted(reply, "provenance.config.value", len(original) - cut, len(original), _TOO_LONG)
    return len(original) + 1, apply


def _sections_stage(reply: dict[str, Any]) -> tuple[int, Callable[[int], None]]:
    blocks = [(section, key, value) for section in _SECTIONS
              for key, value in ((reply.get(section) or {}).get("carried") or {}).items()]
    totals = {section: sum(1 for s, _, _ in blocks if s == section) for section in _SECTIONS}

    def apply(cut: int) -> None:
        kept = blocks[:len(blocks) - cut]
        for section in _SECTIONS:
            if isinstance(reply.get(section), dict) and totals[section]:
                reply[section]["carried"] = {key: value for s, key, value in kept if s == section}
                _noted(reply, f"{section}.carried", len(reply[section]["carried"]), totals[section], _TOO_LONG)
    return len(blocks) + 1, apply


def _incidents_stage(reply: dict[str, Any], state: Mapping[str, Any]) -> tuple[int, Callable[[int], None]]:
    most = len(state["listed"])
    return most + 1, lambda cut: _show(reply, state, most - cut)


def _last_stage(reply: dict[str, Any]) -> tuple[int, Callable[[int], None]]:
    present = [key for key in _LAST_RESORT if key in reply]
    held = {key: reply[key] for key in present}
    scope = reply.get("scope") if isinstance(reply.get("scope"), dict) else None
    keep = ("run_id", "rank", "all_ranks", "world_size_expected", "single_rank_disclaimer")
    left = list(reply["projection"]["left_out"])
    cuts = list(reply["projection"]["cut"])

    def apply(cut: int) -> None:
        for key in present:
            reply.pop(key, None)
        for key in present[cut:] if cut < len(present) else ():
            reply[key] = held[key]
        if scope is not None:
            reply["scope"] = scope if cut <= len(present) else {k: scope[k] for k in keep if k in scope}
        gone = present[:cut] + (["scope"] if scope is not None and cut > len(present) else [])
        reply["projection"]["left_out"] = left + ([{"parts": gone, "reason": _TOO_LONG}] if gone else [])
        reply["projection"]["cut"] = [c for c in cuts if c["path"].split(".")[0] not in gone]
    return len(present) + 2, apply


def _cut(reply: dict[str, Any], state: Mapping[str, Any], fits: Callable[[dict[str, Any]], bool],
         sent: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
    """`reply` cut, stage by stage, until `fits` holds for it as `sent` makes it, each stage keeping the longest
    start that fits."""
    def sent_fits() -> bool:
        return fits(sent(reply))

    stages = [
        lambda: _list_stage(reply, ("co_occurring_steps",), "get_step_context gives a step's other incidents"),
        lambda: _config_stage(reply),
        lambda: _sections_stage(reply),
        lambda: _list_stage(reply, ("next_checks",), "get_incident gives each incident's next check"),
        lambda: _list_stage(reply, ("attempts",), _TOO_LONG),
        lambda: _list_stage(reply, ("scope", "rank_states"), "get_all_ranks_status gives every rank's state"),
        lambda: _incidents_stage(reply, state),
        lambda: _list_stage(reply, ("progress", "ranks"), "get_all_ranks_status gives every rank's place"),
        lambda: _last_stage(reply),
    ]
    for stage in stages:
        if sent_fits():
            break
        _mcp_context._least_cut(*stage(), sent_fits)
    return reply


def get_run_summary(source: Source, arguments: Mapping[str, Any],
                    fits: Callable[[dict[str, Any]], bool] | None = None,
                    sent: Callable[[dict[str, Any]], Any] | None = None) -> dict[str, Any]:
    """The run's report as a projection (see the module's docstring). `fits` says whether a reply fits one message as
    it is sent, and `sent` gives the reply as it is sent (the protocol's cleaning); without `fits` nothing is cut."""
    rank = _integer(arguments, "rank", minimum=0)
    provenance = arguments.get("include_provenance", False)
    if not isinstance(provenance, bool):
        raise ToolError("`include_provenance` must be true or false.")
    include = arguments.get("include_config")
    if include is not None and not isinstance(include, bool):
        raise ToolError("`include_config` must be true or false.")
    rank = _readings(source, rank)[0]
    kind, where, _ = source.locate()
    observed = {}
    report = _sealed(source, rank, observed=observed)
    reply = _projected(source, report, rank, bool(include))
    if kind == "store" and observed != _ev_report_store._store_stamps(where):
        raise ToolError("The source changed while matching incidents to the report. Call get_run_summary again.")
    state = reply.pop("_state")
    clean = sent or (lambda payload: payload)
    if not provenance:
        _omit_provenance(reply, bool(include), "use include_provenance=true")
    elif fits is not None:
        if fits(clean(reply)):
            return reply
        _omit_provenance(reply, bool(include), _TOO_LONG)
    if fits is None:
        return reply
    return _cut(reply, state, fits, clean)
