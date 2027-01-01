"""How the MCP server's tools show a run's evidence: an incident in brief and where it is (`_brief`, `_where`), the
kinds checked and not checked, the counts by rank, what the server's status says it did not store, the blocks of
the evidence carried beside the incidents (`EVIDENCE_BLOCKS`, `INCIDENT_BLOCKS`, `_carry_blocks`), a score and a
router's routing source in words, and a recorded number made fit for strict JSON (`_strict_number`, `_finite`).
Shared by the incident tools, the all-ranks status and the tools over other runs.

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `evidence_common`, `evidence_kinds`, `evidence_checks`,
`evidence_status`, `evidence_all_ranks`, `evidence_summary`, `kind_support`, `runs_not_stored` and `mcp_source`. It must
not import `mcp_server` or a module of tools (`mcp_incidents`, `mcp_series`, `mcp_status`, `mcp_other_runs`), which
import it.
"""

from __future__ import annotations

import copy
import json
import math
from typing import Any, Iterable, Mapping

from . import evidence_common as _ev_common
from . import runs_not_stored as _runs_not_stored
from .kind_support import PROVEN_WORDS, _incident_proven
from .evidence_common import NO_PEER_WORDS
from .evidence_status import capture_stopped_words, _stop_reason, judged_to_stop_words
from .evidence_all_ranks import all_ranks_kinds
from .evidence_kinds import incident_class
from . import evidence_kinds as _ev_kinds
from .evidence_summary import incident_summary
from . import evidence_summary as _ev_summary
from .evidence_checks import kinds_by_value
from .mcp_source import ToolError, _ranges


WHERE_NAMES = 12


PER_RANK_ROWS = 64


def _class_of(incident: Mapping[str, Any]) -> str:
    """The class from the kind, as `run_state` takes it; an unknown kind keeps the one it carries."""
    own = incident.get("class")
    return incident_class(incident.get("kind")) or (own if isinstance(own, str) else "unclassified")


def _name(item: Any) -> Any:
    if not isinstance(item, Mapping):
        return item
    for key in ("name", "module", "rank"):
        if key in item:
            return item[key]
    if "expert" in item:
        return {key: item[key] for key in ("layer", "router", "expert") if key in item}
    if "router" in item:
        return item["router"]
    return dict(item)


def _where(incident: Mapping[str, Any]) -> dict[str, Any]:
    """What an incident names, in one shape for every kind: the MoE layer and router with its
    expert numbers (from 1), and the parameters, modules, layers, gradients, experts or ranks; for an
    activation mismatch the group of ranks compared and the blocks whose outputs differ, and for a
    routing entropy collapse of more than one router every router besides the first.
    At most `WHERE_NAMES` of each, with the count when there are more."""
    where: dict[str, Any] = _ev_kinds._packed_where(incident)
    if isinstance(loss := incident.get("training_loss"), Mapping):
        where["training_loss"] = loss.get("name")
    for key in ("layer", "router"):
        if incident.get(key) is not None:
            where[key] = incident[key]
    if incident.get("kind") == "replica_activation_mismatch" and isinstance(incident.get("group"), list):
        where["group"] = list(incident["group"])
    if incident.get("kind") == "loss_mask_empty":
        if incident.get("dataset_revision") is not None:
            where["dataset_revision"] = incident["dataset_revision"]
        elif isinstance(incident.get("dataset_revisions"), list) and incident["dataset_revisions"]:
            where["dataset_revisions"] = list(incident["dataset_revisions"][:WHERE_NAMES])
        if isinstance(incident.get("microbatches"), list):
            where["microbatches"] = [m.get("mb") for m in incident["microbatches"][:WHERE_NAMES] if isinstance(m, Mapping) and "mb" in m]
    if incident.get("kind") == "resume_config_mismatch" and isinstance(incident.get("changes"), list) and incident["changes"]:
        first = incident["changes"][0] if isinstance(incident["changes"][0], Mapping) else {}
        where["fields"] = [d["field"] for d in first.get("differences") or () if isinstance(d, Mapping) and isinstance(d.get("field"), str)][:WHERE_NAMES]
    for key in ("overloaded", "dead", "parameters", "modules", "layers", "gradients", "experts", "ranks", "blocks",
                "routers"):
        if key == "routers" and not (isinstance(incident.get(key), list) and len(incident[key]) > 1):
            continue
        value = incident.get(key)
        if isinstance(value, Mapping):
            names = list(value)
        elif isinstance(value, list):
            names = [_name(item) for item in value]
        else:
            continue
        if names or key in ("overloaded", "dead"):
            where[key] = names[:WHERE_NAMES]
            if len(names) > WHERE_NAMES:
                where[f"{key}_count"] = len(names)
    return where


def _base_id(kind: Any, step: Any) -> str:
    return f"{kind}@{step}" if isinstance(step, int) and not isinstance(step, bool) else str(kind)


def _entries(opened: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every incident of the evidence with its id: `<kind>@<step>`, and `#2` onwards when the
    same kind is listed at the same step more than once. In the all-ranks view an entry is a
    group of ranks showing the same incident, or an incident of the run as a whole."""
    evidence = opened["evidence"]
    found: list[dict[str, Any]] = []
    if opened["shape"] == "rank":
        # Trigger lookup also enumerates incidents, without opening an MCP source.
        found += [{"incident": i, "rank": opened.get("source", {}).get("rank")}
                  for i in evidence.get("incidents") or () if isinstance(i, dict)]
    else:
        for group in evidence.get("incident_groups") or ():
            if isinstance(group, dict) and isinstance(group.get("incident"), dict):
                found.append({"incident": group["incident"], "group": group})
        found += [{"incident": i, "run_level": True} for i in evidence.get("run_incidents") or () if isinstance(i, dict)]
    seen: dict[str, int] = {}
    for entry in found:
        incident = entry["incident"]
        base = _base_id(incident.get("kind"), incident.get("step"))
        seen[base] = seen.get(base, 0) + 1
        entry["id"] = base if seen[base] == 1 else f"{base}#{seen[base]}"
    return found


def _proven(incident: Mapping[str, Any], meaning: bool = False) -> dict[str, Any]:
    """How the incident's kind's rule has been proven (`kind_support`: "gpu", "cpu" or "untested"), with its words when
    `meaning`; nothing for a kind the table does not hold. Taken from the kind, as `class` is."""
    value = _incident_proven(incident)
    if value is None:
        return {}
    return {"proven": value, **({"proven_meaning": PROVEN_WORDS[value]} if meaning else {})}


def _select_batch(entry, rank, target, answer):
    """Use the requested member's attribution even when another rank supplies the numbers."""
    incident = entry["incident"]
    group = entry.get("group")
    member = entry.get("rank")
    if group:
        representative = group.get("incident_rank")
        member = representative if rank is None else rank
        if member != representative and member in group.get("ranks", ()):
            answer["note"] = f"Measurements are from rank {representative}. Batch attribution is for rank {member}."
    batch = _ev_common._member_batches(incident, group, entry.get("rank")).get(member)
    if batch is None:
        target.pop("batch", None)
        answer["note"] = " ".join(filter(None, (answer.get("note"), _ev_common._BATCH_UNAVAILABLE)))
    else:
        target["batch"] = batch


def _brief(entry: Mapping[str, Any], rank: int | None = None) -> dict[str, Any]:
    incident = entry["incident"]
    out: dict[str, Any] = {
        "id": entry["id"], "kind": incident.get("kind"), "class": _class_of(incident), **_proven(incident),
        "step": incident.get("step"),
        **_since_start(incident),
        "where": _where(incident),
    }
    if incident.get("kind") in _ev_common._BATCH_KINDS:
        _select_batch(entry, rank, out, out)
    if incident.get("kind") == "loss_weighting_mismatch":
        out.update({key: incident[key] for key in ("objective", "observed", "expected", "tolerance") if key in incident})
    if incident.get("kind") == "batch_plan_mismatch":
        out.update({key: incident[key] for key in ("category", "planned", "observed", "lower_bound", "unit", "reason")
                    if key in incident})
    if "training_loss" in incident:
        out["training_loss"] = incident["training_loss"]
        if "step_skipped" in incident:
            out["step_skipped"] = incident["step_skipped"]
    group = entry.get("group")
    if group is not None:
        ranks = group.get("ranks") or []
        out.update({
            "on_ranks": _ranges(ranks), "rank_count": len(ranks),
            "on_all_judged_ranks": group.get("on_all_judged_ranks"), "numbers_differ": group.get("numbers_differ"),
        })
    elif entry.get("run_level"):
        out["on_ranks"] = "the run as a whole"
    return out


def _not_checked(opened: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What was not checked, as the evidence lists it; in the all-ranks view each rank's own
    entries are gathered, with the ranks that list them."""
    evidence = opened["evidence"]
    listed = [dict(item) for item in evidence.get("not_checked") or () if isinstance(item, dict)]
    if opened["shape"] == "rank":
        return listed
    by_text: dict[str, dict[str, Any]] = {}
    for entry in [*(evidence.get("ranks") or ()), *(evidence.get("not_checked_by_rank") or ())]:
        for item in entry.get("not_checked") or () if isinstance(entry, dict) else ():
            if isinstance(item, dict):
                held = by_text.setdefault(json.dumps(item, sort_keys=True, default=str), {**item, "ranks": []})
                held["ranks"].append(entry.get("rank"))
    return listed + [{**item, "ranks": _ranges(item["ranks"])} for item in by_text.values()]


def _kinds(opened: Mapping[str, Any], answer: dict[str, Any]) -> None:
    """Put what "no incidents" covers into an answer, under `kinds`: the kinds that were looked
    for with enough history, those still warming up, and those that could not be looked for.
    For a run folder they are the run's (`all_ranks_kinds`), and when the view cannot say,
    `kinds_not_stated` gives the reason in place of `kinds`."""
    evidence = opened["evidence"]
    kinds = all_ranks_kinds(evidence) if opened["shape"] == "all_ranks" else kinds_by_value(evidence)
    if kinds is not None:
        answer["kinds"] = kinds
    elif isinstance(evidence.get("kind_checks_not_stated"), dict):
        answer["kinds_not_stated"] = evidence["kind_checks_not_stated"]


def _summary(evidence: Mapping[str, Any], rank: int | None = None) -> str | None:
    """The evidence's text summary. Every evidence shape an earlier version wrote is read by `incident_summary`
    (held by test_mcp_answers.py), so an error here is a fault of the summary and reaches `call_tool`'s failure
    path, which names it, instead of an answer that silently lacks the summary."""
    if rank is not None and evidence.get("view") == _ev_common.ALL_RANKS_VIEW:
        return _ev_summary._all_ranks_summary(evidence, batch_rank=rank)
    return incident_summary(evidence)


def _rank_counts(evidence: Mapping[str, Any]) -> dict[str, Any]:
    def group(key: str) -> dict[str, Any]:
        ranks = evidence.get(key) or []
        return {"count": len(ranks), "ranks": _ranges(ranks)}

    return {
        "count": evidence.get("rank_count"), "world_size": evidence.get("world_size"),
        "judged": group("judged_ranks"), "unknown": group("unknown_ranks"), "clean": group("clean_ranks"),
        "with_incidents": group("ranks_with_incidents"),
        **({"capture_stopped": {**group("capture_stopped_ranks"), "stops": dict(evidence["capture_stopped"]),
                                "said": capture_stopped_words(evidence["capture_stopped"]),
                                **({"judged": judged_to_stop_words(evidence["judged_to_stop"])}
                                   if evidence.get("judged_to_stop") else {})}}
           if isinstance(evidence.get("capture_stopped"), Mapping) and evidence["capture_stopped"] else {}),
        "note": f"an unknown rank's report is not current: it is not counted as having no incidents. {topic('ranks')}",
    }


def _rank_entry(evidence: Mapping[str, Any], rank: int) -> dict[str, Any]:
    for entry in evidence.get("ranks") or ():
        if isinstance(entry, dict) and entry.get("rank") == rank:
            previous = entry.get("last_report")
            if isinstance(previous, dict) and isinstance(previous.get("incidents"), list):
                incidents = [_ev_common._checked_batch_incident(item, rank) if isinstance(item, dict) else item
                             for item in previous["incidents"]]
                return {**entry, "last_report": {**previous, "incidents": incidents}}
            return entry
    known = _ranges(e.get("rank") for e in evidence.get("ranks") or () if isinstance(e, dict))
    raise ToolError(f"rank {rank} is not in this run. Its ranks are: {known or 'none yet'}.")


def _dropped(opened: Mapping[str, Any]) -> dict[str, Any] | None:
    """The rows the server dropped, for a null key or for a `schema_version` it does not support
    (`unsupported_schema_version`, since wave AA), from the run folder's `watchdog.json` (L22,
    lane Z5, Nov 20, 2026; `runs.dropped_rows`): None for any other source, and when no rank
    dropped a row, so every answer of such a run is as before. Batches refused whole are not
    rows and are not here (`_refused`). An upper bound: a batch sent again after a lost
    acknowledgement is counted again."""
    if "store" not in opened:
        return None
    return _runs_not_stored.dropped_rows(opened["store"]["status"])


def _refused(opened: Mapping[str, Any]) -> dict[str, Any] | None:
    """The batches the server refused whole because a key column was missing or of another type
    (RS10, wave AA; `runs.refused_batches`), from the run folder's `watchdog.json`: None for any
    other source, and when no rank refused one, so every answer of such a run is as before. A
    count of batches, never added to `_dropped`'s rows (lane AB5, Nov 20, 2026)."""
    if "store" not in opened:
        return None
    return _runs_not_stored.refused_batches(opened["store"]["status"])


def _not_newer(opened: Mapping[str, Any]) -> dict[str, Any] | None:
    """The rows the server received and did not store because their step was not above one it had
    kept for their attempt, and the distinct steps among them confirmed late inside one stored part
    (L30, WAVE_AE_CONTRACT.md, section 6; `runs.rows_not_newer`), from the run folder's
    `watchdog.json`: None for any other source, and when no rank has `rows_not_newer`, so every
    answer of such a run is as before. Never added to `_dropped`'s rows."""
    if "store" not in opened:
        return None
    return _runs_not_stored.rows_not_newer(opened["store"]["status"])


def _rank_not_newer(found: Mapping[str, Any] | None, rank: int) -> dict[str, Any] | None:
    """One rank's part of `_not_newer`, `{"rows", "late_steps_confirmed"?, "note"}` with the
    page's sentence of that rank's counts, or None when the rank has none."""
    mine = _rank_dropped(found, rank)
    if mine is None:
        return None
    return {**mine, "note": _runs_not_stored.rows_not_newer_note(mine["rows"], mine.get("late_steps_confirmed", 0))}


def _capture_stopped(opened: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    """Each rank's `capture_stopped` from the run folder's `watchdog.json`, copied as written, by
    rank: empty for any other source and for a rank whose capture did not stop."""
    if "store" not in opened:
        return {}
    status = opened["store"]["status"]
    found: dict[int, dict[str, Any]] = {}
    for entry in (status or {}).get("ranks") or ():
        if isinstance(entry, Mapping) and isinstance(entry.get("capture_stopped"), Mapping):
            rank = entry.get("rank")
            if isinstance(rank, int) and not isinstance(rank, bool):
                found[rank] = copy.deepcopy(dict(entry["capture_stopped"]))
                if "reason" in found[rank]:
                    found[rank]["reason"] = _stop_reason(found[rank]["reason"])
    return found


def _dropped_shown(dropped: Any) -> Any:
    """`dropped_rows` or `refused_batches` as an answer shows it: the total and the keys whole,
    and the ranks up to `PER_RANK_ROWS` (`ranks_omitted` counts the rest; `rank=` gives one
    rank's). A missing key or an old sender usually hits every rank, so the list would otherwise
    grow with the run."""
    if not isinstance(dropped, dict) or len(dropped.get("ranks") or ()) <= PER_RANK_ROWS:
        return dropped
    return {**dropped, "ranks": dropped["ranks"][:PER_RANK_ROWS], "ranks_omitted": len(dropped["ranks"]) - PER_RANK_ROWS}


def _rank_dropped(dropped: Mapping[str, Any] | None, rank: int) -> dict[str, Any] | None:
    """One rank's part of `_dropped` (`{"rows", "by_key"}`) or of `_refused` (`{"batches",
    "by_key"}`), or None when it dropped or refused none."""
    for item in (dropped or {}).get("ranks") or ():
        if item.get("rank") == rank:
            return {key: value for key, value in item.items() if key != "rank"}
    return None


MEASUREMENT_BLOCKS = ("gradient_trend", "attention_trends", "update_trends", "weight_jumps")
EVIDENCE_BLOCKS = ("skipped_updates", "skipped_updates_by_rank", "checkpoint_tensors", "checkpoint_tensors_by_rank",
                   "resume_config", "microbatches", "microbatches_by_rank", "training_loss", "training_loss_by_rank",
                   "loss_weighting", "loss_weighting_by_rank", "batch_plan", "batch_plan_by_rank",
                   *MEASUREMENT_BLOCKS,
                   *(f"{name}_by_rank" for name in MEASUREMENT_BLOCKS), "moe_source_by_rank")
KIND_CHECK_KEYS = ("parameters_not_judged", "parameters_not_judged_by_rank", "modules_not_judged", "coverage",
                   "starting_state", "categories", "pending", "pending_by_rank",
                   "modules_not_judged_by_rank", "starting_state_by_rank", "routers_not_judged",
                   "routers_not_judged_by_rank", "reasons_not_judged", "reasons_not_judged_by_rank")
_SKIPS = ("skipped_updates", "skipped_updates_by_rank")
INCIDENT_BLOCKS = {
    "resume_incomplete": ("checkpoint_tensors", "checkpoint_tensors_by_rank"),
    "resume_config_mismatch": ("resume_config",),
    "loss_weighting_mismatch": ("loss_weighting", "loss_weighting_by_rank"),
    "batch_plan_mismatch": ("batch_plan", "batch_plan_by_rank"),
    "non_finite": (*_SKIPS, "training_loss", "training_loss_by_rank"),
    **{kind: _SKIPS for kind in ("update_spike", "stalled_weights", "loss_scale_trouble")},
    "grad_spike": (*_SKIPS, "gradient_trend", "gradient_trend_by_rank"),
    "update_spike": (*_SKIPS, "update_trends", "weight_jumps", "update_trends_by_rank", "weight_jumps_by_rank"),
    **{kind: ("attention_trends", "attention_trends_by_rank")
       for kind in ("attention_collapse", "attention_uniform", "attention_logit_growth")},
    **{kind: ("moe_source_by_rank",) for kind in ("moe_imbalance", "starved_experts", "routing_entropy_collapse")},
}

SCORE_WORDS = {
    "short_history": "no score: fewer than 10 earlier values",
    "no_dispersion": "no score: the earlier values had zero median absolute deviation",
}
ROUTING_WORDS = {
    "dispatched": "the dispatched assignments",
    "requested": "the assignments the router asked for",
    "unknown": "the assignments the model gave; whether a capacity limit was applied before this point is not known",
}


def score_display(entry: Mapping[str, Any]) -> str | None:
    """The words for an entry's `score` (`score 31.2`, or why there is none); None for an entry
    that has neither `score` nor `score_note`, as one written before the score."""
    if "score" not in entry and "score_note" not in entry:
        return None
    score = entry.get("score")
    if _finite(score) is not None:
        return f"score {score:.1f}"
    return SCORE_WORDS.get(str(entry.get("score_note")), "no score")


def _scores(incident: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each `ratio` of an incident that has a score beside it, with the words: the incident's own,
    then those of its `parameters` and `modules`, in their order."""
    found: list[dict[str, Any]] = []

    def add(at: str, entry: Mapping[str, Any]) -> None:
        said = score_display(entry)
        if said is not None and "ratio" in entry:
            found.append({"at": at, "ratio": entry.get("ratio"), "score": entry.get("score"),
                          **({"score_note": entry["score_note"]} if "score_note" in entry else {}), "display": said})

    add("incident", incident)
    for key in ("parameters", "modules", "routers"):
        listed = incident.get(key)
        for item in listed if isinstance(listed, list) else ():
            if isinstance(item, Mapping):
                name = item.get("name", item.get("module", item.get("router")))
                add(f"{key}: {name}" + (f" ({item['stat']})" if isinstance(item.get("stat"), str) else ""), item)
    return found


def _since_start(incident: Mapping[str, Any]) -> dict[str, Any]:
    """For a `moe_imbalance` incident of a router flagged since its first sample (part 3): when it
    began (`step`) and when it became reportable, kept apart, with the words. Empty otherwise."""
    if incident.get("since_start") is not True:
        return {}
    return {"since_start": True, "reportable_step": incident.get("reportable_step"),
            "when": f"collapsed since step {incident.get('step')}, reportable at step {incident.get('reportable_step')}"}


def routing_words(source: Any) -> str | None:
    """The words for one router's `moe_source` entry (`{"form", "point"}`); None without one."""
    return ROUTING_WORDS.get(source.get("point")) if isinstance(source, Mapping) else None


def _routing(sources: Any, routers: Iterable[Any] | None = None) -> dict[str, Any]:
    """`moe_source` (of `routers`, when given) and `moe_source_words` beside it; empty when the
    evidence or records have no `moe_source`, so a reader makes no claim."""
    if not isinstance(sources, Mapping):
        return {}
    wanted = set(routers) if routers is not None else None
    kept = {router: _ev_common._routing_source(entry) for router, entry in sources.items()
            if isinstance(entry, Mapping) and (wanted is None or router in wanted)}
    if not kept:
        return {}
    words = {router: said for router, entry in kept.items() if (said := routing_words(entry)) is not None}
    return {"moe_source": kept, **({"moe_source_words": words} if words else {})}


def _kind_check_keys(evidence: Mapping[str, Any], kinds: Iterable[Any] | None = None) -> dict[str, Any] | None:
    """`{kind: {...}}`: of each kind's entry in the evidence's `kind_checks` (of `kinds`, when
    given), the keys of `KIND_CHECK_KEYS` it has and its `note` when it is `NO_PEER_WORDS`, as the
    entry has them; None when no entry has any, so the answer has no such key."""
    checks = evidence.get("kind_checks")
    if not isinstance(checks, Mapping):
        return None
    wanted = set(kinds) if kinds is not None else None
    found: dict[str, Any] = {}
    for kind, check in checks.items():
        if not isinstance(check, Mapping) or (wanted is not None and kind not in wanted):
            continue
        kept = {key: copy.deepcopy(check[key]) for key in KIND_CHECK_KEYS if key in check}
        if check.get("note") == NO_PEER_WORDS:
            kept["note"] = NO_PEER_WORDS
        if kept:
            found[kind] = kept
    return found or None


def _carry_blocks(evidence: Mapping[str, Any], answer: dict[str, Any], keys: Iterable[str] = EVIDENCE_BLOCKS,
                  ranks: Iterable[Any] | None = None) -> None:
    """Put the evidence's blocks of `keys` into `answer`, copied, each only where the evidence has
    it. `ranks` keeps an all-ranks list's entries of those ranks only, with no key when none is
    left. An all-ranks list has one entry a judged rank, so it is listed up to `PER_RANK_ROWS`
    entries, with `<key>_omitted` counting the rest (`rank=` gives any rank's), as the dropped
    rows' ranks are. The evidence is the kept one, so nothing of it is changed."""
    wanted = set(ranks) if ranks is not None else None
    for key in keys:
        value = evidence.get(key)
        if key == "moe_source_by_rank":
            value = [{"rank": row["rank"], "moe_source": _routing(row["moe_source"]).get("moe_source", {})}
                     for row in value if isinstance(row, Mapping) and type(row.get("rank")) is int
                     and isinstance(row.get("moe_source"), Mapping)] if isinstance(value, list) else []
        if isinstance(value, Mapping) and value:
            answer[key] = copy.deepcopy(dict(value))
        elif isinstance(value, list) and value:
            kept = [e for e in value if isinstance(e, Mapping) and (wanted is None or e.get("rank") in wanted)]
            if kept:
                answer[key] = copy.deepcopy(kept[:PER_RANK_ROWS])
            if len(kept) > PER_RANK_ROWS:
                answer[f"{key}_omitted"] = len(kept) - PER_RANK_ROWS


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _strict_number(value: Any) -> Any:
    """A recorded value for a reply: six significant digits, and a NaN or Inf as the string the
    capture writes for it, because strict JSON has neither."""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return float(f"{value:.6g}")
    if isinstance(value, str) and value not in ("nan", "inf", "-inf"):
        return None
    return value


def _too_large(value: Any) -> bool:
    """An integer no float holds (10**400: `Session.log` takes it and the capture writes it)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    try:
        float(value)
    except OverflowError:
        return True
    return False


def _finite(value: Any) -> int | float | None:
    """A finite number as recorded, else None: a bool, anything not a number, NaN, an Inf and an
    integer too large for a float (`_too_large`, BUG-25, wave AO: `math.isfinite` raised on it)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or _too_large(value) or not math.isfinite(value):
        return None
    return value


#: The keys of a row of the report's `progress.ranks` that the tools leave out: the look's state and reason are the
#: answer's own, and the report's revision, time and last known incidents are not.
_ROW_LEFT_OUT = ("report_state", "report_reason")


def _freshness(opened: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    """How far the judgment of what `opened` holds reaches, as `tensorquill report` says it of the same source: the
    run's block (the report's `progress.freshness`), and for a run folder in a store each rank's row (a row of the
    report's `progress.ranks` without the look's state and reason, which the answer gives beside it), from the one
    look `Source.open` read (`evidence_report_store._store_look`); None for any other source, which has no rows. A store's rows
    are `evidence_report_store._freshness_rows` and its block `_run_freshness`; saved evidence's block is
    `evidence_report._progress`, which says when the evidence does not tell how far its records reach (`stated`
    false); a capture is judged here from every record read, so its block is current through its last training step,
    as the report of a records file has it."""
    from . import evidence_report as _ev_report
    from . import evidence_report_store as _ev_store

    evidence, store = opened["evidence"], opened.get("store")
    if store is not None:
        keep = sorted(e["rank"] for e in evidence.get("ranks") or () if isinstance(e, Mapping))
        rows = _ev_store._freshness_rows(evidence, store["unreadable"], store["disagree"], keep)
        return (_ev_store._run_freshness(rows, store["status"]),
                [{key: value for key, value in row.items() if key not in _ROW_LEFT_OUT} for row in rows])
    if opened["source"].get("kind") == "capture":
        last = (opened["source"].get("steps") or {}).get("last")
        if type(last) is int:
            return {"stated": True, "current": True, "why": None, "judged_to_step": last, "records_to_step": last,
                    "unjudged_steps": 0}, None
        return {"stated": True, "current": False, "why": _ev_report._NO_TRAINING_ROW, "judged_to_step": None,
                "records_to_step": None, "unjudged_steps": None}, None
    return dict(_ev_report._progress(evidence)[0]["freshness"]), None


def _not_current_first(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`rows` with the ranks that are not current first, then the others, each part by rank."""
    return sorted(rows, key=lambda row: (row["current"] is True, row["rank"]))


def topic(name: str) -> str:
    """How a note names the guide's topic that explains its block (`mcp_guide.TOPICS`): as where more is, not as a
    step to take."""
    return f"More in get_guide topic {name}."


_MEASURED = "A description of the run with no threshold: no rule reads it, and it is never a finding."
#: The note a block that an answer holds only sometimes carries inside it, in an MCP answer only (never in the
#: evidence, a report or the command line's JSON): what the block is or what is most often misread in it, and the
#: guide's topic. A list of such a block (`<key>_by_rank`) has the same words beside it, as `<key>_by_rank_note`.
BLOCK_NOTES: dict[str, tuple[str, str]] = {
    "skipped_updates": ("Updates skipped, by who reported them: a non-finite gradient on an update the caller or the"
                        " optimizer skipped raises no incident and shows only under `non_finite_gradients`.",
                        "updates"),
    "microbatches": ("How many microbatches each update covered: a layer's mean, std and zero_frac are of the last"
                     " one.", "updates"),
    "batch_plan": ("The declared batch plan: a part still pending is not matched.", "updates"),
    **{key: (_MEASURED, "updates") for key in MEASUREMENT_BLOCKS},
    "head_trends": ("The probe's head numbers over the run: values with no threshold, never an incident.", "updates"),
    "checkpoint_tensors": ("What a judged resume's load found of the checkpoint's tensors: only an entry `compared`"
                           " was matched.", "incident"),
    "writers": ("Another process wrote this run ID and rank at once: this file is one of the rank's writers, not the"
                " rank's whole.", "records"),
    "stopped_stacks": ("Where the stopped ranks' main threads were: an observation, never the cause; a group is called"
                       " odd only when `verdict` is odd_group.", "stalls"),
}
BATCH_NOTE = ("The batch at the incident's rank, attempt and step: association, not cause; check `incomplete`"
              " first.", "incident")
KIND_CHECKS_NOTE = ("What `kinds` leaves out of a kind's entry: what it did not judge, its coverage, or no peer to"
                    " compare with.", "not_checked")
ATTRIBUTION_NOTE = ("An inconclusive verdict names no rank: which replica is wrong is not known, and that is not a"
                    " clean result.", "ranks")
CHECKED_NOTE = ("A kind one run did not look for cannot be called absent there: only `checked` in `absent_from` means"
                " that run looked.", "compare")
#: A block keyed by data (a router's name) whose `_by_rank` list carries a note beside it; the block itself has none.
LIST_NOTES = {"moe_source": ("How each rank's capture read the routing: only `point` dispatched gives the dispatched"
                             " assignments.", "benign_causes")}
FRESHNESS_NOTE = ("The row's evidence does not cover the newest step its records reach: the steps after"
                  " `judged_to_step` are not judged, and unless `why` is records_newer the row's state is unknown.",
                  "records")
#: The blocks whose note the evidence already gives; the MCP answer adds the topic to it.
NOTED_BLOCKS = {"rows_not_newer": "records", "dropped_rows": "records", "refused_batches": "records"}


def _with_note(block: Mapping[str, Any], words: str, name: str) -> dict[str, Any]:
    """`block`, copied, with `note`: its own note with the topic after it where it has one, else `words` and the
    topic."""
    own = block.get("note")
    if isinstance(own, str) and own:
        if own.endswith(topic(name)):
            return dict(block)
        return {**block, "note": f"{own.rstrip()}{'' if own.rstrip().endswith('.') else '.'} {topic(name)}"}
    return {**block, "note": f"{words} {topic(name)}"}


def _noted_level(level: dict[str, Any]) -> None:
    """The notes of `BLOCK_NOTES` and `kind_checks` on one mapping that holds blocks (an answer, its `rank` entry),
    each only where the block is."""
    for key, (words, name) in {**BLOCK_NOTES, **LIST_NOTES}.items():
        if key in BLOCK_NOTES and isinstance(level.get(key), Mapping) and level[key]:
            level[key] = _with_note(level[key], words, name)
        listed = f"{key}_by_rank"
        if isinstance(level.get(listed), list) and level[listed]:
            level[f"{listed}_note"] = f"{words} {topic(name)}"
    if isinstance(level.get("kind_checks"), Mapping) and level["kind_checks"]:
        level["kind_checks_note"] = f"{KIND_CHECKS_NOTE[0]} {topic(KIND_CHECKS_NOTE[1])}"


def _noted_incident(incident: Any) -> Any:
    """An incident as an answer holds it, copied, with the note of its `batch` and, when an entry of its
    `attribution` is inconclusive, `attribution_note` beside that list."""
    if not isinstance(incident, Mapping):
        return incident
    out = dict(incident)
    if isinstance(out.get("batch"), Mapping) and out["batch"]:
        out["batch"] = _with_note(out["batch"], *BATCH_NOTE)
    if isinstance(out.get("attribution"), list) and any(
            isinstance(e, Mapping) and e.get("verdict") == "inconclusive" for e in out["attribution"]):
        out["attribution_note"] = f"{ATTRIBUTION_NOTE[0]} {topic(ATTRIBUTION_NOTE[1])}"
    return out


def _noted_counts(value: Any) -> Any:
    """`value`, each mapping in it copied, with the topic after the note of each block of `NOTED_BLOCKS` in it."""
    if isinstance(value, list):
        return [_noted_counts(item) for item in value]
    if not isinstance(value, Mapping):
        return value
    out = {key: _noted_counts(item) for key, item in value.items()}
    for key, name in NOTED_BLOCKS.items():
        if isinstance(out.get(key), Mapping) and isinstance(out[key].get("note"), str):
            out[key] = _with_note(out[key], "", name)
    return out


def _noted_rank_counts(entry: dict[str, Any]) -> None:
    """One rank's `dropped_rows` and `refused_batches` in an answer's `rank` entry, which the evidence gives without
    the run's note: the note of the run's block, with the topic. A rank's entry in `per_rank` has none (the run's
    block beside it has it)."""
    for key in ("dropped_rows", "refused_batches"):
        block = entry.get(key)
        if isinstance(block, Mapping) and "note" not in block:
            words = (_runs_not_stored.REFUSED_BATCHES_NOTE if key == "refused_batches"
                     else _runs_not_stored.DROPPED_ROWS_NOTE_WITH_VERSIONS
                     if _runs_not_stored.UNSUPPORTED_VERSION_KEY in (block.get("by_key") or {})
                     else _runs_not_stored.DROPPED_ROWS_NOTE)
            entry[key] = {**block, "note": f"{words}. {topic(NOTED_BLOCKS[key])}"}


#: The note beside the incidents of an answer that carries one of class observation (a stall among them), once per
#: answer: what such an incident claims, never that the run is sound.
OBSERVATIONS_NOTE = ("An incident of class observation claims no failure: none is concluded from it, and it does not"
                     " make the run sound.", "benign_causes")
#: The note beside an answer's `incidents` when that list is empty, whatever its filter or page.
INCIDENTS_NOTE = ("An empty incident list is not a clean run: it speaks only for the kinds checked and the steps"
                  " judged, and for this filter and page.", "kinds")
#: Where an answer carries incidents, the key the note of observations stands beside first.
_CARRIERS = ("incidents", "incident", "incidents_at_step")


def _beside(answer: dict[str, Any], anchor: str | None, key: str, value: str) -> dict[str, Any]:
    """`answer`, copied, with `key` right after `anchor` (at the end where `anchor` is None)."""
    out: dict[str, Any] = {}
    for name, item in answer.items():
        if name != key:
            out[name] = item
        if name == anchor:
            out[key] = value
    if anchor is None:
        out[key] = value
    return out


def incident_notes(answer: Any) -> Any:
    """`answer` with `observations_note` beside its incidents when one it carries (`incidents`, `incident`,
    `incidents_at_step`, `run_incidents_apart.incidents`, `rank.last_report.incidents`) is of class observation, and
    `incidents_note` beside `incidents` when that list is empty and has no note of its own, each taken out where it no
    longer holds (`fit` calls it again after a cut). Incidents in another shape (by kind and run in `compare_runs`, a
    rank's kinds in `per_rank`) are not read. The answer's own `note` is not touched."""
    if not isinstance(answer, Mapping):
        return answer
    out = dict(answer)
    carried: list[Any] = []
    if isinstance(out.get("incident"), Mapping):
        carried.append(out["incident"])
    for key in ("incidents", "incidents_at_step"):
        if isinstance(out.get(key), list):
            carried += out[key]
    apart, rank = out.get("run_incidents_apart"), out.get("rank")
    last = rank.get("last_report") if isinstance(rank, Mapping) else None
    for holder in (apart, last):
        if isinstance(holder, Mapping) and isinstance(holder.get("incidents"), list):
            carried += holder["incidents"]
    seen = any(isinstance(item, Mapping) and _class_of(item) == "observation" for item in carried)
    words = f"{OBSERVATIONS_NOTE[0]} {topic(OBSERVATIONS_NOTE[1])}"
    out.pop("observations_note", None)
    if seen:
        out = _beside(out, next((key for key in _CARRIERS if key in out), None), "observations_note", words)
    empty = f"{INCIDENTS_NOTE[0]} {topic(INCIDENTS_NOTE[1])}"
    if isinstance(out.get("incidents"), list):
        if out["incidents"] and out.get("incidents_note") == empty:
            out.pop("incidents_note")
        elif not out["incidents"] and not isinstance(out.get("incidents_note"), str):
            out = _beside(out, "incidents", "incidents_note", empty)
    return out


def with_notes(answer: Any) -> Any:
    """A tool's answer with the note of each block it holds that an answer holds only sometimes, inside the block (a
    list's beside it), each naming the guide's topic that explains it. Nothing is added where a block is absent, and
    nothing to the answer's own `note`. Every mapping of the answer is copied, so the evidence it was made from is not
    changed."""
    if not isinstance(answer, Mapping):
        return answer
    out = _noted_counts(answer)
    _noted_level(out)
    if isinstance(out.get("rank"), Mapping):
        out["rank"] = dict(out["rank"])
        _noted_level(out["rank"])
        _noted_rank_counts(out["rank"])
    if isinstance(out.get("incident"), Mapping):
        out["incident"] = _noted_incident(out["incident"])
    if isinstance(out.get("incidents"), list):
        out["incidents"] = [_noted_incident(item) for item in out["incidents"]]
    checked = out.get("checked")
    if isinstance(checked, Mapping) and (checked.get("differs") or checked.get("not_said_by")):
        out["checked"] = _with_note(checked, *CHECKED_NOTE)
    if isinstance(out.get("runs"), list):
        out["runs"] = [{**row, "freshness": _with_note(row["freshness"], *FRESHNESS_NOTE)}
                       if isinstance(row, Mapping) and isinstance(row.get("freshness"), Mapping) and row["freshness"]
                       else row for row in out["runs"]]
    return incident_notes(out)
