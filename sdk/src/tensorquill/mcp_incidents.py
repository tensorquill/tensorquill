"""The MCP server's incident tools: `list_incidents` (what the detectors found, with the run state and what was not
checked, one page of the list at a call, with the order of the list and the cursor that goes on with it) and
`get_incident` (one incident in full, by its list id or its lookup id, with the context of its samples and where to
look next).

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `compact`, `evidence_common`, `evidence_status`, `mcp_source`,
`mcp_render` and `mcp_lookup`. It must not import `mcp_server`, `mcp_tools` or `mcp_protocol`, which import it.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from typing import Any, Callable, Mapping

from . import evidence_common as _ev_common
from . import evidence_status as _ev_status

from . import compact as _compact
from .evidence_common import ATTN_KINDS, _router_total
from .mcp_source import ToolError, _ranges, Source, _integer
from .mcp_render import (
    _class_of,
    _name,
    _where,
    _entries,
    _proven,
    _brief,
    _select_batch,
    _not_checked,
    _kinds,
    _summary,
    _rank_counts,
    _rank_entry,
    _dropped,
    _refused,
    _not_newer,
    _rank_not_newer,
    _rank_dropped,
    INCIDENT_BLOCKS,
    _scores,
    _since_start,
    _routing,
    _kind_check_keys,
    _carry_blocks,
    _strict_number,
)
from .mcp_lookup import _parse_lookup, _looked_up, _NotIdentifiable, _delivery_id_hint, _STALL_KINDS
from .mcp_render import _freshness, _not_current_first


DEFAULT_INCIDENTS = 50
MAX_INCIDENTS = 200
#: The most ranks' rows `list_incidents` gives in `freshness`, which rides every page.
FRESHNESS_ROWS = 16
#: How many steps on either side of an incident's step its follow-up reads.
FOLLOW_STEPS = 20


TOP_EXPERTS = 8


CLASS_MEANINGS = {
    "invariant": "something that should never happen in a healthy run, by a fixed rule",
    "anomaly": "a statistical judgement against a baseline, the run's own history",
    "observation": "context that claims no failure, such as an intended change at a resume",
    "unclassified": "a kind this version does not know: the run state counts it as a failure",
}



ORDERS = ("default", "priority")
CLASS_PRIORITY = ("invariant", "anomaly", "observation")
_BOUND = ("offset", "order", "rank", "incident_class", "total", "digest")
_NOT_A_CURSOR = ("`cursor` is not a cursor list_incidents gave: pass `pagination.next_cursor` exactly as it was returned,"
                 " or leave `cursor` out to start the list again.")


def _word(arguments: Mapping[str, Any], name: str, allowed: tuple[str, ...]) -> str | None:
    value = arguments.get(name)
    if value is not None and (not isinstance(value, str) or value not in allowed):
        raise ToolError(f"`{name}` must be one of: {', '.join(allowed)}.")
    return value


def _cursor(offset: int, order: str, rank: int | None, incident_class: str | None, total: int, digest: str) -> str:
    """Where a list goes on, as one word of letters and digits: the selection (`rank`, `incident_class`), the order,
    the offset, and the length and the digest of the whole sequence the page was cut from. It is the base64 of JSON
    that holds digits, lowercase letters and JSON's own marks alone, which gives no `-`, `_` or `=`. It holds no text
    of the run: the digest is a SHA-256."""
    bound = {"v": 1, "offset": offset, "order": order, "rank": rank, "incident_class": incident_class, "total": total,
             "digest": digest}
    text = json.dumps(bound, separators=(",", ":"), sort_keys=True)
    return base64.urlsafe_b64encode(text.encode("ascii")).rstrip(b"=").decode("ascii")


def _read_cursor(text: Any) -> dict[str, Any]:
    """What `_cursor` bound, read from the very text it gave. Any other value is refused with one sentence that
    repeats nothing of it: a text `_cursor` would not give for what it decodes to, one of more than 512 characters,
    one with a key more or less, a number where a word belongs."""
    def whole(value: Any) -> bool:
        return type(value) is int and value >= 0

    try:
        if not isinstance(text, str) or not 0 < len(text) <= 512 or not text.isascii() or not text.isalnum():
            raise ValueError
        bound = json.loads(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)))
        if not (isinstance(bound, dict) and set(bound) == {"v", *_BOUND} and type(bound["v"]) is int and bound["v"] == 1
                and whole(bound["offset"]) and whole(bound["total"]) and bound["order"] in ORDERS
                and (bound["rank"] is None or whole(bound["rank"]))
                and (bound["incident_class"] is None or bound["incident_class"] in CLASS_MEANINGS)
                and isinstance(bound["digest"], str) and _cursor(*(bound[key] for key in _BOUND)) == text):
            raise ValueError
    except (ValueError, TypeError, RecursionError):
        raise ToolError(_NOT_A_CURSOR) from None
    return bound


def _priority(entry: Mapping[str, Any], place: int) -> tuple[Any, ...]:
    """Where an entry stands in the order `priority`: by its class (invariant, anomaly, observation, then any
    other), its step (an incident with no step after those with one), its kind, the lowest rank that shows it (an
    incident of the run as a whole first) and `place`, its place in the evidence's own list, which is what numbers
    its id."""
    incident = entry["incident"]
    found, step = _class_of(incident), incident.get("step")
    stepped = isinstance(step, int) and not isinstance(step, bool)
    ranks = (entry["group"].get("ranks") or ()) if "group" in entry else (entry.get("rank"),)
    numbers = [rank for rank in ranks if isinstance(rank, int) and not isinstance(rank, bool)]
    return (CLASS_PRIORITY.index(found) if found in CLASS_PRIORITY else len(CLASS_PRIORITY), not stepped,
            step if stepped else 0, str(incident.get("kind")), min(numbers) if numbers else -1, place)


def _who(entry: Mapping[str, Any]) -> Any:
    """The ranks that show an entry, as the digest of a sequence reads them: an id alone does not tell one rank's
    incident from the same kind at the same step on another rank."""
    if "group" in entry:
        return _ranges(entry["group"].get("ranks") or [])
    return "run" if entry.get("run_level") else entry.get("rank")


def _attempts(entry: Mapping[str, Any], found_by: Mapping[Any, Mapping[Any, Any]] | None = None) -> list[Any]:
    """The attempts an entry names, as the digest of a sequence reads them: an id names no attempt, so a later attempt
    that finds the same kind at the same step again on the same ranks holds another incident. They are read where
    `mcp_context._named_attempt` reads them: the incident's own `attempt` and its batch's, and in a group of ranks
    each rank's batch (`batches_by_rank`); a value that is not a whole number reads as None. A reader of a stored
    report leaves out the `attempt` a judge adds to a kind that names none, so for a store and a capture
    `Source.open` keeps beside the evidence the attempts that found each kind at each step on each rank (`found_by`),
    and they are read for every rank the entry names, also those whose batch the entry does not hold. Saved evidence
    has no `found_by`: there an incident that names no attempt is told apart by its id and ranks alone."""
    incident, group = entry["incident"], entry.get("group") or {}
    batch = incident.get("batch") if isinstance(incident.get("batch"), Mapping) else {}
    members = group.get("batches_by_rank") if isinstance(group.get("batches_by_rank"), list) else []

    def whole(value: Any) -> int | None:
        return value if type(value) is int else None

    named = [whole(incident.get("attempt")), whole(batch.get("attempt")),
             [[whole(member.get("rank")), whole(member.get("attempt"))] for member in members if isinstance(member, Mapping)]]
    if found_by is not None:
        kind, step = incident.get("kind"), incident.get("step")
        ranks = (group.get("ranks") or []) if "group" in entry else [entry.get("rank")]
        named.append([[rank, ((found_by.get(rank) or {}).get(kind) or {}).get(step, [])
                       if isinstance(kind, str) and type(step) is int else []] for rank in ranks])
    return named


def list_incidents(source: Source, arguments: Mapping[str, Any],
                   fitted: Callable[[dict[str, Any], Callable[[int], dict[str, Any]]], dict[str, Any]] | None = None) -> dict[str, Any]:
    """One page of the list of incidents, with the run state and what was not checked.

    The list is every incident of the run, or of `rank`, and of `incident_class` alone when one is named, in one
    order that is fixed over the whole of it before a page is cut: `default`, the evidence's own, or `priority`
    (`_priority`). The page is `limit` incidents from `offset`, and is never put in another order afterwards.
    `pagination` says where the page stands and counts by what is returned, never by `limit`: `next_offset` is
    `offset` and `returned` together, and `next_cursor` and `next_call` go on from there, all three null on the
    last page. `incident_count` and `by_class` stay those of the run or the rank, and `incidents_omitted` counts
    every incident of them that this answer does not list.

    `fitted` is the reply's fitter (`mcp_protocol`): given the answer and how its `pagination` reads when only the
    first so many of the page are returned, it gives the answer as it is sent, cleaned and cut to the reply line.
    So the page that is returned is the longest start of the page asked for that fits, at least one incident, and
    `pagination` is of that. Without `fitted` the page is all that `limit` asks for.

    With no `order`, no `cursor` and no `offset` above 0, the order is `default` unless the fitter had to leave
    incidents of the page out: then the page is cut again from the order `priority`, so that what is shown first
    matters most, and `pagination.order` says so. An incident that cannot be shown even alone (its id, kind, class
    and step are never cut) is the fitter's error, with the offset to go on from after it.

    A cursor carries the selection, the order, the offset, and the length and a digest of the whole sequence
    (`_cursor`); an argument beside it that names another selection, order or offset is refused. When the sequence
    read now is not the one the cursor was given for, `snapshot_changed_since_cursor` is true and `previous_total`
    is the length it had; the page is cut from the sequence as it is now, which can be empty. The digest is of each
    entry's id, the ranks that show it and the attempts it names or that found it (`_attempts`), in order: the same
    kind at the same step found again by a later attempt is a change of the sequence, and a change of an incident's
    numbers alone is not. Saved evidence that names no attempt for an incident cannot show that change for it."""
    rank = _integer(arguments, "rank", minimum=0)
    limit = _integer(arguments, "limit", minimum=1, maximum=MAX_INCIDENTS) or DEFAULT_INCIDENTS
    offset = _integer(arguments, "offset", minimum=0)
    order = _word(arguments, "order", ORDERS)
    wanted = _word(arguments, "incident_class", tuple(CLASS_MEANINGS))
    held = _read_cursor(arguments["cursor"]) if arguments.get("cursor") is not None else None
    if held is not None:
        for name, given in (("rank", rank), ("offset", offset), ("order", order), ("incident_class", wanted)):
            if given is not None and given != held[name]:
                raise ToolError(f"`{name}` does not agree with `cursor`: a cursor goes on with the list it was given for."
                                " Pass it with `limit` alone, or leave it out to start another list.")
        rank, offset, order, wanted = held["rank"], held["offset"], held["order"], held["incident_class"]
    asked_rank, choose, offset = rank, order is None and held is None and not offset, offset or 0
    opened = source.open(rank)
    evidence, found_by = opened["evidence"], opened.get("found_by")
    entries = _entries(opened)
    place = {id(entry): number for number, entry in enumerate(entries)}
    answer: dict[str, Any] = {"source": opened["source"]}
    if opened["shape"] == "all_ranks":
        rank = rank if rank is not None else opened["default_rank"]
        answer["ranks"] = _rank_counts(evidence)
        if rank is not None:
            entry = _rank_entry(evidence, rank)
            detection = entry.get("detection") or {}
            entries = [e for e in entries if "group" in e and rank in (e["group"].get("ranks") or ())]
            answer["rank"] = {
                "rank": rank, "judged": detection.get("judged"), "report": detection.get("state"),
                "reason": detection.get("reason"),
                "note": "only this rank's incidents are listed; incidents of the run as a whole are left out",
            }
            if isinstance(detection.get("capture_stopped"), Mapping):
                answer["rank"]["note"] = (_ev_status.capture_stopped_words({rank: detection["capture_stopped"]})
                                          + "; only this rank's incidents are listed")
            elif not detection.get("judged"):
                answer["rank"]["note"] = (
                    "this rank's report is not current, so nothing is said about incidents on it; an empty list"
                    " here does not mean it has none (get_all_ranks_status with rank= gives its last report)"
                )
            mine = _rank_dropped(_dropped(opened), rank)
            if mine is not None:
                answer["rank"]["dropped_rows"] = mine
            refused = _rank_dropped(_refused(opened), rank)
            if refused is not None:
                answer["rank"]["refused_batches"] = refused
            not_newer = _rank_not_newer(_not_newer(opened), rank)
            if not_newer is not None:
                answer["rank"]["rows_not_newer"] = not_newer
    state = evidence.get("run_state")
    answer["run_state"] = state if isinstance(state, dict) else None
    if not isinstance(state, dict):
        answer["run_state_note"] = "this evidence file carries no run_state (it was written by an older version)"
    freshness, rows = _freshness(opened)
    if rows is not None:
        if rank is not None:
            freshness["ranks"] = [row for row in rows if row["rank"] == rank]
        else:
            freshness["ranks"] = _not_current_first(rows)[:FRESHNESS_ROWS]
            if len(rows) > FRESHNESS_ROWS:
                freshness["ranks_omitted"] = len(rows) - FRESHNESS_ROWS
        freshness["ranks_not_current"] = sum(1 for row in rows if row["current"] is not True)
    answer["freshness"] = freshness
    by_class: dict[str, list[Any]] = {}
    for entry in entries:
        kinds = by_class.setdefault(_class_of(entry["incident"]), [])
        if entry["incident"].get("kind") not in kinds:
            kinds.append(entry["incident"].get("kind"))
    answer["incident_count"] = len(entries)
    answer["by_class"] = by_class
    answer["incidents"], answer["incidents_omitted"], answer["pagination"] = [], 0, {}
    answer["not_checked"] = _not_checked(opened)
    _kinds(opened, answer)
    if isinstance(evidence.get("detection"), dict):
        answer["detection"] = evidence["detection"]
    if isinstance(evidence.get("run_end"), dict):
        answer["run_end"] = evidence["run_end"]
    if isinstance(evidence.get("writers"), dict):
        answer["writers"] = evidence["writers"]
    if isinstance(evidence.get("head_trends"), dict):
        answer["head_trends"] = evidence["head_trends"]
    _carry_blocks(evidence, answer, ranks=[rank] if opened["shape"] == "all_ranks" and rank is not None else None)
    answer.update(_routing(evidence.get("moe_source")))
    kind_keys = _kind_check_keys(evidence)
    if kind_keys is not None:
        answer["kind_checks"] = kind_keys
    summary = _summary(evidence, rank)
    if summary:
        answer["summary"] = summary
    chosen = [entry for entry in entries if wanted is None or _class_of(entry["incident"]) == wanted]

    def page(named: str) -> tuple[dict[str, Any], Callable[[int], dict[str, Any]]]:
        """The answer with the page cut from the whole sequence in the order `named`, and how its `pagination` reads
        when the first `count` incidents of the page are returned."""
        sequence = sorted(chosen, key=lambda entry: _priority(entry, place[id(entry)])) if named == "priority" else chosen
        total = len(sequence)
        digest = hashlib.sha256(json.dumps([[entry["id"], _who(entry), _attempts(entry, found_by)] for entry in sequence]
                                           ).encode("ascii")).hexdigest()

        def pagination(count: int) -> dict[str, Any]:
            end = offset + count
            more = end < total
            cursor = _cursor(end, named, asked_rank, wanted, total, digest) if more else None
            block: dict[str, Any] = {
                "order": named, "offset": offset, "limit_requested": limit, "returned": count, "total": total,
                "remaining": max(0, total - end), "has_more": more, "next_offset": end if more else None, "next_cursor": cursor,
                "next_call": {"tool": "list_incidents", "arguments": {"cursor": cursor, "limit": limit}} if more else None,
            }
            if held is not None:
                block["snapshot_changed_since_cursor"] = held["total"] != total or held["digest"] != digest
                if block["snapshot_changed_since_cursor"]:
                    block["previous_total"] = held["total"]
            return block

        made = dict(answer)
        made["incidents"] = [_brief(entry, rank) for entry in sequence[offset:offset + limit]]
        made["incidents_omitted"] = len(entries) - len(made["incidents"])
        if not made["incidents_omitted"]:
            del made["incidents_omitted"]
        made["pagination"] = pagination(len(made["incidents"]))
        return made, pagination

    named = order or "default"
    made, pagination = page(named)
    if fitted is None:
        return made
    try:
        shown = fitted(made, pagination)
        if choose and shown["pagination"]["returned"] < len(made["incidents"]):
            named = "priority"
            shown = fitted(*page(named))
    except ToolError as error:
        raise ToolError(f"{error} The incident at offset {offset} of this list cannot be listed whole: list_incidents with"
                        f" offset {offset + 1}, order {named} and the same rank and incident_class goes on after it.") from None
    return shown


def _sample_context(evidence: Mapping[str, Any], incident: Mapping[str, Any]) -> dict[str, Any] | None:
    """The MoE sample an incident points at: the largest shares, and the sample before it.

    In compact evidence that left steps out, the last earlier sample it keeps is the sample
    before only when both are in one window of steps kept one after another. Otherwise it is
    `previous_kept_sample`, with a note: the steps between were left out, and it may be another
    incident's window (CLI-22, lane V5, Nov 19, 2026)."""
    step, layer = incident.get("step"), incident.get("layer")
    own = [s for s in evidence.get("samples") or ()
           if isinstance(s, dict) and s.get("layer") == layer and _router_total(s.get("counts") or []) is not None]
    sample = next((s for s in own if s.get("step") == step), None)
    if sample is None or not sample.get("routed_tokens"):
        return None
    tokens, counts = sample["routed_tokens"], sample.get("counts") or []
    top = sorted(range(len(counts)), key=lambda i: -counts[i])[:TOP_EXPERTS]
    out: dict[str, Any] = {
        "step": step, "layer": layer, "router": sample.get("router"), "routed_tokens": tokens,
        "experts": len(counts), "diversity": sample.get("diversity"),
        "largest_shares": [{"expert": i + 1, "share": _strict_number(counts[i] / tokens)} for i in top],
        "experts_with_no_tokens": sum(1 for c in counts if c == 0),
    }
    if sample.get("overload_rule"):
        out["overload_rule"] = sample["overload_rule"]
    before = [s for s in own if isinstance(s.get("step"), int) and s["step"] < step and s.get("routed_tokens")]
    if before:
        previous = max(before, key=lambda s: s["step"])
        found = {
            "step": previous["step"], "diversity": previous.get("diversity"),
            "largest_share": _strict_number(max(previous.get("counts") or [0]) / previous["routed_tokens"]),
        }
        marker = _compact._omits(evidence)
        windows = marker.get("kept_steps") if marker is not None else None
        same = marker is None or any(
            isinstance(w, list) and len(w) == 2 and w[0] <= previous["step"] and step <= w[1] for w in windows or ()
        )
        if same:
            out["previous_sample"] = found
        else:
            found["note"] = (
                f"the last sample before step {step} that this compact evidence keeps: the steps between were left out,"
                " so it is not known to be the sample before (start the server on the .jsonl capture or the run folder"
                " for every step)"
            )
            out["previous_kept_sample"] = found
    return out


def _look_next(incident: Mapping[str, Any], rank: int | None = None) -> list[dict[str, Any]]:
    """The `get_series` calls that show the data behind an incident, on `rank` when it is known:
    without it, a run of several ranks answers with the default rank's series (CLI-15, lane V5,
    Nov 19, 2026)."""
    calls: list[dict[str, Any]] = []

    def add(**arguments: Any) -> None:
        if rank is not None:
            arguments["rank"] = rank
        if len(calls) < 4 and arguments not in [c["arguments"] for c in calls]:
            calls.append({"tool": "get_series", "arguments": arguments})

    if isinstance(incident.get("router"), str):
        if incident.get("kind") == "routing_entropy_collapse":
            add(name=incident["router"], kind="router", stat="token_entropy_share")
        add(name=incident["router"], kind="router")
        for expert in (incident.get("overloaded") or incident.get("dead") or [])[:1]:
            add(name=incident["router"], kind="router", expert=expert)
    parameters = incident.get("parameters")
    for item in list(parameters)[:2] if isinstance(parameters, (list, Mapping)) else ():
        name = _name(item)
        if isinstance(name, str):
            add(name=name, kind="parameter")
    for item in (incident.get("modules") or [])[:2] if isinstance(incident.get("modules"), list) else ():
        if isinstance(item, Mapping) and isinstance(item.get("module"), str):
            if incident.get("kind") in ATTN_KINDS:
                stat = "max_logit" if incident["kind"] == "attention_logit_growth" else "entropy_share"
                add(name=item["module"], kind="attention", stat=stat)
                continue
            stat = item.get("stat")
            add(name=item["module"], kind="layer", **({"stat": stat} if isinstance(stat, str) else {}))
    for name in (incident.get("layers") or [])[:2] if isinstance(incident.get("layers"), list) else ():
        if isinstance(name, str):
            add(name=name, kind="layer")
    if incident.get("kind") == "loss_mask_empty":
        add(name="loss_tokens", kind="data")
        add(name="min_loss_tokens", kind="data")
        add(name="zero_loss_batches", kind="data")
    for name in sorted(incident.get("scalars") or ())[:1] if isinstance(incident.get("scalars"), Mapping) else ():
        add(name=name, kind="scalar")
    return calls


def _window(step: int, first: int | None, last: int | None) -> dict[str, Any]:
    """`FOLLOW_STEPS` steps on either side of `step`, cut at the attempt's first and last recorded step when they are
    known and at step 0; each flag says that end of the attempt cut the window."""
    low, high = step - FOLLOW_STEPS, step + FOLLOW_STEPS
    return {"start": max(low if first is None else max(low, first), 0),
            "end": high if last is None else min(high, last),
            "cut_at_attempt_start": first is not None and low < first,
            "cut_at_attempt_end": last is not None and high > last}


def _follow_up(source: Source, entry: Mapping[str, Any], rank: int | None,
               all_ranks: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """The calls that follow `entry`'s incident into its evidence, and where they read (`look_next_target`), or None
    for an incident with no step of one rank.

    A stall, and an incident of the run as a whole, is followed by `get_all_ranks_status` alone, on a source that has
    an all-ranks status. Any other incident with a step is read on `rank` (the default rank when None), in the attempt
    it names for that rank (`mcp_context._named_attempt`: a group's batch of that rank, else its own attempt, else its
    batch's), else the attempt the run as it stands holds the step from. The target is `verified` only when the rank's
    own rows (`Source.rank_records(..., history=True)`) show that attempt wrote one training row at the step; the
    window is then cut at that attempt's first and last recorded step, also when the attempt wrote the step more than
    once, which the reason says, since which writing holds the incident's row is not known. The calls are `get_step_context` at the step, only
    when verified, then the `get_series` calls `_look_next` gives, each with the window, the rank and the attempt. When
    the rows cannot be read at all (saved evidence with none beside it, a store without pyarrow, a rank with no
    records) the reason says so and only a router's series the saved evidence holds samples of is given, as before:
    every call given is one its tool accepts."""
    from . import mcp_context as _context

    incident = entry["incident"]
    if entry.get("run_level") or incident.get("kind") in _STALL_KINDS:
        return ([{"tool": "get_all_ranks_status", "arguments": {}}] if all_ranks else []), None
    step = incident.get("step")
    series = _look_next(incident, rank)
    if type(step) is not int:
        return series, None
    named = _context._named_attempt(entry, rank) if rank is not None else (
        incident.get("attempt") if type(incident.get("attempt")) is int else
        (incident.get("batch") or {}).get("attempt") if type((incident.get("batch") or {}).get("attempt")) is int
        else None)
    history, reason, picked = None, None, rank
    held = _context._held(source)
    if held is None:
        reason = f"the evidence file {source.path} has no records beside it"
    elif rank is not None and rank not in held[2]:
        reason = f"rank {rank} has no records in {held[1]}"
    else:
        try:
            records = source.rank_records(rank, history=True)
        except ToolError as error:
            reason = str(error)
        else:
            if records is None:
                reason = f"{source.path} has no records beside it"
            else:
                history = source.attempt_history(records[0])
                picked = records[2]["rank"]
    target: dict[str, Any] = {"rank": picked, "attempt": named, "step": step, "verified": False}
    if history is None:
        target.update(reason=reason, window=_window(step, None, None))
        samples = {s.get("router") for s in _samples_of(source)}
        return [call for call in series if call["arguments"].get("kind") == "router"
                and call["arguments"].get("name") in samples], target
    spans, rows = history["spans"], history["training"]

    def written(attempt: Any) -> int:
        return sum(1 for row in rows.get(attempt, ()) if int(row["step"]) == step)

    if named is None:
        standing = [span["attempt"] for span in spans if written(span["attempt"]) and not (
            span.get("superseded_from_step") is not None and step >= span["superseded_from_step"])]
        named = target["attempt"] = standing[-1] if standing else None
    span = next((span for span in spans if span["attempt"] == named), None)
    count = written(named) if span is not None else 0
    if not count:
        target["reason"] = (f"no attempt of rank {picked} holds step {step} in the run as it stands" if named is None
                            else f"rank {picked} has no attempt {named}" if span is None
                            else f"attempt {named} of rank {picked} wrote no training row at step {step}")
        target["window"] = _window(step, None, None)
    else:
        target.update(verified=count == 1, occurrences_at_step=count, window=_window(step, span["first_step"],
                                                                                       span["last_step"]))
        if count > 1:
            target["reason"] = (f"attempt {named} of rank {picked} wrote step {step} {count} times, and which writing"
                                " holds the incident's row is not known: get_step_context with occurrence= reads each")
        if span.get("superseded_from_step") is not None and step >= span["superseded_from_step"]:
            target["rolled_back"] = True
    calls = []
    if target["verified"]:
        calls.append({"tool": "get_step_context", "arguments": {"step": step, "rank": picked, "attempt": named}})
    for call in series if span is not None else ():
        arguments = {**call["arguments"], "start": target["window"]["start"], "end": target["window"]["end"]}
        if named is not None:
            arguments["attempt"] = named
        calls.append({"tool": call["tool"], "arguments": arguments})
    return calls, target


def _samples_of(source: Source) -> list[Mapping[str, Any]]:
    """The samples saved evidence holds, which a router's series reads without records; none for any other source."""
    kind, where, _ = source.locate()
    if kind != "evidence":
        return []
    return [s for s in source.document(where).get("samples") or () if isinstance(s, Mapping)]


def _guidance(source: Source, opened: Mapping[str, Any], entry: Mapping[str, Any],
              rank: int | None) -> tuple[dict[str, Any] | None, str | None]:
    """The incident's guidance as `tensorquill report` gives it for the same source and the same reading, and a note
    when no guidance can be given for that reading. The reading is the run, or the rank the answer is given for
    (`rank`, a rank's lookup id or a store's rank folder as the path) when that rank shows the incident. The report is
    the one `get_run_summary` reads and keeps (`mcp_summary._sealed`: a store's run or rank folder, a records file,
    saved evidence), so the two tools build it once between them while no file of the folder changes, and a store's is
    read once at each call. Saved evidence of every rank is reported whole, never for one rank, so an answer given for
    one rank there has no guidance and says why. (A folder of records files is not read by this tool.) The report's incident is the one of the same kind at
    the same step, the same number of times over among those of the reading. The guidance, the incident, the target
    and the calls of one answer thus speak of one row."""
    from . import mcp_summary as _summary_tool

    kind, where, _ = source.locate()
    group = entry.get("group")
    narrowed = rank if group is not None and rank in (group.get("ranks") or ()) else None
    if kind == "evidence" and opened["shape"] == "all_ranks" and rank is not None:
        return None, (f"Saved evidence of every rank is reported whole, never for one rank, so no guidance is given"
                      f" for rank {rank} here; get_incident with this id and no `rank` gives the guidance of the"
                      " ranks that show it.")
    if kind == "store":
        made = lambda: _summary_tool._sealed(Source(where), narrowed)  # noqa: E731
    else:
        chosen = rank if rank is not None or kind != "capture" or "ranks_here" not in opened["source"] else (
            opened["source"].get("rank"))
        made = lambda: _summary_tool._sealed(source, chosen)  # noqa: E731
    reading = [e for e in _entries(opened)
               if narrowed is None or narrowed in ((e.get("group") or {}).get("ranks") or ())]
    place = next((i for i, e in enumerate(reading) if e["id"] == entry["id"]), None)
    if place is None:
        return None, None
    key = (entry["incident"].get("kind"), entry["incident"].get("step"))
    times = sum(1 for e in reading[:place] if (e["incident"].get("kind"), e["incident"].get("step")) == key)
    try:
        report = made()
    except Exception:  # noqa: BLE001  an answer without guidance rather than no answer
        return None, None
    found = [e["guidance"] for e in report.get("incidents") or () if (e.get("kind"), e.get("step")) == key]
    guidance = found[times] if times < len(found) else None
    if key[0] == "non_finite" and guidance:
        # The sealed report is a second reading. A rollback can reuse this id between reads.
        measurement = guidance["supporting_measurements"][0]
        if measurement["name"] == "evidence.gradient_boundary":
            owner = narrowed if narrowed is not None else (group or {}).get("incident_rank", entry.get("rank"))
            batch = _ev_common._member_batches(entry["incident"], group, entry.get("rank")).get(owner)
            where = guidance["location"]
            attempt = batch["attempt"] if batch else entry["incident"].get("attempt")
            if attempt is None and type(key[1]) is int:
                attempts = opened.get("found_by", {}).get(owner, {}).get(key[0], {}).get(key[1], [])
                if len(attempts) == 1:
                    attempt = attempts[0]
            if ((not batch and measurement["status"] == "present")
                    or where["rank"] != owner or where["attempt"] != attempt or where["step"] != key[1]
                    or report["scope"]["run_id"] != opened["evidence"].get("run_id")):
                return None, "The report could not verify the same incident. Read the incident again."
    return copy.deepcopy(guidance), None


#: What an incident's guidance loses first, in this order, when the answer does not fit.
_GUIDANCE_CUT = ("supporting_measurements", "hypotheses.items", "incomplete_evidence_notes")


def _shed(source: Source, answer: dict[str, Any], fits: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    """A copy of `answer` whose guidance is cut until `fits` holds for it AS IT IS SENT (`mcp_context._as_sent`), in
    stages: the supporting measurements from the end, then the hypotheses' items (their disclaimer stays), then the
    notes on incomplete evidence, each stage keeping as much as fits (`mcp_context._least_cut`) and saying in
    `truncated` how much it kept. The copy is deep, so nothing the source keeps is changed. What is left is cut by the
    general rule of every reply (`mcp_protocol.fit`), which never cuts the guidance's other parts or the calls."""
    from . import mcp_context as _context

    if not isinstance(answer.get("guidance"), dict):
        return answer
    answer = copy.deepcopy(answer)
    guidance = answer["guidance"]
    notes: list[str] = []
    answer["truncated"] = notes

    def sent_fits() -> bool:
        return fits(_context._as_sent(source, answer))

    for path in _GUIDANCE_CUT:
        parent, key = (guidance.get("hypotheses"), "items") if path == "hypotheses.items" else (guidance, path)
        whole = parent.get(key) if isinstance(parent, dict) else None
        if not isinstance(whole, list) or not whole or sent_fits():
            continue
        note = len(notes)

        def keep(index: int, parent: dict = parent, key: str = key, whole: list = whole, path: str = path,
                 note: int = note) -> None:
            parent[key] = whole[:len(whole) - index]
            del notes[note:]
            if index:
                notes.append(f"guidance.{path}: {len(whole) - index} of {len(whole)} items shown")

        _context._least_cut(len(whole) + 1, keep, sent_fits)
    if not notes:
        del answer["truncated"]
    return answer


def get_incident(source: Source, arguments: Mapping[str, Any],
                 fits: Callable[[dict[str, Any]], bool] = lambda _: True) -> dict[str, Any]:
    wanted = arguments.get("id")
    if not isinstance(wanted, str) or not wanted:
        raise ToolError("`id` is required: the id of an incident, as list_incidents gives it (for example grad_spike@310),"
                        " or the `mcp_id` the trigger handed over (for example my-run/rank0/grad_spike@310).")
    rank = _integer(arguments, "rank", minimum=0)
    lookup = _parse_lookup(wanted)
    if lookup is not None:
        try:
            opened, entry, rank = _looked_up(source, wanted, lookup, rank)
        except _NotIdentifiable as unknown:
            current = unknown.current
            return {
                "source": unknown.source, "id": wanted, "identified": False,
                "result": "original_incident_no_longer_identifiable", "reason": unknown.reason,
                "current_stall": None if current is None else {
                    "id": current["id"], "kind": current["incident"].get("kind"), "step": current["incident"].get("step"),
                    "note": "a stall the run lists now, not established to be the one this id fired for; call"
                            " get_incident with this id to read it as a separate incident",
                },
            }
    else:
        opened = source.open(rank)
        entries = _entries(opened)
        entry = next((e for e in entries if e["id"] == wanted), None)
        if entry is None:
            known = ", ".join(e["id"] for e in entries[:20]) or "none"
            more = f" and {len(entries) - 20} more" if len(entries) > 20 else ""
            raise ToolError(
                f"no incident has the id {wanted!r}. The incidents here are: {known}{more}."
                " Call list_incidents for the current list." + _delivery_id_hint(wanted)
            )
    if opened["shape"] == "all_ranks" and rank is None:
        rank = opened["default_rank"]
    incident = entry["incident"]
    found = _class_of(incident)
    answer: dict[str, Any] = {
        "source": opened["source"], "id": entry["id"],
        **({"looked_up_as": entry["looked_up_as"],
            "note": "the stall this id named has changed its kind or step since the trigger fired; this is the run's"
                    " stall as it reads now"} if "looked_up_as" in entry else {}),
        "kind": incident.get("kind"), "class": found,
        "class_meaning": CLASS_MEANINGS.get(found, CLASS_MEANINGS["unclassified"]), **_proven(incident, meaning=True),
        "step": incident.get("step"),
        **_since_start(incident),
        "where": _where(incident),
    }
    group = entry.get("group")
    series_rank: int | None = opened["source"].get("rank") if opened["shape"] == "rank" else None
    if group is not None:
        ranks = group.get("ranks") or []
        numbers_from = group.get("incident_rank")
        series_rank = rank if rank is not None and rank in ranks else (
            numbers_from if isinstance(numbers_from, int) and not isinstance(numbers_from, bool) else None)
        answer["ranks"] = {
            "on_ranks": _ranges(ranks), "rank_count": len(ranks), "on_all_judged_ranks": group.get("on_all_judged_ranks"),
            "numbers_differ": group.get("numbers_differ"), "numbers_are_from_rank": group.get("incident_rank"),
        }
        if rank is not None and rank not in ranks:
            answer["ranks"]["note"] = f"rank {rank} is not among the ranks that show this incident"
        elif rank is not None and rank != group.get("incident_rank"):
            answer["ranks"]["note"] = (
                f"the numbers below are rank {group.get('incident_rank')}'s, not rank {rank}'s: one rank's incident is"
                " kept for each group of ranks (get_series with rank= reads any rank's own values)"
            )
    elif entry.get("run_level"):
        answer["ranks"] = {"on_ranks": "the run as a whole"}
    if incident.get("kind") in _ev_common._BATCH_KINDS:
        incident = dict(incident)
        _select_batch(entry, rank, incident, answer)
        own = rank if rank is not None else (group or {}).get("incident_rank", opened["source"].get("rank"))
        evidence = opened["evidence"]
        stops = evidence.get("capture_stopped")
        stop = stops.get(str(own)) if isinstance(stops, Mapping) else _ev_status._ended_stop(own, evidence.get("run_end"))
        state = evidence.get("run_state")
        if not isinstance(stop, Mapping) and isinstance(state, dict):
            # Older documents may have only the run-state counts and reasons.
            for reason in state.get("reasons") or ():
                if isinstance(reason, dict) and reason.get("code") == "capture_stopped" and own in reason.get("ranks", ()):
                    stop = {"reason": reason.get("reasons", {}).get(str(own))}
                    if str(own) in reason.get("steps", {}):
                        stop["step"] = reason["steps"][str(own)]
                    break
        if isinstance(stop, Mapping) and own is not None:
            words = _ev_status.capture_stopped_words({own: stop})
            answer["note"] = " ".join(filter(None, (answer.get("note"), words)))
    answer["incident"] = incident
    _carry_blocks(opened["evidence"], answer, INCIDENT_BLOCKS.get(str(incident.get("kind")), ()),
                  ranks=(group.get("ranks") or []) if group is not None else None)
    kind_keys = _kind_check_keys(opened["evidence"], [incident.get("kind")])
    if kind_keys is not None:
        answer["kind_checks"] = kind_keys
    scores = _scores(incident)
    if scores:
        answer["scores"] = scores
    if isinstance(incident.get("router"), str):
        answer.update(_routing(opened["evidence"].get("moe_source"), [incident["router"]]))
    if incident.get("kind") == "moe_imbalance":
        sample = _sample_context(opened["evidence"], incident)
        if sample is not None:
            answer["sample"] = sample
    guidance, unsaid = _guidance(source, opened, entry, rank)
    if guidance is not None:
        answer["guidance"] = guidance
    elif unsaid is not None:
        answer["guidance_note"] = unsaid
    calls, target = _follow_up(source, entry, series_rank, opened["shape"] == "all_ranks")
    if target is not None:
        answer["look_next_target"] = target
    if calls:
        answer["look_next"] = calls
    return _shed(source, answer, fits)
