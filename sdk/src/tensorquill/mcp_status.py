"""The MCP server's all-ranks status tool, `get_all_ranks_status`: every rank of a run folder, judged, unknown, clean
or with incidents, from one look at the run (`all_ranks_look`). An unknown rank is never shown as a clean one.

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `evidence_common`, `mcp_source`, `mcp_render` and `mcp_incidents`. It
must not import `mcp_server`, `mcp_tools` or `mcp_protocol`, which import it.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from typing import Any, Callable, Mapping

from .evidence_common import ALL_RANKS_VIEW
from .mcp_source import ToolError, _ranges, Source, _integer, records_folder_view
from .mcp_render import (
    PER_RANK_ROWS,
    _entries,
    _brief,
    _not_checked,
    _kinds,
    _summary,
    _rank_counts,
    _rank_entry,
    _dropped,
    _refused,
    _not_newer,
    _rank_not_newer,
    _capture_stopped,
    _dropped_shown,
    _rank_dropped,
    _kind_check_keys,
    _carry_blocks,
    _is_number,
    _freshness,
)
from .mcp_incidents import DEFAULT_INCIDENTS



_TOOL = "get_all_ranks_status"
_INVALID = "Invalid get_all_ranks_status cursor or rank. Pass pagination.next_cursor unchanged or omit cursor to restart."
_CHANGED = "The status incidents or source changed. Omit cursor to restart get_all_ranks_status."


def _cursor(rank: int | None, offsets: list[int], digest: str) -> str:
    """The rank and one position per present list, with no source text in the cursor."""
    data = json.dumps([rank, offsets, digest], separators=(",", ":"))
    return base64.urlsafe_b64encode(data.encode("ascii")).rstrip(b"=").decode("ascii")


def _read_cursor(text: Any, rank: int | None) -> tuple[int | None, list[int]]:
    # The cursor appears twice in the same 50,000-byte reply, once inside next_call.
    try:
        if not isinstance(text, str) or not 0 < len(text) <= 25_000 or not text.isascii() or not text.isalnum():
            raise ValueError
        selected, offsets, digest = json.loads(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)))
        if ((selected is not None and (type(selected) is not int or selected < 0))
                or (rank is not None and selected != rank)
                or not isinstance(offsets, list) or not 1 <= len(offsets) <= 3
                or not all(type(i) is int and i >= 0 for i in offsets) or not any(offsets)
                or not isinstance(digest, str) or len(digest) != 64 or _cursor(selected, offsets, digest) != text):
            raise ValueError
    except (ValueError, TypeError, RecursionError):
        raise ToolError(_INVALID) from None
    return selected, offsets


def _lists(answer: dict[str, Any]) -> dict[str, dict[str, Any]]:
    row = answer.get("rank", {})
    previous = row.get("last_report")
    return {key: parent for key, parent in (("incidents", answer), ("rank.incidents", row),
                                             ("rank.last_report.incidents", previous))
            if isinstance(parent, dict) and isinstance(parent.get("incidents"), list)}


def _page(answer: dict[str, Any], opened: dict[str, Any], entries: list[dict[str, Any]], rank: int | None,
          offsets: list[int], cursor: str | None, fitted: Callable | None) -> dict[str, Any]:
    """Advance each list by its own returned count. Bind the positions to the full lists before
    cleaning or cutting them, including repeated occurrences and the reports that supplied them."""
    row = answer.get("rank")
    if row is not None:
        answer["rank"] = dict(row)
        if isinstance(row.get("last_report"), dict):
            answer["rank"]["last_report"] = dict(row["last_report"])
    answer["incidents"] = entries
    lists = _lists(answer)
    totals = {key: len(parent["incidents"]) for key, parent in lists.items()}
    starts = dict(zip(lists, offsets or [0] * len(lists)))
    snapshot = None

    def token(positions: list[int]) -> str:
        nonlocal snapshot
        if snapshot is None:
            source = opened["source"]
            # A missing report's reason can include a live clock. Bind its state and places, not its age.
            origins = []
            for item in opened["evidence"].get("ranks") or ():
                if isinstance(item, dict):
                    detection = item.get("detection") or {}
                    origins.append([item.get("rank"), item.get("attempt"), item.get("last_step"),
                                    {k: v for k, v in detection.items() if k != "reason"}])
            selected = [row.get("incidents"), row.get("last_report")] if row else None
            data = [os.path.realpath(source["path"]), source, opened.get("found_by"), origins, selected, totals]
            snapshot = hashlib.sha256(json.dumps(data, default=str).encode("ascii"))
            for entry in entries:
                snapshot.update(json.dumps(entry.get("group", entry), default=str).encode("ascii"))
        bound = snapshot.copy()
        bound.update(json.dumps([rank, positions]).encode("ascii"))
        return _cursor(rank, positions, bound.hexdigest())

    if cursor is not None:
        if cursor != token(offsets):
            raise ToolError(_CHANGED)
        if len(offsets) != len(lists) or any(starts[k] > n for k, n in totals.items()) or starts == totals:
            raise ToolError(_INVALID)
    for key, parent in lists.items():
        start = starts[key]
        if parent is answer:
            parent["incidents"] = [_brief(entry, rank) for entry in entries[start:start + DEFAULT_INCIDENTS]]
        else:
            parent["incidents"] = parent["incidents"][start:]
        omitted = totals[key] - len(parent["incidents"])
        if omitted:
            prior = parent.get("incidents_omitted")
            parent["incidents_omitted"] = omitted + (prior if type(prior) is int else 0)

    def pagination(shown: dict[str, Any]) -> dict[str, Any]:
        block = {}
        ends = []
        for key, parent in _lists(shown).items():
            count = len(parent["incidents"])
            end = starts[key] + count
            ends.append(end)
            block[key] = {"offset": starts[key], "returned": count, "total": totals[key], "remaining": totals[key] - end}
        more = ends != list(totals.values())
        following = token(ends) if more else None
        return {**block, "has_more": more, "next_cursor": following,
                "next_call": {"tool": _TOOL, "arguments": {"cursor": following}} if more else None}

    if cursor is not None or len(entries) > DEFAULT_INCIDENTS:
        answer["pagination"] = pagination(answer)
    return fitted(answer, status=pagination) if fitted else answer


def get_all_ranks_status(source: Source, arguments: Mapping[str, Any], fitted: Callable | None = None) -> dict[str, Any]:
    rank = _integer(arguments, "rank", minimum=0)
    offsets = []
    if "cursor" in arguments:
        rank, offsets = _read_cursor(arguments["cursor"], rank)
    kind, where, _ = source.locate()
    if kind == "capture" or (kind == "evidence" and source.document(where).get("view") != ALL_RANKS_VIEW):
        raise ToolError(
            f"{source.path} is one rank's {'capture' if kind == 'capture' else 'evidence file'}, so it has no all-ranks"
            " status: nothing is known here about the job's other ranks. list_incidents gives this rank's run state."
            " For every rank, start the server on the run folder in the server's store (runs/<run_id>), or on the"
            " folder of records files every rank writes to."
        )
    opened = (records_folder_view(where) if kind == "store" else None) or source.open(None)
    evidence = opened["evidence"]
    entries = _entries(opened)
    answer: dict[str, Any] = {"source": opened["source"]}
    state = evidence.get("run_state")
    answer["run_state"] = state if isinstance(state, dict) else None
    freshness, fresh_rows = _freshness(opened)
    by_rank = {row["rank"]: row for row in fresh_rows or ()}
    if fresh_rows is not None:
        freshness["ranks_not_current"] = sum(1 for row in fresh_rows if row["current"] is not True)
    answer["freshness"] = freshness
    answer["ranks"] = _rank_counts(evidence)
    by_state = evidence.get("ranks_by_state") if isinstance(evidence.get("ranks_by_state"), dict) else {}
    rows = {e.get("rank"): e for e in evidence.get("ranks") or () if isinstance(e, dict) and _is_number(e.get("rank"))}
    answer["reports"] = [
        {"state": name, "count": len(ranks), "ranks": _ranges(ranks),
         "reason": ((rows.get(ranks[0]) or {}).get("detection") or {}).get("reason") if ranks else None}
        for name, ranks in by_state.items() if isinstance(ranks, list)
    ]
    answer["last_step"] = evidence.get("last_step")
    answer["incidents"] = []
    answer["not_checked"] = _not_checked(opened)
    _kinds(opened, answer)
    if isinstance(evidence.get("watchdog"), dict):
        answer["watchdog"] = evidence["watchdog"]
    if isinstance(evidence.get("whole_norms"), dict):
        answer["whole_norms"] = evidence["whole_norms"]
    if isinstance(evidence.get("stopped_stacks"), dict):
        answer["stopped_stacks"] = evidence["stopped_stacks"]
    dropped = _dropped(opened)
    if dropped is not None:
        answer["dropped_rows"] = _dropped_shown(dropped)
    refused = _refused(opened)
    if refused is not None:
        answer["refused_batches"] = _dropped_shown(refused)
    not_newer = _not_newer(opened)
    if not_newer is not None:
        answer["rows_not_newer"] = _dropped_shown(not_newer)
    if rank is not None:
        if offsets and rank not in rows:
            raise ToolError(_CHANGED)
        answer["rank"] = _rank_entry(evidence, rank)
        if rank in by_rank:
            answer["rank"] = {**answer["rank"], "freshness": by_rank[rank]}
        mine = _rank_dropped(dropped, rank)
        if mine is not None:
            answer["rank"] = {**answer["rank"], "dropped_rows": mine}
        theirs = _rank_dropped(refused, rank)
        if theirs is not None:
            answer["rank"] = {**answer["rank"], "refused_batches": theirs}
        late = _rank_not_newer(not_newer, rank)
        if late is not None:
            answer["rank"] = {**answer["rank"], "rows_not_newer": late}
    elif len(rows) <= PER_RANK_ROWS:
        answer["per_rank"] = [
            {"rank": number, "report": (entry.get("detection") or {}).get("state"),
             "judged": (entry.get("detection") or {}).get("judged"),
             "last_step": (entry.get("detection") or {}).get("report_last_step"),
             **({"incidents": [i.get("kind") for i in entry["incidents"] if isinstance(i, dict)]}
                if isinstance(entry.get("incidents"), list) else {}),
             **({"kinds": {key: entry["kind_counts"].get(key) for key in (
                 "checked", "not_enough_history", "not_configured", "unavailable")}}
                if isinstance(entry.get("kind_counts"), dict) else {}),
             **({"stream": entry["stream"]} if isinstance(entry.get("stream"), dict) else {}),
             **({"dropped_rows": mine["rows"]} if (mine := _rank_dropped(dropped, number)) is not None else {}),
             **({"refused_batches": theirs["batches"]} if (theirs := _rank_dropped(refused, number)) is not None
                else {}),
             **({"rows_not_newer": late["rows"],
                 **({"late_steps_confirmed": late["late_steps_confirmed"]} if "late_steps_confirmed" in late else {})}
                if (late := _rank_dropped(not_newer, number)) is not None else {}),
             **({"freshness": by_rank[number]} if number in by_rank else {})}
            for number, entry in sorted(rows.items(), key=lambda item: item[0] if isinstance(item[0], int) else -1)
        ]
    else:
        answer["per_rank_note"] = f"{len(rows)} ranks: pass rank= for one rank's entry"
    _carry_blocks(evidence, answer, ranks=[rank] if rank is not None else None)
    kind_keys = _kind_check_keys(evidence)
    if kind_keys is not None:
        answer["kind_checks"] = kind_keys
    stopped = _capture_stopped(opened)
    if rank is not None and rank in stopped:
        answer["rank"] = {**answer["rank"], "capture_stopped": stopped[rank]}
    for item in answer.get("per_rank") or ():
        if item.get("rank") in stopped:
            item["capture_stopped"] = stopped[item["rank"]]
    summary = _summary(evidence, rank)
    if summary:
        answer["summary"] = summary
    return _page(answer, opened, entries, rank, offsets, arguments.get("cursor"), fitted)
