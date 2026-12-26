"""The MCP server's expert-load tool, `get_expert_load`: the `expert_load` block of the evidence a reader builds or
reads, one page of whole routers at a call, with the cursor that goes on with the next.

The block is the evidence's own, never worked out again here: one rank's `expert_load` (`evidence_moe._ExpertLoad`, as
`RankJudge` gives it for a records file, and as a saved evidence file, whole or compact, holds it), and for a run
folder in a store, an all-ranks evidence file or a folder of records files every rank writes to, the all-ranks view's
`expert_load` (`evidence_moe._group_load`, the routers pooled over the ranks) and `expert_load_by_rank` (each judged
rank's own block, `evidence_all_ranks._rank_blocks`). `mcp_source.Source.open` and `records_folder_view` take the
block out of what they hand every other tool; this one alone asks them to keep it.

Imports: the standard library and, of the package, `evidence_status`, `mcp_source`, `mcp_render` and `mcp_series`
(whose `get_series` is asked whether it answers the call a router given without its lists names). It must not
import `mcp_server`, `mcp_tools` or `mcp_protocol`, which import it.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from typing import Any, Callable, Mapping

from . import evidence_status as _ev_status
from .mcp_source import ToolError, Source, _integer, records_folder_view
from .mcp_render import _rank_counts, _rank_entry
from .mcp_series import get_series


BLOCK = ("expert_load", "expert_load_by_rank")
_BOUND = ("offset", "rank", "all_ranks", "total", "digest")
_NOT_A_CURSOR = ("`cursor` is not a cursor get_expert_load gave: pass `pagination.next_cursor` exactly as it was"
                 " returned, or leave `cursor` out to start the list again.")
_DISAGREES = ("`{name}` does not agree with `cursor`: a cursor goes on with the list it was given for."
              " Pass it with `limit` alone, or leave it out to start another list.")
_LISTS = ("counts", "left_out")
_ANOTHER_SOURCE = ("`cursor` was given for another source than the one this server reads: a cursor goes on with the list"
                   " it was given for. Leave `cursor` out to start the list here.")
_PYARROW_REFUSED = "reading a store's step records needs pyarrow"

NO_ROUTER = "No router's counts are in what was read, so the block holds no router: that is an answer, not an error."
NOT_CURRENT = ("this rank's report is not current, so nothing is said about its expert load; an empty block here does"
               " not mean it has none (get_all_ranks_status with rank= gives its last report)")
LISTS_OMITTED = ("A router's entry is too large for one reply with its per-expert lists, so they are left out of it"
                 " (`counts_omitted`, and `left_out_omitted` where it had them); `experts` is how many experts it has."
                 " Where the entry has `series_call`, that call reads one expert's share over the steps (change"
                 " `expert`, numbered from 1); the entry's `series_note`, where it has one, says whose share the call"
                 " reads or why there is no call.")
NO_SERIES = ("get_series does not answer this call on this source, so no series call is given: one expert's share over"
             " the steps is read with get_series from the rank's own records file or from the run's folder in a store.")
POOLED_SERIES = "`series_call` reads rank {rank}'s share of one expert alone, not the share pooled over the ranks."
NAME_CHANGED = ("A router's name held text that is not shown, so it is shown changed in this reply: `router` with the"
                " name shown does not find it, and its `series_call` does not reach it; read its entry by paging"
                " without `router`.")
NO_PYARROW = ("get_series does not answer this call here, so no series call is given: it reads a store's step records"
              " with pyarrow (the SDK's `flight` extra), which is not installed here. One expert's share over the steps"
              " is read with get_series from this store once pyarrow is installed, or from the rank's own records file.")
NAME_TAKEN = ("Another router of this block has a name that held text that is not shown and reads as this one's once"
              " cleaned, so in a reply without `router` either may be shown as this name and the other with a number"
              " after it: the entry here is the router named so in the run.")


def _cursor(offset: int, rank: int | None, all_ranks: bool, total: int, digest: str) -> str:
    """Where the routers go on, as one word of letters and digits: the selection (`rank`, `all_ranks`), the offset,
    and the number and a digest of the routers the page was cut from and of the source they were read from
    (`_digest`), encoded as `mcp_incidents._cursor` encodes its own. It holds no text of the run: the digest is made
    of two halves of SHA-256s."""
    bound = {"v": 2, "tool": "get_expert_load", "offset": offset, "rank": rank, "all_ranks": all_ranks,
             "total": total, "digest": digest}
    text = json.dumps(bound, separators=(",", ":"), sort_keys=True)
    return base64.urlsafe_b64encode(text.encode("ascii")).rstrip(b"=").decode("ascii")


def _read_cursor(text: Any) -> dict[str, Any]:
    """What `_cursor` bound, read from the very text it gave; any other value, a cursor of list_incidents included,
    is refused with one sentence that repeats nothing of it."""
    def whole(value: Any) -> bool:
        return type(value) is int and value >= 0

    try:
        if not isinstance(text, str) or not 0 < len(text) <= 512 or not text.isascii() or not text.isalnum():
            raise ValueError
        bound = json.loads(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)))
        if not (isinstance(bound, dict) and set(bound) == {"v", "tool", *_BOUND} and bound["v"] == 2
                and bound["tool"] == "get_expert_load" and whole(bound["offset"]) and whole(bound["total"])
                and (bound["rank"] is None or whole(bound["rank"])) and type(bound["all_ranks"]) is bool
                and isinstance(bound["digest"], str) and _cursor(*(bound[key] for key in _BOUND)) == text):
            raise ValueError
    except (ValueError, TypeError, RecursionError):
        raise ToolError(_NOT_A_CURSOR) from None
    return bound


def _digest(source: Source, entries: Any) -> str:
    """The first half of the SHA-256 of `entries`, then the first half of the SHA-256 of the path `source` reads, made
    absolute with its links followed: a cursor given on one source is told from one given on another."""
    block = hashlib.sha256(json.dumps(entries, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    where = hashlib.sha256(os.fsencode(os.path.realpath(source.path))).hexdigest()
    return block[:32] + where[:32]


def _answered(source: Source, arguments: dict[str, Any]) -> bool | str:
    """Whether `get_series` answers `arguments` on `source` as written and reaches that router's expert. It is asked
    the call itself: a folder of records files, an all-ranks evidence file and an evidence file with no records beside
    it hold no step records it reads, and a store's need pyarrow; where it refuses a store's for want of pyarrow,
    `NO_PYARROW` is given for False."""
    try:
        found = get_series(source, arguments)
    except ToolError as error:
        return NO_PYARROW if str(error).startswith(_PYARROW_REFUSED) else False
    except Exception:  # noqa: BLE001  a call that fails in any way is not one to name
        return False
    return (found.get("name"), found.get("kind")) == (arguments["name"], "router") and "expert_share" in (
        found.get("values") or {})


def _without_lists(source: Source, entry: Mapping[str, Any], name: str, rank: int | None,
                   pooled: bool) -> dict[str, Any]:
    """`entry` with its per-expert lists left out, each in its place, and `series_call`, the get_series call that
    reads one expert of the router `name` on `rank`, only where `get_series` answers it (`_answered`). `series_note`
    says, for a pooled router, which rank's share the call reads, and where no call is given, why."""
    out: dict[str, Any] = {}
    for key, value in entry.items():
        if key in _LISTS and isinstance(value, list):
            out[f"{key}_omitted"] = True
        else:
            out[key] = value
    arguments = {"name": name, "kind": "router", "expert": 1, **({"rank": rank} if rank is not None else {})}
    answered = _answered(source, arguments)
    if answered is True:
        out["series_call"] = {"tool": "get_series", "arguments": arguments}
        if pooled:
            out["series_note"] = POOLED_SERIES.format(rank=rank)
    else:
        out["series_note"] = answered or NO_SERIES
    return out


def _block(source: Source, rank: int | None, all_ranks: bool) -> tuple[dict[str, Any], Any, int | None]:
    """The facts every answer carries, the block asked for, and the rank whose routers a series call reads."""
    kind, where, _ = source.locate()
    opened = (records_folder_view(where, keep=BLOCK) if kind == "store" else None) or source.open(
        None if kind == "store" else rank, keep=BLOCK)
    evidence = opened["evidence"]
    head: dict[str, Any] = {"source": opened["source"]}
    if opened["shape"] != "all_ranks":
        if all_ranks:
            raise ToolError(
                f"{source.path} is one rank's {'capture' if kind == 'capture' else 'evidence file'}, so it has no"
                " all-ranks view: nothing is known here about the job's other ranks. Leave out `all_ranks` for this"
                " rank's routers.")
        return head, evidence.get("expert_load"), opened["source"].get("rank")
    head["ranks"] = _rank_counts(evidence)
    if all_ranks:
        return head, evidence.get("expert_load"), None
    if rank is None:
        rank = opened["default_rank"]
    if rank is None:
        known = sorted(e["rank"] for e in evidence.get("ranks") or () if isinstance(e, dict)
                       and type(e.get("rank")) is int)
        rank = known[0] if known else 0
    entry = _rank_entry(evidence, rank)
    detection = entry.get("detection") or {}
    head["rank"] = {"rank": rank, "judged": detection.get("judged"), "report": detection.get("state"),
                    "reason": detection.get("reason")}
    if isinstance(detection.get("capture_stopped"), Mapping):
        head["rank"]["note"] = _ev_status.capture_stopped_words({rank: detection["capture_stopped"]})
    elif not detection.get("judged"):
        head["rank"]["note"] = NOT_CURRENT
    own = next((e.get("expert_load") for e in evidence.get("expert_load_by_rank") or ()
                if isinstance(e, Mapping) and e.get("rank") == rank), None)
    return head, own, rank


def get_expert_load(source: Source, arguments: Mapping[str, Any],
                    sent: Callable[[dict[str, Any]], bool] = lambda _: True,
                    shown_as: Callable[[str], str] = lambda text: text) -> dict[str, Any]:
    """One page of the expert-load block: `expert_load.routers`, the routers of the page by name, each entry as the
    evidence holds it, in the block's order, and `pagination` (`offset`, `returned`, `total`, `next_cursor`,
    `next_call`, null on the last page).

    `sent` says whether an answer fits a reply as it is sent (made strict, cleaned of what a run recorded as private,
    the whole line with its newline and margin against the cap): the page is the longest run of whole routers from
    `offset`, at most `limit`, that it accepts, never fewer than one. A router that does not fit even alone is given
    without its per-expert lists, with the get_series call that reads one expert only where that call is answered
    (`_without_lists`). What still does not fit is left to the cut every reply has.
    `shown_as` is how a router's name is shown; where it shows one otherwise, `note` says so, and where `router` names
    a router whose name another router's reads as once cleaned, `note` says that too.

    A cursor carries the selection (`rank`, `all_ranks`), the offset, and the number and a digest of the routers of
    the whole block and of the source; an argument beside it that names another selection, `router` included, is
    refused, but for a `rank` beside a cursor of a call that gave none, which is the rank that call answered. A cursor
    given on another source is refused. When the block read now is not the one the cursor was given for,
    `snapshot_changed_since_cursor` is true and `previous_total` is the number it had; the page is cut from the block
    as it is now."""
    rank = _integer(arguments, "rank", minimum=0)
    limit = _integer(arguments, "limit", minimum=1)
    all_ranks = arguments.get("all_ranks")
    if all_ranks is not None and not isinstance(all_ranks, bool):
        raise ToolError("`all_ranks` must be true or false.")
    router = arguments.get("router")
    if router is not None and not isinstance(router, str):
        raise ToolError(f"`router` must be a string, a router's name as the block gives it, not {router!r}.")
    held = _read_cursor(arguments["cursor"]) if arguments.get("cursor") is not None else None
    late = None
    if held is not None:
        if held["digest"][32:] != _digest(source, None)[32:]:
            raise ToolError(_ANOTHER_SOURCE)
        for name, given, bound in (("rank", rank, held["rank"]), ("all_ranks", all_ranks, held["all_ranks"]),
                                   ("router", router, None)):
            if given is not None and given != bound:
                if name == "rank" and bound is None and not held["all_ranks"]:
                    late = given
                    continue
                raise ToolError(_DISAGREES.format(name=name))
        rank, all_ranks = held["rank"], held["all_ranks"]
    all_ranks = bool(all_ranks)
    if all_ranks and rank is not None:
        raise ToolError("`all_ranks` and `rank` cannot be given together: `all_ranks` reads the routers pooled over"
                        " every rank, `rank` one rank's own.")
    head, block, series_rank = _block(source, rank, all_ranks)
    if late is not None and late != series_rank:
        raise ToolError(_DISAGREES.format(name="rank"))
    routers = (block.get("routers") if isinstance(block, Mapping) else None) or {}
    names = list(routers)
    taken = False
    if router is not None:
        if router not in routers:
            raise ToolError(f"no router named {router!r} in this block, which holds {len(names)}: get_expert_load"
                            " without `router` lists them.")
        names = [router]
        taken = any(other != router and shown_as(other) == router for other in routers)
    total = len(names)
    digest = _digest(source, [[name, routers[name]] for name in names])
    offset = held["offset"] if held is not None else 0
    asked_rank = None if all_ranks else rank

    def pagination(count: int) -> dict[str, Any]:
        end = offset + count
        more = end < total
        cursor = _cursor(end, asked_rank, all_ranks, total, digest) if more else None
        page: dict[str, Any] = {
            "offset": offset, "returned": count, "total": total, "next_cursor": cursor,
            "next_call": {"tool": "get_expert_load", "arguments": {"cursor": cursor, **(
                {"limit": limit} if limit is not None else {})}} if more else None,
        }
        if held is not None:
            page["snapshot_changed_since_cursor"] = held["total"] != total or held["digest"] != digest
            if page["snapshot_changed_since_cursor"]:
                page["previous_total"] = held["total"]
        return page

    def made(count: int, shed: bool = False) -> dict[str, Any]:
        page = names[offset:offset + count]
        entries = {name: routers[name] for name in page}
        if shed:
            name = page[0]
            first = entries[name]
            at = series_rank if series_rank is not None else (first.get("ranks") or [None])[0]
            entries[name] = _without_lists(source, first, name, at, all_ranks)
        answer = {**head, "expert_load": {"routers": entries}, "pagination": pagination(len(page))}
        notes = [NO_ROUTER] if not routers else []
        if shed:
            notes.append(LISTS_OMITTED)
        if any(shown_as(name) != name for name in page):
            notes.append(NAME_CHANGED)
        if taken:
            notes.append(NAME_TAKEN)
        if notes:
            answer["note"] = " ".join(notes)
        return answer

    most = max(0, min(total - offset, limit if limit is not None else total))
    if most == 0 or sent(made(most)):
        return made(most)
    low, high = 1, most - 1
    if not sent(made(1)):
        return made(1, shed=True)
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if sent(made(middle)) else (low, middle - 1)
    return made(low)
