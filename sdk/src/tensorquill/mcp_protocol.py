"""The answer to one tool call (`call_tool`) and to one request line (`handle_line`, for tests): the arguments held to
the tool's schema, the answer made strict JSON, cleaned of what a run recorded as private (`_safe`) and cut to fit a
reply line of `MAX_ANSWER_BYTES` (`fit`), an error cut to fit it too, the thread that answers held to reading
(`_refuse_changes`), and the JSON-RPC error codes. It needs no MCP package; the server on the MCP SDK (`mcp_server`)
calls `call_tool`.

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `evidence_common`, `evidence_records`, `manifest`, `jsontext`, `mcp_source`,
`mcp_series`, `mcp_incidents` and `mcp_tools`. It must not import `mcp_server`, which imports it.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping

from . import evidence_common as _ev_common
from . import manifest as _manifest
from . import mcp_access
from .jsontext import loads as _json_loads
from . import evidence_records as _ev_records
from .mcp_source import ToolError, Source, _CALL
from .mcp_series import get_series
from .mcp_incidents import get_incident, list_incidents
from .mcp_tools import ACCESS_HANDLERS, TOOLS, _HANDLERS
from .mcp_render import incident_notes, with_notes
from .mcp_context import get_step_context
from .mcp_expert_load import get_expert_load
from .mcp_summary import get_run_summary
from .mcp_status import get_all_ranks_status


MAX_ANSWER_BYTES = 50_000


PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602



def _strict(value: Any) -> Any:
    """`value` as strict JSON: a NaN or Inf becomes the string the capture writes for it."""
    if isinstance(value, float):
        return value if math.isfinite(value) else "nan" if math.isnan(value) else "inf" if value > 0 else "-inf"
    if isinstance(value, Mapping):
        return {str(key): _strict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict(item) for item in value]
    return value if value is None or isinstance(value, (str, int, bool)) else str(value)


def _line(message: Any) -> bytes:
    """One reply as a line of ASCII: `json.dumps` escapes every other character."""
    return json.dumps(message, separators=(",", ":"), allow_nan=False).encode("ascii")


def _tool_reply(request_id: Any, text: str, is_error: bool) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": {"content": [{"type": "text", "text": text}], "isError": is_error}}


def _text(payload: Any) -> str:
    return json.dumps(payload, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


_KEEP = {"entries": 8, "characters": 128, "items": 4}
_KEEP_LOOSE = {"entries": 1, "characters": 64, "items": 4}


_IDENTITY = ("id", "kind", "class", "step")
_HELD_AT_TOP = ("id", "look_next", "look_next_target", "truncated", "pagination", "observations_note",
                "incidents_note")
#: The parts of an incident's guidance never cut: what it is, what was observed, where, when, the limits of the
#: evidence, the next check and what cannot be concluded. The rest is cut by `get_incident` first.
_GUIDANCE_HELD = ("guidance_version", "kind", "category", "class", "guidance_status", "observed", "location", "timing",
                  "coverage_limits", "next_check", "cannot_conclude")
_PER_RANK_KEPT = 16
_NOT_CHECKED_KEPT = 8
_NAMES_KEPT = 3


def _held(payload: dict[str, Any]) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[str, dict[str, Any]]], set[int],
                                           set[tuple[int, Any]]]:
    """What the general rule of `fit` may not cut in `payload`: its lists of incidents and its lists of what was not
    checked, each with its path and the map it is in (`fit` shortens them itself, last and from the end), the maps
    whose entries are never dropped, and the values never cut: an incident's id, kind, class and step, the calls of
    `look_next`, the `pagination` of a list of incidents and the notes of what was cut. The lists are the answer's
    own, those of one rank's entry (`rank=`) and those of that rank's last report."""
    incidents: list[tuple[str, dict[str, Any]]] = []
    limits: list[tuple[str, dict[str, Any]]] = []
    rank = payload.get("rank")
    previous = rank.get("last_report") if isinstance(rank, dict) else None
    for prefix, parent in (("", payload), ("rank.", rank), ("rank.last_report.", previous)):
        if isinstance(parent, dict) and isinstance(parent.get("incidents"), list):
            incidents.append((prefix + "incidents", parent))
        if isinstance(parent, dict) and isinstance(parent.get("not_checked"), list):
            limits.append((prefix + "not_checked", parent))
    whole = {id(parent["incidents"]) for _, parent in incidents} | {id(parent["not_checked"]) for _, parent in limits}
    fixed = {(id(payload), key) for key in _HELD_AT_TOP}
    incident = payload.get("incident")
    if isinstance(incident, dict):
        whole.add(id(incident))
        fixed |= {(id(incident), key) for key in _IDENTITY}
    guidance = payload.get("guidance")
    if isinstance(guidance, dict):
        whole.add(id(guidance))
        fixed |= {(id(guidance), key) for key in _GUIDANCE_HELD}
    return incidents, limits, whole, fixed


def _largest(value: Any, path: str, found: list[tuple[int, str, Any, Any]], parent: Any = None, key: Any = None,
             loose: bool = False, whole: Any = (), fixed: Any = (), take: str = "all") -> int:
    """The length of `value` as JSON, noting in `found` every part that can be cut: a list of
    more than four items, a string of more than 256 characters, and a map of more than sixteen
    entries unless one entry is most of it (then that entry is what to cut). `loose`: also a
    string longer than its loose floor and a map of two entries or more, so that an answer made
    of many small maps and short strings can still be cut. `take`: "lists" notes lists and maps alone, "strings"
    strings alone. A list in `whole` and a value in `fixed` (`_held`) are measured and left as they are, with all
    they hold; a map in `whole` keeps every entry."""
    if (id(parent), key) in fixed or (isinstance(value, list) and id(value) in whole):
        return len(json.dumps(value))
    if isinstance(value, dict):
        sizes = [
            len(json.dumps(k)) + 2 + _largest(v, f"{path}.{k}" if path else str(k), found, value, k, loose, whole, fixed, take)
            for k, v in value.items()
        ]
        size = 2 + sum(sizes)
        if (parent is not None and take != "strings" and id(value) not in whole and len(value) > (1 if loose else 16)
                and max(sizes) <= size / 2):
            found.append((size, path, parent, key))
        return size
    if isinstance(value, list):
        size = 2 + sum(1 + _largest(v, f"{path}[{i}]", found, value, i, loose, whole, fixed, take) for i, v in enumerate(value))
        if len(value) > 4 and take != "strings":
            found.append((size, path, parent, key))
        return size
    size = len(json.dumps(value))
    if isinstance(value, str) and take != "lists" and len(value) > (_KEEP_LOOSE["characters"] + 2 if loose else 256):
        found.append((size, path, parent, key))
    return size


def fit(payload: dict[str, Any], fits: Callable[[dict[str, Any]], bool],
        turn: Callable[[int], dict[str, Any]] | None = None, *,
        status: Callable[[dict[str, Any]], dict[str, Any]] | None = None) -> dict[str, Any]:
    """`payload`, cut until `fits` accepts it, and `truncated` says what is shown of each part cut. The original is
    not changed. What goes first is what matters least, in this order, and the cutting stops as soon as the answer
    fits:

    1. the references of an incident's batch;
    2. the settings of the runs of a comparison;
    3. the summary in words, whole;
    4. the per-rank list past 16 rows, which keeps those 16 from then on, then the largest list or map outside the
       incidents, which loses its last quarter, again and again;
    5. strings of more than 256 characters outside the incidents, the same way;
    6. inside the incidents, all alike: the names each one lists, down to 3 with their count, then the length of a
       name;
    7. the list of what was not checked, from its end, never below 8 entries;
    8. whole incidents, from the end of the list, with `incidents_omitted` counting every one left out.

    Steps 6 to 8 take the answer's own lists and, for one rank's entry (`rank=`), that rank's lists and those of its
    last report, the larger list first in steps 7 and 8; each note gives its own list's total.

    `turn`, for an answer that is one page of a list (`list_incidents`), gives the answer's `pagination` for a page
    of so many incidents: in step 8, each length tried for the answer's own list is measured with the `pagination` of
    that length in place, so the page kept is the longest that fits together with what says how to go on from it.
    For all-ranks status, `status` updates the continuation of all three lists together when any loses an incident.

    An incident's id, kind, class and step, the calls of `look_next`, an answer's `pagination`, `observations_note` and
    `incidents_note` (each set again from the incidents kept, `mcp_render.incident_notes`) and the entries kept of
    what was not checked are never cut. When all of that is not enough, smaller maps and shorter strings outside them
    are cut too (`_largest`'s `loose`), and a `ToolError` is raised when nothing is left to cut. `look_next_target` and
    the parts of an incident's guidance `_GUIDANCE_HELD` names are never cut either, and the notes of what the tool cut
    itself (`truncated` as given) come first in `truncated`."""
    if fits(payload):
        return payload
    payload = copy.deepcopy(payload)
    cut: dict[str, tuple[int, int, str]] = {}
    before = list(payload.get("truncated") or ())

    batch_notes: dict[str, tuple[dict[str, Any], int]] = {}

    def noted() -> dict[str, Any]:
        notes = before.copy()
        for path, (shown, total, unit) in cut.items():
            if path in batch_notes:
                parent, index = batch_notes[path]
                if index >= len(parent["incidents"]):
                    continue
            notes.append(f"{path}: {shown} of {total} {unit} shown")
        return incident_notes({**payload, "truncated": notes})

    entries = [("incident", payload.get("incident"), None, 0)]
    rank = payload.get("rank")
    previous = rank.get("last_report") if isinstance(rank, dict) else None
    for prefix, parent in (("", payload), ("rank.", rank), ("rank.last_report.", previous)):
        if isinstance(parent, dict) and isinstance(parent.get("incidents"), list):
            entries.extend((f"{prefix}incidents[{i}]", item, parent, i) for i, item in enumerate(parent["incidents"]))
    for path, item, parent, index in entries:
        if isinstance(item, dict) and item.get("kind") in _ev_common._BATCH_KINDS:
            batch = item.get("batch")
            if isinstance(batch, dict) and batch.get("references"):
                note = path + ".batch.references"
                cut[note] = (0, len(batch["references"]), "items")
                if status is not None and parent is not None:
                    batch_notes[note] = parent, index
                item["batch"] = _ev_common._without_batch_references(batch)
    # A comparison already carries the differences and gaps. Keep them ahead of
    # duplicate setup details. Cutting a fact in half can lose its state or its source.
    setup = payload.get("setup")
    if payload.get("view") == "compare" and isinstance(setup, dict) and isinstance(setup.get("provenance"), dict):
        # A legacy config can already be incomplete in the bounded projection.
        # Keep every shared key and the explicit omission count before dropping other detail.
        shared = set(setup.get("config_keys_same", ()))
        for run in setup["provenance"].values():
            config = run.get("config") if isinstance(run, dict) else None
            if (isinstance(config, dict) and config.get("omitted") and config.get("reason_code") == "field_truncated_size_limit"
                    and isinstance(config.get("value"), dict) and config["value"].keys() <= shared):
                config["omitted"] += len(config.pop("value"))
                config["state"] = "unavailable"
        if not cut and fits(payload):
            return payload
        cut["setup.provenance"] = (0, len(setup.pop("provenance")), "runs")
    # The human summary repeats references (even those outside a filtered list).
    # Drop it whole before generic shortening could leave part of an identifier.
    if "incidents" in payload and isinstance(payload.get("summary"), str) and (cut or len(payload["summary"]) > 256):
        cut["summary"] = (0, len(payload.pop("summary")), "characters")
    incidents, limits, whole, fixed = _held(payload)
    if status is not None:
        whole.update(id(item) for item in (rank, previous) if isinstance(item, dict))
        fixed.update((id(item), key) for item in (payload, rank) for key in ("freshness", "detection"))

    def shorten(take: str, loose: bool = False) -> bool:
        """Cut the largest part the general rule may cut, again and again, until the answer fits or none is left."""
        floors = _KEEP_LOOSE if loose else _KEEP
        for _ in range(400):
            if fits(noted()):
                return True
            found: list[tuple[int, str, Any, Any]] = []
            _largest(payload, "", found, loose=loose, whole=whole, fixed=fixed, take=take)
            if not found:
                return False
            _, path, parent, key = max(found, key=lambda item: item[0])
            value = parent[key]
            if isinstance(value, str):
                keep, unit = max(len(value) * 3 // 4, floors["characters"]), "characters"
                parent[key] = value[:keep] + " …"
            elif isinstance(value, dict):
                keep, unit = max(len(value) * 3 // 4, floors["entries"]), "entries"
                parent[key] = dict(list(value.items())[:keep])
            else:
                keep, unit = max(len(value) * 3 // 4, floors["items"]), "items"
                parent[key] = value[:keep]
            cut[path] = (keep, cut[path][1] if path in cut else len(value), unit)
        return fits(noted())

    def from_the_end(path: str, parent: dict[str, Any], key: str, least: int) -> bool:
        """Keep the longest start of the list `parent[key]`, of `least` items or more, with which the answer fits, and
        add those left out to the count beside it when there is one or when incidents leave. False, with `least`
        kept, when not even that fits. The list kept is held from the general rule like the one it replaces."""
        items, counted = parent[key], parent.get(f"{key}_omitted")
        before = counted if isinstance(counted, int) and not isinstance(counted, bool) else 0

        def keep(count: int) -> bool:
            whole.discard(id(parent[key]))
            parent[key] = items[:count]
            whole.add(id(parent[key]))
            if key == "incidents" or f"{key}_omitted" in parent:
                parent[f"{key}_omitted"] = before + len(items) - count
            cut[path] = (count, cut[path][1] if path in cut else len(items), "items")
            if turn is not None and parent is payload and key == "incidents":
                payload["pagination"] = turn(count)
            if status is not None and key == "incidents":
                payload["pagination"] = status(payload)
            return fits(noted())

        low, high = least, len(items) - 1
        if high < least:
            return False
        if not keep(low):
            return False
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if keep(middle) else (low, middle - 1)
        return keep(low)

    if fits(noted()):
        return noted()
    per_rank = payload.get("per_rank")
    if isinstance(per_rank, list):
        if len(per_rank) > _PER_RANK_KEPT:
            cut["per_rank"] = (_PER_RANK_KEPT, len(per_rank), "items")
            payload["per_rank"] = per_rank[:_PER_RANK_KEPT]
        whole.add(id(payload["per_rank"]))
    if shorten("lists") or shorten("strings"):
        return noted()
    named = []
    for path, parent in incidents:
        for item in parent["incidents"]:
            if isinstance(item, dict):
                where = item.get("where")
                named.append((f"{path}[].where", where) if isinstance(where, dict) else (f"{path}[]", item))
    for note, where in named:
        for key, names in list(where.items()):
            if isinstance(names, list) and len(names) > _NAMES_KEPT:
                where.setdefault(f"{key}_count", len(names))
                omitted = where.get(f"{key}_omitted")
                if type(omitted) is int:
                    where[f"{key}_omitted"] = omitted + len(names) - _NAMES_KEPT
                where[key] = names[:_NAMES_KEPT]
                cut[note] = (_NAMES_KEPT, max(cut[note][1] if note in cut else 0, len(names)), "names of a list")
    if fits(noted()):
        return noted()
    for floor in (_KEEP["characters"], _KEEP_LOOSE["characters"]):
        for path, where in named:
            note = f"{path} names"
            for names in where.values():
                for index, entry in enumerate(names) if isinstance(names, list) else ():
                    name = entry.get("name") if isinstance(entry, dict) else entry
                    if isinstance(name, str) and len(name) > floor + 2:
                        if isinstance(entry, dict):
                            entry["name"] = name[:floor] + " …"
                        else:
                            names[index] = name[:floor] + " …"
                        cut[note] = (floor, max(cut[note][1] if note in cut else 0, len(name)), "characters")
        if fits(noted()):
            return noted()

    def largest_first(lists: list[tuple[str, dict[str, Any]]], key: str) -> list[tuple[str, dict[str, Any]]]:
        return sorted(lists, key=lambda entry: len(json.dumps(entry[1][key])), reverse=True)

    for path, parent in largest_first(limits, "not_checked"):
        if from_the_end(path, parent, "not_checked", _NOT_CHECKED_KEPT):
            return noted()
    for path, parent in largest_first(incidents, "incidents"):
        if from_the_end(path, parent, "incidents", 1):
            return noted()
    if status is not None:
        # One from each list may be too much together. Keep at least one incident on the page.
        active = [entry for entry in incidents if entry[1]["incidents"]]
        for path, parent in largest_first(active, "incidents")[:-1]:
            if from_the_end(path, parent, "incidents", 0):
                return noted()
    if shorten("all", loose=True):
        return noted()
    notes = noted()["truncated"]
    raise ToolError(
        f"the answer is longer than {MAX_ANSWER_BYTES} bytes and could not be shortened further"
        + (f" (already cut: {'; '.join(notes)[:1000]})" if notes else "") + "."
    )


_ERROR_READ = 20_000
_IN_A_CALL = threading.local()
_GUARD = False
_GUARD_LOCK = threading.Lock()
_GUARD_PROBE = "tensorquill.mcp_guard"  # Internal, no arguments or OS action.
_CHANGES = ("os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.chmod", "os.chown", "os.truncate", "os.symlink",
            "os.link", "os.utime", "os.mkfifo", "os.mknod", "os.setxattr", "os.removexattr", "shutil.rmtree",
            "shutil.move", "shutil.copyfile", "shutil.copymode", "shutil.copystat", "shutil.copytree", "shutil.chown",
            "shutil.make_archive", "shutil.unpack_archive", "subprocess.Popen", "os.exec", "os.fork", "os.forkpty",
            "os.posix_spawn", "os.spawn", "os.system", "os.startfile", "socket.connect", "socket.bind",
            "socket.sendto", "socket.sendmsg")
_WRITING = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def _refuse_changes(event: str, args: tuple[Any, ...]) -> None:
    """The audit hook that holds a tool call to reading: on the thread that is answering one, opening a file to write,
    changing or removing one, starting a process and opening a connection raise PermissionError. It does nothing on
    any other thread or outside a call. Python cannot remove an audit hook, so it is added once, at the first call."""
    if event == _GUARD_PROBE and getattr(_IN_A_CALL, "installing", False):
        _IN_A_CALL.seen = True
        return
    if not getattr(_IN_A_CALL, "on", False):
        return
    if event == "open":
        mode, flags = (*args, None, None)[1:3]
        if not ((isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and flags & _WRITING)):
            return
    elif event not in _CHANGES:
        return
    raise PermissionError(f"the MCP server is read-only: a tool call may not {event} ({str(args[:1])[:200]})")


def _guard_ready() -> bool:
    """Verify installation on this interpreter. A RuntimeError in an older hook can silently
    veto addaudithook. Probe before retrying in case installation succeeded but the probe failed.
    A hook calling back into the server during installation cannot run a tool or wait for itself."""
    global _GUARD
    if _GUARD:
        return True
    if getattr(_IN_A_CALL, "installing", False):
        return False
    _IN_A_CALL.installing = True
    try:
        with _GUARD_LOCK:
            if not _GUARD:
                _IN_A_CALL.seen = False
                sys.audit(_GUARD_PROBE)
                if not _IN_A_CALL.seen:
                    sys.addaudithook(_refuse_changes)
                    sys.audit(_GUARD_PROBE)
                _GUARD = _IN_A_CALL.seen
            return _GUARD
    except (Exception, SystemExit):
        return False
    finally:
        _IN_A_CALL.installing = False


def call_tool(source: Source, request_id: Any, params: Mapping[str, Any], margin: int = 0) -> dict[str, Any]:
    """Answer `tools/call`. A tool that cannot answer replies with `isError` and the reason; an
    unknown tool is a protocol error, as the specification has it. The answer is cut to fit a reply line of
    `MAX_ANSWER_BYTES` less `margin`, the bytes the transport adds to this envelope (the SDK's on the
    2026-07-28 revision), and so is an error. What a run recorded as a signed URL, a credential or a private path is
    not shown (`_safe`). `list_incidents` is handed the fitter itself, so that the page it returns and the `pagination`
    beside it are those of the answer as cut (`fit`'s `turn`); `get_series` and `get_expert_load` are handed the
    measure of an answer as it is sent, cleaned, so that a series thins its points and the expert load cuts its page
    between routers only, and `get_run_summary` the measure and the cleaning, so that it cuts in its own order what it
    measures as sent. Measurement and output tools filter before exact sizing and refuse an oversized part
    instead of calling the summary fitter. An error's words are cleaned before they are cut: a failure inside a tool shows 1,000 characters
    of them, read from the first `_ERROR_READ` without the word that limit may have split, and writes on standard
    error its frames and then its type with those same words, never the words as raised nor those of an error chained
    to it. While it answers, this thread can only read (`_refuse_changes`)."""
    if not _guard_ready():
        return _tool_error(request_id, "The read-only audit hook could not be installed. No tool ran.", margin)
    before = getattr(_IN_A_CALL, "on", False), getattr(_CALL, "paths", None), getattr(_CALL, "evidence", None)
    _IN_A_CALL.on, _CALL.paths, _CALL.evidence = True, set(), []
    try:
        return _answer_tool(source, request_id, params, margin)
    finally:
        _IN_A_CALL.on, _CALL.paths, _CALL.evidence = before


def _answer_tool(source: Source, request_id: Any, params: Mapping[str, Any], margin: int) -> dict[str, Any]:
    """`call_tool`'s answer, without its guard."""
    name = params.get("name")
    if not isinstance(name, str) or name not in _HANDLERS:
        message = _safe(f"Unknown tool: {name!r}. The tools are: {', '.join(_HANDLERS)}.", ())
        return _cut_to_fit(message, lambda words: _error(request_id, INVALID_PARAMS, words), margin)
    arguments = params.get("arguments")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return _error(request_id, INVALID_PARAMS, "`arguments` must be an object.")

    def fits(payload: dict[str, Any]) -> bool:
        return len(_line(_tool_reply(request_id, _text(_strict(payload)), False))) + 1 + margin <= MAX_ANSWER_BYTES

    made: list[Any] = []
    known: list[frozenset[str]] = []

    def names() -> frozenset[str]:
        """The names the evidence gives, from the answer and from the whole of the evidence it was made from
        (`mcp_source._answered_from`), found once."""
        if not known:
            try:
                known.append(_incident_names(*made, *getattr(_CALL, "evidence", ())))
            except Exception:  # noqa: BLE001  without the names every assignment is read as one
                known.append(frozenset())
        return known[0]

    try:
        allowed = next(tool for tool in TOOLS if tool["name"] == name)["inputSchema"]["properties"]
        unknown = [key for key in arguments if key not in allowed]
        if unknown:
            raise ToolError(f"{name} takes no argument named {', '.join(map(repr, unknown))}. It takes: {', '.join(allowed) or 'none'}.")
        handler = _HANDLERS[name]

        def fitted(answer: dict[str, Any], turn: Callable[[int], dict[str, Any]] | None = None, *,
                   status: Callable[[dict[str, Any]], dict[str, Any]] | None = None) -> dict[str, Any]:
            """`answer` as it is sent: strict, cleaned, then cut to fit. What `turn` gives is cleaned the same way."""
            made.append(answer)
            own = _own_paths(source)
            return fit(_private(_strict(with_notes(answer)), own, names), fits,
                       None if turn is None else lambda count: _private(_strict(with_notes(turn(count))), own, names),
                       status=None if status is None else lambda shown: _private(status(shown), own, names))

        if name in ACCESS_HANDLERS:
            def clean(value: Any) -> Any:
                return _private(_strict(value), (), names)

            try:
                answer = handler(source, arguments, fits, clean)
                if not fits(answer):
                    raise ToolError(mcp_access._SIZE)
                return _tool_reply(request_id, _text(answer), False)
            except (ToolError, _ev_records._SelectionChanged) as error:
                # Reader errors can include configured paths, even relative ones.
                message = str(error)
                if message not in mcp_access.PUBLIC_ERRORS:
                    message = mcp_access.UNAVAILABLE
                return _tool_error(request_id, message, margin)
        if handler is list_incidents or handler is get_all_ranks_status:
            return _tool_reply(request_id, _text(handler(source, arguments, fitted)), False)
        if handler is get_step_context or handler is get_incident:
            return _tool_reply(request_id, _text(fitted(handler(source, arguments, fits))), False)
        if handler is get_expert_load:
            return _tool_reply(request_id, _text(fitted(handler(
                source, arguments, lambda answer: fits(_private(_strict(with_notes(answer)), _own_paths(source), names)),
                lambda text: _safe(text, _own_paths(source), names)))), False)
        if handler is get_run_summary:
            return _tool_reply(request_id, _text(fitted(handler(
                source, arguments, fits, lambda answer: _private(_strict(with_notes(answer)), _own_paths(source), names)))), False)
        answer = (handler(source, arguments, lambda answer: fits(_private(_strict(with_notes(answer)), _own_paths(source), names)),
                          lambda text: _safe(text, _own_paths(source), names))
                  if handler is get_series else handler(source, arguments))
        return _tool_reply(request_id, _text(fitted(answer)), False)
    except (ToolError, _ev_records._SelectionChanged) as error:
        own = () if name in ACCESS_HANDLERS else _own_paths(source)
        return _tool_error(request_id, _private_words(name, str(error), own, names), margin)
    except (Exception, SystemExit) as error:
        if name in ACCESS_HANDLERS:
            return _tool_error(request_id, mcp_access.UNAVAILABLE, margin)
        traceback.print_tb(error.__traceback__, file=sys.stderr)
        words = str(error)
        if len(words) > _ERROR_READ:
            whole = words[:_ERROR_READ].rsplit(None, 1)
            words = whole[0] if len(whole) == 2 else ""
        words = _safe(words, _own_paths(source), names)[:1000]
        print(f"{type(error).__name__}: {words}", file=sys.stderr)
        text = f"{name} failed inside the server ({type(error).__name__}: {words}). The server is still running."
        return _tool_error(request_id, text, margin)


def _cut_to_fit(text: str, reply: Callable[[str], dict[str, Any]], margin: int) -> dict[str, Any]:
    """`reply(text)`, the text cut to 4,000 characters and further, from its end, until the reply line with its newline
    holds to `MAX_ANSWER_BYTES` less `margin`. When the request's id alone is too long for that, no text is left."""
    text = text[:4000]

    def over(count: int) -> bool:
        return len(_line(reply(text[:count]))) + 1 + margin > MAX_ANSWER_BYTES

    low, high = 0, len(text)
    if not over(high):
        return reply(text)
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (low, middle - 1) if over(middle) else (middle, high)
    return reply(text[:low])


def _tool_error(request_id: Any, text: str, margin: int = 0) -> dict[str, Any]:
    """A tool's error as a reply, its words cut until the line fits (`_cut_to_fit`)."""
    return _cut_to_fit(text, lambda words: _tool_reply(request_id, words, True), margin)


def _own_paths(source: Any) -> tuple[str, ...]:
    """The paths that are the server's own while it answers a call: the path it was started on, `--records` and
    `--runs`, each as given, made absolute and with its links followed, and every path the server itself reads or
    names for this call (`mcp_source._own`: the run folder, the folder of runs, the records beside an evidence
    file). A form with no separator in it, a bare name, is never one of them: the sanitizer leaves a bare name as
    it is. No folder is listed, so a path a run recorded is not own unless it is the very path the server names.
    Read after the tool has answered or failed. Never raises: a path that cannot be found is left out, and is then
    cleaned like any other."""
    found: set[str] = set()
    try:
        for root in (getattr(source, "path", None), getattr(source, "records_path", None), getattr(source, "runs_path", None)):
            if isinstance(root, Path):
                found.add(str(root))
                for form in (os.path.abspath, os.path.realpath):
                    try:
                        found.add(form(root))
                    except (OSError, ValueError):
                        pass
        found.update(getattr(_CALL, "paths", None) or ())
    except Exception:  # noqa: BLE001  finding them may not stop an answer
        pass
    return tuple(sorted((p for p in found if len(p) > 1 and ("/" in p or "\\" in p)), key=len, reverse=True))


def _incident_names(*roots: Any) -> frozenset[str]:
    """Every text without a space that an incident under `roots` holds, and the names of its scalars: what a run's
    evidence gives as the names of its modules, parameters, routers and scalars."""
    found: set[str] = set()

    def walk(value: Any, inside: bool, under: Any = None) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if inside and under == "scalars" and isinstance(key, str):
                    found.add(key)
                walk(item, inside or key in ("incident", "incidents", "incident_groups", "run_incidents"), key)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item, inside, under)
        elif inside and isinstance(value, str):
            found.add(value)

    for root in roots:
        walk(root, False)
    return frozenset(name for name in found if name and not any(character.isspace() for character in name))


_safe = _manifest._safe_text


def _private(value: Any, own: tuple[str, ...], names: Callable[[], frozenset[str]] | None = None) -> Any:
    """`value`, a strict JSON answer, with every string and every key passed through `_safe`, each key once. Two keys
    that become the same text are told apart by a number, so no entry is lost; the next number of each text is kept, so
    many keys that become one text cost what as many other keys cost."""
    if isinstance(value, str):
        return _safe(value, own, names)
    if isinstance(value, list):
        return [_private(item, own, names) for item in value]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        numbered: dict[str, int] = {}
        for key, item in value.items():
            base = _safe(key, own, names)
            number = numbered.get(base, 1)
            name = base if number == 1 else f"{base} #{number}"
            while name in out:
                number += 1
                name = f"{base} #{number}"
            numbered[base] = number
            out[name] = _private(item, own, names)
        return out
    return value


def _private_words(name: str, text: str, own: tuple[str, ...], names: Callable[[], frozenset[str]] | None = None) -> str:
    """An error's words through `_safe`. When that leaves nothing but the sanitizer's mark (the words held a
    credential, or began as a private path), one sentence says which tool could not answer and why its reason is
    withheld."""
    safe = _safe(text, own, names)
    if safe in _manifest._REDACTIONS:
        return f"{name} could not answer, and the reason is withheld because it names private text ({safe})."
    return safe


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def handle_line(source: Source, line: bytes) -> bytes:
    """For tests: the reply line to one request line, as the server answers `tools/list` and `tools/call`,
    through the same `TOOLS` and `call_tool`, with nothing of the protocol around them (no `initialize`, no
    `ping`, no batch, no notification: those are the MCP SDK's since Dec 4, 2026). Any other method is
    answered "Method not found". It needs no MCP package, so the tests of the answers run without one."""
    try:
        message = _json_loads(line.decode("utf-8"))
    except ValueError as error:
        return _line(_error(None, PARSE_ERROR, f"Parse error: the line is not JSON ({error})."))
    if not isinstance(message, dict):
        return _line(_error(None, INVALID_REQUEST, "A message must be a JSON object."))
    request_id, method = message.get("id"), message.get("method")
    params = message.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return _line(_error(request_id, INVALID_PARAMS, "`params` must be an object."))
    if method == "tools/list":
        return _line({"jsonrpc": "2.0", "id": request_id, "result": {"tools": list(TOOLS)}})
    if method == "tools/call":
        return _line(call_tool(source, request_id, params))
    return _line(_error(request_id, METHOD_NOT_FOUND, f"Method not found: {method}. handle_line has tools/list and tools/call."))
