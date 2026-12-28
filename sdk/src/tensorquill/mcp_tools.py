"""The MCP server's tool list as `tools/list` gives it (`TOOLS`: each tool's name, title, description, input schema
and read-only annotations), and the function that answers each tool (`_HANDLERS`).

Each description says what the tool returns, when to call it and its hard rules, and nothing more: every agent reads
the whole list, so its line is held under a ceiling (`tests/test_mcp_bounded_replies.py`, at most 12,000 bytes on
each revision). What a block of an answer means is in the guide `get_guide` serves (`mcp_guide`), and the block's
note names that topic (`mcp_render.with_notes`); the passages the descriptions shared until Dec 27, 2026 stand there.

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `evidence_kinds`, `mcp_source`, `mcp_guide` and the modules of the
tools (`mcp_incidents`, `mcp_series`, `mcp_status`, `mcp_other_runs`, `mcp_context`, `mcp_expert_load`,
`mcp_summary`), for the functions and the limits they define. It must not import `mcp_server` or `mcp_protocol`,
which import it.
"""

from __future__ import annotations

from typing import Any, Callable

from .evidence_kinds import SERVER_KINDS
from .mcp_source import SERIES_KINDS
from .mcp_incidents import CLASS_MEANINGS, DEFAULT_INCIDENTS, MAX_INCIDENTS, ORDERS, list_incidents, get_incident
from .mcp_series import DEFAULT_POINTS, MAX_POINTS, get_series
from .mcp_status import get_all_ranks_status
from .mcp_other_runs import DEFAULT_RUNS, MAX_RUNS, MAX_COMPARED, list_runs, compare_runs
from .mcp_context import TOP_K_DEFAULT, TOP_K_MOST, get_step_context
from .mcp_expert_load import get_expert_load
from .mcp_summary import get_run_summary
from .mcp_source import ToolError
from . import mcp_guide as _mcp_guide


_RANK = {
    "type": "integer", "minimum": 0,
    "description": "The rank to read (default: the path's own, else the lowest).",
}
_READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "list_incidents",
        "title": "List incidents",
        "description": (
            "Call this first. Lists what the detectors found in the run: each incident's id, kind, class (invariant,"
            " anomaly or observation), first step and `where`, with the run state and its reasons, `kinds` (what was"
            " checked), `not_checked`, `freshness` (how far the judgment reaches) and a summary. An empty list is not"
            " \"no failure\": read the run state's reasons and `kinds`. Healthy speaks for the kinds under"
            " `kinds.checked` only: one under `kinds.not_enough_history` (still warming up, `records` of"
            " `records_needed`) or `kinds.history_not_stated` has no verdict yet, and one under"
            " `kinds.not_configured` was never looked for. With no `kinds`, what was checked is not stated: infer"
            " nothing. A `not_checked` entry or an unknown rank was not judged. An observation claims no failure."
            " Most blocks shown only sometimes carry a `note` naming its get_guide topic; what an absent block means"
            " is in that topic. While `pagination.has_more` is true, call `next_call` as given. For a run folder the"
            " incidents are grouped across ranks."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "rank": _RANK,
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_INCIDENTS,
                          "description": f"Most incidents to list (default {DEFAULT_INCIDENTS})."},
                "offset": {"type": "integer", "minimum": 0, "description": "Incidents to pass over (default 0)."},
                "cursor": {"type": "string", "description": "`pagination.next_cursor` of the page before, as given."},
                "order": {"type": "string", "enum": list(ORDERS),
                          "description": "`priority`: by class, then step."},
                "incident_class": {"type": "string", "enum": list(CLASS_MEANINGS),
                                   "description": "This class only."},
            },
            "additionalProperties": False,
        },
        "annotations": {"title": "List incidents", **_READ_ONLY},
    },
    {
        "name": "get_incident",
        "title": "Get one incident",
        "description": (
            "One incident in full, by the id list_incidents gave (kind@step) or a trigger's `mcp_id`: every number"
            " the detector recorded, what its class means, the ranks that show it, the blocks that bear on it,"
            " `guidance` (what was observed, where, when, the limits of the evidence, hypotheses, one next check) and"
            " `look_next`, the get_step_context and get_series calls that show the data behind it. An observation"
            " claims no failure, and association is not cause: a hypothesis is never a cause. Topic: incident."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "The incident's id from list_incidents, as <kind>@<step>."},
                "rank": _RANK,
            },
            "required": ["id"],
            "additionalProperties": False,
        },
        "annotations": {"title": "Get one incident", **_READ_ONLY},
    },
    {
        "name": "get_series",
        "title": "Get a series",
        "description": (
            "The recorded values of one layer, parameter, MoE router, logged scalar, data metric, probe head or"
            f" attention module over a step range, at most `max_points` points (default {DEFAULT_POINTS}): a longer"
            " range is thinned to about one in `stride`, and `over_range` gives the minimum, maximum and median over"
            " every step, so a one-step spike is not lost. Records of more than one run ID are refused."
            " Topic: series."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "As an incident's `where` gives it."},
                "kind": {"type": "string", "enum": list(SERIES_KINDS), "description": "When a name has two."},
                "stat": {"type": "string", "description": "One column (default: all)."},
                "expert": {"type": "integer", "minimum": 1, "description": "A router's expert's share too."},
                "start": {"type": "integer", "description": "First step."},
                "end": {"type": "integer", "description": "Last step, inclusive."},
                "max_points": {"type": "integer", "minimum": 1, "maximum": MAX_POINTS,
                               "description": f"Default {DEFAULT_POINTS}."},
                "rank": _RANK,
                "whole": {"type": "boolean",
                          "description": "A sharded parameter's whole values, from every rank."},
                "attempt": {"type": "integer", "minimum": 0,
                            "description": "One attempt's own rows (default: the run as it stands)."},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        "annotations": {"title": "Get a series", **_READ_ONLY},
    },
    {
        "name": "get_all_ranks_status",
        "title": "Get the all-ranks status",
        "description": (
            "For a run folder in a store, or an all-ranks evidence file: the run state, how many ranks are judged,"
            " unknown, clean and with incidents, the incidents grouped across ranks and those of the whole run (a"
            " stall, a silent rank), and each rank's entry"
            " (`rank` gives one). A rank whose report is not current is unknown and is never counted as clean."
            " `kinds` is over the judged ranks (`kinds.ranks_not_counted` are in none), nothing found speaks for"
            " `kinds.checked` alone, and `kinds.differs_by_rank` names ranks by value; with no `kinds`,"
            " `kinds_not_stated` says why."
            f" `per_rank[].kinds` counts each rank's own {len(SERVER_KINDS)} kinds. An observation claims no failure."
            " Follow pagination.next_call for more incidents. Topic: ranks."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "rank": {"type": "integer", "minimum": 0, "description": "This rank's entry."},
                "cursor": {"type": "string", "description": "`pagination.next_cursor` of the page before, as given."},
            },
            "additionalProperties": False,
        },
        "annotations": {"title": "Get the all-ranks status", **_READ_ONLY},
    },
    {
        "name": "list_runs",
        "title": "List runs",
        "description": (
            "The runs kept beside this one, by project: each run's name, run ID, run state, last step, incidents by"
            " class and kinds checked. A rank without a current report is unknown (`evidence.unknown_ranks`), never"
            " clean; with `run_state` null, `evidence.state` (`missing`, `several_run_ids`, ...) says why. An"
            " observation claims no failure. Topic: compare."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Only this project's runs."},
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_RUNS,
                          "description": f"Default {DEFAULT_RUNS}."},
            },
            "additionalProperties": False,
        },
        "annotations": {"title": "List runs", **_READ_ONLY},
    },
    {
        "name": "compare_runs",
        "title": "Compare runs",
        "description": (
            "Compare runs list_runs gives, by run ID or name. Read the four parts in order: `setup` (what differs),"
            " `checked` (kinds one run checked and another did not), `incidents` (by kind, with `absent_from`) and"
            " `divergence` (the first step and layer or parameter where two runs part). Read `checked` before"
            " `incidents`: only `checked` in `absent_from` means that run looked and found none."
            " `incidents.other_ranks_not_compared` are ranks not read or not current, never clean. An observation"
            " claims no failure. Topic: compare."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "runs": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": MAX_COMPARED,
                         "description": "Run IDs or names. The first is A, the second B."},
                "project": {"type": "string", "description": "Names of this project only."},
                "rank": {"type": "integer", "minimum": 0, "description": "This rank of every run."},
            },
            "required": ["runs"],
            "additionalProperties": False,
        },
        "annotations": {"title": "Compare runs", **_READ_ONLY},
    },
    {
        "name": "get_step_context",
        "title": "Get one step's context",
        "description": (
            "One rank's records at one step of one attempt: what changed most against the step before, the loss,"
            " batch, save in force, probe and incidents. Nothing of another rank, attempt or step stands in for it."
            " An empty `incidents_at_step` with `incidents_note` means not judged, not clean. An observation claims"
            " no failure. Topic: series."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "step": {"type": "integer", "minimum": 0, "description": "The step to read."},
                "rank": _RANK,
                "attempt": {"type": "integer", "minimum": 0,
                            "description": "Default: the run as it stands."},
                "occurrence": {"type": "integer", "minimum": 1,
                               "description": "Which row at the step, from 1 (default: the last)."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": TOP_K_MOST,
                          "description": f"Default {TOP_K_DEFAULT}."},
                "include_layers": {"type": "boolean", "description": "Default true."},
                "include_parameters": {"type": "boolean", "description": "Default true."},
            },
            "required": ["step"],
            "additionalProperties": False,
        },
        "annotations": {"title": "Get one step's context", **_READ_ONLY},
    },
    {
        "name": "get_expert_load",
        "title": "Get the expert load",
        "description": (
            "Each MoE router's expert load over the recorded steps: a description with no threshold, never a"
            " finding. While `pagination.next_call` is not null, call it as given. Topic: series."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "rank": _RANK,
                "all_ranks": {"type": "boolean",
                              "description": "Pooled over every rank of a run folder; not with `rank`."},
                "router": {"type": "string", "description": "One router."},
                "limit": {"type": "integer", "minimum": 1, "description": "Default: all that fit."},
                "cursor": {"type": "string", "description": "`pagination.next_cursor` of the page before, as given."},
            },
            "additionalProperties": False,
        },
        "annotations": {"title": "Get the expert load", **_READ_ONLY},
    },
    {
        "name": "get_run_summary",
        "title": "Get the run summary",
        "description": (
            "The run's report as `tensorquill report` writes it, shortened: scope, progress, coverage, next checks,"
            " and the incidents briefly in priority order (`incidents_continuation.next_call` goes on). An empty"
            " list is not a clean run. An observation claims no failure. Provenance is optional."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "rank": {"type": "integer", "minimum": 0,
                         "description": "One rank (a file of several ranks needs it)."},
                "include_provenance": {"type": "boolean", "default": False,
                                       "description": "Include the full provenance block. Unchecked or stale evidence stays visible either way."},
                "include_config": {"type": "boolean", "description": "Include configuration values independently of `include_provenance`."},
            },
            "additionalProperties": False,
        },
        "annotations": {"title": "Get the run summary", **_READ_ONLY},
    },
    {
        "name": "get_guide",
        "title": "Get the guide",
        "description": (
            "How to read these answers, by topic. A routine diagnosis needs none: a topic is for the exception (a"
            " field you do not know, a stall, several ranks or a replica drift, a comparison of runs, a rare block"
            " whose note is not enough), each once. With no `topic`, lists them. Reads no run."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "enum": list(_mcp_guide.TOPICS),
                          "description": "With none, the topics are listed."},
            },
            "additionalProperties": False,
        },
        "annotations": {"title": "Get the guide", **_READ_ONLY},
    },
)


def get_guide(source: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    """`get_guide`'s answer (`mcp_guide.get_guide`), which reads no run: `source` is not read. A topic outside
    the list is refused with the topics."""
    try:
        return _mcp_guide.get_guide(arguments)
    except _mcp_guide.UnknownTopic as error:
        raise ToolError(str(error)) from None


_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "list_incidents": list_incidents, "get_incident": get_incident, "get_series": get_series,
    "get_all_ranks_status": get_all_ranks_status, "list_runs": list_runs, "compare_runs": compare_runs,
    "get_step_context": get_step_context, "get_expert_load": get_expert_load, "get_run_summary": get_run_summary,
    "get_guide": get_guide,
}
