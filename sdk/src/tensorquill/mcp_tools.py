"""The MCP server's tool list as `tools/list` gives it (`TOOLS`: each tool's name, title, description, input schema
and read-only annotations), and the function that answers each tool (`_HANDLERS`).

Each description says what the tool returns, when to call it and its hard rules, and nothing more: every agent reads
the whole list, so its line is held under a ceiling (`tests/test_mcp_bounded_replies.py`, at most 12,000 bytes on
each revision). What a block of an answer means is in the guide `get_guide` serves (`mcp_guide`), and the block's
note names that topic (`mcp_render.with_notes`); the passages the descriptions shared until Dec 27, 2026 stand there.

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `mcp_source`, `mcp_guide` and the modules of the
tools (`mcp_incidents`, `mcp_series`, `mcp_status`, `mcp_other_runs`, `mcp_context`, `mcp_expert_load`,
`mcp_summary`, `mcp_measurements`, `mcp_outputs`), for the functions and the limits they define. It must not import `mcp_server` or `mcp_protocol`,
which import it.
"""

from __future__ import annotations

from typing import Any, Callable

from .mcp_source import SERIES_KINDS
from .mcp_access import WORK_UNITS
from .mcp_incidents import CLASS_MEANINGS, DEFAULT_INCIDENTS, MAX_INCIDENTS, ORDERS, list_incidents, get_incident
from .mcp_series import DEFAULT_POINTS, MAX_POINTS, get_series
from .mcp_status import get_all_ranks_status
from .mcp_other_runs import DEFAULT_RUNS, MAX_RUNS, MAX_COMPARED, list_runs, compare_runs
from .mcp_context import TOP_K_DEFAULT, TOP_K_MOST, get_step_context
from .mcp_expert_load import get_expert_load
from .mcp_summary import get_run_summary
from .mcp_measurements import get_measurement, list_measurements
from .mcp_outputs import get_output, list_outputs
from .mcp_source import ToolError
from . import mcp_guide as _mcp_guide


_RANK = {
    "type": "integer", "minimum": 0,
    "description": "The rank to read (default: the path's own, else the lowest).",
}
_READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}


def _access(name: str, description: str, properties: dict, *required: str) -> dict[str, Any]:
    schema = {
        "type": "object", "additionalProperties": False,
        "properties": {**properties, "cursor": {"type": "string"}},
    }
    if required:
        schema["required"] = list(required)
    return {"name": name, "title": name.replace("_", " ").capitalize(), "description": description,
            "inputSchema": schema, "annotations": _READ_ONLY.copy()}


_SCOPE = {"rank": {"type": "integer", "minimum": 0, "maximum": 99999}, "attempt": {"type": "integer"}}
_SEARCH = {"q": {"type": "string", "maxLength": 160}, **_SCOPE,
           "limit": {"type": "integer", "minimum": 1, "maximum": 100}}
_SELECT = {"id": {"type": "string"}, "generation": {"type": "string"}, **_SCOPE}
_COUNT = {"type": "integer", "minimum": 0}
_WINDOW = {"from_step": {"type": "integer"}, "to_step": {"type": "integer"},
           "limit": {"type": "integer", "minimum": 1, "maximum": 256}}


TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "list_incidents",
        "title": "List incidents",
        "description": (
            "Start here. Inspect incidents, coverage and run state. Empty results do not clear"
            " unchecked ranks or kinds. Observations are not failures. Follow pagination.next_call."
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
            "Read one incident by listed id or trigger mcp_id. Inspect evidence and look_next calls."
            " Hypotheses do not establish cause. Topic: incident."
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
            "One metric over inclusive steps. Display may be thinned. over_range summarizes the full"
            " window. Topic: series."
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
            "Check rank coverage and incidents. Unknown ranks have no verdict. Follow"
            " pagination.next_call. Topic: ranks."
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
        "description": "List nearby runs by project. Missing reports leave coverage unknown. Topic: compare.",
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
        "description": "Compare listed runs. Check coverage before interpreting absent incidents. Topic: compare.",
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
            "Inspect a rank, attempt and step against the previous step. Check incidents_note before"
            " inferring coverage. Topic: series."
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
        "description": "MoE routing measurements without a verdict. Follow pagination.next_call.",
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
        "description": "Inspect progress, scope and coverage. Request provenance and config separately.",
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
        "description": "Read guidance by topic. No run data is read.",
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
    _access("list_measurements",
            "Discover measurements and coverage. Attempt requires rank. Recovery takes only limit and cursor."
            " Follow pagination.next_call until null.",
            {**_SEARCH, "training": {"type": "boolean"}, "recovery": {"type": "boolean"}}),
    _access("get_measurement",
            "Read a point by step, exact rows, overview buckets or expert tiles in [from_step,to_step)."
            " Follow pagination.next_call until null, including empty pages and fragments.",
            {**_SELECT, **_WINDOW, "mode": {"type": "string", "enum": ["point", "rows", "overview", "tile"]},
             "buckets": {"type": "integer", "minimum": 1, "maximum": 1024},
             "step": {"type": "integer"},
             "seq": _COUNT, "ordinal": _COUNT, "field": {"type": "string", "maxLength": 64}, "index": _COUNT,
             "resolution": {"type": "string", "enum": ["exact", "latest_scalar"]}},
            "id", "generation", "rank", "mode"),
    _access("list_outputs",
            "Find reports, investigations and exports offline, or status and progress live. Set calculations=true for derived measurements."
            " Follow pagination.next_call until null.", {**_SEARCH, "calculations": {"type": "boolean"}}),
    _access("get_output",
            "Read a listed output. End step excluded. Follow pagination.next_call until null, including fragments."
            " For a conditional ETA on work_rates, supply work_unit and remaining only with assume_stable=true"
            " confirming unchanged model, precision, allocation, price and target.",
            {**_SELECT, **_WINDOW, "work_unit": {"type": "string", "enum": list(WORK_UNITS)},
             "remaining": {**_COUNT, "maximum": 2**63 - 1}, "assume_stable": {"type": "boolean", "const": True}},
            "id", "generation"),
)


def get_guide(source: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    """`get_guide`'s answer (`mcp_guide.get_guide`), which reads no run: `source` is not read. A topic outside
    the list is refused with the topics."""
    try:
        return _mcp_guide.get_guide(arguments)
    except _mcp_guide.UnknownTopic as error:
        raise ToolError(str(error)) from None


ACCESS_HANDLERS = {
    "list_measurements": list_measurements, "get_measurement": get_measurement,
    "list_outputs": list_outputs, "get_output": get_output,
}


_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "list_incidents": list_incidents, "get_incident": get_incident, "get_series": get_series,
    "get_all_ranks_status": get_all_ranks_status, "list_runs": list_runs, "compare_runs": compare_runs,
    "get_step_context": get_step_context, "get_expert_load": get_expert_load, "get_run_summary": get_run_summary,
    "get_guide": get_guide,
    **ACCESS_HANDLERS,
}
