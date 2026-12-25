"""A sealed single-run report made from one saved evidence document, and its Markdown account.

The report is one strict JSON object, `artifact_kind` `tensorquill.single_run_report`, `report_schema_version` 1, made
by `_summary` from an evidence document as `build_evidence` or the all-ranks view wrote it and, when there is one, the
run's manifest (`.run.json`). It holds nine sections. A section, or a part of one, that the saved evidence cannot give
says so by name (`source_limitations`, the reason `not_in_saved_evidence`) and is never filled in: an interval the
evidence did not judge is not called clean, an evaluation or a compute figure the evidence does not hold is not made
up, and a check that did not run is listed in the bucket it belongs to (required and degraded, waiting for history,
optional and not configured). The missing and stopped ranks of a run (`ranks_missing`, `ranks_stopped`) are left out,
not written as empty lists, since one rank's evidence does not say which other ranks there are. A key the evidence puts
on an incident (such as `lower_bound`, on a count that is only the least it can have been) is carried in the
incident's `record` as it is, and the Markdown prints no count of an incident of its own: what it shows of one is its
kind, class, rank, attempt and step, its sentence and its guidance, as the evidence and the guidance catalog word them.

Every string of the run is given to `manifest.sanitize_text` before the report is sealed, except the guidance, whose
strings of the run already passed it at the catalog's one place. What that sanitizer keeps is written in its own
docstring. Every non-finite number is written as the string "nan", "inf" or "-inf".

The seal: `snapshot.snapshot_sha256` is the SHA-256 of the report's canonical bytes, the report with
`snapshot.snapshot_id` and `snapshot.snapshot_sha256` both taken out, written by `json.dumps(..., sort_keys=True,
ensure_ascii=False, separators=(",", ":"), allow_nan=False)` and encoded as UTF-8; `snapshot.snapshot_id` is
`tqrep-<generated_at_utc without "-" and ":">-<the first 12 hex digits of the digest>`. Neither depends on the order of
the report's own keys. The order of the evidence's keys can change the report: the coverage buckets follow the order
of `kind_checks`, and the guidance follows the order of an incident's own mappings. `_verify` checks both from the JSON alone and, given the Markdown, its header and that it is this JSON's
rendering.

`_markdown` renders the Markdown from the sealed report alone: it reads no file and judges nothing. Every value it takes
from the report, of the run or not, is written as one code span (`_md`): made one line by `one_line` (line breaks,
controls and marks that turn the reading direction become their escapes) and fenced by more backticks than the
longest run of backticks inside it, with one space inside each fence where the value begins or ends with a backtick or
both begins and ends with a space, so that the span holds the value exactly; an empty value is shown as a span of two
spaces, since Markdown has no empty code span. Outside the spans there are only the renderer's own words and the
numbers it counts itself. Inside a code span a renderer makes no link, image, HTML, emphasis or heading.

Why code spans and not escapes. On Dec 25, 2026 (about 04:37 UTC) GitHub's public Markdown endpoint, in its `gfm` mode,
was given generic example text. A web address, a `www.` address and an e-mail address written bare each became a link.
With every ASCII punctuation character escaped by a backslash, the two web addresses were no longer linked, but the
e-mail address still became a `mailto:` link, also with a character reference (`&#64;`, `&commat;`, `&#46;`) in place
of the at-sign or the dot, and so did escaped `mailto:` and `xmpp:` addresses. Inside a code span none of them was
linked. markdown-it-py, with its link detection on, does not link the escaped e-mail address, so a test through that
parser alone would pass where GitHub makes a link: no test here calls GitHub's renderer, and what it does rests on that
measurement. The tests hold the rule itself (every value is one code span that holds it exactly, and the text outside
the spans does not change with the values), and through the parser they show no link, image, HTML or heading.

Every name is private. Imports the standard library and the SDK's own modules that import no optional package; never
torch.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from typing import Any, Callable, Mapping

from . import evidence_common as _ev_common
from . import evidence_guidance as _guide
from . import evidence_guidance_text as _guide_text
from . import evidence_provenance as _ev_provenance
from . import manifest as _manifest

_KIND = "tensorquill.single_run_report"
_VERSION = 1
_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_SOURCE_KIND = "evidence_document"

_HEADINGS = (
    "## 1. Snapshot, Scope & Progress",
    "## 2. Run Setup & Reproducibility",
    "## 3. Covered Ranks, Attempts & Check Coverage",
    "## 4. Incidents & Investigation Guidance",
    "## 5. Learning, Numerical & Model Evidence",
    "## 6. Data, Batch Plan & Packing",
    "## 7. Performance & System Telemetry",
    "## 8. Checkpoints, Resume & Logged Evaluations",
    "## 9. Prioritized Next Checks & Evidence Pointers",
)

# The evidence blocks each of sections 5 to 8 carries as the evidence holds them.
_CARRIED = {
    "learning_and_numerics": ("training_loss", "skipped_updates", "gradient_trend", "weight_trends", "head_trends",
                              "replica", "activation_across_ranks"),
    "data_and_batch": ("batch_plan", "loss_weighting", "microbatches", "slices"),
    "performance_and_system": ("memory", "watchdog", "flight_recorder", "traincheck"),
    "checkpoints_and_evaluations": ("checkpoint_tensors", "resume_config", "resume_position"),
}
_NOT_IN_EVIDENCE = "not_in_saved_evidence"
_CLASS_ORDER = ("invariant", "anomaly", "observation")


def _plain(value: Any, sanitize: Callable[[str], str] | None) -> Any:
    """`value` as strict JSON: non-finite floats as "nan", "inf" or "-inf", tuples as lists, keys as strings, any other
    object as its text; each string (keys too) given to `sanitize` when one is given. Of two keys that come out the
    same, the first is kept."""
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return value
    if isinstance(value, str):
        return sanitize(value) if sanitize is not None else value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            name = key if isinstance(key, str) else str(key)
            name = sanitize(name) if sanitize is not None else name
            if name not in out:
                out[name] = _plain(item, sanitize)
        return out
    if isinstance(value, (list, tuple)):
        return [_plain(item, sanitize) for item in value]
    return _plain(str(value), sanitize)


def _canonical_bytes(report: Mapping[str, Any]) -> bytes:
    """The bytes the seal is taken over: `report` without `snapshot.snapshot_id` and `snapshot.snapshot_sha256`."""
    stripped = copy.deepcopy(dict(report))
    snapshot = dict(stripped.get("snapshot") or {})
    snapshot.pop("snapshot_id", None)
    snapshot.pop("snapshot_sha256", None)
    stripped["snapshot"] = snapshot
    return json.dumps(stripped, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _snapshot_id(generated_at_utc: str, digest: str) -> str:
    return f"tqrep-{generated_at_utc.replace('-', '').replace(':', '')}-{digest[:12]}"


def _seal(report: dict[str, Any]) -> dict[str, Any]:
    digest = hashlib.sha256(_canonical_bytes(report)).hexdigest()
    report["snapshot"]["snapshot_sha256"] = digest
    report["snapshot"]["snapshot_id"] = _snapshot_id(report["snapshot"]["generated_at_utc"], digest)
    return report


def _whole(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _check_buckets(evidence: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """The three coverage buckets: required checks that could not be made, checks still waiting for history, and
    optional measurements not configured. Nothing is put in a bucket the evidence does not name. A check that could
    not be made is one entry: a `not_checked` entry, once for each check it names, and a kind that is unavailable
    only where no `not_checked` entry names its check (the writer marks a kind unavailable because one does). A reason
    of the run state is no check: the stop of a capture and the run state are said in the progress block."""
    named = {entry.get("check"): {"check": entry.get("check"), "source": "not_checked", "reason": entry.get("reason"),
                                  "detail": entry.get("detail")}
             for entry in reversed(evidence.get("not_checked") or ()) if isinstance(entry, Mapping)}
    degraded: list[dict[str, Any]] = list(reversed(named.values()))
    pending: list[dict[str, Any]] = []
    optional: list[dict[str, Any]] = []
    checks = evidence.get("kind_checks")
    for kind, check in (checks.items() if isinstance(checks, Mapping) else ()):
        if not isinstance(check, Mapping):
            continue
        value = check.get("value")
        if value == "unavailable" and (check.get("check") or kind) not in named:
            named[check.get("check") or kind] = {}
            degraded.append({"check": kind, "source": "kind_checks", "reason": check.get("reason"),
                             "detail": check.get("needs")})
        elif value == "not_configured":
            optional.append({"check": kind, "source": "kind_checks", "detail": check.get("needs")})
        elif value == "checked" and (check.get("enough_history") is False or check.get("pending")):
            pending.append({"check": kind, "source": "kind_checks", "records": check.get("records"),
                            "records_needed": check.get("records_needed"), "pending": check.get("pending")})
    return {"degraded_required_checks": degraded, "warming_up_or_pending": pending, "optional_not_configured": optional}


def _progress(evidence: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    limits: list[dict[str, Any]] = []
    fresh = evidence.get("freshness")
    if isinstance(fresh, Mapping):
        judged, stored = _whole(fresh.get("judged_to_step")), _whole(fresh.get("records_to_step"))
        freshness = {"stated": True, "current": fresh.get("current"), "why": fresh.get("why"),
                     "judged_to_step": fresh.get("judged_to_step"), "records_to_step": fresh.get("records_to_step"),
                     "unjudged_steps": (stored - judged if judged is not None and stored is not None and stored >= judged
                                        else None)}
    else:
        freshness = {"stated": False, "current": None, "why": None, "judged_to_step": None, "records_to_step": None,
                     "unjudged_steps": None}
        limits.append({"section": "progress", "field": "freshness", "reason": _NOT_IN_EVIDENCE,
                       "detail": "The evidence was judged once from what it read; records written after it are not"
                                 " covered, and it does not say how far they reach."})
    end = evidence.get("run_end")
    stops = {str(rank): stop for rank, stop in (evidence.get("capture_stopped") or {}).items()}
    if isinstance(end, Mapping) and end.get("state") == "capture_stopped":
        stops[str(evidence.get("rank"))] = end
    stopped = [{"rank": int(rank) if rank.isdigit() else None, "reason": stop.get("reason"),
                "detail": stop.get("detail"), "step": stop.get("step")}
               for rank, stop in sorted(stops.items(), key=lambda item: (len(item[0]), item[0]))]
    if "compute_at_risk" not in evidence:
        risk: dict[str, Any] = {"available": False, "label": "at risk",
                                "reason": "The saved evidence holds no compute at risk (a server's stored report"
                                          " leaves it out)."}
    elif not isinstance(evidence.get("compute_at_risk"), Mapping):
        risk = {"available": True, "label": "at risk", "hours": None,
                "detail": "No incident of the saved evidence starts a span of compute at risk."}
    else:
        risk = {**dict(evidence["compute_at_risk"]), "available": True, "label": "at risk"}
    progress = {
        "run_state": evidence.get("run_state"),
        "run_end": end,
        "freshness": freshness,
        "stored_place": {"attempt": None, "step": freshness["records_to_step"]},
        "judged_place": {"attempt": None, "step": freshness["judged_to_step"]},
        "capture_stopped": stopped,
        "compute_at_risk": risk,
    }
    limits.append({"section": "progress", "field": "stored_place.attempt", "reason": _NOT_IN_EVIDENCE,
                   "detail": "The saved evidence does not name the attempt of its last stored or judged step."})
    return progress, limits


_SHAPES = {"run": Mapping, "run_state": Mapping, "run_end": Mapping, "freshness": Mapping, "kind_checks": Mapping,
           "not_checked": list, "compute_at_risk": Mapping, "watchdog": Mapping, "incidents": list,
           "incident_groups": list, "judged_ranks": list, "unknown_ranks": list, "judged_to_stop_ranks": list,
           "capture_stopped_ranks": list, "capture_stopped": Mapping}


def _refuse_another_shape(evidence: Any) -> None:
    """Raise a `ValueError` naming the first part the report reads that has a shape no writer of this package gives it
    (`build_evidence`, the all-ranks view of a records folder or of a store): a one-rank `compute_at_risk` holds `hours`
    and an all-ranks one `rank_hours`."""
    if not isinstance(evidence, Mapping):
        raise ValueError("The evidence is not a mapping, as the writer gives it.")
    state, risk, stops = evidence.get("run_state"), evidence.get("compute_at_risk"), evidence.get("capture_stopped")
    for part, shape in _SHAPES.items():
        if evidence.get(part) is not None and not isinstance(evidence[part], shape):
            raise ValueError(f"The evidence's {part} has another shape than the writer gives it: a"
                             f" {'mapping' if shape is Mapping else 'list'} is written there.")
    for part, held, ok in (
            ("run_state.reasons", (state or {}).get("reasons"), lambda v: isinstance(v, list) and all(
                isinstance(item, Mapping) for item in v)),
            ("compute_at_risk", risk, lambda v: "hours" in v or "rank_hours" in v),
            ("capture_stopped", stops, lambda v: all(isinstance(item, Mapping) for item in v.values()))):
        if held is not None and not ok(held):
            raise ValueError(f"The evidence's {part} has another shape than the writer gives it.")


def _summary(evidence: Mapping[str, Any], *, generated_at_utc: str, manifest: Mapping[str, Any] | None = None,
             changed_sources: tuple[str, ...] = (), concurrent_modification_detected: bool = False,
             sanitize: Callable[[str], str] | None = None) -> dict[str, Any]:
    """The sealed report of one saved evidence document, as of `generated_at_utc` (`YYYY-MM-DDTHH:MM:SSZ`, given by
    the caller, so that the same inputs give the same bytes). Nothing given is changed."""
    if not isinstance(generated_at_utc, str) or not _UTC.fullmatch(generated_at_utc):
        raise ValueError("generated_at_utc must be a UTC time written YYYY-MM-DDTHH:MM:SSZ")
    _refuse_another_shape(evidence)
    sanitize = sanitize or _manifest.sanitize_text
    guidance = _guide._read_guidance(evidence, sanitize=sanitize, freshness=_guide_text._freshness(evidence))
    listed = _guide._listed_incidents(evidence)
    all_ranks = isinstance(evidence.get("incident_groups"), list)
    rank = _whole(evidence.get("rank"))
    run = evidence.get("run") if isinstance(evidence.get("run"), Mapping) else {}
    said = [evidence.get("world_size"), (evidence.get("watchdog") or {}).get("world_size"),
            manifest.get("world_size") if isinstance(manifest, Mapping) else None,
            evidence.get("rank_count") if all_ranks else None]
    world = next((n for n in map(_whole, said) if n is not None), None)
    covered = (sorted({n for n in map(_whole, [*(evidence.get("judged_ranks") or ()),
                                               *(evidence.get("judged_to_stop_ranks") or ())]) if n is not None})
               if all_ranks else [rank] if rank is not None else [])
    ranks = ({"ranks_missing": sorted(n for n in map(_whole, evidence.get("unknown_ranks") or ())
                                      if n is not None and n not in covered),
              "ranks_stopped": sorted(n for n in map(_whole, evidence.get("capture_stopped_ranks") or ()) if n is not None)}
             if all_ranks else {})
    disclaimer = None
    if not all_ranks and (world is None or world != 1):
        disclaimer = (f"This report covers rank {rank if rank is not None else 'unnamed'} alone; the run has "
                      + (f"{world} ranks" if world is not None else "a number of ranks the evidence does not state")
                      + ", and no other rank's evidence is in it.")
    progress, limits = _progress(evidence)
    entries: list[dict[str, Any]] = []
    pointers: list[dict[str, Any]] = []
    co_steps: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
    for index, ((incident, group), found) in enumerate(zip(listed, guidance), 1):
        kind, step = incident.get("kind"), _whole(incident.get("step"))
        where = _whole(group.get("incident_rank")) if group is not None else rank
        entry = {"index": index, "id": f"{kind}@{step}" if isinstance(kind, str) and step is not None else None,
                 "kind": kind, "category": incident.get("category"),
                 "class": incident.get("class") if isinstance(incident.get("class"), str) else None,
                 "rank": where, "attempt": _whole(incident.get("attempt")), "step": step,
                 "proven": incident.get("proven"), "sentence": incident.get("sentence"),
                 "record": {k: v for k, v in incident.items() if k != "guidance"},
                 "guidance": found,
                 "guidance_note": None if found is not None else
                 "This version has no guidance form for this built-in kind."}
        entries.append(entry)
        if entry["id"] is not None:
            pointers.append({"incident": index, "tool": "get_incident",
                             "arguments": {"id": entry["id"], **({"rank": where} if where is not None else {})}})
        for measured in (found or {}).get("supporting_measurements", ()):
            if measured.get("name") == "co_occurring_at_step":
                value = measured["value"]
                co_steps.setdefault((value["rank"], value["attempt"], value["step"]), {
                    "rank": value["rank"], "attempt": value["attempt"], "step": value["step"], "incidents": [],
                    "batch_comparison": value["batch_comparison"], "note": measured["note"]})["incidents"].append(index)
    buckets = _check_buckets(evidence)
    checks = [{"group": "coverage_recovery", "action": f"Recover the capture of rank {stop['rank']}, stopped at step"
               f" {stop['step']}", "reason": stop["reason"], "incident": None} for stop in progress["capture_stopped"]]
    checks += [{"group": "coverage_recovery", "action": f"Recover the check {item['check']}", "reason": item.get("reason"),
                "incident": None} for item in buckets["degraded_required_checks"]]
    for group in (*_CLASS_ORDER, None):
        for entry in entries:
            if (entry["class"] if entry["class"] in _CLASS_ORDER else None) == group and entry["guidance"]:
                checks.append({"group": group or "other", "action": entry["guidance"]["next_check"]["action"],
                               "reason": None, "incident": entry["index"]})
    sections: dict[str, Any] = {}
    for section, keys in _CARRIED.items():
        sections[section] = {"carried": {key: evidence[key] for key in keys if key in evidence},
                             "not_in_saved_evidence": [key for key in keys if key not in evidence]}
    sections["checkpoints_and_evaluations"]["evaluations"] = None
    limits.append({"section": "checkpoints_and_evaluations", "field": "evaluations", "reason": _NOT_IN_EVIDENCE,
                   "detail": "Logged evaluations are in the rank's records, not in the saved evidence; none is shown"
                             " or attached to a checkpoint."})
    limits.append({"section": "attempts", "field": "attempts", "reason": _NOT_IN_EVIDENCE,
                   "detail": "The saved evidence holds no attempt timeline; it is read from the rank's records."})
    unsaid = []
    if progress["freshness"]["current"] is False:
        unsaid.append("steps after the judged step are unjudged")
    if progress["capture_stopped"]:
        unsaid.append("capture stopped")
    body = {
        "artifact_kind": _KIND,
        "report_schema_version": _VERSION,
        "snapshot": {"generated_at_utc": generated_at_utc, "source_kind": _SOURCE_KIND,
                     "run_closed_at_snapshot": (None if not isinstance(evidence.get("run_end"), Mapping) else
                                                evidence["run_end"].get("state") == "closed"),
                     "concurrent_modification_detected": bool(concurrent_modification_detected),
                     "changed_sources": list(changed_sources)},
        "scope": {"run_id": evidence.get("run_id"), "project": run.get("project"), "name": run.get("name"),
                  "rank": rank, "all_ranks": all_ranks, "world_size_expected": world, "ranks_covered": covered,
                  **ranks, "ranks_in_source": evidence.get("ranks_in_source"), "single_rank_disclaimer": disclaimer},
        "progress": progress,
        "provenance": _ev_provenance.provenance_summary(manifest, (), source_kind="evidence", evidence=dict(evidence)),
        "coverage": buckets,
        "incidents": entries,
        "incidents_note": (f"{len(entries)} incident(s) were judged in the saved evidence"
                           + (f"; {', '.join(unsaid)}" if unsaid else "")
                           + ". An empty or short list does not mean the run is clean beyond what was judged."),
        "co_occurring_steps": list(co_steps.values()),
        **sections,
        "next_checks": [{"priority": n, **check} for n, check in enumerate(checks, 1)],
        "evidence_pointers": pointers,
        "source_limitations": limits,
    }
    guidance_held = [entry.pop("guidance") for entry in body["incidents"]]
    report = _plain(body, sanitize)
    for entry, held in zip(report["incidents"], guidance_held):
        entry["guidance"] = _plain(held, None)
    return _seal(report)


def _verify(report: Mapping[str, Any], markdown: str | None = None) -> list[str]:
    """What does not hold of `report` (and of `markdown`, its Markdown account, when given): an empty list when the
    digest, the identifier, the Markdown header and the Markdown itself all agree with the JSON."""
    problems: list[str] = []
    snapshot = report.get("snapshot") if isinstance(report.get("snapshot"), Mapping) else {}
    sha, sid, at = snapshot.get("snapshot_sha256"), snapshot.get("snapshot_id"), snapshot.get("generated_at_utc")
    try:
        digest = hashlib.sha256(_canonical_bytes(report)).hexdigest()
    except (TypeError, ValueError) as error:
        return [f"the report is not strict JSON: {error}"]
    if sha != digest:
        problems.append("snapshot_sha256 is not the digest of the report's canonical bytes")
    if not isinstance(at, str) or not _UTC.fullmatch(at) or sid != _snapshot_id(at, digest):
        problems.append("snapshot_id is not derived from generated_at_utc and the digest")
    if markdown is not None:
        try:
            header, rendered = _header(report), _markdown(report)
        except KeyError as error:
            return [*problems, f"the report has no {error.args[0]}"]
        except (TypeError, AttributeError) as error:
            return [*problems, f"the report has a part of another shape than the report gives it: {error}"]
        if header not in markdown.split("\n")[:4]:
            problems.append("the Markdown header does not carry this report's snapshot_id and snapshot_sha256")
        if markdown != rendered:
            problems.append("the Markdown is not the rendering of this report")
    return problems


def _md(value: Any) -> str:
    """A value of the report as one Markdown code span that holds it exactly (see the module's docstring)."""
    text = _ev_common.one_line(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False,
                                                                              sort_keys=True))
    fence = "`" * (max(map(len, re.findall("`+", text)), default=0) + 1)
    pad = " " if not text or "`" in (text[0], text[-1]) or (text[0] == text[-1] == " " and text.strip(" ")) else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _header(report: Mapping[str, Any]) -> str:
    snapshot = report.get("snapshot") or {}
    return (f"**Snapshot ID:** {_md(snapshot.get('snapshot_id'))} · **JSON SHA-256:** "
            f"{_md(snapshot.get('snapshot_sha256'))} · **As of:** {_md(snapshot.get('generated_at_utc'))}"
            f" · **Concurrent modification:** {'Yes' if snapshot.get('concurrent_modification_detected') else 'No'}")


def _tree(value: Any, depth: int = 0, budget: list[int] | None = None) -> list[str]:
    """A block as nested list items, at most two levels and 40 lines; the rest is named, not shown. A fact of the run's
    setup (a mapping with `state` and `source`) is one line: its state, and its value or its reason."""
    budget = budget if budget is not None else [40]
    lines: list[str] = []
    items = list(value.items()) if isinstance(value, Mapping) else list(enumerate(value)) if isinstance(value, list) else []
    for shown, (key, item) in enumerate(items):
        if budget[0] <= 0:
            lines.append("  " * depth + f"- {len(items) - shown} more entries are in the JSON")
            break
        budget[0] -= 1
        if isinstance(item, Mapping) and "state" in item and "source" in item:
            said = (f": {_md(item['value'])}" if "value" in item else
                    f" ({_md(item.get('reason_code'))})" if item.get("reason_code") else "")
            lines.append("  " * depth + f"- {_md(key)}: {_md(item['state'])}{said}")
        elif isinstance(item, (Mapping, list)) and depth < 1:
            lines.append("  " * depth + f"- {_md(key)}:")
            lines += _tree(item, depth + 1, budget)
        elif isinstance(item, (Mapping, list)):
            lines.append("  " * depth + f"- {_md(key)}: {len(item)} entries, in the JSON")
        else:
            lines.append("  " * depth + f"- {_md(key)}: {_md(item)}")
    return lines


def _guidance_lines(guidance: Mapping[str, Any]) -> list[str]:
    """The nine elements of one guidance in the command line's words (`evidence_guidance_text._block`), each line one
    code span in a nested Markdown list item."""
    lines = []
    for line in _guide_text._block(guidance):
        bare = line.lstrip(" ")
        level = max(0, (len(line) - len(bare)) // 2 - 1)
        lines.append("  " * level + "- " + _md(bare[2:] if bare.startswith("- ") else bare))
    return lines


def _markdown(report: Mapping[str, Any]) -> str:
    """The Markdown account of a sealed report, from the report alone."""
    snapshot, scope, progress = report["snapshot"], report["scope"], report["progress"]
    fresh, risk, state = progress["freshness"], progress["compute_at_risk"], progress.get("run_state") or {}
    out = ["# TensorQuill single-run report", "", _header(report), "", _HEADINGS[0], ""]
    out.append(f"- **Run:** {_md(scope['run_id'])} · **Project:** {_md(scope['project'])} · **Name:** "
               f"{_md(scope['name'])}")
    out.append("- **Source:** saved evidence document · **Run closed cleanly at snapshot:** "
               + {True: "Yes", False: "No"}.get(snapshot["run_closed_at_snapshot"], "Not known"))
    out.append(f"- **Run state:** {_md(state.get('state'))}")
    out += [f"  - {_md(reason.get('code'))}: {_md(reason.get('detail'))}" for reason in state.get("reasons") or ()]
    if fresh["stated"]:
        out.append(f"- **Freshness:** {'Current' if fresh['current'] is True else 'Not current'} ({_md(fresh['why'])}) · "
                   f"judged through step {_md(fresh['judged_to_step'])} · records reach step "
                   f"{_md(fresh['records_to_step'])} · unjudged steps {_md(fresh['unjudged_steps'])}")
    else:
        out.append("- **Freshness:** not stated by the saved evidence; it covers what it read when it was judged,"
                   " and later records are not covered.")
    out.append(f"- **Ranks covered:** {_md(scope['ranks_covered'])} · **Expected ranks:** "
               f"{_md(scope['world_size_expected'])}")
    if scope["single_rank_disclaimer"]:
        out.append(f"- **Single rank:** {_md(scope['single_rank_disclaimer'])}")
    for stop in progress["capture_stopped"]:
        out.append(f"- **Capture stopped:** rank {_md(stop['rank'])} at step {_md(stop['step'])} ({_md(stop['reason'])})")
    figure = risk.get("hours") if risk.get("hours") is not None else risk.get("rank_hours")
    if not risk["available"]:
        out.append(f"- **Compute at risk:** unavailable; {_md(risk['reason'])}")
    elif figure is None:
        out.append(f"- **Compute at risk:** {_md(risk.get('detail') or risk.get('reason'))}")
    else:
        unit = "hours" if risk.get("hours") is not None else _md(risk.get("unit"))
        out.append(f"- **Compute at risk:** {_md(figure)} {unit} at risk (at risk, not confirmed waste)"
                   + (f"; {_md(risk['detail'])}" if risk.get("detail") else ""))
    out += ["", _HEADINGS[1], ""]
    out += _tree(report["provenance"])
    out += ["", _HEADINGS[2], ""]
    for name, words in (("degraded_required_checks", "Degraded or unavailable required checks"),
                        ("warming_up_or_pending", "Warming up or pending"),
                        ("optional_not_configured", "Optional measurements not configured")):
        bucket = report["coverage"][name]
        out.append(f"- **{words}:** {_md(len(bucket))}" + (
            f" · **Capture stopped on ranks:** {_md([stop['rank'] for stop in progress['capture_stopped']])}"
            if name == "degraded_required_checks" and progress["capture_stopped"] else ""))
        out += [f"  - {_md(item.get('check'))}: {_md(item.get('reason') or item.get('detail'))}" for item in bucket]
    out += [f"- **Attempts:** {_md(limit['detail'])}" for limit in report["source_limitations"]
            if limit["field"] == "attempts"]
    incidents = report["incidents"]
    out += ["", _HEADINGS[3], "", f"- **Incidents judged:** {_md(len(incidents))}", f"- {_md(report['incidents_note'])}"]
    for step in report["co_occurring_steps"]:
        out.append(f"- **Same update:** rank {_md(step['rank'])}, step {_md(step['step'])}, incidents "
                   f"{_md(step['incidents'])}: {_md(step['note'])}")
    for number, entry in enumerate(incidents, 1):
        out += ["", f"### Incident {number} of {len(incidents)}", "",
                f"- **Kind:** {_md(entry['kind'])} · **Class:** {_md(entry['class'])} · **Rank:** {_md(entry['rank'])}"
                f" · **Attempt:** {_md(entry['attempt'])} · **Step:** {_md(entry['step'])}",
                f"- **Sentence:** {_md(entry['sentence'])}"]
        if entry["guidance"] is not None:
            out += _guidance_lines(entry["guidance"])
        else:
            out.append(f"- {_md(entry['guidance_note'])}")
    for section, heading in zip(_CARRIED, _HEADINGS[4:8]):
        block = report[section]
        out += ["", heading, ""]
        for key, value in block["carried"].items():
            out.append(f"- {_md(key)}:")
            out += ["  " + line for line in _tree(value)]
        if block["not_in_saved_evidence"]:
            out.append(f"- **Not in the saved evidence:** {_md(block['not_in_saved_evidence'])}")
    out += ["", _HEADINGS[8], ""]
    out += [f"{number}. {_md(check['group'])}: {_md(check['action'])}"
            + (f" (incident {_md(check['incident'])})" if check["incident"] is not None else "")
            for number, check in enumerate(report["next_checks"], 1)] or ["- No next check: nothing judged calls for one."]
    out.append("")
    out += [f"- Incident {_md(pointer['incident'])}: {_md(pointer['tool'])} {_md(pointer['arguments'])}"
            for pointer in report["evidence_pointers"]]
    out += ["", "**Source limitations:**", ""]
    out += [f"- {_md(limit['section'])} {_md(limit['field'])}: {_md(limit['detail'])}"
            for limit in report["source_limitations"]]
    return "\n".join(out) + "\n"
