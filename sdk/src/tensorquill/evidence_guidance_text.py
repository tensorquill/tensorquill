"""The command line's lines for incident guidance: one `Next check:` line under a finding of the summary, and the
full guidance of every finding of a document (`--guidance`).

The lines are made from guidance objects alone (`evidence_guidance._read_guidance`), never from the evidence: every
string of the run in them has already passed the sanitizer, then `one_line`, then the length limit, in that order, at
the catalog's one place. The sanitizer is `manifest.sanitize_text` unless a caller gives another; `one_line` alone
removes no secret. Each line is given to `one_line` once more as a whole, which only keeps it one printable line.
Nothing given is changed, and the evidence document a command writes holds none of this.

A next check is an inspection to make before anything is changed. It names no cause, and neither does any other line
here: the possible explanations are printed under their own sentence, which says they are hypotheses.

Every name is private. Imports the standard library, `evidence_common`, `evidence_status` and `evidence_guidance`; `manifest` is
imported when the default sanitizer is first used.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Mapping

from . import evidence_common as _ev_common
from . import evidence_guidance as _catalog
from . import evidence_status as _ev_status


def _default_sanitize(text: str) -> str:
    """The shared sanitizer of run labels, for every string of the run in a guidance line."""
    from . import manifest

    return manifest.sanitize_text(text)


def _freshness(evidence: Mapping[str, Any]) -> str:
    """Use a rank's own places to establish lag when thresholds differ or an attempt changed.
    Neither a spread between ranks nor an unreadable attempt order proves a later training step."""
    block = evidence.get("freshness")
    if not isinstance(block, Mapping) or block.get("current") is not False:
        return "static_snapshot"
    if block.get("why") in ("records_newer", "nothing_judged"):
        return "stale_behind_stored"
    if block.get("why") in ("thresholds_changed", "earlier_attempt"):
        ranks = evidence.get("ranks")
        for entry in ranks if isinstance(ranks, list) else (evidence,):
            if not isinstance(entry, Mapping):
                continue
            if _ev_status._rank_gap(entry) is not None:
                return "stale_behind_stored"
            d = entry.get("detection")
            held = entry.get("freshness")
            if (isinstance(d, Mapping) and (d.get("state") in ("behind", "stale")
                    or isinstance(held, Mapping) and held.get("why") == "earlier_attempt")
                    and d.get("attempt_order") in ("first_seen", "numeric_then_first_seen")
                    and all(type(d.get(key)) is int for key in ("report_attempt", "stored_attempt",
                                                               "report_last_step", "stored_last_step"))
                    and d["report_attempt"] != d["stored_attempt"]):
                return "stale_behind_stored"
    return "static_snapshot"


def _read(evidence: Mapping[str, Any], sanitize: Callable[[str], str] | None = None,
          found_by: Mapping[int, Any] | None = None) -> list[tuple[Mapping[str, Any], dict[str, Any]]]:
    """Every incident of `evidence` that has guidance, with it, in the document's order; read once for one look. With
    `found_by` (the evidence was made from a server's stored reports) each incident's guidance names the attempt its
    judge wrote on it (`evidence_common._with_judged_attempts`)."""
    found = _catalog._read_guidance(_ev_common._with_judged_attempts(evidence, found_by),
                                    sanitize=sanitize or _default_sanitize, freshness=_freshness(evidence))
    return [(incident, guidance) for (incident, _), guidance in zip(_catalog._listed_incidents(evidence), found)
            if guidance is not None]


def _cue(guidance: Mapping[str, Any]) -> str:
    return _ev_common.one_line("Next check: " + guidance["next_check"]["action"])


def _cues(read: list[tuple[Mapping[str, Any], dict[str, Any]]]) -> Callable[[Mapping[str, Any]], list[str]]:
    """What the summary puts under an incident it tells: the one line of its next check, and nothing for an incident
    without guidance. An incident is known by being the document's own object."""
    held = {id(incident): guidance for incident, guidance in read}

    def under(incident: Mapping[str, Any]) -> list[str]:
        guidance = held.get(id(incident))
        return [_cue(guidance)] if guidance is not None else []

    return under


def _shown(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _where(place: Mapping[str, Any]) -> str:
    ranks = place["ranks"]
    who = (f"rank {place['rank']}" if place["rank"] is not None
           else "ranks " + ", ".join(map(str, ranks)) if ranks else "no rank named")
    attempt = f"attempt {place['attempt']}" if place["attempt"] is not None else "no attempt named"
    step = f"step {place['step']}" if place["step"] is not None else "no step named"
    return f"{who}, {attempt}, {step}"


def _co_occurring(value: Mapping[str, Any], note: str) -> str:
    rank = f"rank {value['rank']}"
    attempt = f"attempt {value['attempt']}" if value["attempt"] is not None else "no attempt shared by every member"
    members = "; ".join(f"{member['kind']}" + (f" {member['category']}" if member["category"] else "")
                        + f" ({member['class']}, batch {member['microbatch_status']})" for member in value["members"])
    return f"{rank}, {attempt}, step {value['step']}; also recorded on this update: {members}. {note}"


def _block(guidance: Mapping[str, Any]) -> list[str]:
    """The nine elements of one guidance, each under its own heading."""
    place, timing, limits = guidance["location"], guidance["timing"], guidance["coverage_limits"]
    batch, check = place["microbatch"], guidance["next_check"]
    lines = ["  Observed: " + guidance["observed"]["summary"]]
    lines += [f"    - {fact['label']}: {_shown(fact['value'])} [{fact['source_field']}]"
              for fact in guidance["observed"]["facts"]]
    lines.append("  Supporting measurements:")
    for entry in guidance["supporting_measurements"]:
        at = f" at step {entry['step']}" if entry["step"] is not None else ""
        if entry["name"] == "co_occurring_at_step":
            said = ": " + _co_occurring(entry["value"], entry["note"])
        else:
            said = (": " + _shown(entry["value"]) if entry["value"] is not None else "") + (
                ". " + entry["note"] if entry["note"] else "")
        lines.append(f"    - {entry['name']} ({entry['status']}){at}{said}")
    if not guidance["supporting_measurements"]:
        lines.append("    - none")
    lines.append(f"  Location: scope {place['scope']}; " + _where(place).replace(", ", "; "))
    if batch["status"] != "not_applicable":
        noted = (f"; {batch['train_batches']} of {batch['microbatches']} microbatches noted"
                 if batch["microbatches"] is not None and batch["train_batches"] is not None else "")
        lines.append(f"    Batch: {batch['status']}" + (f"; hash {batch['batch_hash']}" if batch["batch_hash"] else "")
                     + noted + ("; update skipped" if batch["step_skipped"] else "")
                     + (f"; incomplete ({', '.join(batch['incomplete_reasons'])})" if batch["incomplete_reasons"] else ""))
        if batch["references"]:
            lines.append("    References: " + _shown(batch["references"]))
    named = {name: found for name, found in place["entities"].items() if found}
    if named:
        lines.append("    Entities: " + "; ".join(f"{name} {_shown(found)}" for name, found in named.items()))
    steps = [f"first affected step {timing['first_affected_step']}" if timing["first_affected_step"] is not None
             else "first affected step not known",
             f"detected at step {timing['detected_at_step']}" if timing["detected_at_step"] is not None
             else "detection step not known"]
    if timing["through_step"] is not None:
        steps.append(f"through step {timing['through_step']}")
    lines.append("  Timing: " + "; ".join([*steps, f"lag {timing['lag_kind']}"]))
    lines += ["    " + words for words in (timing["lag_basis"], timing["interval_note"]) if words]
    lines.append(f"  Coverage limits: proven tier {limits['proven_tier']}; kind check {limits['kind_check_state']};"
                 f" report {limits['report_freshness']}")
    lines += ["    " + words for words in (limits["scope_limit"], limits["sampling_cadence_note"]) if words]
    for reason in limits["not_checked_reasons"]:
        on = f" on rank(s) {', '.join(map(str, reason['ranks']))}" if reason["ranks"] else ""
        more = "".join([f"; {reason['records']} record(s)" if reason["records"] is not None else "",
                        f"; from step {reason['first_step']}" if reason["first_step"] is not None else "",
                        f"; parameters {_shown(reason['parameters'])}" if reason["parameters"] else ""])
        lines.append(f"    Not checked{on} ({reason['check']}): {reason['reason']}{more}")
    if limits["missing_ranks"]:
        lines.append("    Missing ranks: " + ", ".join(map(str, limits["missing_ranks"])))
    if limits["stopped_ranks"]:
        lines.append("    Stopped ranks: " + ", ".join(map(str, limits["stopped_ranks"])))
    lines.append("  " + guidance["hypotheses"]["disclaimer"])
    lines += ["    - " + item["statement"] for item in guidance["hypotheses"]["items"]]
    lines.append("  Next check: " + check["action"])
    lines.append("    Inspect: " + "; ".join(map(_shown, check["inspect"])))
    lines.append("    Separates: " + check["what_it_separates"])
    lines.append("  Cannot conclude:")
    lines += ["    - " + words for words in guidance["cannot_conclude"]]
    lines.append("  Incomplete evidence:")
    lines += ["    - " + words for words in guidance["incomplete_evidence_notes"]] or ["    - nothing noted"]
    return lines


def _full_lines(read: list[tuple[Mapping[str, Any], dict[str, Any]]]) -> list[str]:
    """The full guidance of every incident read, in the document's order, each one alone under its own heading line;
    no line joins two findings."""
    lines: list[str] = []
    for number, (_, guidance) in enumerate(read, 1):
        category = f" {guidance['category']}" if guidance["category"] else ""
        status = "" if guidance["guidance_status"] == "known" else ", a kind this version does not know"
        lines.append(f"Guidance {number} of {len(read)}: {guidance['kind']}{category} ({guidance['class']}{status}),"
                     f" {_where(guidance['location'])}")
        lines += _block(guidance)
    return [_ev_common.one_line(line) for line in lines]
