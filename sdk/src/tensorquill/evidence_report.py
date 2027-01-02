"""A sealed single-run report made from one saved evidence document, and its Markdown account.

The report is one strict JSON object, `artifact_kind` `tensorquill.single_run_report`, `report_schema_version` 1, made
by `_summary` from an evidence document as `build_evidence` or the all-ranks view wrote it and, when there is one, the
run's manifest (`.run.json`). It holds nine sections. A section, or a part of one, that the saved evidence cannot give
says so by name (`source_limitations`, the reason `not_in_saved_evidence`) and is never filled in: an interval the
evidence did not judge is not called clean, an evaluation or a compute figure the evidence does not hold is not made
up, and a check that did not run is listed in the bucket it belongs to (required and degraded, waiting for history,
optional and not configured). The missing and stopped ranks of a run (`ranks_missing`, `ranks_stopped`) are left out,
not written as empty lists, since one rank's evidence does not say which other ranks there are. Lines of a records
file that were not whole records are counted under `progress.lines_left_out`, a whole number, where the evidence gives
a count (one rank's evidence, its compact file, a records file); the all-ranks view gives none and names the files
that held such lines instead, under `progress.unfinished_lines_left_out` (true) and `progress.unfinished_in` (each
file's name without its folder). A key the evidence puts
on an incident (such as `lower_bound`, on a count that is only the least it can have been) is carried in the
incident's `record` as it is, and the Markdown prints no count of an incident of its own: what it shows of one is its
kind, class, rank, attempt and step, its sentence and its guidance, as the evidence and the guidance catalog word them.
An incident's `proven` and `sentence` are the incident's own where it carries them (saved evidence whose incidents
hold them), and otherwise made from the incident as the judge makes them, by `kind_support._incident_proven` and
`judge.incident_sentence`: null for a kind the table does not hold and for an incident the describing function cannot
read, whose Markdown line says "none made". The sentence is the evidence command's line of the incident: each name of
the incident is cleaned as its own value (`evidence_common._sanitized_copy`) before the line is made. Over a store,
the incident the store's view gives carries neither key, so both are made from the stored incident, also where the
stored report is from before the judge wrote them; where the stored report holds them, they are the same.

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

Publication, `tensorquill report <saved evidence>` (`_main`). The evidence and its run's manifest beside it
(`<run_id>.run.json`) are each stamped (device, inode, size, modification time in nanoseconds) before and after both
are read; when a stamp changed they are read once more, and when one changes again the report says so
(`concurrent_modification_detected`) and names the files (`changed_sources`, their names without folders). Every
destination is checked before any file is made (`_check_destination`): its folder resolved and every folder above
it looked at for the marks of a server's store (`_store_marker`), its name, and the name a link there points to,
against the names of records, sidecar, manifest and store files (`_protected_name`, case aside), its identity against
the files read, and its scratch file's name against 255 bytes. A name made from the run's ID goes through
`manifest.conform_run_id`, and ends in `.rank<N>` where the report says it covers rank N alone (`_stem`). The JSON is replaced first, then the Markdown, each through its own scratch file and
`os.replace`: the two replacements are not one atomic act, and a failure or an interruption between them leaves the
new JSON beside the old Markdown (the message names the file replaced). Such a pair is told by its Markdown header,
whose snapshot_id and snapshot_sha256 are not the JSON's. A file made at a destination between its check and its
replacement is replaced, `--overwrite` or not. After both are written the pair is read back (`_check_published`), and
one that does not read back as written is a failed write.

`_check_published` is the one reading of a published report from its text: strict UTF-8 JSON in which no object holds
a key twice (a reader that keeps the first of two and one that keeps the last would read two reports), then `_verify`.
CRLF line ends in the Markdown are read as LF, and that is safe: the renderer writes no carriage return of its own,
and one in the run's text reaches the Markdown escaped by `one_line`, so a carriage return in a Markdown file can only
come from a change of its line ends. Every other changed byte is a difference.

What the publication does depends on the system in three places, read in the code and not run here (macOS only):
names are compared without regard to case, which is right on the usual disks of macOS and Windows and refuses a little
more than needed on Linux; a symbolic link is followed by `Path.resolve` on every system, and the tests that make one
skip by name where the user may not make links (Windows without the privilege); `os.replace` over a file another
process holds open fails on Windows and is then a failed write (exit 1).

A rank's records file (`tensorquill report <run_id>.rank<N>.jsonl[.gz]`, `_rank_file_report`). The kind of input is
decided by its name first: a path named as records (`sink.is_records_path`) is read as records, never as an evidence
document, whatever it holds. It is read as the evidence verb reads it, by one `RankJudge` with the default thresholds,
and each incident is given its attempt by the judge's own rule (`judge._with_attempts`) before any guidance is made
of it: the attempt that the change it lists at its own step names, where it lists one that names an attempt; for
`repeated_steps` the attempt that first wrote its step again, as the incident names it; otherwise the attempt whose
records hold its step after the rollbacks. The attempts (`attempts`) are laid out from every record written, before the
rollbacks are resolved and before the scalar-only records are set apart, with `resolve_attempts`' cutoffs: an attempt a
later one replaced reads `superseded_from_step` and `superseded_rows`, the training rows it wrote at or after that step
(rows, not steps: a step written twice there counts twice; the evidence's own `superseded_rows`, which this report
does not carry, counts another thing: rows of an older attempt written after a newer attempt's first row). An attempt
without a cutoff reads `active` if it trained and `scalar_only` otherwise. Neither has supersession keys.
`resume_source` and `resumed_from_saved_after_step` say only what an attempt's records hold. An invalid position
reads `invalid`. A later attempt that recorded no resume reads `not_recorded`. The stored and judged place is
the judge's newest training attempt and last step. A scalar-only record never moves it. Every scalar-only
record is listed in `checkpoints_and_evaluations.evaluations` (its names, not its values, in the order written), each
attached to no checkpoint; the Markdown groups them by attempt, names, `superseded` and association. An incident of one step whose attempt is known carries
`occurrences`, the training rows of its rank, attempt and step; an incident without the key was not counted (a saved
evidence file holds no rows), which is not "once". `learning_and_numerics.last_probe` is the newest probe that counts,
at its own step, with how far behind the last stored step it is; when every probe was rolled back it is null and
`last_probe_rolled_back` names the newest of them. A missing block reads `not_recorded` when no training row has
its inputs, `not_in_judged_evidence` when some row has them, or `not_from_records` for the watchdog and dumps
given by their own flags. A rank the file does not hold is refused as the evidence verb refuses it, and a file with no
training row reads not current. The report covers that rank alone: it carries the
single-rank disclaimer unless the run's manifest says one rank and no other rank's file lies beside it. A second
writer's file beside it is reported (`scope.writers`), not refused. The file, the other writers' files and its sidecars
are stamped around each reading as the evidence document and its manifest are.

Every name is private. Imports the standard library and the SDK's own modules that import no optional package; never
torch.
"""

from __future__ import annotations

import argparse
import copy
import errno
import hashlib
import json
import math
import os
import re
import stat
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from . import evidence_common as _ev_common
from . import evidence_guidance as _guide
from . import evidence_guidance_text as _guide_text
from . import evidence_provenance as _ev_provenance
from . import evidence_status as _ev_status
from . import jsontext as _jsontext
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
    "learning_and_numerics": ("training_loss", "skipped_updates", "gradient_trend", "update_trends", "weight_trends",
                              "weight_jumps", "head_trends", "attention_trends", "expert_load", "replica",
                              "activation_across_ranks"),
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


def _stopped_at(stop: Mapping[str, Any], show: Callable[[Any], str] = str, records: bool = False) -> str:
    """Where a rank's capture stopped, for every sentence that says it: `step <N>` when the input gives the step as an
    integer (`show` writes it), else a step the input does not give, the input named as it is (`records`: a rank's
    records file; else the saved evidence)."""
    step = _whole(stop.get("step"))
    if step is not None:
        return f"step {show(step)}"
    return "a step the rank's records do not give" if records else "a step the saved evidence does not give"


def _check_buckets(evidence: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """The three coverage buckets: required checks that could not be made, checks still waiting for history, and
    optional measurements not configured. Nothing is put in a bucket the evidence does not name. A check that could
    not be made is one entry: a `not_checked` entry, once for each check it names (including one unnamed check)
    and once per distinct reason for `incidents_not_read`, and a kind that is unavailable
    only where no `not_checked` entry names its check (the writer marks a kind unavailable because one does). A reason
    of the run state is no check: the stop of a capture and the run state are said in the progress block. In the
    all-ranks view a rank's own entries stay on its row, under `ranks` or `not_checked_by_rank`, and the run state
    counts them. Top-level entries come first, then the ranks' `incidents_not_read` entries (`read_server_report`),
    then every other check those rows name that no top-level entry names, once for each check,
    with the reason and detail of the first rank that names it in the order of the rows (rank order)."""
    named: set[str | None] = set()
    unread: set[str] = set()
    degraded: list[dict[str, Any]] = []
    rows = [entry for key in ("ranks", "not_checked_by_rank") if isinstance(evidence.get(key), list)
            for entry in evidence[key] if isinstance(entry, Mapping) and isinstance(entry.get("not_checked"), list)]
    own = [item for entry in rows for item in entry["not_checked"] if isinstance(item, Mapping)]
    incidents = _ev_status._INCIDENTS_NOT_READ_CHECK
    own.sort(key=lambda item: item.get("check") != incidents)
    for item in [*(evidence.get("not_checked") or ()), *own]:
        if not isinstance(item, Mapping):
            continue
        check = item.get("check") if isinstance(item.get("check"), str) else None
        if check == incidents:
            reason = json.dumps(item.get("reason"), sort_keys=True)
            if reason in unread:
                continue
            unread.add(reason)
        elif check in named:
            continue
        named.add(check)
        degraded.append({"check": check, "source": "not_checked", "reason": item.get("reason"),
                         "detail": item.get("detail")})
    pending: list[dict[str, Any]] = []
    optional: list[dict[str, Any]] = []
    offline = []
    checks = evidence.get("kind_checks")
    for kind, check in (checks.items() if isinstance(checks, Mapping) else ()):
        if not isinstance(check, Mapping):
            continue
        value = check.get("value")
        if kind in ("memory_imbalance", "collective_hang", "collective_desync", "traincheck_violation"):
            enough = check.get("enough_history")
            offline.append({"check": kind, "value": value if value in ("checked", "not_configured", "unavailable") else None,
                            "enough_history": enough if isinstance(enough, bool) else None})
        name = check.get("check") if isinstance(check.get("check"), str) else None
        if value == "unavailable" and (name or kind) not in named:
            named.add(name or kind)
            degraded.append({"check": kind, "source": "kind_checks", "reason": check.get("reason"),
                             "detail": check.get("needs")})
        elif value == "not_configured":
            optional.append({"check": kind, "source": "kind_checks", "detail": check.get("needs")})
        elif value == "checked" and (check.get("enough_history") is False or check.get("pending")):
            pending.append({"check": kind, "source": "kind_checks", "records": check.get("records"),
                            "records_needed": check.get("records_needed"), "pending": check.get("pending")})
    return {"offline_checks": offline, "degraded_required_checks": degraded, "warming_up_or_pending": pending,
            "optional_not_configured": optional}


_MEMORY_REASONS = ("cuda", "cuda_memory", "columns_not_read")


def _memory_inputs(evidence, snapshots):
    """The all-ranks check's actual participants, independent of any positive incident."""
    from . import evidence_checks as _ev_checks

    check = (evidence.get("kind_checks") or {}).get("memory_imbalance")
    if not check:
        return []
    states = {n: value for value, ranks in check.get("ranks", {}).items() for n in ranks}
    reasons = {entry["rank"]: _ev_checks._kinds_not_checked(entry.get("not_checked") or ()).get("memory_pressure", {})
               for entry in evidence.get("not_checked_by_rank") or ()}
    rows = []
    for n in sorted(evidence.get("judged_ranks", [])):
        snapshot = snapshots.get(n) or {}
        reading = snapshot.get("memory")
        peak = _whole(reading.get("peak_allocated")) if isinstance(reading, Mapping) else None
        state = states.get(n, check["value"])
        if peak is not None:
            state = "checked"
        own = (snapshot.get("kind_checks") or {}).get("memory_pressure") or reasons.get(n, {})
        code = own.get("check") if isinstance(own, Mapping) else None
        reason = code if state == "unavailable" and code in _MEMORY_REASONS else state
        rows.append({"rank": n, "state": state, "reason": None if state == "checked" else reason,
                     "attempt": _whole(reading.get("attempt")) if peak is not None else None,
                     "step": _whole(reading.get("step")) if peak is not None else None, "peak_allocated": peak})
    return rows


def _unjudged_steps(evidence: Mapping[str, Any], fresh: Mapping[str, Any]) -> int | None:
    """The widest same-attempt gap when every rank has a judgment. Run bounds can describe other ranks."""
    ranks = evidence.get("ranks")
    if isinstance(ranks, list):
        widest = None
        for rank in ranks:
            if not isinstance(rank, Mapping):
                return None
            detection, block = rank.get("detection"), rank.get("freshness")
            if not isinstance(detection, Mapping) or detection.get("state") in (
                    "nothing_stored", "missing", "unreadable", "unusable"):
                return None
            if _whole(detection.get("report_last_step")) is None and not (
                    isinstance(block, Mapping) and _whole(block.get("judged_to_step")) is not None):
                return None
            width = _ev_status._rank_gap(rank)
            if width is not None and (widest is None or width > widest):
                widest = width
        return widest
    if evidence.get("view") == _ev_common.ALL_RANKS_VIEW or "ranks" in evidence:
        return None
    detection = evidence.get("detection")
    if isinstance(detection, Mapping) and "report_attempt" in detection and "stored_attempt" in detection:
        return _ev_status._rank_gap(evidence)
    judged, stored = _whole(fresh.get("judged_to_step")), _whole(fresh.get("records_to_step"))
    if judged is not None and stored is not None and stored > judged and fresh.get("why") != "earlier_attempt":
        return stored - judged
    return None


def _progress(evidence: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    limits: list[dict[str, Any]] = []
    fresh = evidence.get("freshness")
    if isinstance(fresh, Mapping):
        freshness = {"stated": True, "current": fresh.get("current"), "why": fresh.get("why"),
                     "judged_to_step": fresh.get("judged_to_step"), "records_to_step": fresh.get("records_to_step"),
                     "unjudged_steps": _unjudged_steps(evidence, fresh)}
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
                "detail": _NO_RISK_SAVED}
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


_UNASSOCIATED = "unassociated_no_verified_checkpoint_match"
_RECORDS_SOURCE = "rank_file"
_FOLDER_SOURCE = "records_folder"
_STORE_SOURCE = "server_store_reports"
_RECOMPUTED_SOURCE = "server_store_recomputed"
_NOT_STORED = "not_in_stored_reports"
_RANKS_APART = "The ranks are not at one place; each rank's stored and judged place is under progress.ranks."
_NOT_RECORDED = "not_recorded"
_NO_TRAINING_ROW = "The file holds no training row, so no step was judged."
_NO_RISK_SAVED = "No incident of the saved evidence starts a span of compute at risk."
_NO_RISK_RECORDS = "No incident judged from the rank's records starts a span of compute at risk."
_RECORDS_ONLY = ("rank", "flight_recorder", "flight_recorder_prefix", "traincheck")
_NOT_JUDGED = "not_in_judged_evidence"
_NOT_FROM_RECORDS = "not_from_records"
_FROM_ELSEWHERE = ("watchdog", "flight_recorder", "traincheck")


class _Refused(ValueError):
    """A refusal of the report or evidence command, said as it is in one sentence of the command's own: of a rank's
    records file given to the report, of a destination (`_check_destination`, `-o`), or of a folder that could not be
    made for one. The command ends with exit 2."""


def _recorded_blocks(records: list[dict[str, Any]]) -> set[str]:
    """Inputs present on any training row, even invalid values or rows a later attempt replaced."""
    from . import data_checks as _data

    fields: set[str] = set()
    blocks: set[str] = set()
    for row in records:
        fields.update(row)
        if "probe" in row:
            probe = _ev_common._object(row, "probe")
            if "head" in probe:
                blocks.add("head_trends")
            if "attention" in probe:
                blocks.add("attention_trends")
        if "system" in row and "cuda" in _ev_common._object(row, "system"):
            blocks.add("memory")
        if "checkpoint" in row:
            load = _data._load(row) or {}
            if "tensors" in load:
                blocks.add("checkpoint_tensors")
            if "resume_config" in load or any("resume_config" in save for save in _data.record_saves(row)):
                blocks.add("resume_config")
    inputs = {
        "training_loss": ("training_loss",),
        "skipped_updates": ("step_skipped", "step_skipped_by", "step_skipped_part", "step_skipped_not_read"),
        "gradient_trend": ("grad_norm", "clip_grad_norm"),
        "update_trends": ("update_rms",),
        "weight_trends": ("weight_norms", "weights_not_read"),
        "weight_jumps": ("weight_norms", "weights_not_read"),
        "expert_load": ("moe", "moe_top_k", "moe_unassigned", "moe_left_out"),
        "replica": ("replica", "replica_spread"),
        "activation_across_ranks": ("replica_probe",),
        "batch_plan": ("batch_plan", "batch_units"),
        "loss_weighting": ("loss_weighting",),
        "microbatches": ("microbatches", "microbatches_noted"),
        "slices": ("slices", "clip_grad_norm_whole"),
        "resume_position": ("resume_position",),
    }
    blocks.update(key for key, names in inputs.items() if not fields.isdisjoint(names))
    return blocks


def _resume_keys(records: list[dict[str, Any]], first: bool) -> dict[str, Any]:
    """What an attempt's own records say of where it resumed: `resume_source` as its first training record's resume
    position gives it and `resumed_from_saved_after_step` as its first recorded load gives it, each only where
    recorded. An unreadable position gives "invalid". A later attempt with neither reads `resume_source` "not_recorded"
    (it resumed, from where is not recorded); the first to appear with neither has no such key."""
    from . import data_checks as _data
    from . import evidence_records as _ev_records

    position = _ev_records.resume_position(records[0]) if records else {}
    load = next((found for r in records if (found := _data._load(r)) is not None), None)
    keys: dict[str, Any] = {}
    if isinstance(position.get("source"), str):
        keys["resume_source"] = position["source"]
    elif records and "resume_position" in records[0]:
        keys["resume_source"] = "invalid"
    if load is not None:
        keys.setdefault("resume_source", _NOT_RECORDED)
        saved = load.get("saved_after_step")
        keys["resumed_from_saved_after_step"] = saved if _whole(saved) is not None else None
    if not keys and not first:
        keys["resume_source"] = _NOT_RECORDED
    return keys


def _watch_event(hit: Mapping[str, Any]) -> dict[str, Any] | None:
    """A status event's identity, including the named reader's stopped membership."""
    from . import evidence_liveness as _ev_liveness

    rows = []
    for group in ("ranks", "other_ranks"):
        members = hit.get(group, ())
        if group == "ranks" and group not in hit and "rank" in hit:
            members = ({"rank": hit["rank"]},)
        for row in members:
            stopped = _ev_liveness.rank_is_stopped(row)
            if stopped and group == "other_ranks":
                return None
            rows.append({"rank": row["rank"], "attempt": row.get("attempt"),
                         "last_step": None if row.get("attempt_without_steps") else row.get("last_step"),
                         "state": row.get("state"), "group": group, "stopped": stopped})
    return {"kind": hit["kind"], "step": hit.get("step"), "written_at_ms": hit.get("written_at_ms"),
            "ranks": sorted(rows, key=lambda row: row["rank"])}


def _watch_observation(status: Mapping[str, Any]) -> dict[str, Any] | None:
    """Only an unambiguous dated observation of all peers can support a listed suspicion."""
    from . import evidence_checks as _ev_checks
    from . import evidence_liveness as _ev_liveness

    ranks = status["ranks"]
    size = status.get("world_size")
    if (len(ranks) != size or len({row.get("rank") for row in ranks}) != size
            or any(row.get("attempt_without_steps") or row.get("state") not in _ev_status.RANK_STATES
                   or row.get("rank") is None or row.get("attempt") is None or row.get("last_step") is None
                   for row in ranks)):
        return None
    observed = [i for i in _ev_liveness.detect_watchdog_incidents(status) if i["kind"] in _ev_checks.LIVENESS_KINDS]
    incidents, unread = _ev_status._status_incidents(status) if "incidents" in status else ([], [])
    listed = [i for i in incidents if i["kind"] in _ev_checks.LIVENESS_KINDS]
    if unread or len(observed) != 1 or len(listed) > 1:
        return None
    for hit in observed + listed:
        if (hit.get("assessment") != "suspected_hang" or hit.get("world_size") != size
                or hit.get("missing_ranks") or hit.get("missing_ranks_omitted")):
            return None
    event = _watch_event(observed[0])
    if event is None or len(event["ranks"]) != size or listed and _watch_event(listed[0]) != event:
        return None
    return event


def _judged(training: list[dict[str, Any]], *, rank: int | None, path: Path, end: Any, run_manifest: Any,
            **other: Any) -> tuple[dict[str, Any], Any]:
    """One rank's training records judged by one `RankJudge` and its evidence built as `build_evidence` builds it,
    each incident given its attempt by the judge's own rule (`judge._with_attempts`) before any guidance is made of
    it; and the judge."""
    from . import evidence_checks as _ev_checks
    from . import evidence_rank as _ev_rank
    from . import judge as _judge

    status = other.get("watchdog")
    unread = 0
    if isinstance(status, Mapping) and isinstance(status.get("incidents"), list):
        # Leave an impossible listed role out. The rank reader retains what the status itself supports.
        kept = [hit for hit in status["incidents"] if not isinstance(hit, Mapping)
                or hit.get("kind") not in _ev_checks.LIVENESS_KINDS or _watch_event(hit) is not None]
        unread = len(status["incidents"]) - len(kept)
        if unread:
            gap = _ev_status._incidents_not_read(
                ["a stopped rank is listed as an unaffected peer"], _ev_status._STATUS_WHERE)
            if unread > 1:
                gap["detail"] = f"{unread} listed incidents had this conflict."
            other["unread_from"] = gap
            other["watchdog"] = copy.copy(status)
            other["watchdog"]["incidents"] = kept
    judge = _ev_rank.RankJudge(rank=rank)
    judge.feed(training)
    evidence = _ev_rank._build_evidence([], None, judge=judge, rank=rank, records_file=other.pop("records_file", path),
                                        run_manifest=run_manifest, end=end, **other)
    _judge._with_attempts(evidence, judge._attempt_steps)
    if "watchdog" in evidence and isinstance(status, Mapping):
        watch = evidence["watchdog"]
        watch["run_id"] = status.get("run_id")
        watch["available"] = (not unread and status.get("server_running") is not False and not status.get("abandoned")
                              and not getattr(status, "not_read", ())
                              and all(evidence["kind_checks"][k]["value"] == "checked"
                                      for k in ("job_stalled", "rank_silent")))
        if watch["available"] and (event := _watch_observation(status)) is not None:
            watch["observation"] = event
    if other.get("traincheck") is not None or other.get("flight_recorder") is not None:
        last = judge.stamps.last()
        if (last is not None and judge.stamps.why_not(last) is None
                and judge.stamps.stamps[last] == judge.newest_ts and 0 <= judge.newest_ts < 2**63 / 1e9):
            evidence["latest_training_ns"] = round(judge.newest_ts * 1e9)
    return evidence, judge


def _rank_file_read(path: Path, rank: int | None, other: Mapping[str, Any],
                    more: tuple[Path, ...] = (), expected_run: str | None = None, required=(), receipt=None,
                    setup_files=None,
                    ) -> tuple[dict[str, Any], dict[str, Any]]:
    """One reading of a rank's records file by the evidence verb's own path: its end read first, then every record
    written (retained history: every attempt, scalar-only records in their place); the attempts, the training rows of
    each step and the scalar-only records laid out from that whole stream; then the training records judged by one
    `RankJudge`, each incident given its attempt by the judge's own rule (`judge._with_attempts`: the attempt that the
    change it lists at its own step names, for `repeated_steps` the one the incident names, otherwise the attempt whose records hold its
    step) before any guidance is made of it, and the evidence built as `build_evidence` builds it.
    The rank's stored place is the judge's: the newest attempt and the last training step that counts after the
    rollbacks, which a scalar-only record never moves. `more` are the rank's other files of a folder (a resumed job's
    file of a name of its own): the rank is read by `compare._rank_reading`, as every reader of a folder reads it,
    so their records not already read are taken in the attempts' order across the files, and the rank's end is the
    end told by the files that hold its newest record (`compare._rank_end`)."""
    from . import compare as _compare
    from . import evidence_records as _ev_records
    from . import sink as _sink

    if receipt is not None:
        receipt.clear()
    ended = _sink.read_end_marker(path) if receipt is None else _sink._read_end_marker(path, receipt)
    setup = _ev_provenance._LocalSetup((path, *more) if setup_files is None else setup_files)

    def load(source):
        rows, cut = _ev_records._load_counted(source, None, scalars=True, receipt=receipt if source == path else None)
        setup.observe(source, rows)
        return rows, cut

    every, left_out = load(path)
    if more:
        every, left_out, ended, _ = _compare._rank_reading(
            path, more, rank, every, left_out, ended, load, required=required)
    in_file = sorted({int(r.get("rank", 0)) for r in every})
    held = sorted({int(r.get("rank", 0)) for r in every if not _ev_records.is_scalar_record(r)})
    if rank is not None and every and rank not in in_file:
        raise _Refused(f"{path} has records of rank{'s' if len(in_file) > 1 else ''} "
                       f"{_ev_common._rank_ranges(in_file, 8)}, not of rank {rank}: choose a rank it has with --rank N")
    if rank is not None and not every and rank != ((named := _sink.records_file_parts(path)) or (None, 0))[1]:
        raise _Refused(f"{path} has no record, and "
                       f"{f'its name says rank {named[1]}' if named else 'a file not named <run_id>.rank<N>.jsonl is read as rank 0'}"
                       f", not rank {rank}: nothing is written for a rank it is not of")
    if rank is None and len(held) > 1:
        raise _Refused(f"{path.name} holds ranks {held}: choose one with --rank N")
    if rank is None:
        rank = held[0] if held else None
    own = every if rank is None else [r for r in every if r.get("rank", 0) == rank]
    try:
        if why := _ev_records._other_run(own, expected_run, path):
            raise ValueError(why)
    except ValueError as error:
        raise _Refused(str(error)) from None
    owner = _ev_records.run_of(own[0]) if own else expected_run
    manifest = _ev_records._records_manifest(path, owner, receipt)
    ended = dict(_sink._rank_marker(ended, owner, rank))
    attempts, scalars = _ev_records._attempt_timeline(own)
    training, _ = _ev_records.set_apart_scalars(own)
    rows: dict[tuple[Any, int], int] = {}
    by_attempt: dict[Any, list[dict[str, Any]]] = {}
    for record in training:
        key = (record.get("attempt", 0), int(record["step"]))
        rows[key] = rows.get(key, 0) + 1
        by_attempt.setdefault(record.get("attempt", 0), []).append(record)
    for n, span in enumerate(attempts):
        span.update(_resume_keys(by_attempt.get(span["attempt"], []), n == 0))
    evidence, judge = _judged(own, rank=rank, path=path, end=ended, run_manifest=manifest or {},
                              score_cut=bool(left_out), **other)
    if left_out:
        evidence["lines_left_out"] = left_out
    parts = judge._parts()
    place = {"attempt": parts["attempt"], "step": parts["last_step"] if training else None}
    kept = _ev_records.resolve_attempts(list(training))
    probe = next((r for r in reversed(kept) if r.get("probe") is not None), None)
    counted = {id(r) for r in kept}
    rolled = None if probe is not None else next(
        (r for r in reversed(training) if r.get("probe") is not None and id(r) not in counted), None)
    view = {"setup_order": setup.order(owner, rank), "setup_run_id": owner,
            "attempts": attempts, "place": place, "held_ranks": in_file, "records": training, "rows": rows,
            **({"files": [path.name, *(extra.name for extra in more)]} if more else {}),
            "manifest": manifest,
            "last_probe": None if probe is None or place["step"] is None else {
                "probe_step": int(probe["step"]), "steps_behind_latest": place["step"] - int(probe["step"])},
            "last_probe_rolled_back": None if rolled is None else {"probe_step": int(rolled["step"]),
                                                                   "attempt": rolled.get("attempt", 0)},
            "evaluations": [{**s, "association": _UNASSOCIATED} for s in scalars]}
    return evidence, view


def _rank_file_peers(path, named):
    from . import sink as _sink

    if named is None:
        return ()
    return tuple(sorted({parts[1] for p in path.parent.glob(f"{named[0]}.rank*.jsonl*")
                         if (parts := _sink.records_file_parts(p)) and parts[0] == named[0]}))


def _rank_file_report(path: Path, *, generated_at_utc: str, rank: int | None = None, more: tuple[Path, ...] = (),
                      unread: Any = (), expected_run: str | None = None, required=(), receipt=None,
                      setup_files=None, refresh_setup=None, **other: Any) -> tuple[dict[str, Any], list[str]]:
    """The sealed report of one rank's records file, and the names of the files that changed during the second
    reading too. The file, every other writer's file of its run and rank, and its sidecars (manifest, rank settings,
    end marker, stop notice) are stamped before and after a reading; when one changed it is read once more, and when
    one changes again the report says so. `unread` are the source limitations of the files of its folder that could
    not be read and whose run is not known: one of them may hold the rank's newest session, so whether the rank
    closed is then not known."""
    from . import sink as _sink

    named = _sink.records_file_parts(path)
    changed: list[str] = []
    for _ in range(2):
        sources = list(dict.fromkeys([path, *_sink.writers_of(path), _sink.end_marker_path(path),
                                      _sink.stop_notice_path(path),
                                      *(f for extra in more for f in (extra, _sink.end_marker_path(extra),
                                                                       _sink.stop_notice_path(extra)))]))
        if named is not None:
            settings = _manifest.rank_settings_path(path, named[0], named[1])
            sources += [_manifest.local_manifest_path(path, named[0]), settings]
        if setup_files is not None and (named is None or named[0] != expected_run):
            sources.extend(_manifest.manifest_candidates(path, expected_run))
        before = {p: _stamp(p) for p in dict.fromkeys([*sources, *(setup_files or ())])}
        evidence, view = _rank_file_read(path, rank, other, more, expected_run, required, receipt, setup_files)
        after = refresh_setup() if setup_files is not None else None
        changed = [p.name for p, b in before.items() if _stamp(p) != b]
        if setup_files is not None:
            availability_changed = bool(setup_files) != ("setup_provenance" in (view["manifest"] or {}))
            if availability_changed:
                changed.append(f"{expected_run}{_manifest.MANIFEST_SUFFIX}")
            changed = sorted(set(changed) | {p.name for p in set(setup_files) ^ set(after)})
            if availability_changed or any(p.name in changed for p in (*setup_files, *after)):
                view["setup_order"] = None
            setup_files = after
        if not changed:
            break
    peers = _rank_file_peers(path, named)
    if receipt is not None:
        receipt.writers = evidence.get("writers")
        receipt.peers = peers
        if named is not None:
            receipt.settings = (settings, before[settings])
        if changed:
            receipt.clear()
    view["peers"] = [n for n in peers if n != evidence.get("rank")]
    view["unread"] = list(unread)
    report = _summary(evidence, generated_at_utc=generated_at_utc, manifest=view["manifest"],
                      changed_sources=tuple(changed), concurrent_modification_detected=bool(changed), rank_file=view)
    return report, changed


def _summary(evidence: Mapping[str, Any], *, generated_at_utc: str, manifest: Mapping[str, Any] | None = None,
             changed_sources: tuple[str, ...] = (), concurrent_modification_detected: bool = False,
             sanitize: Callable[[str], str] | None = None,
             rank_file: Mapping[str, Any] | None = None,
             records_folder: Mapping[str, Any] | None = None,
             store: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The sealed report of one saved evidence document, as of `generated_at_utc` (`YYYY-MM-DDTHH:MM:SSZ`, given by
    the caller, so that the same inputs give the same bytes). Nothing given is changed. `rank_file` and
    `records_folder` are what the report of one rank's file and of a run of a records folder read beside the
    evidence (`_rank_file_read`, `evidence_report_runs._folder_report`). `store` is what the report of a run in a
    server's store reads beside the evidence (`evidence_report_store._document`): each rank's freshness and the
    run's, the attempts the parts' names give, the checks and limits of stored reports; given with `records_folder`,
    the store's parts were judged here (`--recompute`)."""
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
    if not all_ranks and (world is None or world != 1 or (rank_file is not None and rank_file["peers"])):
        disclaimer = (f"This report covers rank {rank if rank is not None else 'unnamed'} alone; the run has "
                      + (f"{world} ranks" if world is not None else "a number of ranks the evidence does not state")
                      + ", and no other rank's evidence is in it.")
    progress, limits = _progress(evidence)
    if rank_file is not None:
        place = dict(rank_file["place"])
        progress["freshness"] = (
            {"stated": True, "current": True, "why": None, "judged_to_step": place["step"],
             "records_to_step": place["step"], "unjudged_steps": 0} if place["step"] is not None else
            {"stated": True, "current": False, "why": _NO_TRAINING_ROW, "judged_to_step": None,
             "records_to_step": None, "unjudged_steps": None})
        if progress["compute_at_risk"].get("detail") == _NO_RISK_SAVED:
            progress["compute_at_risk"]["detail"] = _NO_RISK_RECORDS
        progress["stored_place"], progress["judged_place"] = place, dict(place)
        limits = [x for x in limits if x["field"] not in ("freshness", "stored_place.attempt")]
        limits += [dict(item) for item in rank_file.get("unread") or ()]
    if records_folder is not None:
        progress.update(freshness=dict(records_folder["freshness"]), stored_place=dict(records_folder["place"]),
                        judged_place=dict(records_folder["place"]), ranks=[dict(r) for r in records_folder["ranks"]])
        limits = [x for x in limits if x["field"] not in ("freshness", "stored_place.attempt")]
        if records_folder["place_limit"] is not None:
            limits.append(dict(records_folder["place_limit"]))
        limits += [dict(item) for item in records_folder["unread"]]
        ranks["ranks_missing"] = list(records_folder["ranks_missing"])
        for stop in progress["capture_stopped"]:
            stop["detail"] = stop["detail"] or records_folder["stop_details"].get(stop["rank"])
    if (rank_file or records_folder or {}).get("unread"):
        from . import evidence_report_runs as _report_runs

        progress["run_state"] = _report_runs._uncertain_state(progress["run_state"])
        progress["freshness"].update(current=None, why=_report_runs._UNREAD_RECORDS, unjudged_steps=None)
    if store is not None:
        progress.update(store["progress"])
        if records_folder is None:
            limits = [x for x in limits if x["field"] not in ("freshness", "stored_place.attempt")]
    if (left_out := _lines_left_out(evidence)) is not None:
        progress["lines_left_out"] = left_out
    read = evidence.get("read_from")
    if isinstance(read, Mapping) and read.get("unfinished_lines_left_out"):
        progress["unfinished_lines_left_out"] = read["unfinished_lines_left_out"]
        if isinstance(read.get("unfinished_in"), list):
            progress["unfinished_in"] = [Path(str(p)).name for p in read["unfinished_in"]]
    from . import judge as _judge
    from . import kind_support as _kind_support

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
                 "proven": incident["proven"] if "proven" in incident else _kind_support._incident_proven(incident),
                 "sentence": incident["sentence"] if "sentence" in incident else _judge.incident_sentence(incident),
                 "record": {k: v for k, v in incident.items() if k != "guidance"},
                 "guidance": found,
                 "guidance_note": None if found is not None else
                 "This version has no guidance form for this built-in kind."}
        written = (None if step is None or entry["attempt"] is None else
                   rank_file["rows"].get((entry["attempt"], step), 0) if rank_file is not None else
                   records_folder["rows"].get((where, entry["attempt"], step), 0) if records_folder is not None
                   else None)
        if written:
            entry["occurrences"] = written
            if written > 1 and kind != "repeated_steps":
                entry["occurrences_note"] = (f"Step {step} was written {written} times in attempt {entry['attempt']};"
                                             " this finding is of one of those writes, and which one is not said.")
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
    if rank_file is not None and "latest_training_ns" in evidence:
        buckets["latest_training_ns"] = evidence["latest_training_ns"]
    if all_ranks and (readings := (records_folder or store or {}).get("memory_by_rank")) is not None:
        buckets["memory_inputs"] = _memory_inputs(evidence, readings)
    checks = [{"group": "coverage_recovery", "action": f"Recover the capture of rank {stop['rank']}, stopped at "
               + _stopped_at(stop, records=rank_file is not None or records_folder is not None),
               "reason": stop["reason"], "incident": None} for stop in progress["capture_stopped"]]
    checks += [{"group": "coverage_recovery", "action": f"Recover the check {item['check']}", "reason": item.get("reason"),
                "incident": None} for item in buckets["degraded_required_checks"] if item["check"] is not None]
    for group in (*_CLASS_ORDER, None):
        for entry in entries:
            if (entry["class"] if entry["class"] in _CLASS_ORDER else None) == group and entry["guidance"]:
                checks.append({"group": group or "other", "action": entry["guidance"]["next_check"]["action"],
                               "reason": None, "incident": entry["index"]})
    if store is not None:
        checks = [*store["checks"], *checks]
    sections: dict[str, Any] = {}
    recorded = _recorded_blocks(rank_file["records"]) if rank_file is not None else None
    for section, keys in _CARRIED.items():
        absent = [key for key in keys if key not in evidence]
        sections[section] = {"carried": {key: evidence[key] for key in keys if key in evidence}}
        if section in ("learning_and_numerics", "checkpoints_and_evaluations"):
            names = (("passes", "expert_parameters", "training_diagnostics", "integrity", "numerical_health")
                     if section == "learning_and_numerics" else ("retention",))
            from . import evidence_diagnostics as _ev_diagnostics

            for name in names:
                sections[section]["carried"].update(_ev_diagnostics.carried(evidence, name, rank))
        if "checkpoint_tensors" in absent and "checkpoint_tensors_by_rank" in evidence:
            sections[section]["carried"]["checkpoint_tensors_by_rank"] = evidence["checkpoint_tensors_by_rank"]
            absent.remove("checkpoint_tensors")
        if rank_file is None and records_folder is None:
            sections[section][_NOT_IN_EVIDENCE if store is None else _NOT_STORED] = absent
        else:
            local = [key for key in absent if key not in _FROM_ELSEWHERE]
            if recorded is not None:
                sections[section][_NOT_RECORDED] = [key for key in local if key not in recorded]
                local = [key for key in local if key in recorded]
            sections[section][_NOT_JUDGED] = local
            if section == "performance_and_system":
                sections[section][_NOT_FROM_RECORDS] = [key for key in absent if key in _FROM_ELSEWHERE]
    if rank_file is not None:
        sections["learning_and_numerics"]["last_probe_rolled_back"] = rank_file["last_probe_rolled_back"]
        sections["checkpoints_and_evaluations"]["evaluations"] = [dict(e) for e in rank_file["evaluations"]]
        sections["learning_and_numerics"]["last_probe"] = rank_file["last_probe"]
    elif records_folder is not None:
        sections["checkpoints_and_evaluations"]["evaluations"] = [dict(e) for e in records_folder["evaluations"]]
        numerics = sections["learning_and_numerics"]
        for key in [key for key in numerics[_NOT_JUDGED] if f"{key}_by_rank" in evidence]:
            numerics["carried"][f"{key}_by_rank"] = evidence[f"{key}_by_rank"]
            numerics[_NOT_JUDGED].remove(key)
        limits += [{"section": "learning_and_numerics", "field": field, "reason": "not_given_for_a_folder",
                    "detail": "A folder's report gives no newest probe of the run or of a rank; the report of one"
                              " rank (--rank N) gives that rank's."} for field in ("last_probe", "last_probe_rolled_back")]
    elif store is not None:
        sections["checkpoints_and_evaluations"]["evaluations"] = None
    else:
        sections["checkpoints_and_evaluations"]["evaluations"] = None
        limits.append({"section": "checkpoints_and_evaluations", "field": "evaluations", "reason": _NOT_IN_EVIDENCE,
                       "detail": "Logged evaluations are in the rank's records, not in the saved evidence; none is"
                                 " shown or attached to a checkpoint."})
        limits.append({"section": "attempts", "field": "attempts", "reason": _NOT_IN_EVIDENCE,
                       "detail": "The saved evidence holds no attempt timeline; it is read from the rank's records."})
    if store is not None:
        limits += [dict(x) for x in store["limitations"]]
    unsaid = list(store["unsaid"]) if store is not None else []
    if progress["freshness"]["current"] is False and (store is None or records_folder is not None):
        unsaid.append("steps after the judged step are unjudged")
    if progress["capture_stopped"]:
        unsaid.append("capture stopped")
    attempts = (store["attempts"] if store is not None and "attempts" in store else
                (rank_file or records_folder or {}).get("attempts"))
    body = {
        "artifact_kind": _KIND,
        "report_schema_version": _VERSION,
        "snapshot": {"generated_at_utc": generated_at_utc,
                     "source_kind": (store["source_kind"] if store is not None else
                                     _FOLDER_SOURCE if records_folder is not None else
                                     _SOURCE_KIND if rank_file is None else _RECORDS_SOURCE),
                     "run_closed_at_snapshot": (None if not isinstance(evidence.get("run_end"), Mapping)
                                                or (rank_file is not None and rank_file.get("unread")) else
                                                evidence["run_end"].get("state") == "closed"),
                     "concurrent_modification_detected": bool(concurrent_modification_detected),
                     "changed_sources": list(changed_sources)},
        "scope": {"run_id": evidence.get("run_id"), "project": run.get("project"), "name": run.get("name"),
                  "rank": rank, "all_ranks": all_ranks, "world_size_expected": world, "ranks_covered": covered,
                  **ranks, "ranks_in_source": (rank_file["held_ranks"] if rank_file is not None
                                                         else evidence.get("ranks_in_source")), "single_rank_disclaimer": disclaimer,
                  **({"writers": evidence["writers"]} if isinstance(evidence.get("writers"), Mapping)
                     and evidence["writers"] else {}),
                  **({"rank_files": rank_file["files"]} if rank_file is not None and rank_file.get("files") else {}),
                  **({"rank_states": records_folder["rank_states"]} if records_folder is not None else
                     {"rank_states": [{"rank": e.get("rank"), "state": e["detection"].get("state"),
                                       "reason": e["detection"].get("reason")} for e in evidence["ranks"]]}
                     if rank_file is None and isinstance(evidence.get("ranks"), list)
                     and all(isinstance(e, Mapping) and isinstance(e.get("detection"), Mapping)
                             for e in evidence["ranks"]) and evidence["ranks"] else {}),
                  **({"file_name_disagreements": records_folder["file_name_disagreements"]}
                     if records_folder is not None and records_folder["file_name_disagreements"] else {}),
                  **(store["scope"] if store is not None else {})},
        "progress": progress,
        "provenance": (_ev_provenance.provenance_summary(manifest, evidence=dict(evidence), **store["provenance"])
                       if store is not None else
                       _ev_provenance.provenance_summary(manifest, source_kind="local", evidence=dict(evidence),
                                                         **records_folder["provenance"])
                       if records_folder is not None else
                       _ev_provenance.provenance_summary(manifest, (), source_kind="evidence", evidence=dict(evidence))
                       if rank_file is None else _ev_provenance.provenance_summary(
                           manifest, rank_file["records"], source_kind="local", evidence=dict(evidence),
                           setup_order=rank_file["setup_order"], setup_run_id=rank_file["setup_run_id"])),
        **({"attempts": [dict(a) for a in attempts]} if attempts is not None else {}),
        "coverage": buckets,
        "incidents": entries,
        "incidents_note": (f"{len(entries)} incident(s) were judged "
                           + (store["judged_in"] if store is not None else
                              "from the ranks' records" if records_folder is not None else
                              "in the saved evidence" if rank_file is None else "from the rank's records")
                           + (f"; {('; ' if store is not None else ', ').join(unsaid)}" if unsaid else "")
                           + ". An empty or short list does not mean the run is clean beyond what was judged."),
        "co_occurring_steps": list(co_steps.values()),
        **sections,
        "next_checks": [{"priority": n, **check} for n, check in enumerate(checks, 1)],
        "evidence_pointers": pointers,
        "source_limitations": limits,
        **({"recompute": store["recompute"]} if store is not None and "recompute" in store else {}),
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
    setup (a mapping with `state` and `source`) is one line: its state, its value if it has one, and its reason code in
    brackets if it has one, so a value the manifest cut (`field_truncated_size_limit`) is not read as whole."""
    budget = budget if budget is not None else [40]
    lines: list[str] = []
    items = list(value.items()) if isinstance(value, Mapping) else list(enumerate(value)) if isinstance(value, list) else []
    for shown, (key, item) in enumerate(items):
        if budget[0] <= 0:
            lines.append("  " * depth + f"- {len(items) - shown} more entries are in the JSON")
            break
        budget[0] -= 1
        if isinstance(item, Mapping) and "state" in item and "source" in item:
            said = ((f": {_md(item['value'])}" if "value" in item else "")
                    + (f" ({_md(item.get('reason_code'))})" if item.get("reason_code") else ""))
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


def _lines_left_out(evidence: Mapping[str, Any]) -> int | None:
    """The count of lines left out that the evidence gives (a whole number above 0), or None."""
    count = evidence.get("lines_left_out")
    return count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else None


def _unfinished_words(files: Any) -> str:
    named = ", ".join(map(str, files)) if isinstance(files, list) and files else "the capture"
    return (f"Lines left out: lines of {named} are not a whole JSON record (torn by a killed process, or still being "
            "written) and were skipped; how many is not said.")


def _ev_records_words(left_out: Any) -> str | None:
    from . import evidence_records as _ev_records

    return _ev_records.lines_left_out_line({"lines_left_out": left_out})


def _evaluation_groups(evaluations: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The evaluations grouped by attempt, names, `superseded` and association, in the order each group first
    appears: how many, and the lowest and highest step."""
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for item in evaluations:
        key = (item.get("attempt"), tuple(item.get("names") or ()), item.get("superseded"), item.get("association"),
               item.get("rank"))
        found = groups.setdefault(key, {"attempt": key[0], "names": list(key[1]), "superseded": key[2],
                                        "association": key[3], "rank": key[4], "count": 0, "lowest": item.get("step"),
                                        "highest": item.get("step")})
        found["count"] += 1
        found["lowest"], found["highest"] = min(found["lowest"], item["step"]), max(found["highest"], item["step"])
    return list(groups.values())


_ASSOCIATION_WORDS = {_UNASSOCIATED: "attached to no checkpoint (no verified checkpoint identity)"}


def _evaluation_lines(evaluations: list[Mapping[str, Any]]) -> list[str]:
    out = [f"- **Logged evaluations:** {_md(len(evaluations))}; every one is in the JSON file under "
           "checkpoints_and_evaluations.evaluations. None moves the training step."]
    for group in _evaluation_groups(evaluations):
        steps = (f"step {_md(group['lowest'])}" if group["lowest"] == group["highest"] else
                 f"steps {_md(group['lowest'])} to {_md(group['highest'])}")
        out.append(f"  - {_md(group['count'])} of "
                   + (f"rank {_md(group['rank'])}, " if group["rank"] is not None else "")
                   + f"attempt {_md(group['attempt'])} at {steps}: {_md(group['names'])}"
                   + (" · superseded by a later attempt" if group["superseded"] else "")
                   + f" · {_ASSOCIATION_WORDS.get(group['association']) or _md(group['association'])}")
    return out


def _markdown(report: Mapping[str, Any]) -> str:
    """The Markdown account of a sealed report, from the report alone."""
    snapshot, scope, progress = report["snapshot"], report["scope"], report["progress"]
    fresh, risk, state = progress["freshness"], progress["compute_at_risk"], progress.get("run_state") or {}
    out = ["# TensorQuill single-run report", "", _header(report), "", _HEADINGS[0], ""]
    out.append(f"- **Run:** {_md(scope['run_id'])} · **Project:** {_md(scope['project'])} · **Name:** "
               f"{_md(scope['name'])}")
    store = snapshot["source_kind"] in (_STORE_SOURCE, _RECOMPUTED_SOURCE)
    source = ("saved evidence document" if snapshot["source_kind"] not in (_RECORDS_SOURCE, _FOLDER_SOURCE) and not store
              else "one rank's records file, judged here by the Python detectors with the default thresholds"
              if snapshot["source_kind"] == _RECORDS_SOURCE else
              f"a folder of records files, every rank of run {_md(scope['run_id'])} judged here by the Python"
              " detectors with the default thresholds" if snapshot["source_kind"] == _FOLDER_SOURCE else
              f"the judge's reports in a tensorquill-server store, run {_md(scope['run_id'])}, as the server stored"
              " them; no detector ran here and no part was opened" if snapshot["source_kind"] == _STORE_SOURCE else
              f"the parts of run {_md(scope['run_id'])} in a tensorquill-server store, every rank judged here by the"
              " Python detectors with the default thresholds and compared with its stored report")
    out.append(f"- **Source:** {source} · **Run closed cleanly at snapshot:** "
               + {True: "Yes", False: "No"}.get(snapshot["run_closed_at_snapshot"], "Not known"))
    if scope.get("writers"):
        out.append(f"- **Other writers:** {_md(scope['writers'].get('detail'))} · **Files:** "
                   f"{_md(scope['writers'].get('files'))}")
    out.append(f"- **Run state:** {_md(state.get('state'))}")
    out += [f"  - {_md(reason.get('code'))}: {_md(reason.get('detail'))}" for reason in state.get("reasons") or ()]
    if fresh["stated"]:
        judged = ("no step judged" if fresh["judged_to_step"] is None
                  else f"judged through step {_md(fresh['judged_to_step'])}")
        if fresh["judged_to_step"] is None and fresh["why"] in ("records_newer", "earlier_attempt"):
            judged = "only some ranks have a judgment"
        unjudged_ranks = [] if store else [
            r["rank"] for r in progress.get("ranks") or () if r["stored_place"]["step"] is None
            and r.get("why", "").startswith("The rank's records were not judged")]
        reach = (f"the records of rank{'s' if len(unjudged_ranks) > 1 else ''} {_md(unjudged_ranks)} were not judged,"
                 " so how far the run's records reach is not counted" if unjudged_ranks
                 else "records reach no training step" if fresh["records_to_step"] is None
                 else f"records reach step {_md(fresh['records_to_step'])}")
        unjudged = "none counted" if fresh["unjudged_steps"] is None else _md(fresh["unjudged_steps"])
        if snapshot["source_kind"] == _STORE_SOURCE and len(progress["ranks"]) != 1:
            judged, reach = (f"ranks not current: {_md(scope['ranks_stale_or_unjudged'])}",
                             "each rank's stored and judged place is on its line below")
        out.append(f"- **Freshness:** {'Current' if fresh['current'] is True else 'Not current'} ({_md(fresh['why'])}) · "
                   f"{judged} · {reach} · unjudged steps {unjudged}"
                   + ("" if "status_written_at_utc" not in fresh else
                      f" · the run's status written at {_md(fresh['status_written_at_utc'])}"
                      if fresh["status_written_at_utc"] is not None else " · the run's status gives no time"))
    else:
        out.append("- **Freshness:** not stated by the saved evidence; it covers what it read when it was judged,"
                   " and later records are not covered.")
    out.append(f"- **Ranks covered:** {_md(scope['ranks_covered'])} · **Expected ranks:** "
               f"{_md(scope['world_size_expected'])}")
    if scope["single_rank_disclaimer"]:
        out.append(f"- **Single rank:** {_md(scope['single_rank_disclaimer'])}")
    places = {place["rank"]: place for place in progress.get("ranks") or ()}
    for said in scope.get("rank_states") or ():
        place = places.get(said["rank"])
        if place is not None and "report_state" in place:
            out += _store_rank_lines(said, place)
            continue
        out.append(f"- **Rank** {_md(said['rank'])}: {_md(said['state'])}"
                   + (f" · {_md(said['reason'])}" if said["reason"] else "")
                   + (f" · stored and judged through attempt {_md(place['stored_place']['attempt'])}, step "
                      f"{_md(place['stored_place']['step'])}" if place and place["stored_place"]["step"] is not None
                      else "")
                   + (f" · {_md(place['why'])}" if place and place["stored_place"]["step"] is None and place.get("why")
                      else "")
                   + (f" · {_md(_ev_records_words(place['lines_left_out']))}"
                      if place and place.get("lines_left_out") else ""))
    for entry in scope.get("file_name_disagreements") or ():
        out.append(f"- **File name and records disagree:** {_md(entry['file'])}: named run {_md(entry['named_run_id'])}"
                   f" rank {_md(entry['named_rank'])}; its records are of runs {_md(entry['recorded_run_ids'])}, ranks "
                   f"{_md(entry['recorded_ranks'])}")
    if scope.get("rank_files"):
        out.append(f"- **Records files of the rank:** {', '.join(_md(name) for name in scope['rank_files'])}")
    for compared in report.get("recompute") or ():
        through = compared["compared_through"]
        out.append(f"- **Compared with the stored report:** rank {_md(compared['rank'])}, "
                   + (f"through attempt {_md(through['attempt'])}, step {_md(through['step'])}: " if through else
                      "which has no stored report to compare with: ")
                   + f"{_md(len(compared['same']))} in both · only stored: {_incident_words(compared['only_stored'])}"
                   f" · only judged here: {_incident_words(compared['only_recomputed'])} · thresholds match: "
                   + {True: "yes", False: "no"}.get(compared["thresholds_match"], "not known"))
    if progress.get("lines_left_out"):
        out.append(f"- {_md(_ev_records_words(progress['lines_left_out']))}")
    if progress.get("unfinished_lines_left_out"):
        out.append(f"- {_md(_unfinished_words(progress.get('unfinished_in')))}")
    for stop in progress["capture_stopped"]:
        out.append(f"- **Capture stopped:** rank {_md(stop['rank'])} at "
                   f"{_stopped_at(stop, _md, snapshot['source_kind'] == _RECORDS_SOURCE)} ({_md(stop['reason'])})")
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
        out += [f"  - {_md(item['check'] if item['check'] is not None else 'unnamed check')}: "
                f"{_md(item.get('reason') or item.get('detail'))}" for item in bucket]
    out += [f"- **Attempts:** {_md(limit['detail'])}" for limit in report["source_limitations"]
            if limit["field"] == "attempts"]
    for span in report.get("attempts") or ():
        out.append("- **" + (f"Rank** {_md(span['rank'])}, **attempt** " if "rank" in span else "Attempt** ")
                   + f"{_md(span['attempt'])}: "
                   + ("no training step" if span["first_step"] is None
                      else f"steps {_md(span['first_step'])} to {_md(span['last_step'])}")
                   + ("" if "status" not in span else " · scalar-only" if span["status"] == "scalar_only" else
                      f" · superseded from step {_md(span['superseded_from_step'])}, "
                      f"{_md(span['superseded_rows'])} rows rolled back" if span["status"] != "active" else " · active")
                   + (f" · resume source {_md(span['resume_source'])}" if "resume_source" in span else "")
                   + (f" · resumed from the save after step {_md(span['resumed_from_saved_after_step'])}"
                      if span.get("resumed_from_saved_after_step") is not None else ""))
    incidents = report["incidents"]
    out += ["", _HEADINGS[3], "", f"- **Incidents judged:** {_md(len(incidents))}", f"- {_md(report['incidents_note'])}"]
    for step in report["co_occurring_steps"]:
        out.append(f"- **Same update:** rank {_md(step['rank'])}, step {_md(step['step'])}, incidents "
                   f"{_md(step['incidents'])}: {_md(step['note'])}")
    for number, entry in enumerate(incidents, 1):
        out += ["", f"### Incident {number} of {len(incidents)}", "",
                f"- **Kind:** {_md(entry['kind'])} · **Class:** {_md(entry['class'])} · **Rank:** {_md(entry['rank'])}"
                f" · **Attempt:** {_md(entry['attempt'])} · **Step:** "
                + ("none named" if entry["step"] is None else _md(entry["step"])),
                "- **Sentence:** " + ("none made" if entry["sentence"] is None else _md(entry["sentence"]))]
        if "occurrences" in entry:
            out.append(f"- **Rows written at this step in its attempt:** {_md(entry['occurrences'])}"
                       + (f" · {_md(entry['occurrences_note'])}" if "occurrences_note" in entry else ""))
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
        if block.get(_NOT_IN_EVIDENCE):
            out.append(f"- **Not in the saved evidence:** {_md(block[_NOT_IN_EVIDENCE])}")
        if block.get(_NOT_STORED):
            out.append(f"- **Not in the stored reports:** {_md(block[_NOT_STORED])}")
        if block.get(_NOT_RECORDED):
            out.append(f"- **Not recorded in the rank's records:** {_md(block[_NOT_RECORDED])}")
        if block.get(_NOT_JUDGED):
            out.append(f"- **Not in the evidence judged from the rank's records:** {_md(block[_NOT_JUDGED])}")
        if block.get(_NOT_FROM_RECORDS):
            out.append("- **Not read from a rank's records (the server's watchdog; dumps given by their own flags):** "
                       + _md(block[_NOT_FROM_RECORDS]))
        if "last_probe" in block:
            probe, rolled = block["last_probe"], block.get("last_probe_rolled_back")
            out.append(f"- **Last probe:** step {_md(probe['probe_step'])}, {_md(probe['steps_behind_latest'])} steps"
                       " behind the last stored step" if probe is not None else
                       "- **Last probe:** none in the attempts that count; the last one recorded, at step "
                       f"{_md(rolled['probe_step'])} of attempt {_md(rolled['attempt'])}, was rolled back"
                       if rolled is not None else "- **Last probe:** none recorded")
        if isinstance(block.get("evaluations"), list):
            out += _evaluation_lines(block["evaluations"])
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


def _incident_words(incidents: list[Mapping[str, Any]]) -> str:
    return "; ".join(f"{_md(i['kind'])} at step {_md(i['step'])} of attempt {_md(i['attempt'])}"
                     for i in incidents) or "none"


def _store_rank_lines(said: Mapping[str, Any], place: Mapping[str, Any]) -> list[str]:
    """The Markdown lines of one rank of a store's report: its state, its freshness and places, and what its stored
    report last held when it is not current."""
    stored, judged = place["stored_place"], place["judged_place"]

    def at(where: Mapping[str, Any]) -> str:
        return f"attempt {_md(where['attempt'])}, step {_md(where['step'])}"

    words = ["current" if place["current"] else
             f"not current ({_md(place['why'])})" if place["why"] is not None else "not current"]
    if place["current"]:
        words.append(f"stored and judged through {at(judged)}")
    else:
        words.append(f"stored through {at(stored)}" if stored is not None else "nothing stored")
        words.append(f"judged through {at(judged)}" if judged is not None else "not judged")
        if place["unjudged_steps"] is not None:
            words.append(f"unjudged steps {_md(place['unjudged_steps'])}")
    if place.get("order_unreadable"):
        words.append("its order of attempts could not be read")
    out = [f"- **Rank** {_md(said['rank'])}: {_md(said['state'])}" + (f" · {_md(said['reason'])}" if said["reason"]
                                                                       else "") + "".join(f" · {w}" for w in words)]
    known = place.get("last_known")
    if known is not None:
        out.append(f"  - **Last known:** judged through attempt {_md(known['attempt'])}, step "
                   f"{_md(known['through_step'])}; report written at {_md(known['report_written_at_utc'])}; its"
                   f" incidents: {_incident_words(known['incidents'])}")
    return out



# Publication: `tensorquill report <saved evidence>`

_PROTECTED_SUFFIXES = (".jsonl", ".jsonl.gz", ".parquet", ".run.json", ".settings.json", ".end.json", ".stop.json",
                       ".beat.json", ".offset", ".evidence.json", ".evidence.compact.json", ".rrd")
_PROTECTED_NAMES = ("run.json", "watchdog.json", "incidents.json", "attempts.json", "store.json")
_CATALOG = re.compile(r"catalog-[0-9a-f]{32}-v[0-9]+\.sqlite3(-wal|-shm|-journal|\.lock)?", re.IGNORECASE)
_RANK = re.compile(r"rank=[0-9]+", re.IGNORECASE)
_ATTEMPT = re.compile(r"attempt=[0-9]+", re.IGNORECASE)
_EVIDENCE_SUFFIXES = (".evidence.json", ".evidence.compact.json")
_NAME_MAX = 255
_FORMATS = {"both": ("json", "md"), "json": ("json",), "md": ("md",)}


def _protected_name(name: str, own: tuple[str, ...] = ()) -> str | None:
    """Why a file named `name` is a records, sidecar, manifest or store file never written over, or None; `own` holds
    the suffixes of the files the caller itself writes. Compared without regard to case."""
    low = name.lower()
    for suffix in _PROTECTED_SUFFIXES:
        if low.endswith(suffix) and not low.endswith(own):
            return f"its name ends in {suffix}"
    if low in _PROTECTED_NAMES:
        return f"it is named {low}"
    if _CATALOG.fullmatch(name):
        return "it is named as a server's catalog"
    return None


def _store_marker(folder: Path) -> str | None:
    """What marks `folder` as a folder of a server's store, or None. The marks are the server's own files in its own
    nesting: a root (`store.json` with `last-start.json` or `ingest.lock` beside it), a run folder (in a folder named
    `runs`, holding `watchdog.json` or a `rank=<N>` entry), a rank folder (named `rank=<N>`, holding an
    `attempt=<N>` entry), an attempt folder (named `attempt=<N>` in a folder named `rank=<N>`), or a folder holding a
    catalog of the server's name (`catalog-<store id>-v<N>.sqlite3` and its companions). A name alone marks nothing.
    Names are compared without regard to case and an entry is matched by its name alone: nothing is followed. A
    folder that cannot be listed is asked by name for the fixed names alone; `_Refused` when even that fails."""
    if _ATTEMPT.fullmatch(folder.name) and _RANK.fullmatch(folder.parent.name):
        return f"{folder} is an attempt folder"
    in_runs = folder.parent.name.lower() == "runs"
    try:
        with os.scandir(folder) as entries:
            names = {entry.name.lower() for entry in entries}
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError:
        names = {name for name in ("store.json", "last-start.json", "ingest.lock") + ("watchdog.json",) * in_runs
                 if _named(folder, name)}
    for name in names:
        if _CATALOG.fullmatch(name):
            return f"{folder} holds {name}"
    if "store.json" in names and ("last-start.json" in names or "ingest.lock" in names):
        return f"{folder} holds store.json"
    if in_runs:
        for name in names:
            if name == "watchdog.json" or _RANK.fullmatch(name):
                return f"{folder} holds {name}"
    if _RANK.fullmatch(folder.name):
        for name in names:
            if _ATTEMPT.fullmatch(name):
                return f"{folder} holds {name}"
    return None


def _named(folder: Path, name: str) -> bool:
    """Whether `folder` holds an entry `name`, asked by name; `_Refused` when the question itself fails."""
    try:
        os.lstat(folder / name)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as error:
        raise _Refused(f"the folder {folder} could not be examined ({error.strerror})") from None
    return True


def _is_kind(path: Path, said: str, kind: Callable[[int], bool] = stat.S_ISDIR, *, follow: bool = True) -> bool:
    """Whether `path`, or the link itself when not `follow`, is of `kind` (a folder by default), read as
    `Path.is_dir` and `Path.is_symlink` read it on Python 3.11 and 3.12: False for no file, a name on the way that
    is not a folder, a link that loops and a path holding a NUL. Every other error, which those let through as a
    traceback, is `_Refused` naming `said`: a name or a whole path too long, a folder on the way that cannot be
    entered."""
    try:
        return kind((os.stat if follow else os.lstat)(path).st_mode)
    except OSError as error:
        if (error.errno in (errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP)
                or getattr(error, "winerror", None) in (21, 123, 1921)):
            return False
        raise _Refused(f"{said} could not be examined ({error.strerror})") from None
    except ValueError:
        return False


def _standing(path: Path) -> str | None:
    """What stands at `path` that is not a folder ("a file", or "a link that leads to no folder"), or None when
    nothing is there."""
    if not os.path.lexists(path):
        return None
    return "a link that leads to no folder" if os.path.islink(path) else "a file"


def _resolved(path: Path) -> Path:
    """`path` with its links resolved; `_Refused` for a link that loops (a `RuntimeError` before Python 3.13 and an
    `OSError` from it on, or a path that still cannot be followed)."""
    try:
        found = path.resolve()
        if os.path.islink(found):
            os.stat(found)
    except FileNotFoundError:
        pass
    except (RuntimeError, OSError) as error:
        raise _Refused(f"{path} could not be resolved ({error})") from None
    return found


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _check_destination(target: Path, sources: list[Path], overwrite: bool, *, what: str = "report",
                       own: tuple[str, ...] = (), folders_made: bool = False) -> Path:
    """The path `target` is written at, its folder resolved, after every check; `_Refused` says why not. `what` is
    the word of the refusal inside a store, `own` the suffixes of the caller's own files (`_protected_name`), and
    `folders_made` says the caller makes a folder that is not there (the evidence command does), whose existing
    folders above are then the ones looked at."""
    parent = _resolved(target.parent)
    for part in (target.parents if folders_made or not _is_kind(parent, f"the folder {target.parent}") else ()):
        try:
            if _is_kind(part, str(part)):
                break
        except _Refused:
            continue
        if (standing := _standing(part)) is not None:
            raise _Refused(f"{part} is {standing} where a folder is needed for {target}")
    if not folders_made and not _is_kind(parent, f"the folder {target.parent}"):
        raise _Refused(f"the folder {target.parent} does not exist")
    final = parent / target.name
    places = [final, _resolved(final)] if _is_kind(final, str(target), stat.S_ISLNK, follow=False) else [final]
    for place in places:
        why = _protected_name(place.name, own)
        if why:
            raise _Refused(f"{place} is a records, sidecar, manifest or store file ({why})")
        for folder in (place.parent, *place.parent.parents):
            marker = _store_marker(folder)
            if marker:
                raise _Refused(f"Refusing to write {what} inside a TensorQuill server store ({marker}); "
                               f"pass -o <path-outside-store>.")
        for source in sources:
            if place == source.resolve() or _same_file(place, source):
                raise _Refused(f"{place} is the file {source.name} that is read")
    scratch = _manifest.token_scratch_path(final)
    if len(os.fsencode(scratch.name)) > _NAME_MAX:
        raise _Refused(f"the name {final.name} leaves no room within {_NAME_MAX} bytes for the scratch file "
                       f"written before it")
    if os.path.lexists(final) and not overwrite:
        raise _Refused(f"{final} exists; pass --overwrite to replace it")
    return final


def _stamp(path: Path | None) -> tuple | None:
    """The file version at `path`, or None: for no path, for no file, and
    for the error "File name too long" when the last name is over 255 bytes, which is Linux's answer for a name it
    cannot hold (macOS allows 255 characters and answers that there is no such file while the name is within them).
    The same error with a last name within 255 bytes means the path is too long as a whole: it is raised like every
    other error, since a file may be there. Not told apart: a last name over 255 bytes on a file system that holds
    it, under a path too long as a whole, reads as no file."""
    try:
        found = os.stat(path) if path is not None else None
    except FileNotFoundError:
        return None
    except OSError as error:
        if error.errno != errno.ENAMETOOLONG or len(os.fsencode(path.name)) <= _NAME_MAX:
            raise
        return None
    from .sink import _file_version

    return None if found is None else _file_version(found)


def _saved_manifest_path(path: Path, run_id: Any) -> Path | None:
    """A saved report reads only the manifest named by its recorded run ID."""
    try:
        return _manifest.local_manifest_path(path, run_id) if isinstance(run_id, str) else None
    except ValueError:
        return None


def _read_sources(path: Path, *, receipt=None) -> tuple[Any, Any, Path | None, list[str]]:
    """The evidence at `path` and its run's manifest (`<run_id>.run.json` beside it, None when there is none), each
    stamped before and after both are read, read once more when a stamp changed; the names of the files that changed
    during the second reading too (an empty list when nothing did)."""
    changed: list[str] = []
    for _ in range(2):
        before = _stamp(path)
        if receipt is not None:
            receipt.clear()
        read = Path.read_bytes if receipt is None else receipt.read_bytes
        evidence = _jsontext.loads(read(path))
        run_id = evidence.get("run_id") if isinstance(evidence, Mapping) else None
        manifest_path = _saved_manifest_path(path, run_id)
        manifest_before = _stamp(manifest_path)
        manifest = _jsontext.loads(read(manifest_path)) if manifest_before is not None else None
        if not isinstance(manifest, Mapping):
            manifest = None
        if receipt is not None and manifest_path is not None and manifest_before is None:
            receipt[manifest_path] = None
        changed = [p.name for p, b in ((path, before), (manifest_path, manifest_before))
                   if p is not None and _stamp(p) != b]
        if not changed:
            break
    if receipt is not None and changed:
        receipt.clear()
    return evidence, manifest, manifest_path, changed


def _stem(evidence: Mapping[str, Any], path: Path, scope: Mapping[str, Any]) -> str:
    """The name the files are given: the run's ID through `manifest.sanitize_text`, as the report's `scope.run_id`
    gives it, for every kind of input, or for a document without one the input's name less
    `.evidence.json`, made safe by `manifest.conform_run_id` (one that holds a character a file name cannot hold, or
    is the sanitizer's mark, ends in `-` and 8 hex digits of the SHA-256 of that text), then `.rank<N>` where the
    report's `scope` says it
    covers rank N alone (`single_rank_disclaimer`, with `rank` a number). A report of every rank, or of a job of one
    rank whose report is the run's, keeps the run's name alone. No rank is added for a rank the evidence does not
    name: a records file that holds no record names no run either, so its report keeps the input's name. A run
    whose ID itself ends in `.rank<N>` can share a name with rank N of the run named without that ending; the
    second report is then refused as existing unless `--overwrite` is given."""
    run_id = evidence.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        name = path.name
        run_id = name[:-len(".evidence.json")] if name.lower().endswith(".evidence.json") else path.stem
    else:
        run_id = _manifest.sanitize_text(run_id)
    stem = _manifest._safe_run_id_component(_manifest.conform_run_id(run_id))
    rank = _whole(scope.get("rank"))
    return f"{stem}.rank{rank}" if scope.get("single_rank_disclaimer") and rank is not None else stem


def _targets(output: Path | None, stem: str, formats: tuple[str, ...]) -> list[Path]:
    """The files to write: `<stem>.report.<kind>` in the working folder, or as `-o` names them (a prefix, one file
    of the pair, or a folder, in which the files take `stem`). A name of one kind given with a format of the other is
    refused."""
    if output is None:
        prefix = Path.cwd() / stem
    elif _is_kind(output.expanduser(), f"-o {output}"):
        prefix = output.expanduser() / stem
    else:
        prefix = output.expanduser()
        for kind in ("json", "md"):
            if prefix.name.lower().endswith(f".report.{kind}"):
                if kind not in formats:
                    raise _Refused(f"-o {output} names a .report.{kind} file and --format is {formats[0]}: the "
                                   f"name and the format disagree")
                prefix = prefix.with_name(prefix.name[:-len(f".report.{kind}")])
    return [prefix.with_name(f"{prefix.name}.report.{kind}") for kind in formats]


def _a_folder(given: str, parser: argparse.ArgumentParser) -> bool:
    """Whether `-o` `given`, which ends in a separator, names a folder; the parser's error, which ends the command,
    when it cannot be examined or something else stands there."""
    try:
        found = _is_kind(Path(given).expanduser(), f"the folder {given}")
    except _Refused as refusal:
        parser.error(str(refusal))
    if not found and (standing := _standing(Path(given).expanduser())) is not None:
        parser.error(f"{given} is {standing} where a folder is needed")
    return found


class _Partial(Exception):
    """A publication that did not finish: `done` names the files replaced, `failed` the file the error is about, and
    `error` is what stopped the writing (a `BaseException`) or, when every file was replaced, why one does not read
    back as written (a `str`)."""

    def __init__(self, done: list[Path], failed: Path, error: BaseException | str):
        super().__init__(done, failed, error)
        self.done, self.failed, self.error = done, failed, error


def _publish(items: list[tuple[Path, bytes]]) -> None:
    """Each file through its own scratch file beside it and `os.replace`, in the order given, then each read back.
    A scratch file is removed on any failure or interruption. Raises `_Partial` naming the files replaced; a file
    whose scratch file is gone after a whole write was replaced, also when the interruption came just after."""
    done: list[Path] = []
    for target, data in items:
        scratch = _manifest.token_scratch_path(target)
        written = False
        try:
            with open(scratch, "xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            written = True
            os.replace(scratch, target)
            done.append(target)
        except BaseException as error:
            if written and not os.path.lexists(scratch) and target not in done:
                done.append(target)
            try:
                scratch.unlink()
            except OSError:
                pass
            raise _Partial(done, target, error) from error
    read = {target: _read_back(target) for target, _ in items}
    by_kind = {target.name.rsplit(".", 1)[1]: read[target] for target, _ in items}
    problems = (_check_published(by_kind["json"], by_kind.get("md"))
                if "json" in by_kind and None not in by_kind.values() else [])
    for n, (target, data) in enumerate(items):
        if read[target] != data or (problems and n == len(items) - 1):
            raise _Partial(done, target, "does not read back as written" + (f": {problems[0]}" if problems else ""))


def _read_back(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def _no_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            raise ValueError(f"the key {key!r} appears twice in one object")
        found[key] = value
    return found


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not a strict JSON value")


def _check_published(json_bytes: bytes, md_bytes: bytes | None = None) -> list[str]:
    """What does not hold of a published report read from its text (see the module's docstring): an empty list when
    the JSON is strict UTF-8 JSON with no key twice in any object and `_verify` finds nothing, with the Markdown when
    it is given."""
    try:
        report = json.loads(json_bytes.decode("utf-8"), object_pairs_hook=_no_repeats, parse_constant=_no_constant)
        markdown = None if md_bytes is None else md_bytes.decode("utf-8").replace("\r\n", "\n")
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        return [f"the report's text cannot be read as strict JSON and UTF-8: {error}"]
    if not isinstance(report, dict):
        return ["the report's JSON is not an object"]
    return _verify(report, markdown)


def _main(argv: list[str]) -> int:
    """`tensorquill report` and `python -m tensorquill report`. Exit 0: written; 2: refused, nothing written;
    1: a write failed (the message names what, if anything, was replaced). Ctrl-C ends it as Python ends every
    one-shot verb of the package, after the message."""
    parser = argparse.ArgumentParser(
        prog="tensorquill report",
        description="Write a sealed single-run report of a saved evidence file, of one rank's records file "
        "(.jsonl or .jsonl.gz, judged here by the Python detectors with the default thresholds; a name with "
        "either ending is always read as records), of a run of a folder of records files (every rank, or one "
        "with --rank N; a folder of several runs is refused until --run names one), or of a run kept in a "
        "tensorquill-server store (its folder runs/<run_id>, or one rank's folder rank=<N> in it: the judge's "
        "stored reports, read without opening a part; with --recompute the parts judged here): <run_id>.report.json and its "
        "Markdown account <run_id>.report.md, or <run_id>.rank<N>.report.json and <run_id>.rank<N>.report.md for a "
        "report that says it covers rank N alone, in the working folder unless -o says where. Never inside a "
        "server's store, never over a records, sidecar, manifest or store file, and never over an existing "
        "report without --overwrite. The JSON file is replaced first and the Markdown second: the two "
        "replacements are not one atomic act, so a pair whose Markdown header does not carry the JSON's "
        "snapshot_id and snapshot_sha256 is not one report.")
    parser.add_argument("input", help="a saved evidence file, as `tensorquill <records>` writes it, "
                        "one rank's records file from tensorquill.init, the folder that holds them, or a run's "
                        "folder in a server's store (runs/<run_id>, or rank=<N> in it)")
    parser.add_argument("--format", choices=tuple(_FORMATS), default="both", help="the files to write (both)")
    parser.add_argument("-o", "--output",
                        help="a prefix (<prefix>.report.json), one of the two files, or a folder (the default "
                        "names in it)")
    parser.add_argument("--overwrite", action="store_true", help="replace reports that already exist")
    parser.add_argument("--rank", type=int, help="with a records file of several ranks, or a folder: the rank to report")
    parser.add_argument("--run", help="with a folder of records files: the whole ID of the run to report")
    parser.add_argument("--flight-recorder", type=Path, help="with a records file: PyTorch Flight Recorder dumps")
    parser.add_argument("--flight-recorder-prefix", help="with --flight-recorder: the common start of the dumps' names")
    parser.add_argument("--traincheck", type=Path, help="with a records file: TrainCheck's violations summary")
    parser.add_argument("--recompute", action="store_true", help="with a run's folder in a server's store: judge "
                        "every rank's stored parts here with the default thresholds (needs pyarrow) and compare "
                        "with its stored report")
    args = parser.parse_args(argv)
    typed, args.input = args.input, Path(args.input)
    output = None if args.output is None else Path(args.output)
    if output is not None and _protected_name(output.name):
        parser.error(f"-o {args.output} is a records, sidecar, manifest or store file "
                     f"({_protected_name(output.name)})")
    if args.output and args.output[-1] in (os.sep, os.altsep or os.sep) and not _a_folder(args.output, parser):
        parser.error(f"the folder {args.output} does not exist")
    from .sink import is_records_path

    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    from . import evidence_report_store as _store_report
    from . import evidence_records as _ev_records

    try:
        in_store = (_store_report._store_target(args.input, typed) is not None
                    or _store_report._store_root(args.input, typed))
    except (_Refused, _ev_records._SelectionChanged) as error:
        parser.error(str(error))
    if args.recompute and not in_store:
        parser.error("--recompute is read with a run's folder or a rank's folder in a server's store alone")
    for name in ("run", *_RECORDS_ONLY) if in_store else ():
        if getattr(args, name) is not None:
            parser.error(f"--{name.replace('_', '-')} is read with records files alone; {typed} is a folder in a "
                         "server's store (a rank's folder in it, rank=<N>, reports that rank alone)")
    if args.run is not None and not args.input.is_dir():
        parser.error("--run is read with a folder of records files alone")
    from . import evidence_report_runs as _runs_report

    folder = _runs_report._from_folder(args, parser, now) if args.input.is_dir() and not in_store else None
    if in_store:
        try:
            report, changed = _store_report._store_document(args.input, generated_at_utc=now,
                                                            recompute=args.recompute, said=typed)
        except _Refused as error:
            parser.error(str(error))
        except (OSError, ValueError) as error:
            parser.error(f"{typed} cannot be read as a folder of a server's store: {error}")
        evidence, sources = {"run_id": report["scope"]["run_id"]}, [args.input]
    elif folder is not None:
        report, changed, evidence, sources = folder
    elif is_records_path(args.input):
        try:
            report, changed = _rank_file_report(args.input, generated_at_utc=now, rank=args.rank,
                                                flight_recorder=args.flight_recorder,
                                                flight_recorder_prefix=args.flight_recorder_prefix,
                                                traincheck=args.traincheck)
        except _Refused as error:
            parser.error(str(error))
        except (OSError, ValueError) as error:
            parser.error(f"{args.input} cannot be read as a rank's records file: {error}")
        evidence, sources = {"run_id": report["scope"]["run_id"]}, [args.input]
    else:
        for name in _RECORDS_ONLY:
            if getattr(args, name) is not None:
                parser.error(f"--{name.replace('_', '-')} is read with a rank's records file alone; {args.input} is a"
                             " saved evidence file, judged when it was written")
        try:
            evidence, manifest, manifest_path, changed = _read_sources(args.input)
            report = _summary(evidence, generated_at_utc=now,
                              manifest=manifest, changed_sources=tuple(changed),
                              concurrent_modification_detected=bool(changed))
        except (OSError, ValueError, AttributeError) as error:
            parser.error(f"{args.input} cannot be read as a saved evidence file: {error}")
        sources = [args.input] + ([manifest_path] if manifest_path is not None else [])
    try:
        targets = [_check_destination(target, sources, args.overwrite)
                   for target in _targets(output, _stem(evidence, args.input, report["scope"]),
                                          _FORMATS[args.format])]
    except _Refused as refusal:
        parser.error(str(refusal))
    data = {"json": (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"),
            "md": _markdown(report).encode("utf-8")}
    if changed:
        names = ", ".join(_ev_common.one_line(_manifest.sanitize_text(name)) for name in changed)
        print(f"tensorquill report: warning: {names} changed while it was read, twice; the report "
              "says so (concurrent_modification_detected).", file=sys.stderr)
    try:
        _publish([(target, data[target.name.rsplit(".", 1)[1]]) for target in targets])
    except _Partial as partial:
        replaced = " and ".join(p.name for p in partial.done)
        were = "was" if len(partial.done) == 1 else "were"
        if isinstance(partial.error, str):
            said = f"{partial.failed.name} {partial.error}; {replaced} {were} replaced"
        else:
            missing = " and ".join(p.name for p in targets if p not in partial.done)
            said = (f"{replaced} {were} replaced, then the command was stopped ({type(partial.error).__name__})"
                    if not missing else f"{missing} {'was' if len(targets) - len(partial.done) == 1 else 'were'} not written "
                    f"({type(partial.error).__name__}: {partial.error}); "
                    + (f"{replaced} {were} replaced and holds snapshot {report['snapshot']['snapshot_id']}; the "
                       f"pair does not match until the command is run again" if partial.done else
                       "nothing was replaced"))
        print(f"tensorquill report: error: {said}.", file=sys.stderr, flush=True)
        if isinstance(partial.error, BaseException) and not isinstance(partial.error, Exception):
            raise partial.error from None
        return 1
    for target in targets:
        print(target)
    return 0
