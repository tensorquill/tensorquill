"""The all-ranks view: every rank's look at its report (`_rank_look`), incidents grouped across ranks,
what was checked for the whole run (`run_kind_checks`), ranks' evidence combined (`combine_rank_evidence`), the
cross-rank activation compare, and the view itself (`all_ranks_evidence`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_kinds`, `evidence_records`, `evidence_gradients`, `evidence_activations`, `evidence_trends`,
`evidence_weights`, `evidence_liveness`, `evidence_thresholds`, `evidence_checks`, `evidence_status`,
`evidence_replica`, `evidence_whole`. It must not import `evidence`, nor a module after it in the order `evidence.py`'s docstring
gives.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import manifest as _manifest
from .data_checks import _stall_counts, empty_step_fields
from .identity import MAX_EXPECTED_RANKS
from . import evidence_system as _ev_system
from . import evidence_common as _ev_common
from . import evidence_kinds as _ev_kinds
from . import evidence_records as _ev_records
from . import evidence_gradients as _ev_gradients
from . import evidence_activations as _ev_activations
from . import evidence_trends as _ev_trends
from . import evidence_moe as _ev_moe
from . import evidence_weights as _ev_weights
from . import evidence_liveness as _ev_liveness
from . import evidence_thresholds as _ev_thresholds
from . import evidence_checks as _ev_checks
from . import evidence_status as _ev_status
from . import evidence_replica as _ev_replica
from . import evidence_loss as _ev_loss
from . import evidence_batch as _ev_batch
from . import evidence_batch_ranks as _ev_batch_ranks
from . import evidence_whole as _ev_whole


ALL_RANKS_VIEW_VERSION = 1


def _discover_rank_folders(source: Path) -> dict[int, Path]:
    """The `rank=<n>` folders directly under a run folder, by rank number."""
    return _ev_records._listed_ranks(source)


def _status_members(status: Mapping[str, Any] | None) -> dict[int, str]:
    """Ranks known or expected by status, with a reason to use only if a completed scan found no folder."""
    reasons: dict[int, str] = {}
    if not status:
        return reasons
    world_size = status.get("world_size")
    if isinstance(world_size, int) and not isinstance(world_size, bool) and 0 < world_size <= MAX_EXPECTED_RANKS:
        reasons = dict.fromkeys(range(world_size), f"the job's world_size is {world_size} and nothing is stored for this rank")
    for item in status.get("ranks") or ():
        number = item.get("rank") if isinstance(item, Mapping) else None
        if isinstance(number, int) and not isinstance(number, bool):
            reasons[number] = "the server saw this rank connect, and nothing is stored for it (no rank folder)"
    for number in _ev_liveness._missing_listed(status):
        reasons[number] = "the server's status lists this rank as never connected, and nothing is stored for it"
    for number in _ev_liveness._missing_counted(status):
        reasons.setdefault(number, "the server's status counts this rank as never connected (beyond the ranks it "
                                   "lists), and nothing is stored for it")
    return reasons


def _ranks_without_folder(folders: Mapping[int, Path], status: Mapping[str, Any] | None) -> dict[int, str]:
    """Ranks the server's status knows of or expects that have no folder in the store, with why.

    The status only covers ranks connected since the server started (and `world_size`, when a
    rank sent it), so after a restart it knows less than the store does: the folders are the
    ranks that have stored anything, and the status adds only those that have not.
    """
    return {n: why for n, why in _status_members(status).items() if n not in folders}


class _RankMemory:
    """What the all-ranks watcher keeps about one rank between looks, as the single-rank
    watcher keeps it for its one rank: whether the rank's report was ever seen current, since
    when it has been behind, and its look the last time it was current."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.was_current = False
        self.waiting_since: float | None = None
        self.last_current_look: dict[str, Any] | None = None


def _rank_look(
    folder: Path | None,
    absent: str | None,
    memory: _RankMemory,
    thresholds: Mapping[str, Any],
    report_grace: float,
    now: float,
    status: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """One rank's `read_server_report`, with the single-rank watcher's wait applied to it.

    A report that is `behind`, `missing` or `unreadable` after having been current gets
    `report_grace` seconds from that moment, since a part is stored first and reported on a
    moment later; `behind` for longer is `stale`. A rank never seen current does not wait.
    A change of training parts through the judged step ends the wait immediately.
    Returns the look and whether the rank is inside its wait.
    """
    if folder is None:
        memory.reset()
        return {"state": "nothing_stored", "reason": absent, "stored": None, "report": None}, False
    look = _ev_status._report_with_setup_order(folder, **thresholds, status=status)
    state = look["state"]
    in_grace = False
    if state == "current":
        memory.was_current, memory.waiting_since = True, None
    elif state == "nothing_stored" or _ev_status._cached_parts_changed(
            folder, look, (memory.last_current_look or {}).get("report")):
        memory.reset()
    elif state in ("missing", "behind", "unreadable") and memory.was_current:
        if memory.waiting_since is None:
            memory.waiting_since = now
        if now - memory.waiting_since < report_grace:
            in_grace = True
        elif state == "behind":
            look["state"] = "stale"
    return look, in_grace


def _incident_identity(incident: Mapping[str, Any]) -> str:
    """What makes two ranks' incidents "the same": the kind, the step and what it names (the
    layer, router, experts, parameters or modules), never the measured numbers or the logged
    scalars, which differ from rank to rank for the same fault. A packed finding, which a rank
    holds once for each kind (its first affected training note and its totals), is named by the
    rule it was checked against: the position policy for `packed_position_mismatch`, the target
    alignment for the other two; the microbatch it was first seen in and its counts are its
    numbers. A kind this function does not know is the same only when it is equal, but for its
    `scalars`."""
    kind, step = incident.get("kind"), incident.get("step")
    if kind == "moe_imbalance":
        parts: Any = [incident.get("layer"), incident.get("router"), sorted(incident.get("overloaded") or ()),
                      sorted(incident.get("dead") or ())]
        if incident.get("since_start"):
            parts.append(incident.get("reportable_step"))
    elif kind == "starved_experts":
        parts = sorted(([e.get("layer"), e.get("router"), e.get("expert")] for e in incident.get("experts") or ()), key=repr)
    elif kind in ("grad_spike", "update_spike"):
        parts = sorted(str(p.get("name")) for p in incident.get("parameters") or ())
    elif kind == "stalled_weights":
        parts = sorted(str(name) for name in incident.get("parameters") or ())
    elif kind in ("activation_spike", "activation_drift", "dead_activations"):
        parts = [[m.get("module"), m.get("stat")] for m in incident.get("modules") or ()]
    elif kind in _ev_common.ATTN_KINDS:
        parts = [incident.get("confirmed_step"), [m.get("module") for m in incident.get("modules") or ()]]
    elif kind == "routing_entropy_collapse":
        parts = [incident.get("confirmed_step"), [r.get("router") for r in incident.get("routers") or ()]]
    elif kind == "loss_weighting_mismatch":
        parts = [incident.get("name"), incident.get("objective"), incident.get("rank_reduction")]
    elif kind == "batch_plan_mismatch":
        parts = [incident.get("category"), incident.get("unit")]
    elif kind == "non_finite":
        parts = [list(incident.get("layers") or ()), list(incident.get("gradients") or ())]
        if isinstance(loss := incident.get("training_loss"), Mapping):
            parts.append(loss.get("name"))
    elif kind == "loss_scale_trouble":
        parts = [incident.get("reason")]
    elif kind == "replica_drift":
        parts = sorted(incident.get("parameters") or ())
        if incident.get("source") is not None:
            parts = [parts, incident.get("source"), incident.get("launch"), incident.get("group")]
    elif kind in (
        "repeated_steps", "resume_lr_change", "resume_data_mismatch", "resume_incomplete",
        "memory_growth", "memory_pressure", "allocator_retries",
    ):
        parts = []
    elif kind == "data_stalled":
        parts = [incident.get("reason")]
        if _stall_counts(incident):
            parts.append("mixed")
    elif kind == "epoch_order_repeated":
        parts = [incident.get("epoch")]
    elif kind == "loss_mask_empty":
        parts = [incident.get("scope"), incident.get("label_convention")]
    elif kind == "resume_config_mismatch":
        parts = []
    elif kind == "frozen_weights_changed":
        parts = [incident.get("since_step"), sorted(incident.get("parameters") or ())]
    elif kind == "reply_terminator_masked":
        parts = [incident.get("policy"), incident.get("boundary")]
    elif kind == "packed_position_mismatch":
        parts = [incident.get("position_policy")]
    elif kind in ("packed_first_token_supervised", "packed_padding_supervised"):
        parts = [incident.get("alignment")]
    elif kind == "hardware_errors":
        parts = sorted(incident.get("xid") or ())
    elif kind == "gpu_throttled":
        parts = sorted(str(r) for r in incident.get("reasons") or ())
    elif kind == "input_starvation":
        parts = [incident.get("rule")]
    else:
        parts = {k: v for k, v in incident.items() if k != "scalars"}
    return json.dumps([kind, step, parts], sort_keys=True, default=str)


def _without_scalars(incident: Mapping[str, Any]) -> dict[str, Any]:
    """Scalar context, the batch, and the rank and attempt an incident names are rank-local: each rank names itself, and
    its attempt by its own session start. None is a measured difference in the incident."""
    return {k: v for k, v in incident.items() if k not in ("scalars", "rank", "attempt") and
            not (k == "batch" and incident.get("kind") in _ev_common._BATCH_KINDS)}


def _same_below(left: Any, right: Any, ranks: tuple[int, int]) -> bool:
    """Whether two ranks' copies of one finding hold the same facts inside one of its top-level values, `ranks` being
    the rank of each copy. A key `attempt` or ending in `_attempt` is not compared: an attempt is numbered by the
    session start of the rank that ran it (a resume's change names the attempt it resumed in and the one it was
    compared with, a load the attempt its save was written in). A `rank` is the same when both name one rank, or when
    each names the rank whose finding it is (each rank's resume names itself, and the save it wrote itself); one that
    names another rank, such as the writer of a save one rank loaded, is compared. Where each copy's `rank` names its
    own rank, the `id` beside it is not compared either: each rank that records its save writes a sidecar of its own
    with an id of its own, and loads its own back; where both name one writer, the id is compared. Every other key is
    compared. The rule goes by key name, for every kind: a kind that put a measured value under a nested `rank`, an
    `id` beside such a `rank`, or a key ending in `_attempt` would not have it compared."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        own = left.get("rank") == ranks[0] and right.get("rank") == ranks[1]
        return all(
            (k in left and k in right and _same_below(left[k], right[k], ranks)) or (own and k in ("rank", "id"))
            for k in left.keys() | right.keys() if not (k == "attempt" or str(k).endswith("_attempt")))
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same_below(a, b, ranks) for a, b in zip(left, right))
    return left is right or left == right


def _numbers_differ(incident: Mapping[str, Any], other: Mapping[str, Any], ranks: tuple[int, int]) -> bool:
    """Whether the incidents of two ranks (`ranks`, in that order) differ in anything but what `_without_scalars`
    leaves out and the addresses `_same_below` does not compare."""
    left, right = _without_scalars(incident), _without_scalars(other)
    return left.keys() != right.keys() or not all(_same_below(left[k], right[k], ranks) for k in left)


def _empty_step_ranges(incident: Mapping[str, Any]) -> Iterable[tuple[int, int]]:
    ranges = incident.get("all_empty_step_ranges")
    if isinstance(ranges, list):
        for pair in ranges:
            if (isinstance(pair, list) and len(pair) == 2
                    and all(type(n) is int for n in pair) and pair[0] <= pair[1]):
                yield pair[0], pair[1]
    steps = incident.get("all_empty_steps")
    if isinstance(steps, list):
        for step in steps:
            if type(step) is int:
                yield step, step
    first = incident.get("first_all_empty_step")
    if type(first) is int:
        yield first, first
    step = incident.get("step")
    if type(step) is int and incident.get("all_microbatches_empty") is True and incident.get("coverage_complete") is True:
        yield step, step


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _intersect_ranges(left: list[tuple[int, int]], right: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Intersect two sorted, disjoint range lists without expanding their step IDs."""
    common = []
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if start <= end:
            common.append((start, end))
        if left[i][1] == end:
            i += 1
        if right[j][1] == end:
            j += 1
    return common


def _group_incidents(
    looks: Mapping[int, Mapping[str, Any]],
    judged: list[int],
    *,
    unknown_count: int = 0,
    status: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The incidents of the ranks whose reports are current, grouped across ranks.

    Incidents with the same identity are one group with the ranks that show it; those that
    differ in kind, step or what they name are separate groups, so an incident on one rank is
    listed with that rank alone. A group holds one incident, the first rank's, and says whether
    the other ranks' incidents differ from it in their numbers (`_numbers_differ`: not counting
    `scalars`, the rank and the attempts: the incident's logged context and its addresses are the
    first rank's). An incident whose named fields are not of the shape a judge writes (only a damaged or hand-altered
    report holds one) is the same as another only when the two are equal but for what each rank names of itself
    (`_without_scalars`: `scalars`, `rank`, `attempt`, and the batch of a batch kind), so the same such incident on
    two ranks is one group.
    """
    groups: dict[str, dict[str, Any]] = {}
    for number in judged:
        counted: set[str] = set()
        _ev_kinds.with_classes(i for i in looks[number]["report"]["incidents"] if isinstance(i, dict) and "kind" in i)
        for incident in looks[number]["report"]["incidents"]:
            if not isinstance(incident, dict) or "kind" not in incident:
                continue
            incident = _ev_common._checked_batch_incident(incident, number)
            try:
                identity = _incident_identity(incident)
            except (TypeError, AttributeError):
                identity = json.dumps([incident["kind"], incident.get("step"),
                                       _without_scalars(incident)], sort_keys=True, default=str)
            if identity in counted:
                continue
            counted.add(identity)
            group = groups.get(identity)
            if group is None:
                groups[identity] = {"kind": incident["kind"], "step": incident.get("step"), "ranks": [number],
                                    "incident_rank": number, "numbers_differ": False, "incident": incident,
                                    "members": [incident]}
            else:
                group["ranks"].append(number)
                group["members"].append(incident)
                if not group["numbers_differ"] and _numbers_differ(incident, group["incident"],
                                                                   (number, group["incident_rank"])):
                    group["numbers_differ"] = True
    order = {kind: i for i, kind in enumerate(_ev_kinds.SERVER_KINDS)}
    found = sorted(
        groups.values(),
        key=lambda g: (order.get(g["kind"], len(order)), g["step"] if isinstance(g["step"], int) else -1, g["ranks"][0]),
    )
    status_ws = (status.get("world_size") if isinstance(status, Mapping) else None)
    status_ws = status_ws if isinstance(status_ws, int) and not isinstance(status_ws, bool) and status_ws > 0 else None

    rank_empty_ranges: dict[int, list[tuple[int, int]]] = {}
    rank_lm_inc: dict[int, dict[str, Any]] = {}
    all_lm_ws: set[int] = set()
    for number in judged:
        for incident in looks[number]["report"]["incidents"]:
            if not isinstance(incident, dict) or incident.get("kind") != "loss_mask_empty":
                continue
            rank_lm_inc.setdefault(number, incident)
            ws = incident.get("world_size")
            if isinstance(ws, int) and not isinstance(ws, bool) and ws > 0:
                all_lm_ws.add(ws)
            rank_empty_ranges.setdefault(number, []).extend(_empty_step_ranges(incident))

    expected_lm = status_ws if status_ws is not None else (next(iter(all_lm_ws)) if len(all_lm_ws) == 1 else None)
    common: list[tuple[int, int]] = []
    if (
        unknown_count == 0
        and expected_lm is not None
        and len(judged) == expected_lm
        and len(rank_empty_ranges) == expected_lm
    ):
        common = _merge_ranges(rank_empty_ranges[judged[0]])
        for rank in judged[1:]:
            if not common:
                break
            common = _intersect_ranges(common, _merge_ranges(rank_empty_ranges[rank]))

    if common:
        first_full = common[0][0]
        history = empty_step_fields(common)
        history["through_step"] = common[-1][1]
        history["steps_affected"] = sum(end - start + 1 for start, end in common)
        all_ranks_sorted = sorted(judged)
        matched_group: dict[str, Any] | None = None
        for g in found:
            if (
                g["kind"] == "loss_mask_empty"
                and g["step"] == first_full
                and all(
                    m.get("all_microbatches_empty") is True and m.get("coverage_complete") is True
                    for m in g["members"]
                )
            ):
                matched_group = g
                break
        if matched_group is not None:
            if len(matched_group["ranks"]) < len(all_ranks_sorted):
                matched_group["numbers_differ"] = True
            matched_group["ranks"] = all_ranks_sorted
            matched_group["incident"] = {
                **{k: v for k, v in matched_group["incident"].items() if k != "all_empty_step_ranges"},
                "entire_update_empty": True,
                "scope": "update",
                "ranks_covered": expected_lm,
                "all_microbatches_empty": True,
                "coverage_complete": True,
                **history,
            }
        else:
            first_rank = all_ranks_sorted[0]
            base_inc = rank_lm_inc[first_rank]
            convs = {
                rank_lm_inc[r].get("label_convention")
                for r in all_ranks_sorted
                if isinstance(rank_lm_inc[r].get("label_convention"), str) and rank_lm_inc[r].get("label_convention")
            }
            synth: dict[str, Any] = {
                "kind": "loss_mask_empty",
                **_ev_kinds._class_key("loss_mask_empty"),
                "step": first_full,
                **history,
                "scope": "update",
                "coverage_complete": True,
                "all_microbatches_empty": True,
                "entire_update_empty": True,
                "ranks_covered": expected_lm,
                "world_size": expected_lm,
            }
            if len(convs) == 1:
                synth["label_convention"] = next(iter(convs))
            if base_inc.get("first_all_empty_step") == first_full and isinstance(base_inc.get("first_all_empty_microbatches"), list):
                synth["microbatches"] = base_inc["first_all_empty_microbatches"]
            found.append({
                "kind": "loss_mask_empty",
                "step": first_full,
                "ranks": all_ranks_sorted,
                "incident_rank": first_rank,
                "numbers_differ": True,
                "incident": synth,
                "members": [rank_lm_inc[r] for r in all_ranks_sorted],
            })
            found.sort(
                key=lambda g: (order.get(g["kind"], len(order)), g["step"] if isinstance(g["step"], int) else -1, g["ranks"][0])
            )

    out = []
    for index, group in enumerate(found):
        inc = group["incident"]
        out.append({
            "id": index, "kind": group["kind"], **_ev_kinds._class_key(group["kind"]), "step": group["step"],
            "ranks": group["ranks"], "rank_ranges": _ev_common._rank_ranges(group["ranks"]),
            "on_all_judged_ranks": len(group["ranks"]) == len(judged),
            "numbers_differ": group["numbers_differ"], "incident_rank": group["incident_rank"],
            "incident": inc,
        })
        if len(group["ranks"]) > 1 and group["kind"] in _ev_common._BATCH_KINDS:
            out[-1]["batches_by_rank"] = [
                member["batch"] for member in group["members"] if "batch" in member
            ]
    return out


_CROSS_RANK_NEEDS = {
    "duplicate_batches": "data (session.watch_loader) on every judged rank, at least two ranks, and the server's"
                         " progress status (watchdog.json)",
    "memory_imbalance": "system.cuda (system=True) on every judged rank, and at least two ranks",
    "replica_activation_mismatch": "replica_probe (replica_probe=True, with probe= and replica_group=) on every judged"
                                   " rank, and at least two ranks",
}
_DATA_KIND = "data_stalled"
_MEMORY_KIND = "memory_pressure"
CHECKED_LINE_KINDS = 6


def stated_kind_checks(report: Any) -> Mapping[str, Any] | None:
    """A server report's `kind_checks` when it gives every one of the server's kinds one of
    the three values, else None (a server older than the key wrote the report). The test
    `_report_evidence` applies before it takes them. A kind among the report's incidents is
    never `not_configured` (`checked_where_reported`)."""
    checks = report.get("kind_checks") if isinstance(report, Mapping) else None
    if isinstance(checks, Mapping) and all(
        isinstance(checks.get(kind), Mapping) and checks[kind].get("value") in _ev_kinds.KIND_CHECK_VALUES for kind in _ev_kinds.SERVER_KINDS
    ):
        incidents = report.get("incidents")
        return _ev_checks.checked_where_reported(checks, incidents if isinstance(incidents, (list, tuple)) else ())
    return None


def _worst_value(by_rank: Mapping[int, Mapping[str, Any]]) -> str:
    """The worst judged rank's value: `KIND_CHECK_VALUES` is in that order, best first."""
    return max((check["value"] for check in by_rank.values()), key=_ev_kinds.KIND_CHECK_VALUES.index)


def _ranks_by_value(by_rank: Mapping[int, Mapping[str, Any]]) -> dict[str, list[int]]:
    found: dict[str, list[int]] = {}
    for value in _ev_kinds.KIND_CHECK_VALUES:
        ranks = sorted(rank for rank, check in by_rank.items() if check["value"] == value)
        if ranks:
            found[value] = ranks
    return found


def _run_check(by_rank: Mapping[int, Mapping[str, Any]], needs: str) -> dict[str, Any]:
    """One kind for the run from its entry on each judged rank (rules 2 and 3 of
    docs/adr/sdk-evidence/run-kind-checks-rule.md)."""
    value = _worst_value(by_rank)
    ranks = _ranks_by_value(by_rank)
    stated = {rank: check.get("enough_history") for rank, check in by_rank.items()}
    short = sorted(rank for rank, enough in stated.items() if enough is False)
    silent = sorted(rank for rank, enough in stated.items() if not isinstance(enough, bool))
    warming = [rank for rank in short if by_rank[rank]["value"] == "checked"]
    not_stated = [rank for rank in silent if by_rank[rank]["value"] == "checked"]
    seen = [check["records"] for check in by_rank.values() if isinstance(check.get("records"), int)]
    needed = [check["records_needed"] for check in by_rank.values() if isinstance(check.get("records_needed"), int)]
    first_unavailable = next((by_rank[rank] for rank in ranks.get("unavailable", ())), None)
    return {
        "value": value,
        **({"enough_history": not short} if short or not silent else {}),
        **({"records": min(seen)} if len(seen) == len(by_rank) else {}),
        **({"records_needed": max(needed)} if len(needed) == len(by_rank) else {}),
        "needs": needs,
        **({"note": noted} if (noted := next((c["note"] for c in by_rank.values() if isinstance(c.get("note"), str)), None))
           and value == "checked" else {}),
        **({key: first_unavailable.get(key) for key in ("check", "reason")} if first_unavailable is not None else {}),
        **({"ranks": ranks} if len(ranks) > 1 else {}),
        **({"not_enough_history_ranks": warming} if warming else {}),
        **({"history_not_stated_ranks": not_stated} if not_stated else {}),
    }


def _run_parameters_not_judged(check: dict[str, Any], by_rank: Mapping[int, Mapping[str, Any]]) -> None:
    """The run's `stalled_weights` entry names the parameters some rank did not judge (rules
    contract, part 5): the sorted union of the ranks' `parameters_not_judged`, and
    `parameters_not_judged_by_rank` (rank, as a string, to its list) when the judged ranks' lists
    differ. A judged rank without the key judged every parameter it read: its list is empty, and
    it is in the map only through that difference, by its absence."""
    _run_names_not_judged(check, by_rank, "parameters_not_judged")


def _run_below_precision(check: dict[str, Any], by_rank: Mapping[int, Mapping[str, Any]]) -> None:
    """The run's `stalled_weights` entry shows the stalls some rank's entry shows under `below_precision` (the stalls of
    weights held as 16-bit floats, not incidents): `below_precision` with the `ranks` that show one, the earliest
    `step`, the `parameters` the ranks name (sorted, the first 20), the largest `count` of one rank, whether an
    optimizer that stepped holds them (`optimizer`), and the reason; and `below_precision_by_rank` (rank, as a string, to its own entry), so no rank's is lost."""
    held = {rank: dict(found["below_precision"]) for rank, found in sorted(by_rank.items())
            if isinstance(found, Mapping) and isinstance(found.get("below_precision"), Mapping)}
    if not held:
        return
    steps = [entry["step"] for entry in held.values() if isinstance(entry.get("step"), int)]
    counts = [entry["count"] for entry in held.values() if isinstance(entry.get("count"), int)]
    names = sorted({str(name) for entry in held.values() for name in entry.get("parameters") or ()})
    unknown = [rank for rank, entry in held.items()
               if not (isinstance(entry.get("optimizer"), Mapping) and entry["optimizer"].get("state") == "known")]
    optimizer = ({"state": "known"} if not unknown else
                 {"state": "unknown", "ranks": unknown,
                  "reason": (held[unknown[0]].get("optimizer") or {}).get("reason", "not recorded by this capture")})
    classed: dict[str, Any] = {}
    for entry in held.values():
        for name, step in (entry.get("classed_at") or {}).items() if isinstance(entry.get("classed_at"), Mapping) else ():
            classed.setdefault(str(name), step)
    check["below_precision"] = {
        "ranks": list(held), **({"step": min(steps)} if steps else {}), "parameters": names[:20],
        **({"count": max(counts)} if counts else {}), "optimizer": optimizer,
        **({"classed_at": dict(list(classed.items())[:20])} if classed else {}),
        "reason": next((entry["reason"] for entry in held.values() if isinstance(entry.get("reason"), str)),
                       _ev_weights.BELOW_PRECISION_REASON),
    }
    check["below_precision_by_rank"] = {str(rank): entry for rank, entry in held.items()}


def _run_names_not_judged(check: dict[str, Any], by_rank: Mapping[int, Mapping[str, Any]], key: str) -> None:
    """The run's entry names what some rank's entry names under `key` (`parameters_not_judged`, or
    an activation kind's `modules_not_judged`, EV-03): the sorted union, and `<key>_by_rank` (rank,
    as a string, to its list) when the judged ranks' lists differ, a rank without the key counting
    as an empty list."""
    lists = {rank: sorted({str(name) for name in found.get(key) or ()})
             for rank, found in by_rank.items() if isinstance(found, Mapping)}
    union = sorted({name for names in lists.values() for name in names})
    if not union:
        return
    check[key] = union
    if len({tuple(names) for names in lists.values()}) > 1:
        check[f"{key}_by_rank"] = {str(rank): names for rank, names in sorted(lists.items()) if names}


def _run_starting_state(check: dict[str, Any], by_rank: Mapping[int, Mapping[str, Any]]) -> None:
    """The run's `moe_imbalance` entry names the routers some rank's entry lists as still in their
    starting state (EV-03; rules contract, part 3): `starting_state`, one `{"router", "samples"}`
    for each router named, with the fewest samples any rank gives it, in the order the ranks name
    them, and `starting_state_by_rank` (rank, as a string, to its list) when the judged ranks'
    lists differ. `enough_history` is then false for the run, as it is for the rank. Not on an
    entry that is `unavailable`, as a rank's is not."""
    lists = {rank: [dict(item) for item in found.get("starting_state") or () if isinstance(item, Mapping)]
             for rank, found in by_rank.items() if isinstance(found, Mapping)}
    if not any(lists.values()) or check.get("value") == "unavailable":
        return
    merged: dict[str, dict[str, Any]] = {}
    for rank in sorted(lists):
        for item in lists[rank]:
            name = str(item.get("router"))
            held = merged.get(name)
            fewer = held is not None and _ev_thresholds._count(item.get("samples")) and (
                not _ev_thresholds._count(held.get("samples")) or item["samples"] < held["samples"])
            if held is None or fewer:
                merged[name] = {"router": item.get("router"), "samples": item.get("samples")}
    check["starting_state"] = list(merged.values())
    check["enough_history"] = False
    if len({json.dumps(items, sort_keys=True, default=str) for items in lists.values()}) > 1:
        check["starting_state_by_rank"] = {str(rank): items for rank, items in sorted(lists.items()) if items}


def _cross_rank_check(kind: str, brings: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """A kind that compares ranks, from what each judged rank brings to the comparison
    (rule 5 of docs/adr/sdk-evidence/run-kind-checks-rule.md): the worst rank gives the value, and one rank alone
    compares with nothing."""
    check = {key: value for key, value in _run_check(brings, _CROSS_RANK_NEEDS[kind]).items()
             if key not in ("records", "records_needed", "not_enough_history_ranks", "history_not_stated_ranks")}
    if check["value"] == "checked" and len(brings) < 2:
        check["value"] = "not_configured"
    check["enough_history"] = check["value"] == "checked"
    return {"value": check["value"], "enough_history": check["enough_history"],
            **{key: value for key, value in check.items() if key not in ("value", "enough_history")}}


def run_kind_checks(
    rank_checks: Mapping[int, Mapping[str, Any]],
    others: Mapping[str, Mapping[str, Any]],
    *,
    memory: Mapping[int, Any],
    status: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """`kind_checks` for a whole run, by the rule in docs/adr/sdk-evidence/run-kind-checks-rule.md.

    `rank_checks` is each judged rank's `kind_checks` from its server's report
    (`stated_kind_checks`; at least one rank), `others` the run's `other_kind_checks`,
    `memory` each judged rank's latest memory reading (`memory` in its report) and `status`
    the server's status or None.
    """
    checks: dict[str, dict[str, Any]] = {
        kind: _run_check({rank: found[kind] for rank, found in rank_checks.items()}, _ev_kinds.INPUT_NEEDS[_ev_kinds.KIND_INPUTS[kind]])
        for kind in _ev_kinds.SERVER_KINDS
    }
    if any(check["non_finite"].get("needs") == _ev_kinds.LOSS_NUMBER_NEEDS for check in rank_checks.values()):
        checks["non_finite"]["needs"] = _ev_kinds.LOSS_NUMBER_NEEDS
    _run_parameters_not_judged(checks[_ev_gradients.GRADS_NOT_READ_NAMED], {rank: found[_ev_gradients.GRADS_NOT_READ_NAMED] for rank, found in rank_checks.items()})
    _run_below_precision(checks["stalled_weights"], {rank: found["stalled_weights"] for rank, found in rank_checks.items()})
    for kind in (*_ev_activations.LAYERS_NOT_READ_KINDS, *_ev_common.ATTN_KINDS):
        _run_names_not_judged(checks[kind], {rank: found[kind] for rank, found in rank_checks.items()}, "modules_not_judged")
    for kind, key in (("starved_experts", "routers_not_judged"), ("moe_imbalance", "routers_not_judged"),
                      ("data_stalled", "reasons_not_judged")):
        _run_names_not_judged(checks[kind], {rank: found[kind] for rank, found in rank_checks.items()}, key)
    _run_starting_state(checks["moe_imbalance"], {rank: found["moe_imbalance"] for rank, found in rank_checks.items()})
    checks.update({kind: dict(check) for kind, check in others.items()})

    def brings(has: Any, kind: str) -> dict[int, dict[str, Any]]:
        found: dict[int, dict[str, Any]] = {}
        for rank, own in rank_checks.items():
            if has(rank):
                found[rank] = {"value": "checked", "enough_history": True}
            elif own[kind].get("value") == "unavailable":
                found[rank] = {"value": "unavailable", "enough_history": False,
                               "check": own[kind].get("check"), "reason": own[kind].get("reason")}
            else:
                found[rank] = {"value": "not_configured", "enough_history": False}
        return found

    def peak(rank: int) -> bool:
        reading = memory.get(rank)
        return isinstance(reading, Mapping) and _ev_checks._finite_number(reading.get("peak_allocated")) is not None

    checks["memory_imbalance"] = _cross_rank_check("memory_imbalance", brings(peak, _MEMORY_KIND))
    recorded = [rank for rank in rank_checks if rank_checks[rank][_DATA_KIND].get("records")]
    compared = _ranks_compared(status)
    if compared is None:
        duplicates = _cross_rank_check("duplicate_batches", brings(lambda rank: rank in recorded, _DATA_KIND))
        if duplicates["value"] == "checked":
            if status is None:
                duplicates = {**_ev_checks._unavailable({"check": "status", "reason": _ev_checks._NO_STATUS}, enough_history=False,
                                             needs=duplicates["needs"])}
            else:
                duplicates["note"] = ("the server compares the ranks whose stores it has read since it started, and"
                                      " its status names them only when it finds a duplicate")
    else:
        listed = set(compared) if len(set(compared)) >= 2 else set()
        duplicates = _cross_rank_check("duplicate_batches", brings(lambda rank: rank in listed, _DATA_KIND))
        missed = sorted(rank for rank in recorded if rank not in compared)
        if len(recorded) == 1 and not listed:
            duplicates["value"], duplicates["enough_history"] = "not_configured", False
            duplicates["note"] = _ev_common.NO_PEER_WORDS
        elif missed:
            duplicates["not_compared_ranks"] = missed
            many = len(missed) != 1
            duplicates["note"] = (
                f"rank{'s' if many else ''} {_ev_common._rank_ranges(missed, 8)} recorded data and {'are' if many else 'is'} not"
                " in the server's `ranks_compared`: the judge compares the ranks whose parts it has read since it started"
                " (none right after a restart), and only batches with a batch hash")
    unread = _ev_checks._cross_unread(status, "data_json")
    if unread:
        duplicates = _ev_checks._cross_unread_check("duplicate_batches", "data_json", duplicates, unread)
    if "duplicate_batches" in _ev_checks._status_kinds_not_read(status):
        duplicates = _ev_checks._unavailable(_ev_status._status_not_read(status)[0], enough_history=False,
                                             needs=duplicates["needs"])
    checks["duplicate_batches"] = duplicates
    probe = checks["replica_activation_mismatch"]
    checks["replica_activation_mismatch"] = {**probe, "needs": _CROSS_RANK_NEEDS["replica_activation_mismatch"]}
    return {kind: checks[kind] for kind in _ev_kinds.INCIDENT_CLASSES}


def _ranks_compared(status: Mapping[str, Any] | None) -> list[int] | None:
    """The ranks whose batch hashes the judge compared, from the server's status (`ranks_compared`,
    written whether or not a duplicate is found); None when the status does not say: none was
    read, or a server before the key wrote it."""
    found = status.get("ranks_compared") if isinstance(status, Mapping) else None
    if isinstance(found, list) and all(isinstance(rank, int) and not isinstance(rank, bool) for rank in found):
        return found
    return None


def _all_ranks_kind_checks(
    evidence: dict[str, Any],
    looks: Mapping[int, Mapping[str, Any]],
    status: Mapping[str, Any] | None,
    *,
    flight_recorder: bool,
    traincheck: bool,
) -> None:
    """Put what was checked into the all-ranks evidence: `kind_checks` for the run, or
    `kind_checks_not_stated` with why there is none, and on each judged rank's entry
    `kind_counts`, the count of its own report's kinds (the server's 27). With no rank judged and ranks judged up to
    their capture's stop (`judged_to_stop_ranks`), what those checked on the steps they stored (Dec 4, 2026)."""
    judged = evidence["judged_ranks"] or list(evidence.get("judged_to_stop_ranks") or ())
    stated = {n: found for n in judged if (found := stated_kind_checks(looks[n]["report"])) is not None}
    for entry in evidence["ranks"]:
        if entry["rank"] in stated:
            entry["kind_counts"] = {**(_ev_checks.checked_counts({"kind_checks": stated[entry["rank"]]}) or {}), "kinds": len(_ev_kinds.SERVER_KINDS)}
    silent = [n for n in judged if n not in stated]
    if not judged:
        evidence["kind_checks_not_stated"] = {
            "code": "no_judged_rank", "ranks": [],
            "detail": "no rank is judged, so nothing is said about what was checked",
        }
        return
    if silent:
        evidence["kind_checks_not_stated"] = {
            "code": "report_without_kind_checks", "ranks": silent,
            "detail": f"the report of rank{'s' if len(silent) != 1 else ''} {_ev_common._rank_ranges(silent, 8)} does not say what was"
                      " checked (`kind_checks`: an older tensorquill-server wrote it), so the kinds are not counted for"
                      " the run",
        }
        return
    others = _ev_checks.other_kind_checks(
        status=status, status_expected=True, not_checked=evidence.get("not_checked", ()),
        flight_recorder=flight_recorder, traincheck=traincheck,
    )
    evidence["kind_checks"] = run_kind_checks(
        stated, others, memory={n: looks[n]["report"].get("memory") for n in judged}, status=status)


_STATUS_INCIDENT_KINDS = ("job_stalled", "rank_silent", "duplicate_batches")


def _comparison_status(status, marks, counts, reports):
    """Keep the status's liveness, but withhold a comparison left behind by newer rank reports."""
    replica = (status or {}).get("replica")
    if not isinstance(replica, Mapping):
        return status
    if _ev_replica._covers_parts(replica, counts):
        if "training_parts" not in replica:
            return status
        if (marks.keys() == counts.keys() and replica.get("covers") == marks and all(
                _ev_status._comparison_covers_rank(replica, rank, at, counts[rank], reports[rank]) for rank, at in marks.items())):
            return status
    return _ev_status._without_comparison(status)


def _comparison_for_looks(status, looks):
    """The comparison must cover the complete run, even if a report displays only one rank."""
    reports = {str(n): look["report"] for n, look in looks.items()
               if look["state"] in ("current", _ev_status.CAPTURE_STOPPED_LOOK)}
    marks = {n: [r.get("attempt"), r.get("last_step")] for n, r in reports.items()}
    counts = {n: r.get("training_parts") for n, r in reports.items()}
    return _comparison_status(status, marks, counts, reports)


def _readable_incidents(rank: int, evidence: Mapping[str, Any]) -> Mapping[str, Any]:
    """A saved rank's evidence with ungroupable incidents counted once, before any use of their kinds."""
    incidents = evidence.get("incidents")
    if not isinstance(incidents, list):
        return evidence
    shapes = [shape for i in incidents if (shape := _ev_status._not_read_shape(i)) is not None]
    if not shapes:
        return evidence
    gap = _ev_status._incidents_not_read(shapes, f"rank {rank}'s saved evidence", rank=rank)
    return {**evidence, "incidents": [i for i in incidents if _ev_status._not_read_shape(i) is None],
            "not_checked": [*(evidence.get("not_checked") or ()), gap]}


def combine_rank_evidence(
    per_rank: Mapping[int, Mapping[str, Any]],
    *,
    status: Mapping[str, Any] | None = None,
    status_expected: bool = False,
    unknown_ranks: Mapping[int, str] | None = None,
    memory: Mapping[int, Any] | None = None,
    replica_records: Iterable[Mapping[str, Any]] | None = None,
    drift_tolerance: float = _ev_common.DRIFT_TOLERANCE,
    attempt_order: Mapping[tuple[str, Any], list[Any]] | None = None,
    stored_orders: Mapping[int, Sequence[int] | None] | None = None,
) -> dict[str, Any]:
    """The run-level part of the all-ranks view, built from one evidence per judged rank.

    The ranks' replica observations (SDK-22) are compared across ranks here. For local files,
    `replica_records` are every rank's records as written (all of them, not one rank's resolved
    ones), compared by `compare_replicas` with `drift_tolerance` and `attempt_order` (each rank's
    attempts oldest first, for a rank in several files). For a store, the server's result is
    taken from `status` (`replica` in `watchdog.json`), and `replica_not_stated` says when the
    status has none. Either way the result is under `replica`, its first incident from
    observations is a run incident, and `kind_checks`' `replica_drift` entry says what was
    compared (`replica_kind_check`). Records without an observation give no `replica` key.

    For the ranks `all_ranks_evidence` cannot read as a whole: a run of local `.jsonl` files
    (each rank judged by `build_evidence`, or read from its evidence file), and a store whose
    ranks are not all current (some judged from their reports, some from their parts). It
    applies the view's rules and no other: incidents grouped across ranks by
    `_incident_identity` (`incident_groups`), the run's own incidents apart (`run_incidents`:
    the server's status, read once, and `memory_imbalance` across ranks), what was checked by
    `run_kind_checks` (`kind_checks`, or `kind_checks_not_stated`), and `run_state` over all of
    it. `unknown_ranks` are the ranks with no evidence, with why: they are in no value. `compute_at_risk` sums the
    counted ranks' hours since their first incidents (`run_compute_at_risk`).

    `status` is the server's status for a store (`status_expected=True`); a local run has none,
    and then `duplicate_batches`, which only the judge beside a server compares, is `not_configured`.
    `memory` is each rank's latest memory reading where its evidence does not carry it (a
    server report's `memory`). An evidence may carry `last_step`, which the caller knows from
    the records or the report; the run's is `{"min", "max"}` over the judged ranks.

    A rank that the status shows to be judged by an earlier attempt (`_not_current_by_status`:
    marked `attempt_without_steps`, or shown at another attempt than its evidence's report) is
    moved to the unknown ranks, as `earlier_attempt` with why, and is in no value (L6).
    `stored_orders` is each rank's attempts oldest first as its store holds them (the
    `stored_order` of `read_server_report`): a rank whose status shows an attempt stored before
    the one its report judged keeps its place and its incidents, since that status is the older
    of the two. Without a rank's order it is moved as before.
    """
    return _combine_rank_evidence(
        per_rank, status=status, status_expected=status_expected, unknown_ranks=unknown_ranks, memory=memory,
        replica_records=replica_records, drift_tolerance=drift_tolerance, attempt_order=attempt_order,
        stored_orders=stored_orders)


def _combine_rank_evidence(per_rank, *, status, status_expected, unknown_ranks=None, memory=None,
                           replica_records=None, drift_tolerance=_ev_common.DRIFT_TOLERANCE,
                           attempt_order=None, stored_orders=None, comparison=None):
    """For a recomputed store, use the comparison validated before selecting ranks and replacing reports."""
    per_rank = {n: _readable_incidents(n, found) for n, found in per_rank.items()}
    unknown = dict(unknown_ranks or {})
    for rank, own in per_rank.items():
        loss = own.get("training_loss")
        if isinstance(loss, Mapping) and "first_non_finite" not in loss:
            unknown[rank] = "the report predates the training loss verdict"
    named = _ev_status.capture_stopped_in(status, [*per_rank, *unknown],
                               {n: found.get("run_end") for n, found in per_rank.items()})
    if status is not None:
        earlier = _ev_status._not_current_by_status(status, {
            n: _ev_records._whole_attempt((per_rank[n].get("detection") or {}).get("report_attempt")) for n in per_rank},
            stored_orders)
        for number, why in earlier.items():
            unknown[number] = f"{_ev_status.EARLIER_ATTEMPT}: {why}"
        per_rank = {n: found for n, found in per_rank.items() if n not in earlier}
    stopped = {n: stop for n, stop in named.items() if n in per_rank}
    for number in stopped:
        unknown[number] = f"{_ev_status.CAPTURE_STOPPED_LOOK}: {_ev_status.capture_stopped_words({number: stopped[number]})}"
    counted = sorted(per_rank)
    judged = [n for n in counted if n not in stopped]
    basis = judged or sorted(stopped)
    marks = {str(n): [d.get("report_attempt"), d.get("report_last_step")]
             for n, own in per_rank.items() if (d := own.get("detection")) and d.get("state") == "current"}
    counts = {str(n): (own.get("detection") or {}).get("report_training_parts") for n, own in per_rank.items()}
    original = status
    if comparison is not None:
        status = comparison
    elif not (per_rank and all("detection" not in own and own.get("replica") for own in per_rank.values())):
        status = _comparison_status(status, marks, counts, {str(n): own.get("detection") for n, own in per_rank.items()})
    run_incidents, unread = _ev_status._status_incidents(status)
    looks = {n: {"report": {"incidents": [dict(i) for i in per_rank[n].get("incidents") or ()
                                          if isinstance(i, Mapping) and not (status is not None and i.get("kind") in _STATUS_INCIDENT_KINDS)]}}
             for n in counted}
    groups = _group_incidents(looks, counted, unknown_count=len(unknown), status=status)
    readings = {n: (memory or {}).get(n, per_rank[n].get("memory")) for n in judged}
    imbalance = _ev_system.detect_memory_imbalance(readings)
    if imbalance is not None:
        run_incidents.append(imbalance)
    _ev_kinds.with_classes(run_incidents)
    own = {n: [item for item in per_rank[n].get("not_checked") or () if item not in unread] for n in counted}
    not_checked = [*unread, *(dict(item) for n in counted for item in own[n] if isinstance(item, Mapping))]
    steps = [s for n in basis if isinstance(s := per_rank[n].get("last_step"), int) and not isinstance(s, bool)]
    by_thresholds = _ev_thresholds._thresholds_by_rank({n: _ev_thresholds._judged_thresholds(per_rank[n]) for n in basis})
    differing = len(by_thresholds) > 1
    combined: dict[str, Any] = {
        "rank_count": len(set(judged) | set(unknown)),
        "judged_ranks": judged,
        "unknown_ranks": sorted(unknown),
        **({"capture_stopped_ranks": sorted(named),
            "capture_stopped": {str(n): dict(stop) for n, stop in named.items()}} if named else {}),
        **({"judged_to_stop_ranks": sorted(stopped),
            "judged_to_stop": {str(n): {"through_step": per_rank[n].get("last_step"),
                                        "incidents": sum(1 for group in groups if n in group["ranks"]),
                                        **_ev_status._kinds_judged(stated_kind_checks(per_rank[n]))}
                               for n in sorted(stopped)}} if stopped else {}),
        "ranks_with_incidents": sorted({n for group in groups for n in group["ranks"]}),
        "last_step": {"min": min(steps), "max": max(steps)} if steps else None,
        **({"thresholds": by_thresholds[0]["thresholds"]}
           if by_thresholds and (differing or _ev_thresholds._off_default(by_thresholds[0]["thresholds"])) else {}),
        **({"thresholds_by_rank": by_thresholds} if differing else {}),
        "incident_groups": groups,
        "run_incidents": run_incidents,
        "compute_at_risk": _ev_common.run_compute_at_risk({n: per_rank[n] for n in counted}, unknown,
                                               observations=_ev_kinds.no_compute_at_risk_kinds()),
        **({"stopped_stacks": stacks} if (stacks := _ev_liveness.group_stopped_stacks(status)) else {}),
        **({"head_trends_by_rank": heads} if (heads := _head_trends_by_rank(
            {n: per_rank[n].get("head_trends") for n in judged})) else {}),
        **({"skipped_updates_by_rank": skips} if (skips := _skipped_updates_by_rank(
            {n: per_rank[n].get("skipped_updates") for n in judged})) else {}),
        **({"checkpoint_tensors_by_rank": blocks} if (blocks := _ev_checks._checkpoint_tensors_by_rank(
            {n: per_rank[n].get("checkpoint_tensors") for n in judged})) else {}),
        **_rank_blocks({n: per_rank[n] for n in judged}),
        **({"expert_load": group} if (group := _ev_moe._group_load(
            {n: per_rank[n].get("expert_load") for n in judged}, set(counted) | set(unknown),
            (status or {}).get("world_size"), {n: per_rank[n].get("moe_source") for n in judged})) else {}),
        **({"not_checked_by_rank": unchecked} if (unchecked := _not_checked_by_rank(own)) else {}),
        **({"not_checked": [dict(item) for item in unread]} if unread else {}),
        **({"watchdog": {**{k: status[k] for k in (
            "summary", "written_at_ms", "world_size", "pauses", "recommended_silent_seconds",
            "silent_floor_seconds", "critical_seconds",
        ) if k in status}, **said}} if (said := _ev_status._dropped_rows_said(status)) else {}),
    }
    if "gradient_boundary_by_rank" in combined:
        owner = per_rank[judged[0]].get("run_id")
        if owner and all(per_rank[n].get("run_id") == owner for n in judged):
            combined["run_id"] = owner
        else:
            del combined["gradient_boundary_by_rank"]
    stated = {n: found for n in basis if (found := stated_kind_checks(per_rank[n])) is not None}
    silent = [n for n in basis if n not in stated]
    if not basis:
        combined["kind_checks_not_stated"] = {"code": "no_judged_rank", "ranks": [],
                                              "detail": "no rank is judged, so nothing is said about what was checked"}
    elif silent:
        combined["kind_checks_not_stated"] = {
            "code": "report_without_kind_checks", "ranks": silent,
            "detail": f"the evidence of rank{'s' if len(silent) != 1 else ''} {_ev_common._rank_ranges(silent, 8)} does not say what"
                      " was checked (`kind_checks`: an older version wrote it), so the kinds are not counted for the run",
        }
    else:
        others = _ev_checks.other_kind_checks(status=status, status_expected=status_expected, not_checked=not_checked,
                                   flight_recorder=False, traincheck=False)
        checks = run_kind_checks(stated, others, memory=readings, status=status)
        if status is not original:
            # A withheld comparison cannot supply coverage, but each rank still knows its unread columns.
            for column, kind in _ev_checks.CROSS_RANK_COLUMNS.items():
                gaps = {}
                for n in basis:
                    for gap in own[n]:
                        if (not isinstance(gap, Mapping) or gap.get("check") != _ev_checks.COLUMNS_NOT_READ_CHECK
                                or gap.get("column") != column):
                            continue
                        if column == "data_json" and gap.get("replaced_records"):
                            if gap["replaced_records"] == gap.get("records"):
                                continue
                            gap = {}  # The span includes replaced batches, so only the rank is known.
                        gaps[n] = gap
                if gaps:
                    checks[kind] = _ev_checks._cross_unread_check(kind, column, checks[kind], gaps)
        if status is None and not status_expected:
            checks["duplicate_batches"] = {"value": "not_configured", "enough_history": False,
                                           "needs": _CROSS_RANK_NEEDS["duplicate_batches"]}
        combined["kind_checks"] = checks
        _ev_checks._cross_unread_not_checked({"duplicate_batches": checks["duplicate_batches"]}, not_checked)
    replica_records = None if replica_records is None else list(replica_records)
    batch_plan = None
    if replica_records is not None:
        listed = [dict(r) for r in replica_records]
        if any("loss_weighting" in r for r in listed):
            training, _ = _ev_records.set_apart_scalars(listed)
            resolved = _ev_records.resolve_attempts(training, order=attempt_order)
            sources = {rank: (0, []) for rank in set(per_rank) | set(unknown)}
            for packet in _ev_loss.distributed(resolved):
                if packet["rank"] in per_rank:
                    sources[packet["rank"]][1].append(packet)
            aligned = _ev_loss.Alignment().update(sources)
            _fold_weighting(combined, _ev_checks.weighting_report(aligned), not_checked)
        if any(_ev_batch_ranks.carries(r) for r in listed):
            training, _ = _ev_records.set_apart_scalars(_ev_records.in_attempt_order(listed, attempt_order or {}))
            held = _ev_batch_ranks.of_records(training, _ev_records.resolve_attempts(training, order=attempt_order))
            for rank, batches in held.items():
                batches.end = per_rank.get(rank, {}).get("run_end")
            over = {n for n, own in per_rank.items() if _ev_batch.verified_end(own.get("run_end"), None, None)} | set(named)
            batch_plan = _ev_batch_ranks.BatchRanks().update(
                {rank: (0, held.get(rank) if rank in per_rank else None) for rank in set(per_rank) | set(unknown)}, over)
        if any(_ev_replica._observation(r) is not None for r in listed):
            result, details = _ev_replica._replica_judged(listed, drift_tolerance, attempt_order)
            _ev_replica._fold_replica(combined, _ev_replica._replica_object(result, drift_tolerance), None, run_incidents, not_checked, details)
    else:
        if status is original:
            _ev_replica._fold_replica(combined, *_ev_replica._replica_from_status(status), run_incidents, not_checked)
        current = marks if len(marks) == len(per_rank) else {}
        _stored_weighting(combined, current, not_checked)
        batch_plan = _stored_batch_plan(combined, current)
    _fold_batch_plan(combined, batch_plan, not_checked)
    _ev_checks._cross_unread_not_checked({"replica_drift": (combined.get("kind_checks") or {}).get("replica_drift")}, not_checked)
    if replica_records is not None:
        _fold_activation(combined, activation_across_ranks(replica_records, attempt_order=attempt_order), run_incidents,
                         not_checked)
    else:
        found = status.get("replica") if isinstance(status, Mapping) else None
        _fold_activation(combined, found.get("probe") if isinstance(found, Mapping) else None, run_incidents, not_checked,
                         replica=found)
    _ev_kinds.with_classes(run_incidents)
    incidents = [group["incident"] for group in groups] + run_incidents
    combined["run_state"] = _ev_status.run_state(
        incidents=incidents, steps_judged=bool(steps) or bool(stopped),
        status=status, status_age=_ev_status._status_age(status), not_checked=not_checked, unknown_ranks=unknown,
        judged_ranks=judged, status_expected=status_expected,
        judged_attempts={n: _ev_records._whole_attempt((per_rank[n].get("detection") or {}).get("report_attempt")) for n in judged},
        stopped_here={n: stop for n in counted if (stop := _ev_status._ended_stop(n, per_rank[n].get("run_end"))) is not None},
        judged_to_stop=combined.get("judged_to_stop"), stored_orders=stored_orders,
    )
    if status is not original:
        if replica_records is None:
            _ev_replica._remake_note(combined, original["replica"], shown=False)
        _ev_status._comparison_pending(combined["run_state"], original)
    return combined



def _stored_weighting(evidence, marks, not_checked):
    """The judge's comparison of the loss weighting across ranks, taken out of the view's `replica` whether or not every
    rank is current, and folded into the view, its incidents without the keys the judge adds for a reader (`sentence`,
    `proven`, `guidance`), when it covers just the reports the view is made of."""
    replica = evidence.get("replica", {})
    result = replica.pop("loss_weighting", None)
    made = replica.get("made_with")
    if (not isinstance(result, dict) or not marks or replica.get("covers") != marks
            or any(replica.get(key) for key in ("waiting", "not_made", "remake_pending"))
            or not isinstance(made, Mapping) or made.get("loss_weighting") != 1):
        return
    complete, missing = result.get("compared"), result.get("missing")
    last, check = result.get("last"), result.get("check")
    gaps, hits = result.get("not_checked"), result.get("incidents")
    if (type(complete) is not int or type(missing) is not int or min(complete, missing) < 0
            or not isinstance(last, dict) or not isinstance(check, dict) or check.get("records") != complete
            or check.get("value") != ("unavailable" if missing else "checked")
            or not isinstance(gaps, list) or not all(isinstance(g, dict) and g.get("check") == "loss_weighting"
                                                   and type(g.get("records")) is int for g in gaps)
            or sum(g["records"] for g in gaps) != missing or not isinstance(hits, list)
            or len(hits) > min(complete, 1) or not all(isinstance(h, dict) and h.get("kind") == _ev_loss.KIND for h in hits)):
        return
    rows = evidence.get("not_checked_by_rank", evidence.get("ranks", []))
    if not missing:
        pending = {str(row["rank"]): gap.get("records") for row in rows for gap in row.get("not_checked", ())
                   if gap.get("check") == _ev_loss.PENDING}
        if (not complete or last.get("ranks") != sorted(map(int, marks))
                or pending != dict.fromkeys(marks, complete)):
            return
    result["incidents"] = [{k: v for k, v in hit.items() if k not in ("sentence", "proven", "guidance")} for hit in hits]
    _fold_weighting(evidence, result, not_checked)


def _fold_weighting(evidence, result, not_checked):
    if not result:
        return
    evidence["loss_weighting"] = {key: result[key] for key in ("compared", "missing", "last")}
    evidence["run_incidents"].extend(copy.deepcopy(result["incidents"]))
    checks = evidence.get("kind_checks", {})
    gaps = result["not_checked"]
    if gaps:
        not_checked.extend(gaps)
        if "ranks" not in evidence:
            evidence.setdefault("not_checked", []).extend(gaps)
    else:
        not_checked[:] = [item for item in not_checked if item["check"] != _ev_loss.PENDING]
        for row in evidence.get("not_checked_by_rank", []) + evidence.get("ranks", []):
            if "not_checked" in row:
                row["not_checked"] = [item for item in row["not_checked"] if item["check"] != _ev_loss.PENDING]
                if not row["not_checked"]:
                    del row["not_checked"]
        if "not_checked_by_rank" in evidence:
            remaining = [row for row in evidence["not_checked_by_rank"] if row.get("not_checked")]
            if remaining:
                evidence["not_checked_by_rank"] = remaining
            else:
                del evidence["not_checked_by_rank"]
    if _ev_loss.KIND in checks:
        other = next((item for row in evidence.get("not_checked_by_rank", []) + evidence.get("ranks", [])
                      for item in row.get("not_checked", ()) if item.get("check") != _ev_loss.PENDING
                      and _ev_loss.KIND in item.get("kinds", ())), None)
        check = dict(result["check"])
        if other:
            check.update(value="unavailable", check=other["check"], reason=other["reason"])
        checks[_ev_loss.KIND] = check


def _stored_batch_plan(evidence: dict[str, Any], marks: Mapping[str, Any]) -> dict[str, Any] | None:
    """The judge's comparison of the batch plan across ranks, taken out of the view's `replica`, when it covers just the
    reports the view is made of; else None."""
    replica = evidence.get("replica") or {}
    found, made = replica.pop("batch_plan", None), replica.get("made_with")
    if (not marks or replica.get("covers") != marks or not isinstance(made, Mapping) or made.get("batch_plan") != 1
            or any(replica.get(key) for key in ("waiting", "not_made", "remake_pending"))):
        return None
    return _ev_batch_ranks.stored(found)


def _fold_batch_plan(evidence: dict[str, Any], result: Mapping[str, Any] | None, not_checked: list[dict[str, Any]]) -> None:
    """Put the batch plan across ranks into an all-ranks evidence: the comparison under `batch_plan`, its incidents among
    the run's, and one kind check whose `categories` are the worst of the ranks' own and the job's. The job's comparison
    settles the `units` a rank leaves waiting for the others; without it they stay pending."""
    blocks = {row["rank"]: row["batch_plan"]["categories"] for row in evidence.get("batch_plan_by_rank", ())
              if isinstance(row["batch_plan"].get("categories"), Mapping)}
    if result is not None:
        evidence["batch_plan"] = {key: copy.deepcopy(result[key]) for key in ("scope", "launches", "launches_omitted", "categories")
                                  if key in result}
        evidence["run_incidents"].extend(copy.deepcopy(result["incidents"]))
        not_checked.extend(result["not_checked"])
        if result["not_checked"] and "ranks" not in evidence:
            evidence.setdefault("not_checked", []).extend(result["not_checked"])
    checks = evidence.get("kind_checks") or {}
    if _ev_batch.KIND not in checks or not (blocks or result):
        return
    states: dict[str, list[str]] = {category: [] for category in _ev_batch.CATEGORIES}
    waiting = []
    for rank, categories in sorted(blocks.items()):
        for category in _ev_batch.CATEGORIES:
            found = categories.get(category)
            state = found.get("state") if isinstance(found, Mapping) else None
            if state not in _ev_batch_ranks.SEVERITY:
                continue
            if state == "pending" and found.get("waits_for") == _ev_batch.RANKS_MISSING and result is not None:
                continue
            states[category].append(state)
            if state == "pending" and rank not in waiting:
                waiting.append(rank)
    across = result["categories"] if result is not None else {}
    for category, found in across.items():
        states[category].append(found["state"])
    merged = {category: _ev_batch_ranks.worst(held) for category, held in states.items()}
    pending = [category for category, state in merged.items() if state == "pending"]
    short = bool(waiting) or any(found["state"] == "pending" for found in across.values())
    check = {key: value for key, value in checks[_ev_batch.KIND].items() if key != "not_enough_history_ranks"}
    if not short and isinstance(check.get("records"), int):
        check["records_needed"] = 1
    check.update(enough_history=not short, categories=merged, **({"pending": pending} if pending else {}),
                 **({"not_enough_history_ranks": waiting} if waiting else {}))
    if result is not None and result["not_checked"] and check["value"] != "unavailable":
        check.update(value="unavailable", check=result["not_checked"][0]["check"], reason=result["not_checked"][0]["reason"])
    checks[_ev_batch.KIND] = check


def activation_across_ranks(
    records: Iterable[Mapping[str, Any]], *, attempt_order: Mapping[tuple[str, Any], list[Any]] | None = None,
) -> dict[str, Any] | None:
    """The ranks' activations compared (`activation_compare.compare_probes`) from a run's local rank files, as the
    judge puts it under the status's `replica.probe`; None when no record holds a `replica_probe`. `records` are every
    rank's records as written, in the order `compare_replicas` takes (`attempt_order` as there)."""
    from . import activation_compare as _ac

    listed = [dict(r) for r in records]
    if not any(isinstance(r.get("replica_probe"), Mapping) for r in listed):
        return None
    if attempt_order:
        listed = _ev_records.in_attempt_order(listed, attempt_order)
    return _ac.bounded(_ac.compare_probes(listed))


def _fold_activation(
    evidence: dict[str, Any], found: Any, run_incidents: list[dict[str, Any]], not_checked: list[dict[str, Any]],
    *, replica: Any = None,
) -> None:
    """Put the ranks' activations compared into an all-ranks evidence: the result under `activation_across_ranks`
    (taken out of `replica`, where the status carries it), its first incident among `run_incidents`, and the run's
    `replica_activation_mismatch` entry of `kind_checks` (`activation_compare.kind_check`) with its `not_checked`
    entry when it is unavailable. `replica` is the status's `replica` object: where some rank's extra_json could
    not be read (`columns_not_read`) the kind is unavailable with that reason, and the differences the judge withheld
    for it (`not_raised`) are said, bounded (`activation_compare.not_raised_words`), in the reason, the
    `not_checked` entry and `activation_not_raised`. A rank's own report that names the kind not checked (its
    extra_json not read) leaves it unavailable, as it is."""
    from . import activation_compare as _ac

    kind = _ac.KIND
    if isinstance(evidence.get("replica"), dict):
        evidence["replica"].pop("probe", None)
    if isinstance(found, Mapping):
        evidence["activation_across_ranks"] = dict(found)
        first = _ac.first_incident(found)
        if first is not None:
            run_incidents.append(first)
    checks = evidence.get("kind_checks")
    if not isinstance(checks, dict) or not isinstance(checks.get(kind), Mapping):
        return
    needs = _CROSS_RANK_NEEDS[kind]
    named = _ev_checks._kinds_not_checked([item for entry in evidence.get("ranks") or () if isinstance(entry, Mapping)
                                for item in entry.get("not_checked") or () if isinstance(item, Mapping)])
    if kind in named and checks[kind].get("value") != "unavailable":
        checks[kind] = {"value": "unavailable", "enough_history": False, "needs": needs,
                        "check": named[kind].get("check"), "reason": named[kind].get("reason")}
    own = checks[kind].get("value") == "unavailable"
    check, gap = (dict(checks[kind]), None) if own else _ac.kind_check(found, needs)
    unread = _ev_checks._cross_unread({"replica": replica}, "extra_json") if isinstance(replica, Mapping) else {}
    if unread and isinstance(found, Mapping):
        check = _ev_checks._cross_unread_check(kind, "extra_json", check, unread)
        withheld = _ac.not_raised_words(found)
        if withheld:
            check["not_raised"] = [dict(e) for e in found["not_raised"] if isinstance(e, Mapping)]
            if isinstance(found.get("not_raised_steps"), Mapping):
                check["not_raised_steps"] = dict(found["not_raised_steps"])
            check["reason"] += "; " + withheld
            evidence["activation_not_raised"] = withheld
        gap = {"check": _ev_checks.COLUMNS_NOT_READ_CHECK, "column": "extra_json", "kinds": [kind],
               "ranks": list(check["not_read_ranks"]), "reason": check.get("reason")}
    checks[kind] = check
    if gap is not None:
        not_checked.append(gap)


def _activation_line(evidence: Mapping[str, Any]) -> str | None:
    from . import activation_compare as _ac

    return _ac.line(evidence.get("activation_across_ranks"), (evidence.get("kind_checks") or {}).get(_ac.KIND))


def _head_trends_by_rank(found: Mapping[int, Any]) -> list[dict[str, Any]]:
    """The probe's head numbers of each judged rank (`head_logit_trends`, with
    `overflow_positions`), for the all-ranks view's `head_trends_by_rank` (L20): one entry per
    rank whose evidence or report has them, `{"rank", "head_trends"}`, by rank. Each rank's are
    its own: a run's ranks probe their own batches, so they are not added up or compared. Not
    under `head_trends`, which one rank's evidence has and a reader of it takes as one rank's."""
    return [{"rank": number, "head_trends": dict(trends)} for number, trends in sorted(found.items())
            if isinstance(trends, Mapping) and trends]


def _skipped_updates_by_rank(found: Mapping[int, Any]) -> list[dict[str, Any]]:
    """Each judged rank's `skipped_updates` (STEP_AND_EVIDENCE_CONTRACT.md, section 1), for the
    all-ranks view's `skipped_updates_by_rank`: `{"rank", "skipped_updates"}` for each rank whose
    evidence or report has the key, by rank, unchanged. Not added up: each rank's skips are its
    own, and a rank without the key has a capture written before it."""
    return [{"rank": number, "skipped_updates": dict(skips)} for number, skips in sorted(found.items())
            if isinstance(skips, Mapping)]


#: The blocks of one rank's evidence or report that say how its observations were made, or what
#: they measured, carried into the all-ranks view as `<block>_by_rank` (WAVE_AF_CONTRACT.md,
#: section 2, EV-04): each rank's are its own, so they are not added up or merged. `expert_load` has a group entry
#: of its own beside, the ranks' counts pooled where they are comparable (`_ev_moe._group_load`).
RANK_BLOCKS = ("gradient_boundary", "passes", "expert_parameters", "retention", "training_diagnostics", "integrity", "numerical_health", "moe_source", *_ev_trends.MEASUREMENT_BLOCKS, "microbatches", "training_loss", "loss_weighting",
               "batch_plan")


def _rank_blocks(found: Mapping[int, Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """`{"<block>_by_rank": [{"rank", "<block>"}, ...]}` for each of `RANK_BLOCKS` that some judged
    rank's evidence or report in `found` has, by rank, each block copied unchanged, as
    `skipped_updates_by_rank` carries its key (EV-04). No key for a block no rank has, so a view
    whose ranks have none is what it was."""
    blocks: dict[str, list[dict[str, Any]]] = {}
    for key in RANK_BLOCKS:
        if key == "gradient_boundary":
            from . import evidence_gradient_boundary as _boundary

            entries = [{"rank": number, key: copy.deepcopy(proof)} for number, own in sorted(found.items())
                       if "gradient_boundary" in own and own.get("rank") == number and (proof := _boundary.rank_block(own))]
        else:
            entries = [{"rank": number, key: copy.deepcopy(dict(block))} for number, own in sorted(found.items())
                       if isinstance(own, Mapping) and isinstance(block := own.get(key), Mapping) and block]
        if entries:
            blocks[f"{key}_by_rank"] = entries
    return blocks


def _not_checked_by_rank(found: Mapping[int, Any]) -> list[dict[str, Any]]:
    """Each counted rank's own `not_checked` entries, for the all-ranks view built from one evidence
    per rank (`combine_rank_evidence`), which has no `ranks` list to put them on (EV-02):
    `{"rank", "not_checked"}` for each rank that lists any, by rank, its entries unchanged. The
    view a store's reports give keeps them on each rank's entry of `ranks`, as before. A rank
    whose capture stopped is counted: it keeps what its stored steps were not checked for, as
    it keeps its incidents, in both views, and the run state counts them in both."""
    return [{"rank": number, "not_checked": [dict(item) for item in items if isinstance(item, Mapping)]}
            for number, items in sorted(found.items())
            if isinstance(items, (list, tuple)) and any(isinstance(item, Mapping) for item in items)]


def _all_ranks_reported(evidence: Mapping[str, Any]) -> dict[Any, set[int]]:
    """The ranks that show an incident of each kind, from the incident groups."""
    found: dict[Any, set[int]] = {}
    for group in evidence.get("incident_groups") or ():
        if isinstance(group, Mapping):
            found.setdefault(group.get("kind"), set()).update(group.get("ranks") or ())
    return found


def _some(parts: list[str]) -> str:
    """The first `CHECKED_LINE_KINDS` of them, and a count of the rest."""
    rest = len(parts) - CHECKED_LINE_KINDS
    return ", ".join(parts[:CHECKED_LINE_KINDS]) + (f", and {rest} more" if rest > 0 else "")


def _on_ranks(ranks: Iterable[int]) -> str:
    ranks = list(ranks)
    return f"on rank{'s' if len(ranks) != 1 else ''} {_ev_common._rank_ranges(ranks, 4)}"


def all_ranks_checked_line(evidence: Mapping[str, Any]) -> str | None:
    """The all-ranks summary's count line, or the line that says why there is no count; None
    for evidence that says neither (an older version wrote it).

    `6 of 44 kinds checked on the 3 judged ranks of 4 (rank 3 not judged, so not counted), 1 of
    them without enough history yet (grad_spike 5 of 13 records on rank 2), 38 not configured,
    1 of them checked on some ranks only (stalled_weights on rank 0)`. A kind is counted as checked only when every judged rank
    checked it; ranks are named wherever the judged ranks differ, and the ranks that are not
    judged are named as not counted. A kind checked on some ranks only says so when those
    ranks are still short of history."""
    counts = _ev_checks.checked_counts(evidence)
    if counts is None:
        missing = evidence.get("kind_checks_not_stated")
        if isinstance(missing, Mapping) and missing.get("code") != "no_judged_rank":
            return f"What was checked is not stated: {missing.get('detail')}."
        return None
    checks, reported = evidence["kind_checks"], _all_ranks_reported(evidence)
    judged, unknown = list(evidence.get("judged_ranks") or ()), list(evidence.get("unknown_ranks") or ())
    stopped = evidence.get("capture_stopped") if isinstance(evidence.get("capture_stopped"), Mapping) else {}
    if unknown:
        others = [n for n in unknown if str(n) not in stopped]
        why = [*([f"rank{'s' if len(others) != 1 else ''} {_ev_common._rank_ranges(others, 4)} not judged"] if others else []),
               *([f"rank{'s' if len(stopped) != 1 else ''} {_ev_common._rank_ranges(sorted(int(n) for n in stopped), 4)} unknown since"
                  f" {'its capture' if len(stopped) == 1 else 'their capture'} stopped"] if stopped else [])]
        to_stop = list(evidence.get("judged_to_stop_ranks") or ())
        if not judged and to_stop:
            where = (f"on the steps stored before the capture stopped, on rank{'s' if len(to_stop) != 1 else ''}"
                     f" {_ev_common._rank_ranges(to_stop, 4)} of {len(unknown)}")
        else:
            where = (f"on the {len(judged)} judged rank{'s' if len(judged) != 1 else ''} of {len(judged) + len(unknown)}"
                     f" ({'; '.join(why)}, so not counted)")
    else:
        where = "on the only rank" if len(judged) == 1 else "on both ranks" if len(judged) == 2 else f"on all {len(judged)} ranks"
    line = f"{counts['checked']} of {counts['kinds']} kinds checked {where}"

    def differing(kind: str, value: str) -> str:
        ranks = (checks[kind].get("ranks") or {}).get(value)
        return f"{kind} {_on_ranks(ranks)}" if ranks else kind

    if counts["not_enough_history"]:
        each = []
        for at, kind in enumerate(counts["not_enough_history_kinds"]):
            seen, needed = checks[kind].get("records"), checks[kind].get("records_needed")
            said = f"{kind} {seen} of {needed}" if seen is not None and needed is not None else kind
            if at == 0 and " of " in said:
                said += " records"
            short = checks[kind].get("not_enough_history_ranks") or ()
            if short and len(short) < len(judged):
                said += f" {_on_ranks(short)}"
            each.append(said + (" but reported by a faster rule" if reported.get(kind, set()) & set(short) else ""))
        line += f", {counts['not_enough_history']} of them without enough history yet ({_some(each)})"
    if counts["history_not_stated"]:
        line += (f", {counts['history_not_stated']} of them with no word on their history on some rank (an older"
                 " tensorquill-server wrote its report)")
    line += f", {counts['not_configured']} not configured"
    partly = [kind for kind in _ev_kinds.INCIDENT_CLASSES if isinstance(checks.get(kind), Mapping)
              and checks[kind].get("value") == "not_configured" and (checks[kind].get("ranks") or {}).get("checked")]
    if partly:
        each = []
        for kind in partly:
            there = checks[kind]["ranks"]["checked"]
            short = checks[kind].get("not_enough_history_ranks") or ()
            silent = checks[kind].get("history_not_stated_ranks") or ()
            said = differing(kind, "checked")
            if short:
                said += " without enough history yet" + ("" if len(short) == len(there) else f" {_on_ranks(short)}")
            if silent:
                said += " with no word on its history" + ("" if len(silent) == len(there) else f" {_on_ranks(silent)}")
            each.append(said + (", where it is reported" if reported.get(kind) else ""))
        line += f", {len(partly)} of them checked on some ranks only ({_some(each)})"
    if counts["unavailable"]:
        line += f", {counts['unavailable']} unavailable ({_some([differing(k, 'unavailable') for k in counts['unavailable_kinds']])})"
    return line


def all_ranks_kinds(evidence: Mapping[str, Any]) -> dict[str, Any] | None:
    """The all-ranks evidence's `kind_checks` by value, as `kinds_by_value` gives one rank's,
    with the ranks named as ranges wherever the judged ranks differ. None for evidence
    without the key (see `kind_checks_not_stated` there).

    - `checked`: checked on every judged rank with enough history. "Nothing found" is a
      verdict for these only, and only for the judged ranks.
    - `not_enough_history`: checked on every judged rank, still warming up on those under
      `ranks` (all of them when there is no `ranks`).
    - `not_configured` and `unavailable` are the worst judged rank's value, so a kind listed
      there may be checked on other ranks: `differs_by_rank` gives each such kind's ranks by
      value, and under `not_enough_history` (or `history_not_stated`) those of its checked
      ranks whose rule is still warming up. An incident of such a kind stands for the ranks
      that show it.
    - `judged_ranks` and `ranks_not_counted`: who the values are about, and who they are not.
    """
    found = _ev_checks.kinds_by_value(evidence)
    if found is None:
        return None
    checks, reported = evidence["kind_checks"], _all_ranks_reported(evidence)
    judged = list(evidence.get("judged_ranks") or ())
    for kind, entry in found["not_enough_history"].items():
        short = checks[kind].get("not_enough_history_ranks") or ()
        if short and len(short) < len(judged):
            entry["ranks"] = _ev_common._rank_ranges(short)
        if reported.get(kind, set()) & set(short):
            entry["reported"] = True
    differs = {
        kind: {**{value: _ev_common._rank_ranges(ranks) for value, ranks in check["ranks"].items()},
               **({"not_enough_history": _ev_common._rank_ranges(check["not_enough_history_ranks"])}
                  if check.get("not_enough_history_ranks") else {}),
               **({"history_not_stated": _ev_common._rank_ranges(check["history_not_stated_ranks"])}
                  if check.get("history_not_stated_ranks") else {})}
        for kind, check in checks.items() if isinstance(check, Mapping) and isinstance(check.get("ranks"), Mapping)
    }
    return {
        **found,
        **({"differs_by_rank": differs} if differs else {}),
        "judged_ranks": _ev_common._rank_ranges(judged),
        "ranks_not_counted": _ev_common._rank_ranges(evidence.get("unknown_ranks") or ()),
    }


def _all_ranks_evidence(
    source: Path,
    folders: Mapping[int, Path],
    looks: Mapping[int, Mapping[str, Any]],
    status: Mapping[str, Any] | None,
    *,
    traincheck: str | Path | None,
    flight_recorder: str | Path | None,
    flight_recorder_prefix: str | None,
    comparison_current: bool = True,
) -> dict[str, Any]:
    """The evidence for the whole run (see `watch_all_ranks`)."""
    judged = sorted(n for n, look in looks.items() if look["state"] == "current")
    named = _ev_status.capture_stopped_in(status, looks)
    stopped = {n: stop for n, stop in named.items() if looks[n]["state"] == _ev_status.CAPTURE_STOPPED_LOOK}
    counted = sorted([*judged, *stopped])
    basis = judged or sorted(stopped)
    groups = _group_incidents(looks, counted, unknown_count=len(looks) - len(judged), status=status)
    by_rank: dict[int, list[dict[str, Any]]] = {n: [] for n in counted}
    for group in groups:
        for number in group["ranks"]:
            by_rank[number].append({"kind": group["kind"], **_ev_kinds._class_key(group["kind"]), "step": group["step"],
                                    "group": group["id"]})
    streams: dict[int, dict[str, Any]] = {}
    for item in (status or {}).get("ranks") or ():
        if isinstance(item, dict) and isinstance(item.get("rank"), int):
            streams[item["rank"]] = {k: item[k] for k in (
                "state", "last_step", "phase", "severity", "seconds_since_progress", "heartbeat_age_seconds",
                "stopped_as",
            ) if k in item}
    entries = []
    for number in sorted(looks):
        look = looks[number]
        report = look.get("report") or {}
        detection = {k: v for k, v in _ev_status._detection(look, "server", number).items() if k not in ("source", "rank")}
        detection["judged"] = number in judged
        if number in named:
            detection["capture_stopped"] = dict(named[number])
        entry: dict[str, Any] = {"rank": number, "detection": detection}
        if number in by_rank:
            if report.get("moe_flagged") is not None:
                detection["moe_flagged"] = report["moe_flagged"]
            if assumed := _ev_thresholds.thresholds_assumed(report):
                detection["thresholds_assumed"] = assumed
            entry["incidents"] = by_rank[number]
            unchecked = [dict(i) for i in report.get("not_checked") or ()
                         if isinstance(i, dict) and i.get("check") not in ("flight_recorder", "traincheck")]
            if unchecked:
                entry["not_checked"] = unchecked
        elif look["state"] in ("behind", "stale", _ev_status.EARLIER_ATTEMPT) and report:
            entry["last_report"] = {
                "attempt": report.get("attempt"), "last_step": report.get("last_step"), "steps": report.get("steps"),
                "incidents": [dict(i) for i in report.get("incidents") or () if isinstance(i, dict)],
            }
            _ev_kinds.with_classes(entry["last_report"]["incidents"])
        if number in streams:
            entry["stream"] = streams[number]
        if isinstance(look.get("freshness"), Mapping):
            entry["freshness"] = dict(look["freshness"])
        entries.append(entry)

    stream_incidents, not_checked = _ev_status._status_incidents(status)
    run_incidents = list(stream_incidents)
    imbalance = _ev_system.detect_memory_imbalance({n: looks[n]["report"].get("memory") for n in judged})
    if imbalance is not None:
        run_incidents.append(imbalance)

    def newest_ts() -> float | None:
        newest = max(((look["stored"], n) for n, look in looks.items() if look.get("stored")), default=None)
        if newest is None or newest[1] not in folders:
            return None
        _, part, _ = _ev_records._newest_part(folders[newest[1]])
        return _ev_records._newest_stamp(_ev_records._read_part(part) if part else ())

    last_step = max((look["stored"][1] for look in looks.values() if look.get("stored")), default=0)
    traincheck_summary, recorder_summary = _ev_liveness._check_other_sources(
        run_incidents, stream_incidents, not_checked, last_step=last_step, newest_ts=newest_ts,
        traincheck=traincheck, flight_recorder=flight_recorder, flight_recorder_prefix=flight_recorder_prefix,
    )
    _ev_kinds.with_classes(run_incidents)
    states: dict[str, list[int]] = {}
    for number in sorted(looks):
        states.setdefault(looks[number]["state"], []).append(number)
    steps = [looks[n]["report"].get("last_step") for n in basis if isinstance(looks[n]["report"].get("last_step"), int)]
    run_ids = [str(r["run_id"]) for n in judged if (r := looks[n]["report"]).get("run_id") is not None]
    by_thresholds = _ev_thresholds._thresholds_by_rank({number: _ev_thresholds.applied_thresholds(looks[number]["report"]) for number in basis})
    evidence = {
        "view": _ev_common.ALL_RANKS_VIEW,
        "view_version": ALL_RANKS_VIEW_VERSION,
        "run_id": run_ids[0] if run_ids else source.name,
        "run": _manifest.run_block(run_ids[0] if run_ids else source.name, _manifest.find_manifest(source)),
        "run_folder": str(source.resolve()),
        "written_at_ms": int(time.time() * 1000),
        "rank_count": len(looks),
        "world_size": (status or {}).get("world_size"),
        "judged_ranks": judged,
        "unknown_ranks": [n for n in sorted(looks) if n not in judged],
        "clean_ranks": [n for n in judged if not by_rank[n]],
        **({"capture_stopped_ranks": sorted(named),
            "capture_stopped": {str(n): dict(stop) for n, stop in named.items()}} if named else {}),
        **({"judged_to_stop_ranks": sorted(stopped),
            "judged_to_stop": {str(n): {"through_step": looks[n]["report"].get("last_step"), "incidents": len(by_rank[n]),
                                        **_ev_status._kinds_judged(stated_kind_checks(looks[n]["report"]))}
                               for n in sorted(stopped)}} if stopped else {}),
        "ranks_with_incidents": [n for n in counted if by_rank[n]],
        "never_reporting_ranks": states.get("nothing_stored", []),
        "ranks_by_state": states,
        "last_step": {"min": min(steps), "max": max(steps)} if steps else None,
        "thresholds": by_thresholds[0]["thresholds"] if by_thresholds else None,
        "incident_groups": groups,
        "run_incidents": run_incidents,
        **({"stopped_stacks": stacks} if (stacks := _ev_liveness.group_stopped_stacks(status)) else {}),
        **({"head_trends_by_rank": heads} if (heads := _head_trends_by_rank(
            {n: looks[n]["report"].get("head_trends") for n in judged})) else {}),
        **({"skipped_updates_by_rank": skips} if (skips := _skipped_updates_by_rank(
            {n: looks[n]["report"].get("skipped_updates") for n in judged})) else {}),
        **({"checkpoint_tensors_by_rank": blocks} if (blocks := _ev_checks._checkpoint_tensors_by_rank(
            {n: looks[n]["report"].get("checkpoint_tensors") for n in judged})) else {}),
        **_rank_blocks({n: looks[n]["report"] for n in judged}),
        **({"expert_load": group} if (group := _ev_moe._group_load(
            {n: looks[n]["report"].get("expert_load") for n in judged}, looks, (status or {}).get("world_size"),
            {n: looks[n]["report"].get("moe_source") for n in judged})) else {}),
        "ranks": entries,
        **({"not_checked": not_checked} if not_checked else {}),
        **({"flight_recorder": recorder_summary} if recorder_summary else {}),
        **({"traincheck": traincheck_summary} if traincheck_summary else {}),
        **({"watchdog": {**{k: status[k] for k in (
            "summary", "written_at_ms", "world_size", "pauses", "recommended_silent_seconds",
            "silent_floor_seconds", "critical_seconds",
        ) if k in status}, **_ev_status._dropped_rows_said(status), **_ev_status._clock_said(status)}} if status else {}),
    }
    _all_ranks_kind_checks(evidence, looks, status, flight_recorder=flight_recorder is not None,
                           traincheck=traincheck is not None)
    if comparison_current:
        _ev_replica._fold_replica(evidence, *_ev_replica._replica_from_status(status), run_incidents, not_checked)
    _ev_checks._cross_unread_not_checked(evidence.get("kind_checks"), not_checked)
    found = status.get("replica") if isinstance(status, Mapping) else None
    _fold_activation(evidence, found.get("probe") if isinstance(found, Mapping) else None, run_incidents, not_checked,
                     replica=found)
    marks = {str(n): [looks[n]["report"].get("attempt"), looks[n]["report"].get("last_step")] for n in counted}
    _stored_weighting(evidence, marks, not_checked)
    _fold_batch_plan(evidence, _stored_batch_plan(evidence, marks), not_checked)
    _ev_kinds.with_classes(run_incidents)
    if not_checked:
        evidence["not_checked"] = not_checked
    return evidence


def _all_ranks_run_state(evidence: Mapping[str, Any], looks: Mapping[int, Mapping[str, Any]],
                         status: Mapping[str, Any] | None, status_age: float | None) -> dict[str, Any]:
    """The run state of the all-ranks view: every judged rank's incidents and the run's, the
    ranks that are not judged (with their states), and what was not checked on any rank."""
    judged = set(evidence.get("judged_ranks", ()))
    incidents = [group["incident"] for group in evidence.get("incident_groups", ())]
    incidents += list(evidence.get("run_incidents", ()))
    not_checked = [*evidence.get("not_checked", ()), *(item for entry in evidence.get("ranks", ())
                                                        for item in entry.get("not_checked", ()))]
    unknown = {n: f"{look['state']}: {look['reason']}" for n, look in looks.items() if n not in judged}
    steps = any((looks[n].get("report") or {}).get("steps")
                for n in [*judged, *(evidence.get("judged_to_stop_ranks") or ())])
    attempts = {n: _ev_records._whole_attempt((looks[n].get("report") or {}).get("attempt")) for n in judged}
    return _ev_status.run_state(incidents=incidents, steps_judged=steps, status=status, status_age=status_age,
                     not_checked=not_checked, unknown_ranks=unknown, judged_ranks=judged, judged_attempts=attempts,
                     judged_to_stop=evidence.get("judged_to_stop"),
                     stored_orders={n: looks[n].get("stored_order") for n in judged})


def _all_ranks_source(source: str | Path) -> Path:
    """The run folder the all-ranks view looks at; `ValueError` for a file or one rank's folder."""
    source = _ev_records._store_directory(Path(source))
    if source.exists() and not source.is_dir():
        raise ValueError(f"rank='all' needs a run folder in a server's store (runs/<run_id>), not the file {source}")
    if _ev_records._own_rank(source) is not None:
        raise ValueError(f"{source} is one rank's folder; rank='all' needs the run folder that holds the rank=<n> folders")
    return source


def _all_ranks_status_file(source: Path, watchdog: Any) -> Path:
    return Path(watchdog) if isinstance(watchdog, (str, Path)) else _ev_status._watchdog_beside(source) or source / "watchdog.json"


def _look_at_ranks(
    source: Path,
    status: Mapping[str, Any] | None,
    memory: dict[int, _RankMemory],
    thresholds: Mapping[str, Any],
    report_grace: float,
    *,
    folders: dict[int, Path] | None = None,
    selected: tuple[Path, dict[str, Any]] | None = None,
) -> tuple[dict[int, Path], dict[int, dict[str, Any]], tuple[Any, ...]]:
    """One look at every rank of a run folder: its `rank=<n>` folders, each rank's look
    (`_rank_look`), and the key the watcher compares with what it last wrote, every rank's.
    Inside the wait keep the last current report under unchanged thresholds, alongside the
    newest stored place and attempt order. `memory` is what the watcher keeps about each rank between looks, updated here;
    an empty one is a first look. A single-rank watcher checking the comparison can supply its
    selected rank's completed look so only its peers need reading here."""
    if folders is None:
        folders = _discover_rank_folders(source)
    absent = _ranks_without_folder(folders, status)
    numbers = sorted({*folders, *absent})
    for gone in set(memory) - set(numbers):
        del memory[gone]
    now = time.monotonic()
    looks: dict[int, dict[str, Any]] = {}
    keys: list[tuple[int, Any]] = []
    for number in numbers:
        if selected is not None and folders.get(number) == selected[0]:
            looks[number] = selected[1]
            keys.append((number, _ev_common._rank_key(selected[1])))
            continue
        held = memory.setdefault(number, _RankMemory())
        look, in_grace = _rank_look(folders.get(number), absent.get(number), held, thresholds, report_grace, now,
                                    status)
        if look["state"] == "current":
            held.last_current_look = look
        elif in_grace and held.last_current_look is not None:
            last = held.last_current_look
            if _ev_thresholds._thresholds_moved(look, last.get("report")):
                look = {**look, "freshness": _ev_status.freshness_block(
                    (look.get("report") or {}).get("last_step"), (look.get("stored") or (None, None))[1],
                    "thresholds_changed")}
            else:
                block = _ev_status._report_freshness({**last, "state": look["state"], "stored": look.get("stored")}, True)
                cached = _ev_status._cached_report(folders[number], last, look)
                look = {**last, "report": cached, "stored": look["stored"], "stored_order": look["stored_order"],
                        "attempt_order": look["attempt_order"], "order_unreadable": look.get("order_unreadable"),
                        **({"freshness": block} if block else {})}
        looks[number] = look
        keys.append((number, _ev_common._rank_key(look)))
    return folders, looks, tuple(keys)


def _earlier_attempt_looks(looks: Mapping[int, Mapping[str, Any]],
                           status: Mapping[str, Any] | None) -> dict[int, Mapping[str, Any]]:
    """`looks` with each current rank that the server's status says was judged by an earlier
    attempt (`_not_current_by_status`: marked `attempt_without_steps`, or shown at another
    attempt than its report's, unless the rank's stored order, the look's `stored_order`, places
    the status's attempt before the report's) read as `earlier_attempt`, with why. Such a rank is not judged:
    it is in none of the view's values, as `run_state` calls it unknown, and its report is
    shown as its `last_report`. Only the view's copy changes, never the watcher's memory or the
    key it compares looks by (the status's stamp carries the flag, so it changing is news)."""
    if status is None:
        return dict(looks)
    attempts = {n: _ev_records._whole_attempt((look.get("report") or {}).get("attempt"))
                for n, look in looks.items() if look["state"] == "current"}
    orders = {n: looks[n].get("stored_order") for n in attempts}
    found = {n: (_ev_status.EARLIER_ATTEMPT, why)
             for n, why in _ev_status._not_current_by_status(status, attempts, orders).items()}
    for n, stop in _ev_status.capture_stopped_in(status, found).items():
        found[n] = (_ev_status.EARLIER_ATTEMPT, f"{found[n][1]}; {_ev_status.capture_stopped_words({n: stop})}")
    for n, stop in _ev_status.capture_stopped_in(status, attempts).items():
        found.setdefault(n, (_ev_status.CAPTURE_STOPPED_LOOK, _ev_status.capture_stopped_words({n: stop})))
    return {n: ({**look, "state": found[n][0], "reason": found[n][1]} if n in found else look)
            for n, look in looks.items()}


def _all_ranks_whole(
    source: Path,
    folders: Mapping[int, Path],
    looks: Mapping[int, Mapping[str, Any]],
    status: Mapping[str, Any] | None,
    status_age: float | None,
    other_sources: Mapping[str, Any],
    *,
    ruled: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The whole all-ranks evidence of one look: `_all_ranks_evidence`, how old the status is
    when that is too old, and the run state. A rank whose current report the status shows to be
    an earlier attempt's is `earlier_attempt` here (`_earlier_attempt_looks`). The run state and
    the freshness block say how far a stored judgment that is not current reaches as the store's
    report says it (`evidence_report_store._as_the_report_says`, given `ruled`, its rules' answer)."""
    from . import evidence_report_store as _ev_store

    compared = ruled is not None and "comparison" in ruled
    if not compared:
        looks = _earlier_attempt_looks(looks, status)
    looks = {n: ({**look, "freshness": _ev_status.freshness_block(
                 (look.get("report") or {}).get("last_step"), (look.get("stored") or (None, None))[1],
                 "thresholds_changed")}
                 if look.get("state") == "other_thresholds" and not look.get("freshness") else look)
             for n, look in looks.items()}
    current = ruled["comparison"] if compared else _comparison_for_looks(status, looks)
    evidence = _all_ranks_evidence(source, folders, looks, current, comparison_current=current is status, **other_sources)
    _ev_whole.fold_whole(evidence, current)
    if status_age is not None and "watchdog" in evidence:
        evidence["watchdog"]["not_written_for_seconds"] = round(status_age, 1)
    if (clock := _ev_status._status_clock(status)) is not None and "watchdog" in evidence:
        evidence["watchdog"]["status_clock"] = dict(clock)
    if (block := _all_ranks_freshness(evidence, looks)) is not None:
        evidence["freshness"] = block
    evidence["run_state"] = _all_ranks_run_state(evidence, looks, status, status_age)
    if current is not status:
        _ev_replica._remake_note(evidence, status["replica"], shown=False)
        _ev_status._comparison_pending(evidence["run_state"], status)
    _ev_store._as_the_report_says(evidence, folders, looks, status, ruled)
    return evidence


def _all_ranks_freshness(evidence: Mapping[str, Any], looks: Mapping[int, Mapping[str, Any]]) -> dict[str, Any] | None:
    """The all-ranks view's `freshness` block (CLI-10, lane AD1), or None when every judged rank's
    report covers its newest stored step: `thresholds_changed` when a rank's server judges by other
    thresholds since its last current report or the rank is `other_thresholds`, `nothing_judged` when no rank is judged and steps are
    stored, `earlier_attempt` across attempts and `records_newer` during a wait within one attempt. The steps
    are the lowest judged and the highest stored over the ranks with a block of their own, on their
    entries in `ranks` (a rank inside its wait, or judged under thresholds not in force). Other
    unjudged ranks beside judged ones give no block: they are unknown by their state."""
    blocks = [look["freshness"] for look in looks.values() if isinstance(look.get("freshness"), Mapping)]
    judged = [b["judged_to_step"] for b in blocks if type(b.get("judged_to_step")) is int]
    stored = [b["records_to_step"] for b in blocks if type(b.get("records_to_step")) is int]
    for why in ("thresholds_changed", "earlier_attempt"):
        if any(b.get("why") == why for b in blocks):
            return _ev_status.freshness_block(min(judged, default=None), max(stored, default=None), why)
    if not evidence.get("judged_ranks") and not evidence.get("judged_to_stop_ranks"):
        steps = [look["stored"][1] for look in looks.values() if look.get("stored")]
        return _ev_status.freshness_block(None, max(steps), "nothing_judged") if steps else None
    if blocks:
        return _ev_status.freshness_block(min(judged, default=None), max(stored, default=None), "records_newer")
    return None


RECORDS_STATES = ("not_read", "rank_collision", "other_run_id")


def collision_said(rank: int, names: str) -> str:
    """Why a rank that another writer also wrote is held out (`rank_collision`), its files named in `names`: the
    all-ranks reading's reason, and the refusal of the readers of that rank alone."""
    return (f"rank {rank} was written by two processes at once, each in a file of its own ({names}): its records"
            " are not one rank's, so they are refused and not combined. Give each process its own rank (the"
            " launcher's RANK and WORLD_SIZE, never a node's LOCAL_RANK) or its own run ID")
"""The states of a rank the all-ranks view of a records folder keeps out, beside `current`, the capture-stopped look and
`nothing_stored`: a file that could not be read just now, two processes that wrote as the rank, records of another
run ID in the rank's file."""


def _records_run(source: Path) -> list[Path] | None:
    """Classify a standalone records folder without opening its files before the actual read."""
    from .runs_find import _has_primary, _local_entries

    records, _, _ = _local_entries(source, {}, standalone=True)
    return records if _has_primary(records) else None


def _records_options(found: Mapping[str, Any]) -> None:
    """`ValueError` for a threshold or another source given to the view of a records folder, whose ranks are judged
    here with the default thresholds and nothing else."""
    given = sorted(name for name, value in found.items() if value is not None)
    if given:
        raise ValueError(f"{', '.join(given)} cannot be applied to the all-ranks view of a folder of records files: its"
                         " ranks are judged here with the default thresholds; judge one rank with them, by its file and"
                         " --rank N")


def _records_read(source: Path, chosen: tuple[dict[str, Any], list[dict[str, Any]]] | None = None,
                  judge_rank: Callable[..., dict[str, Any]] | None = None, *, receipt=None) -> dict[str, Any] | None:
    """What the all-ranks view of a folder of records files reads (`_records_view`), and what every step's whole values
    of it come from (`records_whole_norms`): the run written to last and the folder's runs; the ranks kept out, each
    with its `(why, reason)` (`rank_collision`, `not_read`, `other_run_id`); the evidence of the ranks read
    (`opened`) and their records and ends (`rows_read`). None when `source` is not a folder of records files.
    `chosen`, when given, is the run to read and the folder's runs, in place of the run written to last
    (`_records_run`); `judge_rank` is handed to `compare._open_local_all_ranks`."""
    from . import compare as _compare
    from .runs_find import RunLookupError

    from . import evidence_report_runs as _report_runs
    from . import evidence_provenance as _ev_provenance

    if chosen is None:
        run, runs, unassigned = receipt.select(source) if receipt is not None else _report_runs._local_projection(source)
        if run is None:
            return None
    else:
        run, runs = chosen
        run = _report_runs._selected_sources(run, single=False)
        unassigned = False

    setup = _ev_provenance._LocalSetup.for_run(run) if chosen is not None else None
    run_id = run["run_id"]
    files = dict(run["files"])
    held_out: dict[int, tuple[str, str]] = {}
    for number, paths in sorted((run.get("other_writers") or {}).items()):
        names = ", ".join(p.name for p in ([files[number]] if number in files else []) + list(paths))
        misnamed = (run.get("misnamed") or {}).get(number)
        reason = (_report_runs._misnamed_said(number, [_report_runs._said(name) for name in misnamed])
                  if misnamed else collision_said(number, names))
        held_out[number] = ("rank_collision", reason)
        files.pop(number, None)
    opened: dict[str, Any] | None = None
    rows_read: dict[str, Any] = {}
    if files:
        sources = _compare._local_sources(run, files, held_out, receipt=receipt, setup=setup)
        try:
            opened = _compare._open_local_all_ranks(run, files, sources, rows_read=rows_read,
                                                    held_out=held_out, judge_rank=judge_rank)
        except RunLookupError:
            opened = None
    if setup is not None:
        rows_read["setup_order"] = setup.order(run_id)
    return {"run": run, "runs": runs, "run_id": run_id, "held_out": held_out, "opened": opened, "rows_read": rows_read,
            "unassigned": unassigned}


def _elsewhere(read: Mapping[str, Any], entries: Iterable[Mapping[str, Any]]) -> dict[int, list[str]]:
    """The other run IDs the folder holds records of each rank named in `entries` under."""
    return {n: [other["run_id"] for other in read["runs"] if other["run_id"] != read["run_id"] and n in other["files"]]
            for n in {r for entry in entries for r in entry.get("ranks") or ()}}


def records_whole_norms(source: str | Path) -> dict[str, Any] | None:
    """Every step's whole values of the run a folder of records files holds, the run its all-ranks view reads
    (`_records_view`): `whole_series` over each rank's records, with the ranks that view keeps out named at each
    step, and the ends and stops from the markers beside the files. None for any other folder."""
    read = _records_read(Path(source))
    if read is None:
        return None
    rows_read, held_out = read["rows_read"], read["held_out"]
    ends = rows_read.get("run_ends") or {}
    kept = {n: rows for n, rows in (rows_read.get("rank_records") or {}).items() if n not in held_out}
    found = _ev_whole.whole_series(kept, stops=_ev_whole.stops_from_ends(ends), ended=_ev_whole.ended_from_ends(ends),
                                   held_out=held_out)
    for entry in found["steps"]:
        _ev_whole.said_elsewhere(entry["not_checked"], _elsewhere(read, entry["not_checked"]))
    return found


def _records_view(source: Path, read: Mapping[str, Any] | None = None, *, receipt=None) -> dict[str, Any] | None:
    """The all-ranks view of a run kept as records files in one folder all ranks write to (`_records_run`; the other
    runs there are named in `read_from.other_runs_here`, never read with it): each rank
    judged here from its records by `build_evidence` and the ranks put together by `combine_rank_evidence`, as
    `compare` reads such a run, with the whole values the judge gives for the same records (`newest_whole` over
    each rank's `RankSlices`, the ends and stops from the markers beside the files) under `whole_norms`. Unlike the
    view of a store, the incidents are worked out here, from every record, at every look.

    A rank is kept out, unknown with why and named in the whole values' `not_checked`, when its file cannot be read
    just now (`not_read`: read again at the next look), when two processes wrote as it (`rank_collision`: the second
    writer's `<run_id>.rank<N>.<pid>.jsonl`), or when its file holds records of another run ID (`other_run_id`):
    records of two run IDs are never combined. A rank the labels name with no file of this run is `no_records`,
    and the other run IDs this folder holds records of that rank under are said. None when `source` is not a
    folder of records files. `read`, when given, is what `_records_read` read, made into the view without reading
    again."""
    read = read if read is not None else _records_read(source, receipt=receipt)
    if read is None:
        return None
    run, runs, run_id = read["run"], read["runs"], read["run_id"]
    held_out, opened, rows_read = read["held_out"], read["opened"], read["rows_read"]
    by_rank = rows_read.get("rank_records") or {}
    ends = rows_read.get("run_ends") or {}
    if opened is not None:
        combined = {k: v for k, v in opened["evidence"].items() if k != "incidents"}
        read_from = dict(opened["read_from"])
    else:
        combined = combine_rank_evidence({}, unknown_ranks={n: why for n, (_, why) in held_out.items()})
        read_from = {"path": str(source), "kind": "local records", "rank": None, "all_ranks": True}
    slices = {}
    for number, rows in by_rank.items():
        slices[number] = _ev_whole.RankSlices(number)
        slices[number].feed(rows)
    for number in held_out:
        slices.pop(number, None)
    block = _ev_whole.newest_whole(slices, stops=_ev_whole.stops_from_ends(ends), ended=_ev_whole.ended_from_ends(ends),
                                   held_out=held_out)
    if block is not None:
        _ev_whole.said_elsewhere(block["not_checked"], _elsewhere(read, block["not_checked"]))
    judged, unknown = combined.get("judged_ranks") or [], combined.get("unknown_ranks") or []
    stopped = set(combined.get("capture_stopped_ranks") or ())
    why = {**(read_from.get("unknown_why") or {}), **{n: said for n, (_, said) in held_out.items()}}
    states: dict[str, list[int]] = {}
    entries = []
    for number in sorted({*judged, *unknown}):
        state = ("current" if number in judged else held_out[number][0] if number in held_out
                 else _ev_status.CAPTURE_STOPPED_LOOK if number in stopped else "nothing_stored")
        states.setdefault(state, []).append(number)
        detection: dict[str, Any] = {"state": state, "judged": number in judged, "source": "records"}
        if number not in judged:
            detection["reason"] = why.get(number) or "no record of this rank is read here"
        entries.append({"rank": number, "detection": detection})
    others = [other["run_id"] for other in runs if other["run_id"] != run_id]
    evidence = {
        "view": _ev_common.ALL_RANKS_VIEW,
        "view_version": ALL_RANKS_VIEW_VERSION,
        "run_id": run_id,
        "run": _manifest.run_block(run_id, run.get("manifest")),
        "records_folder": str(source.resolve()),
        "written_at_ms": int(time.time() * 1000),
        **combined,
        "clean_ranks": [n for n in judged if n not in (combined.get("ranks_with_incidents") or ())],
        "ranks_by_state": states,
        "ranks": entries,
        "read_from": {**read_from, **({"other_runs_here": others} if others else {})},
    }
    if block is not None:
        evidence[_ev_whole.WHOLE_CHECK] = block
    if read.get("unassigned"):
        from . import evidence_report_runs as _report_runs

        evidence["run_state"] = _report_runs._uncertain_state(evidence["run_state"])
    return evidence


def all_ranks_evidence(
    source: str | Path,
    *,
    watchdog: str | Path | None = None,
    traincheck: str | Path | None = None,
    flight_recorder: str | Path | None = None,
    flight_recorder_prefix: str | None = None,
    overload_threshold: float | None = None,
    drift_tolerance: float | None = None,
    starve_window: int | None = None,
    starve_ratio: float | None = None,
    update_window: int | None = None,
    below_precision: str | None = None,
) -> dict[str, Any]:
    """One look at every rank of a run: the evidence `watch(source, rank="all")` writes on its
    first look, returned and not written.

    `source` is a run folder in a server's store (`runs/<run_id>`, holding `rank=<n>` folders),
    or a folder of records files every rank writes to (`_records_view`: its run written to last, the detectors
    run here on every rank's records); a file or one rank's folder raises `ValueError`. The look
    at a store reads each rank's
    `incidents.json`, the name of its newest part and the run's `watchdog.json` (`watchdog`
    names another status file). No detector runs, so the server binary is not needed, and no
    part is opened but for one case shared with the watcher: when `flight_recorder` finds a
    stuck collective in complete dumps, the newest stored part is read to date the dump (that
    needs `pyarrow`). A rank counts for or against incidents only while its report is current;
    with nothing stored and no status the evidence has `rank_count` 0. A store is read by
    `evidence_report_store._store_look`, with the report's two rules: when the current ranks'
    reports were judged under different thresholds each is `other_thresholds`, and a rank whose
    `attempts.json` cannot be read is `earlier_attempt`.

    The five thresholds are the reader's (`read_server_report`): left at None, each rank's
    report is taken with what its server applied, which the evidence lists under `thresholds`.
    A first look has no memory of earlier ones, so a rank whose report is behind its store is
    `behind` here where a running watcher would wait `report_grace` for it.
    A threshold given here that no server can apply (`check_thresholds`: not finite, negative, a window below 1, not a number, a bool) raises
    `ValueError` before anything is read; None is "not given".
    The evidence is `{"view": "all_ranks", ...}`: see `_all_ranks_evidence` and the README.
    """
    given = {
        "overload_threshold": overload_threshold, "drift_tolerance": drift_tolerance,
        "starve_window": starve_window, "starve_ratio": starve_ratio,
        "update_window": update_window, "below_precision": below_precision,
    }
    _ev_thresholds.check_thresholds(**given)
    if _records_run(Path(source)) is not None:
        _records_options({**given, "watchdog": watchdog, "traincheck": traincheck, "flight_recorder": flight_recorder,
                          "flight_recorder_prefix": flight_recorder_prefix})
        if (view := _records_view(Path(source))) is not None:
            return view
    from . import evidence_report_store as _ev_store

    other_sources = {"traincheck": traincheck, "flight_recorder": flight_recorder,
                     "flight_recorder_prefix": flight_recorder_prefix}
    return _ev_store._store_look(_all_ranks_source(source), watchdog=watchdog,
                                 thresholds=_ev_thresholds._given_thresholds(given), other=other_sources)["view"]
