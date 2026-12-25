"""Whole-parameter norms from the slices of a sharded model's ranks: each rank of an FSDP2 run records the gradient
and weight norms of its own slice of each parameter, labelled as a slice (`slices` on the first record of an
attempt: each sharded parameter's slice and whole element counts and the global ranks whose slices make it), and a
reader that holds every rank's records gives the whole parameter's norm, the number a run on one rank would have
recorded: the root of the sum of the slices' squares.

Pure functions over records: `combine_step` (one step), `whole_series` (every step of every rank's records, for the
readers of records: `whole_norms` over a store's run folder, MCP's `get_series` with `whole`), `RankSlices` and
`newest_whole` (what the judge keeps of a rank between looks, and the block it puts under `replica.whole_norms` in
the run's cross-rank object), `fold_whole` and `whole_lines` (the all-ranks view, which opens no part). Nothing is
combined from fewer ranks than the label names: a rank missing, behind, stopped, of another start, not labelled,
labelled with no launch or with a label that could not be read, or whose gradient was not read leaves the value under the block's `not_checked` with the ranks named, never a value made
of the ranks that are there. A slice norm that is not finite is a value: the whole is then not finite, given as the
sink writes such a value ("nan" when a slice is NaN, otherwise "inf"), and each rank's value as it recorded it, so
nothing returned holds a float that strict JSON refuses.

Of the evidence modules it imports `evidence_records` and `evidence_status`. It must not import `evidence`, nor
a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import math
from array import array
from bisect import bisect_left, insort
from functools import cmp_to_key
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .flight_rows import COLUMNS_NOT_READ, ColumnsNotRead
from .identity import BOUNDS, is_scalar_record
from . import evidence_records as _ev_records
from . import evidence_status as _ev_status

WHOLE_CHECK = "whole_norms"
LABEL_KEY = "slices"
WHOLE_VERSION = 1
STEPS_HELD = 128
"""Steps of each rank the judge holds to pair with the other ranks' (`RankSlices`)."""
BY_RANK_MOST = 65_536
"""The most slice values (parameters times ranks) the status's block lists beside the whole values."""
PARAMS_MOST = 16_384
"""The most parameters the status's block lists; past it only the total and the count."""
PARAMETERS_LISTED = 8
"""The most parameter names an entry of `not_checked`, or a phrase of `not_combined_said`, lists."""

UNLABELLED_WORDS = ("no rank's records label a slice of a parameter: no parameter is sharded, or the records were"
                    " written before TensorQuill labelled slices, so each rank's values are its own and none is"
                    " combined")
SLICE_WORDS = "over this rank's slice of the parameter, not the whole parameter"
LAYOUT_NOT_READ_WORDS = "its layout could not be read"


def _number(value: Any) -> float | None:
    """A number as a float; an integer too large for one as the infinity of its sign, as a float parser reads 1e400."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _recorded(value: Any) -> float | str | None:
    """A recorded norm: a finite number as a float, and a NaN or an infinity as the string the sink writes for it
    ("nan", "inf", "-inf"), whether the record holds that string, the float or an integer too large for a float
    (`_number`); None for anything else (no value)."""
    if isinstance(value, str):
        return value if value in ("nan", "inf", "-inf") else None
    number = _number(value)
    if number is None or math.isfinite(number):
        return number
    return "nan" if math.isnan(number) else ("inf" if number > 0 else "-inf")


def _not_finite(values: Iterable[Any]) -> str | None:
    """Of recorded norms (`_recorded`), "nan" when one is NaN, else "inf" when one is infinite, else None."""
    found = {value for value in values if isinstance(value, str)}
    return ("nan" if "nan" in found else "inf") if found else None


def _root(squares: float) -> float | str:
    """The root of a sum of squares, "inf" where the sum passed the largest float."""
    root = math.sqrt(squares)
    return root if math.isfinite(root) else "inf"


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def label_of(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """The slice label a record carries (`slices`), with the entries that cannot be read left out, or None."""
    found = record.get(LABEL_KEY)
    if not isinstance(found, Mapping) or not isinstance(found.get("params"), Mapping):
        return None
    params: dict[str, dict[str, Any]] = {}
    for name, entry in found["params"].items():
        if not isinstance(name, str) or not isinstance(entry, Mapping):
            continue
        local, whole, ranks = _count(entry.get("local")), _count(entry.get("whole")), entry.get("ranks")
        if local is None or whole is None or not isinstance(ranks, list) or not ranks or any(
                _count(r) is None for r in ranks):
            continue
        params[name] = {"local": local, "whole": whole, "ranks": [int(r) for r in ranks]}
    launch = found.get("launch")
    not_combined = found.get("not_combined")
    return {"launch": launch if isinstance(launch, str) and launch else None, "params": params,
            "not_combined": {str(k): str(v) for k, v in not_combined.items()} if isinstance(not_combined, Mapping) else {},
            "rank": _count(found.get("rank"))}


def _slim(record: Mapping[str, Any]) -> dict[str, Any]:
    """What the combination reads of a step record: its step and attempt, its gradient and weight norms, its total
    and the gradients and weights it says were not read."""
    out: dict[str, Any] = {"step": record["step"], "attempt": record.get("attempt", 0)}
    for key in ("grad_norms", "weight_norms", "weights_not_read"):
        value = record.get(key)
        if isinstance(value, Mapping):
            out[key] = dict(value)
    if "grad_norm" in record:
        out["grad_norm"] = record["grad_norm"]
    why = record.get("grads_not_read")
    if isinstance(why, Mapping):
        out["grads_not_read"] = frozenset(str(k) for k in why)
    mark = record.get(COLUMNS_NOT_READ)
    if isinstance(mark, ColumnsNotRead) and "extra_json" in mark:
        out["label_unread"] = True
    return out


def _entry(why: str, ranks: Iterable[int], reason: str, *, step: Any = None, parameters: Iterable[str] = (),
           **more: Any) -> dict[str, Any]:
    names = sorted(set(parameters))
    out: dict[str, Any] = {"check": WHOLE_CHECK, "why": why, "ranks": sorted(set(ranks))}
    if step is not None:
        out["step"] = step
    if names:
        out["parameters"] = names[:PARAMETERS_LISTED]
        if len(names) > PARAMETERS_LISTED:
            out["parameters_omitted"] = len(names) - PARAMETERS_LISTED
    out.update(more)
    out["reason"] = reason
    return out


def _ranks_said(ranks: Iterable[int]) -> str:
    ranks = sorted(set(ranks))
    return ("rank " if len(ranks) == 1 else "ranks ") + ", ".join(map(str, ranks))


def _combine(values: Mapping[int, Any], locals_: Mapping[int, int]) -> tuple[float | str | None, dict[str, float | str],
                                                                       list[int], bool]:
    """The whole value of one parameter from each rank's slice value: (whole, by_rank, ranks unread, any read).
    An empty slice (no element) counts 0 whether or not a value was recorded for it. A slice value that is not finite
    is a value (`_recorded`): the whole is then "nan" or "inf" (`_not_finite`)."""
    by_rank: dict[str, float | str] = {}
    unread: list[int] = []
    read = False
    squares = 0.0
    for rank in sorted(locals_):
        value = _recorded(values.get(rank))
        if value is None:
            if locals_[rank] == 0:
                by_rank[str(rank)] = 0.0
                continue
            unread.append(rank)
            continue
        read = read or locals_[rank] > 0
        by_rank[str(rank)] = value
        if not isinstance(value, str):
            squares += value * value
    if unread:
        return None, by_rank, unread, read
    return _not_finite(by_rank.values()) or _root(squares), by_rank, [], read


def _weights_refused(row: Mapping[str, Any], params: Mapping[str, Any], group: tuple[int, ...]) -> set[str]:
    """The parameters sharded over `group` whose slice, one with elements, the rank's weight check did not read: those
    its record names, and those it has no norm of where its extra_json, which would name them, could not be read."""
    said, norms = row.get("weights_not_read", {}), row.get("weight_norms")
    unread = "label_unread" in row and norms is not None
    return {name for name, entry in params.items() if entry["local"] and tuple(entry["ranks"]) == group
            and (name in said or (unread and name not in norms))}


def _weights_read(row: Mapping[str, Any]) -> bool:
    """Whether the rank's weight check read a norm (an empty slice's is 0; a NaN is a norm read)."""
    return any(_recorded(norm) is not None for norm in row.get("weight_norms", {}).values())


def combine_step(
    step: int,
    rows: Mapping[int, Mapping[str, Any]],
    labels: Mapping[int, Mapping[str, Any]],
    missing: Callable[[int], tuple[str, str, dict[str, Any]]],
    *,
    launch: str | None = None,
) -> dict[str, Any]:
    """One step's whole values, every rank's `_slim` record of the step under one launch in `rows` and the
    label of each one's attempt in `labels`. A shard group is the ranks a parameter's label names; for each group,
    a parameter's whole value is made only when every rank of the group recorded the step, every rank's label
    agrees on the group and the whole element count, the slices' counts add up to it, and every rank with a
    non-empty slice recorded a value, one that is not finite among them (`_combine`). The group's total is the root
    of the sum of its parameters' whole values' squares, with each parameter the labels do not name (one that is not
    sharded) taken once, from the group's lowest rank. `missing(rank)` says why a rank of a group has no record of the
    step: `(why, reason, more)`. The weight slices a rank refused are listed also where another rank of the group is
    missing."""
    out: dict[str, Any] = {"step": step, "launch": launch, "groups": [], "not_checked": []}
    entries = out["not_checked"]
    groups: dict[tuple[int, ...], set[str]] = {}
    for rank in sorted(labels):
        for name, entry in labels[rank]["params"].items():
            groups.setdefault(tuple(entry["ranks"]), set()).add(name)
    for group in sorted(groups):
        names = sorted(groups[group])
        made: dict[str, Any] = {"ranks": list(group), "params": {}}
        out["groups"].append(made)
        refused = {rank: _weights_refused(rows[rank], labels.get(rank, {}).get("params", {}), group)
                   for rank in group if rank in rows}
        refusals = [_entry(
            "weights_not_read", [rank], f"{_ranks_said([rank])} could not read its non-empty weight slices"
            + (" (its record has no norm of them, and its extra_json, which would say why, could not be read)"
               if "label_unread" in rows[rank] else "")
            + ", so these whole weight norms are not combined", step=step, parameters=names_refused, group=list(group))
            for rank, names_refused in sorted(refused.items()) if names_refused]
        absent = [rank for rank in group if rank not in rows]
        if absent:
            seen: dict[tuple[str, str], tuple[list[int], dict[str, Any]]] = {}
            for rank in absent:
                why, reason, more = missing(rank)
                held = seen.setdefault((why, reason), ([], more))
                held[0].append(rank)
            for (why, reason), (ranks, more) in seen.items():
                entries.append(_entry(why, ranks, reason, step=step, group=list(group), **more))
            entries.extend(refusals)
            continue
        locals_: dict[str, dict[int, int]] = {}
        bad_count: list[str] = []
        for name in names:
            counts: dict[int, int] = {}
            wholes = set()
            for rank in group:
                entry = labels.get(rank, {}).get("params", {}).get(name)
                if entry is None or tuple(entry["ranks"]) != group:
                    break
                counts[rank] = entry["local"]
                wholes.add(entry["whole"])
            if len(counts) != len(group) or len(wholes) != 1 or sum(counts.values()) != next(iter(wholes)):
                bad_count.append(name)
                continue
            locals_[name] = counts
        if bad_count:
            entries.append(_entry("elements_differ", group, "the slices' element counts the ranks' labels give do not"
                                  " add up to the whole parameter's, or a rank's label does not name it, so these"
                                  " parameters are not combined", step=step, parameters=bad_count, group=list(group)))
        any_grads = any(isinstance(rows[rank].get("grad_norms"), Mapping) for rank in group)
        unread: dict[int, set[str]] = {}
        no_gradient: set[str] = set()
        combined: dict[str, float | str] = {}
        weighed = [rank for rank in group
                   if isinstance(rows[rank].get("weight_norms"), Mapping) or rows[rank].get("weights_not_read")]
        for name, counts in locals_.items():
            item: dict[str, Any] = {}
            if any_grads:
                values = {rank: (rows[rank].get("grad_norms") or {}).get(name) for rank in group}
                value, by_rank, missed, read = _combine(values, counts)
                if missed and not read and all(_recorded(v) is None for v in values.values()):
                    no_gradient.add(name)
                elif missed:
                    for rank in missed:
                        unread.setdefault(rank, set()).add(name)
                else:
                    item["grad_norm"] = {"whole": value, "by_rank": by_rank, "slice": True}
                    combined[name] = value
            if weighed and len(weighed) == len(group):
                values = {rank: rows[rank].get("weight_norms", {}).get(name) for rank in group if name not in refused[rank]}
                value, by_rank, missed, _ = _combine(values, counts)
                if not missed:
                    item["weight_norm"] = {"whole": value, "by_rank": by_rank, "slice": True}
            if item:
                made["params"][name] = item
        if weighed and len(weighed) != len(group):
            entries.append(_entry("weight_check_partial", [r for r in group if r not in weighed],
                                  f"no weight check on {_ranks_said(r for r in group if r not in weighed)} at this step,"
                                  f" where {_ranks_said(weighed)} ran one: the whole weight norms are not made",
                                  step=step, group=list(group)))
        entries.extend(refusals)
        for rank, missed in sorted(unread.items()):
            said = rows[rank].get("grads_not_read") or frozenset()
            entries.append(_entry(
                "grads_not_read", [rank], f"{_ranks_said([rank])} recorded no gradient norm for its non-empty slice of"
                + (" these parameters (its record says they were not read)" if missed & said else " these parameters")
                + ", so their whole gradient norms and the total are not combined", step=step, parameters=missed,
                group=list(group)))
        if not any_grads and all(_recorded(rows[rank].get("grad_norm")) is None for rank in group):
            continue
        total = _group_total(group, rows, labels, names, combined, unread, bad_count)
        if isinstance(total, dict):
            made["grad_norm"] = total
        elif total is not None:
            entries.append(_entry("total_not_combined", group, total, step=step, group=list(group)))
    return out


def _group_total(group: tuple[int, ...], rows: Mapping[int, Mapping[str, Any]], labels: Mapping[int, Mapping[str, Any]],
                 names: list[str], combined: Mapping[str, float | str], unread: Mapping[int, Any],
                 bad_count: list[str]) -> dict[str, Any] | str | None:
    """The group's whole total gradient norm, or why it is not made (None: no rank of the group has one). A value that
    is not finite among those it is made of makes it "nan" or "inf", as `_combine` does. An unsharded parameter is
    counted once, from one rank: another rank's own value for it that is not finite shows in that rank's total under
    `by_rank` and leaves the whole total as it is."""
    totals = {rank: _recorded(rows[rank].get("grad_norm")) for rank in group}
    if all(value is None for value in totals.values()) and not combined:
        return None
    without = [rank for rank in group if totals[rank] is not None and not isinstance(rows[rank].get("grad_norms"), Mapping)]
    if without:
        return (f"{_ranks_said(without)} recorded a total gradient norm without its parameters' norms, so the whole"
                " total is not made from them")
    other = {name for rank in group for name, entry in labels[rank]["params"].items()
             if tuple(entry["ranks"]) != group} | {name for rank in group for name in labels[rank]["not_combined"]}
    if other:
        return ("some parameters of these ranks are sharded over other ranks, or are not combined (the label's"
                " not_combined), so the whole total is not made")
    if unread or bad_count:
        return "the whole total needs every parameter's whole value, and some are not combined at this step"
    lowest = min(group)
    sharded = set(names)
    own = {name: _recorded(value) for name, value in (rows[lowest].get("grad_norms") or {}).items() if name not in sharded}
    if any(value is None for value in own.values()):
        return f"rank {lowest} recorded a gradient norm that is not a number for a parameter that is not sharded"
    marker = _not_finite([*combined.values(), *own.values()])
    whole = marker or _root(sum(value * value for value in combined.values())  # type: ignore[operator]
                            + sum(v * v for v in own.values()))  # type: ignore[operator]
    return {"whole": whole, "by_rank": {str(rank): totals[rank] for rank in group}, "slice": True,
            **({"unsharded_from_rank": lowest} if own else {})}


MISSING_WHYS = ("no_records", "capture_stopped", "not_yet", "no_record", "other_launch", "not_labelled",
                "label_not_read", "launch_unknown", "rank_not_global", "not_read", "rank_collision", "other_run_id")
"""The entries that say a rank of a group has no record of the step: the group has no whole value then."""


def _is_step(record: Any) -> bool:
    """A training step's record: a mapping, not a scalar row, with an integer step."""
    return (isinstance(record, Mapping) and not is_scalar_record(record) and isinstance(record.get("step"), int)
            and not isinstance(record.get("step"), bool))


def _training(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(r) for r in records if _is_step(r)]


def _keep_label(labels: dict[Any, dict[str, Any] | None], record: Mapping[str, Any]) -> None:
    """Keep in `labels` the newest label the record's attempt wrote, None for an attempt that wrote none yet."""
    found = label_of(record)
    attempt = record.get("attempt", 0)
    if found is not None or attempt not in labels:
        labels[attempt] = found if found is not None else labels.get(attempt)


def _rank_data(records: list[dict[str, Any]]) -> tuple[dict[Any, dict[str, Any] | None], list[dict[str, Any]]]:
    """One rank's labels by attempt (the newest label each attempt wrote, None for an attempt that wrote none) and its
    records as the detectors resolve them, slim."""
    labels: dict[Any, dict[str, Any] | None] = {}
    for record in records:
        _keep_label(labels, record)
    return labels, [_slim(r) for r in _ev_records.resolve_attempts(records)]


_KEPT_OUT_WORDS = {
    "not_labelled": "rank {rank}'s records carry no slice label: written before TensorQuill labelled slices, or nothing"
                    " was sharded in its attempts, so none of them is combined with this start's ({launch})",
    "label_not_read": "the store's reader could not read extra_json, where the slice label travels, on some of rank"
                      " {rank}'s records and found no label on the others, so none of them is combined with this"
                      " start's ({launch})",
    "launch_unknown": "rank {rank}'s records label its slices with no launch, so they cannot be shown to be of this"
                      " start ({launch}) and none of them is combined with it",
}
"""What a step's entry says of a rank none of whose records is of a start (the reason of its newest such attempt)."""


def _launch_said(launch: Any) -> str:
    return f"launch {launch[:8]}" if isinstance(launch, str) else "an unknown launch"


def _series(data: Mapping[int, tuple[Mapping[Any, Any], list[dict[str, Any]]]], *, stops: Mapping[int, Any],
            ended: Iterable[int], held_out: Mapping[int, tuple[str, str]] | None = None) -> dict[str, Any]:
    """`whole_series` from each rank's `(labels by attempt, slim records)`."""
    ended = set(ended)
    held_out = dict(held_out or {})
    data = {rank: found for rank, found in data.items() if rank not in held_out}
    if not any(label is not None for labels, _ in data.values() for label in labels.values()):
        return {"steps": [], "not_checked": [_entry("not_labelled", data, UNLABELLED_WORDS)], "not_combined": {}}
    index: dict[Any, dict[int, dict[int, dict[str, Any]]]] = {}
    starts: dict[Any, int] = {}
    attempts: dict[Any, dict[int, set[int]]] = {}
    refused: dict[tuple[Any, int], tuple[str, str]] = {}
    not_global: dict[tuple[Any, int], dict[Any, Any]] = {}
    labelled: dict[tuple[Any, int], dict[str, Any]] = {}
    run_entries: list[dict[str, Any]] = [_entry(why, [rank], reason) for rank, (why, reason) in sorted(held_out.items())]
    kept_out: dict[int, str] = {}
    not_combined: dict[str, str] = {}
    for rank in sorted(data):
        labels, rows = data[rank]
        order = {attempt: i for i, attempt in enumerate(labels)}
        for attempt, found in labels.items():
            if found is not None and found["launch"] is not None and found.get("rank") not in (None, rank):
                not_global.setdefault((found["launch"], rank), {}).setdefault(attempt, [found["rank"], None, None])
        unlabelled: dict[Any, list[int]] = {}
        unknown: dict[Any, list[int]] = {}
        unread_label: set[Any] = set()
        newest: Any = None
        for row in rows:
            attempt = row["attempt"]
            found = labels.get(attempt)
            if found is None or found["launch"] is None:
                newest = attempt
            if found is None:
                held = unlabelled.setdefault(attempt, [row["step"], row["step"]])
                held[0], held[1] = min(held[0], row["step"]), max(held[1], row["step"])
                if row.get("label_unread"):
                    unread_label.add(attempt)
                continue
            launch = found["launch"]
            if launch is None:
                held = unknown.setdefault(attempt, [row["step"], row["step"]])
                held[0], held[1] = min(held[0], row["step"]), max(held[1], row["step"])
                continue
            if (launch, rank) in not_global:
                held = not_global[(launch, rank)].get(attempt)
                if held is not None:
                    held[1] = row["step"] if held[1] is None else min(held[1], row["step"])
                    held[2] = row["step"] if held[2] is None else max(held[2], row["step"])
                continue
            not_combined.update(found["not_combined"])
            labelled[(launch, rank)] = found
            index.setdefault(launch, {}).setdefault(rank, {})[row["step"]] = row
            whole = _count(attempt)
            if whole is not None:
                starts[launch] = min(starts.get(launch, whole), whole)
                attempts.setdefault(launch, {}).setdefault(rank, set()).add(order[attempt])
        for attempt, (first, last) in unlabelled.items():
            if attempt in unread_label:
                run_entries.append(_entry("label_not_read", [rank], f"the store's reader could not read extra_json, where"
                                          f" the slice label travels, on some of rank {rank}'s records of attempt"
                                          f" {attempt} (steps {first} to {last}) and found no label on the others, so"
                                          " they are not combined", first_step=first, last_step=last, attempt=attempt))
                continue
            run_entries.append(_entry("not_labelled", [rank], f"rank {rank}'s records of attempt {attempt} (steps {first}"
                                      f" to {last}) carry no slice label: written before TensorQuill labelled slices,"
                                      " or nothing was sharded in that attempt, so they are not combined",
                                      first_step=first, last_step=last, attempt=attempt))
        if newest is not None and not any(label is not None and label["launch"] is not None
                                          for label in labels.values()):
            kept_out[rank] = ("launch_unknown" if newest in unknown else "label_not_read" if newest in unread_label
                              else "not_labelled")
        for attempt, (first, last) in unknown.items():
            run_entries.append(_entry("launch_unknown", [rank], f"rank {rank}'s attempt {attempt} (steps {first} to"
                                      f" {last}) recorded no launch, so its slices cannot be shown to be of the same"
                                      " start as the other ranks' and are not combined", first_step=first,
                                      last_step=last, attempt=attempt))
    for (launch, rank), by_attempt in sorted(not_global.items(), key=lambda item: (item[0][1], str(item[0][0]))):
        for attempt, (other, first, last) in sorted(by_attempt.items(), key=lambda item: str(item[0])):
            steps_said = f" (steps {first} to {last})" if first is not None else ""
            reason = (f"rank {rank}'s records of attempt {attempt}{steps_said} were written by the process the job's"
                      f" process group numbers rank {other}: the rank in the records is not the job's global rank (a"
                      " local rank, say, on a node after the first), so the slices of rank"
                      f" {rank} in this start ({_launch_said(launch)}) are refused and not combined")
            refused[(launch, rank)] = ("rank_not_global", reason)
            run_entries.append(_entry("rank_not_global", [rank], reason, label_rank=other, attempt=attempt,
                                      **({"first_step": first, "last_step": last} if first is not None else {})))
    for launch, rank in refused:
        index.get(launch, {}).pop(rank, None)
        attempts.get(launch, {}).pop(rank, None)
    for launch in [launch for launch, held in index.items() if not held]:
        del index[launch]
    recorded = {rank for rank, (_, rows) in data.items() if rows}
    steps: list[dict[str, Any]] = []
    for launch in _in_order(index, starts, attempts):
        held = index[launch]

        def missing(rank: int, step: int, launch: Any = launch, held: Any = held) -> tuple[str, str, dict[str, Any]]:
            stop = stops.get(rank)
            if rank in held_out:
                return (*held_out[rank], {})
            if rank not in recorded:
                return ("no_records", f"rank {rank} has stored no records, so the slices it holds are missing", {})
            if (launch, rank) in refused:
                return (*refused[(launch, rank)], {})
            if isinstance(stop, int) and step >= stop:
                return ("capture_stopped", f"rank {rank}'s capture stopped before step {stop}, so from that step on"
                        " the slices it holds are missing", {"from_step": stop})
            if rank not in held and rank in kept_out:
                return (kept_out[rank], _KEPT_OUT_WORDS[kept_out[rank]].format(rank=rank, launch=_launch_said(launch)),
                        {})
            if rank not in held:
                return ("other_launch", f"rank {rank} has no record of this start ({_launch_said(launch)}): its records"
                        " are of another start, which is never combined with this one", {})
            newest = max(held[rank])
            if step > newest and rank not in ended:
                return ("not_yet", f"rank {rank} has written through step {newest} of this start and not yet this"
                        " step: combined once it has", {"through_step": newest})
            if step > newest:
                return ("no_record", f"rank {rank} ended at step {newest} of this start and wrote no later step",
                        {"through_step": newest})
            return ("no_record", f"rank {rank} has no record of this step", {})

        for step in sorted({s for rows in held.values() for s in rows}):
            rows = {rank: by_step[step] for rank, by_step in held.items() if step in by_step}
            labels = {rank: labelled[(launch, rank)] for rank in rows}
            steps.append(combine_step(step, rows, labels, lambda rank, step=step, missing=missing: missing(rank, step),
                                      launch=launch))
    return {"steps": steps, "not_checked": run_entries, "not_combined": not_combined}


def _in_order(launches: Iterable[Any], starts: Mapping[Any, int],
              attempts: Mapping[Any, Mapping[int, set[int]]]) -> list[Any]:
    """The launches oldest first. Compare the order in which attempts first appeared on the lowest rank in both
    launches, even if its clock went backwards. Only launches with no rank in common use their lowest timestamps."""

    def compare(one: Any, other: Any) -> int:
        common = sorted(set(attempts.get(one, {})) & set(attempts.get(other, {})))
        if common:
            first, second = min(attempts[one][common[0]]), min(attempts[other][common[0]])
        else:
            first, second = starts.get(one, 0), starts.get(other, 0)
        if first != second:
            return -1 if first < second else 1
        return (str(one) > str(other)) - (str(one) < str(other))

    return sorted(launches, key=cmp_to_key(compare))


def whole_series(records: Mapping[int, Iterable[Mapping[str, Any]]] | Iterable[Mapping[str, Any]], *,
                 stops: Mapping[int, Any] | None = None, ended: Iterable[int] = (),
                 held_out: Mapping[int, tuple[str, str]] | None = None) -> dict[str, Any]:
    """Every step's whole values from every rank's records of one run (a mapping of rank to its records, every
    attempt, or the records of every rank together): `{"steps": [combine_step's entry, ...], "not_checked": [...],
    "not_combined": {parameter: reason}}`. Each rank's records are resolved across attempts as the detectors resolve
    them, and paired with the other ranks' by launch (the start every rank of one launch shares), never by attempt,
    which is each process's own clock: slices of different starts are never combined. `stops` gives each rank
    whose capture stopped the first step it did not record (`stops_from_status`), `ended` the ranks that wrote their last record (a rank behind the
    others is otherwise `not_yet`), `held_out` the ranks whose records the reader kept out, each with the `(why, reason)`
    its entries take (`not_read`: a file that could not be read just now; `rank_collision`: two processes wrote as
    that rank; `other_run_id`: the rank's file holds records of another run). Records of several run IDs raise `ValueError`; a partly written line is not a record (the readers
    leave it out), so a step it would have held reads as not yet written. A rank whose slice label names another rank
    of the job's process group than its records do (`slices.rank`) is refused in that start, never combined
    (`rank_not_global`); starts are ordered by each rank's own attempts (`_in_order`)."""
    if isinstance(records, Mapping):
        grouped = {int(rank): _training(rows) for rank, rows in records.items()}
    else:
        grouped = {}
        for record in _training(records):
            grouped.setdefault(int(record.get("rank", 0)), []).append(record)
    _ev_records.check_one_run([r for rows in grouped.values() for r in rows])
    return _series({rank: _rank_data(rows) for rank, rows in grouped.items()}, stops=dict(stops or {}), ended=ended,
                   held_out=held_out)


class RankSlices:
    """What the judge keeps of one rank for the whole values between looks: the label each attempt wrote, and the
    newest `STEPS_HELD` step records, slim (`_slim`, its own copies, never the caller's maps), which `newest_whole`
    resolves across attempts as the readers do, so a step a later attempt rolled back is never the newest. Ranks further apart than
    the window read `not_yet` until the one behind catches up. The newest are told by attempt, in the order the attempts
    first came (`labels`) whatever their numbers, then by step. A late row goes to its place among them, so what is held
    is what the same rows leave when they come in order, and no row let go is newer than one held.

    A refusal can outlive the window. Keep the newest such row per shard group (`refused`) and the exact steps at
    which this attempt read a weight norm (`checked`, one packed Int64 per check, no values or space for gaps).
    A rank's own later check cannot prove recovery. Only the same step on every rank can, even if it is followed
    by many checks on just one rank. Both histories end at the next attempt."""

    __slots__ = ("rank", "labels", "rows", "refused", "checked")

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.labels: dict[Any, dict[str, Any] | None] = {}
        self.rows: list[dict[str, Any]] = []
        self.refused: dict[tuple[int, ...], dict[str, Any]] = {}
        self.checked = array("q")

    def feed(self, records: Iterable[Mapping[str, Any]]) -> None:
        for record in records:
            if not _is_step(record) or record.get("rank", 0) != self.rank:
                continue
            known = len(self.labels)
            _keep_label(self.labels, record)
            if len(self.labels) > known:  # another attempt begins
                self.refused, self.checked = {}, array("q")
            order = list(self.labels)
            row = _slim(record)
            insort(self.rows, row, key=lambda row: (order.index(row["attempt"]), row["step"]))
            step = row["step"]
            if row["attempt"] == order[-1] and 0 <= step <= BOUNDS["step"][0]:
                i = (len(self.checked) if not self.checked or step > self.checked[-1]
                     else bisect_left(self.checked, step))
                known_step = i < len(self.checked) and self.checked[i] == step
                if _weights_read(row):
                    if not known_step:
                        self.checked.insert(i, step)
                elif known_step:
                    self.checked.pop(i)
            if len(self.rows) > STEPS_HELD:
                self._let_go(self.rows.pop(0))

    def _let_go(self, row: dict[str, Any]) -> None:
        """Keep the newest refusal of a weight slice for each group when it leaves the window."""
        attempt, step = row["attempt"], row["step"]
        if attempt != next(reversed(self.labels)) or step == self.rows[0]["step"]:
            return  # of an attempt replaced since, or written again on a row still held
        self.refused = {group: kept for group, kept in self.refused.items() if kept["step"] != step}
        if row.get("weights_not_read") or ("label_unread" in row and "weight_norms" in row):
            label = self.labels[attempt]  # until it comes, the row is kept under no group
            groups: set[tuple[int, ...]] = {tuple(e["ranks"]) for e in label["params"].values()} if label else {()}
            for group in groups:
                if (not label or _weights_refused(row, label["params"], group)) and (
                        group not in self.refused or step > self.refused[group]["step"]):
                    self.refused[group] = row


def _recovered(checks: list[array[int]], refused: int, complete: set[int]) -> bool:
    """Did all ranks check again at one step outside the common window? Search only after the refusal."""
    for step in reversed(min(checks, key=len)):
        if step <= refused:
            break
        if step in complete:
            continue
        for steps in checks:
            i = bisect_left(steps, step)
            if i == len(steps) or steps[i] != step:
                break
        else:
            return True
    return False


def _of_group(entry: Mapping[str, Any], group: list[int]) -> bool:
    return entry.get("group") == group


def newest_whole(ranks: Mapping[int, RankSlices], *, stops: Mapping[int, Any] | None = None,
                 ended: Iterable[int] = (), held_out: Mapping[int, tuple[str, str]] | None = None) -> dict[str, Any] | None:
    """The block the judge puts under `replica.whole_norms` in the run's cross-rank object, from each rank's
    `RankSlices` (a rank the labels name that has none has no records): for the newest start (the launch whose
    attempts began last), each shard group's newest step that every rank of the group wrote, with its whole
    values and each rank's slice beside them, the newest weight check every rank of the group ran, and under
    `not_checked` what kept a value out, with the ranks named: those at that step, and the ranks missing from the
    newest step any rank of the group wrote. A newer weight check in which a rank refused a slice takes the place of
    that weight check: only what it combined is shown, and its refusal is listed with its own step, whatever steps
    without a weight check, or with one that only some ranks of the group made, came since. A later check every rank
    of the group made ends it, also where some rank has let go of that check (`RankSlices.checked`). The newest is told
    by its step, not by when it came, and a refusal some rank has let go of (`RankSlices.refused`) is read with the
    other ranks' rows of its step: it is listed, the norms of its step are not shown. None when no rank's records label
    a slice. Bounded for the status: past `BY_RANK_MOST` slice values the ranks' values are left out, past
    `PARAMS_MOST` parameters the parameters too (the total stays), each said. `held_out` is `whole_series`'s."""
    data = {rank: (held.labels, _ev_records.resolve_attempts(list(held.rows))) for rank, held in ranks.items()}
    if not any(label is not None for labels, _ in data.values() for label in labels.values()):
        return None
    series = _series(data, stops=dict(stops or {}), ended=ended, held_out=held_out)
    gone = {row["step"] for held in ranks.values() for row in held.refused.values()}
    past = _series({rank: (labels, [*ranks[rank].refused.values(), *(row for row in rows if row["step"] in gone)])
                    for rank, (labels, rows) in data.items()}, stops={}, ended=(), held_out=held_out)["steps"]
    entries: list[dict[str, Any]] = []
    block: dict[str, Any] = {"v": WHOLE_VERSION, "launch": None, "groups": [], "not_checked": entries}
    if series["not_combined"]:
        named = sorted(series["not_combined"].items())
        block["not_combined"] = dict(named[:PARAMS_MOST])
        if len(named) > PARAMS_MOST:
            block["not_combined_omitted"] = len(named) - PARAMS_MOST
    steps = series["steps"]
    if steps:
        launch = steps[-1]["launch"]
        block["launch"] = launch
        mine = [entry for entry in steps if entry["launch"] == launch]
        read = {}
        for rank, held in ranks.items():
            latest = held.labels.get(next(reversed(held.labels), None))
            if (latest and latest["launch"] == launch and rank not in (held_out or {})
                    and all(label["rank"] in (None, rank) for label in held.labels.values()
                            if label and label["launch"] == launch)):
                read[rank] = held.checked
        for group in sorted({tuple(g["ranks"]) for entry in mine for g in entry["groups"]}):
            ranks_of = list(group)
            made: dict[str, Any] = {"ranks": ranks_of, "step": None, "params": {}}
            block["groups"].append(made)
            having = [e for e in mine if any(g["ranks"] == ranks_of for g in e["groups"])]
            complete = [e for e in having
                        if not any(_of_group(n, ranks_of) and n["why"] in MISSING_WHYS for n in e["not_checked"])]
            if complete:
                newest = complete[-1]
                found = next(g for g in newest["groups"] if g["ranks"] == ranks_of)
                made["step"] = newest["step"]
                made["params"] = {name: {"grad_norm": item["grad_norm"]} for name, item in found["params"].items()
                                  if "grad_norm" in item}
                if "grad_norm" in found:
                    made["grad_norm"] = found["grad_norm"]
                entries.extend(n for n in newest["not_checked"] if _of_group(n, ranks_of))
            if having and having[-1] is not (complete[-1] if complete else None):
                entries.extend(n for n in having[-1]["not_checked"] if _of_group(n, ranks_of) and n["why"] in MISSING_WHYS)
            # Read a refusal that left the window together with any peers that still hold the step.
            let_go = {row["step"] for rank in group if rank in ranks for row in ranks[rank].refused.values()}
            checks = [e for e in past if e["launch"] == launch and e["step"] in let_go] + having
            for entry in sorted(checks, key=lambda e: e["step"], reverse=True):  # at one step, the one let go first
                refused = any(_of_group(n, ranks_of) and n["why"] == "weights_not_read" for n in entry["not_checked"])
                if refused and _recovered([read.get(rank, array("q")) for rank in group], entry["step"],
                                          {e["step"] for e in complete}):
                    break
                weighed = next((g["params"] for g in entry["groups"] if g["ranks"] == ranks_of), {})
                weights = {name: item["weight_norm"] for name, item in weighed.items() if "weight_norm" in item}
                if weights and entry["step"] not in let_go:
                    made["weights"] = {"step": entry["step"], "params": weights}
                if refused:
                    # A rank is said to have no record there only while every rank's window reaches back to that step.
                    reached = bool(complete) and complete[0]["step"] <= entry["step"]
                    entries += [n for n in entry["not_checked"] if _of_group(n, ranks_of) and n not in entries and (
                        n["why"] in ("weights_not_read", "weight_check_partial") or reached and n["why"] in MISSING_WHYS)]
                if weights or refused:
                    break
        # A refusal in a previous attempt still prevents showing an older weight as current. Its reason belongs
        # to the historical series only, just as when the row has already left the window.
        previous = {(rank, row["step"]) for rank, (labels, rows) in data.items() for row in rows
                    if row["attempt"] != next(reversed(labels))}
        entries[:] = [n for n in entries if n["why"] != "weights_not_read" or (n["ranks"][0], n["step"]) not in previous]
    entries.extend(series["not_checked"])
    return _bounded(block)


def _bounded(block: dict[str, Any]) -> dict[str, Any]:
    for made in block["groups"]:
        params = made.get("params") or {}
        if len(params) > PARAMS_MOST:
            made["params_omitted"] = len(params)
            made["params"] = {}
            made.pop("weights", None)
        elif len(params) * len(made["ranks"]) > BY_RANK_MOST:
            for item in params.values():
                item["grad_norm"] = {k: v for k, v in item["grad_norm"].items() if k != "by_rank"}
            for item in (made.get("weights") or {}).get("params", {}).values():
                item.pop("by_rank", None)
            made["by_rank_omitted"] = True
    return block


def stops_from_status(status: Mapping[str, Any] | None) -> dict[int, int]:
    """Each rank whose capture stopped (`capture_stopped_in`, the decision every reader takes) with the first step
    it did not record: the one after the step the stop came after, 0 for a stop before any step."""
    out: dict[int, int] = {}
    for rank, stop in _ev_status.capture_stopped_in(status).items():
        step = stop.get("step")
        out[rank] = step + 1 if isinstance(step, int) and not isinstance(step, bool) else 0
    return out


def ended_from_status(status: Mapping[str, Any] | None) -> set[int]:
    """The ranks the status says ended (`finished` or `capture_stopped`): none of them writes a later step."""
    return {entry["rank"] for entry in (status or {}).get("ranks") or ()
            if isinstance(entry, Mapping) and isinstance(entry.get("rank"), int) and not isinstance(entry.get("rank"), bool)
            and entry.get("state") in ("finished", "capture_stopped")}


def stops_from_ends(run_ends: Mapping[int, Any]) -> dict[int, int]:
    """`stops_from_status` for a run kept as records files: each rank whose stop notice beside its file
    (`sink.read_end_marker` reads `capture_stopped`) says its capture stopped, with the first step it did not
    record."""
    return stops_from_status({"ranks": [{"rank": rank, "capture_stopped": dict(end)} for rank, end in run_ends.items()
                                        if isinstance(end, Mapping) and end.get("state") == "capture_stopped"]})


def ended_from_ends(run_ends: Mapping[int, Any]) -> set[int]:
    """The ranks whose file a session closed (its end marker reads `closed`) or whose capture stopped: none of them
    writes a later step."""
    return {rank for rank, end in run_ends.items()
            if isinstance(end, Mapping) and end.get("state") in ("closed", "capture_stopped")}


def said_elsewhere(entries: Iterable[dict[str, Any]], elsewhere: Mapping[int, Iterable[str]]) -> None:
    """Say, on each entry of a rank with no records (`no_records`), the other run IDs the same folder or store holds
    records of that rank under (`elsewhere`, by rank), as `other_run_ids`: a rank that did not get rank 0's run ID
    at `init` (its process group's store could not be reached, or its wait ran out) writes under one of its own, and
    records of two run IDs are never combined."""
    for entry in entries:
        if entry.get("why") != "no_records":
            continue
        found = sorted({str(run) for rank in entry.get("ranks") or () for run in elsewhere.get(rank, ())})
        if not found:
            continue
        shown = ", ".join(found[:PARAMETERS_LISTED]) + (f" and {len(found) - PARAMETERS_LISTED} more"
                                                         if len(found) > PARAMETERS_LISTED else "")
        entry["other_run_ids"] = found[:PARAMETERS_LISTED]
        entry["reason"] = (f"{entry['reason']}; records of {_ranks_said(entry.get('ranks') or ())} are here under"
                           f" another run ID ({shown}): a rank that did not get rank 0's run ID at init writes under"
                           " one of its own, and records of two run IDs are never combined")


def whole_norms(source: str | Path) -> dict[str, Any]:
    """Every step's whole values of a run folder in a server's store (`runs/<run_id>`): `whole_series` over every
    `rank=<n>` folder's stored records (every attempt; reading the parts needs pyarrow), with the stops and the
    ended ranks the run's status (`watchdog.json`) gives. A rank the labels name that has no folder is
    `no_records`. Of a folder of records files every rank writes to, the run its all-ranks view reads
    (`evidence_all_ranks.records_whole_norms`)."""
    from . import evidence_all_ranks as _ev_all_ranks

    found = _ev_all_ranks.records_whole_norms(source)
    if found is not None:
        return found
    folder = Path(source)
    records: dict[int, list[dict[str, Any]]] = {}
    for entry in sorted(folder.iterdir()):
        number = _ev_records.rank_number(entry.name)
        if number is not None and entry.is_dir():
            records[number] = _ev_records.load_records(folder, rank=number, all_attempts=True)
    status = _ev_status.read_watchdog(folder / "watchdog.json")
    return whole_series(records, stops=stops_from_status(status), ended=ended_from_status(status))


def fold_whole(evidence: dict[str, Any], status: Mapping[str, Any] | None) -> None:
    """Put the judge's whole values (the status's `replica.whole_norms`) into an all-ranks view as they are, under
    `whole_norms`. No part is opened. Nothing is added to the view's `not_checked` or its run state: what kept a
    whole value out stays in the block's own `not_checked`, with its ranks, and `whole_lines` says it."""
    replica = status.get("replica") if isinstance(status, Mapping) else None
    found = replica.get(WHOLE_CHECK) if isinstance(replica, Mapping) else None
    if isinstance(found, Mapping):
        evidence[WHOLE_CHECK] = dict(found)


def _norm(value: Any) -> str:
    """A whole value in words: six significant digits, the sink's string for one that is not finite."""
    found = _recorded(value)
    return found if isinstance(found, str) else f"{found:.6g}" if found is not None else "not a number"


def whole_lines(evidence: Mapping[str, Any]) -> list[str]:
    """The all-ranks view's lines on the whole values: each shard group's newest step every one of its ranks wrote
    and its whole total gradient norm (each rank's own value is over its slice), then every entry of the block's
    `not_checked`, naming its ranks and why. Empty without a block."""
    block = evidence.get(WHOLE_CHECK)
    if not isinstance(block, Mapping):
        return []
    lines = []
    for group in block.get("groups") or ():
        if not isinstance(group, Mapping):
            continue
        ranks = _ranks_said(group.get("ranks") or ())
        step = group.get("step")
        if step is None:
            lines.append(f"Whole norms ({ranks}, slices combined): none yet; each rank's own norms are over its slices")
            continue
        total = group.get("grad_norm")
        said = (f", whole gradient norm {_norm(total.get('whole'))}" if isinstance(total, Mapping) else "")
        count = len(group.get("params") or {}) or group.get("params_omitted") or 0
        lines.append(f"Whole norms ({ranks}, slices combined): step {step}{said}, {count} sharded parameters;"
                     " each rank's own norms are over its slices")
    for entry in block.get("not_checked") or ():
        if isinstance(entry, Mapping):
            where = f" at step {entry['step']}" if "step" in entry else ""
            lines.append(f"Whole norms not checked{where} ({_ranks_said(entry.get('ranks') or ())}):"
                         f" {entry.get('reason')}")
    lines += [f"Whole norms {said}" for said in not_combined_said(block.get("not_combined") or {})]
    return lines


def not_combined_said(not_combined: Mapping[str, Any]) -> list[str]:
    """One phrase a reason: "not combined for <how many> sharded parameters (<the first PARAMETERS_LISTED names>):
    <reason>"."""
    by_reason: dict[str, list[str]] = {}
    for name, reason in not_combined.items():
        by_reason.setdefault(str(reason), []).append(str(name))
    out = []
    for reason, names in by_reason.items():
        more = len(names) - PARAMETERS_LISTED
        shown = ", ".join(names[:PARAMETERS_LISTED]) + (f" and {more} more" if more > 0 else "")
        out.append(f"not combined for {len(names)} sharded parameter{'s' if len(names) != 1 else ''} ({shown}): {reason}")
    return out


NOT_SENT_WORDS = ("the whole values did not fit in the intake's cap beside the rest of the run's cross-rank object, so"
                  " they are not sent; the readers of records (whole_norms, MCP get_series with whole) give them")


def not_sent(block: Mapping[str, Any]) -> dict[str, Any]:
    """What the judge sends in place of a block that would put the cross-rank object over the intake's cap."""
    ranks = sorted({rank for group in block.get("groups") or () for rank in group.get("ranks") or ()})
    return {"v": WHOLE_VERSION, "launch": block.get("launch"), "groups": [],
            "not_checked": [_entry("not_sent", ranks, NOT_SENT_WORDS)]}


class SliceWords:
    """What one rank's evidence says of its slices (`slices`): the newest label among the records fed, as a block
    that names how many parameters' norms here are a slice's, the ranks whose slices make the whole, and that the
    whole values are the all-ranks view's; and, when the newest record with a `clip_grad_norm` marks it whole
    (`clip_grad_norm_whole`, `record_grad_norm(whole=True)`), that it is the job's total and not a slice's. The
    detectors still judge this rank on its slices; no rule reads it."""

    __slots__ = ("label", "clip_whole")

    def __init__(self) -> None:
        self.label: dict[str, Any] | None = None
        self.clip_whole = False

    def feed(self, records: Iterable[Mapping[str, Any]]) -> None:
        for record in records:
            found = label_of(record) if LABEL_KEY in record else None
            if found is not None:
                self.label = found
            if "clip_grad_norm" in record:
                self.clip_whole = record.get("clip_grad_norm_whole") is True

    def result(self) -> dict[str, Any] | None:
        if self.label is None:
            return None
        params, other = self.label["params"], self.label["not_combined"]
        ranks = sorted({rank for entry in params.values() for rank in entry["ranks"]})
        said = []
        if params:
            said.append(f"the gradient and weight norms of the {len(params)} sharded"
                        f" parameter{'s' if len(params) != 1 else ''} here are each {SLICE_WORDS}, and the total"
                        f" gradient norm is over this rank's slices; the whole values ({_ranks_said(ranks)}'s slices"
                        " combined) are the all-ranks view's (whole_norms)")
        said += not_combined_said(other)
        if self.clip_whole:
            said.append("clip_grad_norm is the job's total, reduced across ranks before it was recorded, the same on"
                        " every rank and not this rank's slice")
        words = "; ".join(said) + "; the detectors judge this rank on its own values"
        return {"parameters": len(params), "ranks": ranks, **({"not_combined": dict(other)} if other else {}),
                **({"clip_grad_norm": "whole"} if self.clip_whole else {}), "words": words}
