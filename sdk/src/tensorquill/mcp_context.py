"""`get_step_context`: one training-step occurrence of one rank, as the MCP tool answers it.

The row is located by its rank, its attempt and its occurrence among the attempt's rows at the step, all read from
every row of the rank before the rollbacks are resolved (`Source.rank_records(..., history=True)`), so a row a later
attempt rolled back can be read and a step written twice is two rows. Without `attempt` the attempt is the one whose
row at the step counts in the run as it stands; without `occurrence` the row is the attempt's last written at the step,
which on a records file is the last point a default `get_series` call shows there and on a store the one row it kept.

The reply gives the row's own numbers (`step_metrics`: the identified training loss apart from the logged values), its
batch, its layers ranked by `abs_max` and its parameters by one metric (`grad_norm`, else `update_rms`, else
`weight_norm`), each against the attempt's prior step alone (`_prior`), each companion with its prior value beside it
where both rows have one (`_companion`); the attempt's last save before the step, else the save the judge's resume
checks take as in force where the attempt began (`_save_in_force`, the judge's own `ResumeState.save_in_force`); its
last probe at or before the step; its logged values at the step; and the rank's incidents at the step that name this
attempt, each the entry `list_incidents` gives, with a sentence beside an empty list for a step the incidents read do
not reach (`_not_judged`). The answer is cut to the reply as it is sent, the sanitizer included (`_shed`), so every
count says what the reply holds. Nothing of another rank or another attempt is read
in place of what was asked: a rank with no records is answered as missing with the ranks that have them, and an absent
attempt, an occurrence the attempt does not hold, a step it did not write, an evidence file with no records beside it
and a store without pyarrow are refused.

The ranking (`_ranked`) puts each name in one of five buckets, in this order: a non-finite current value (NaN before
the infinities), a finite rise from a previous zero (by the current value's size, never divided), a finite ratio of
sizes (by the ratio, then the size of the change, then the current size), a current value with no finite previous one
(by the current size), and zero both times; ties go by the name's code points. A name of the current or the previous
row that has no current value is counted apart (`missing_current`) and listed only when every name is one. The two
lists are cut to `top_k`, then, for a reply that does not fit, from the end of the longer one (the parameters' on a
tie), at least one entry each, with the counts said after both cuts.

Of the evidence modules it reads `evidence_common`, `evidence_whole`, `evidence_records` (through `mcp_source`),
`data_checks` and `manifest`; of the MCP modules `mcp_source`, `mcp_series` and `mcp_render`, and `mcp_protocol`'s
sanitizer at call time (that module imports the tools). It imports no optional
package.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Callable, Mapping

from . import data_checks as _data
from . import evidence_common as _ev_common
from . import evidence_whole as _ev_whole
from . import manifest as _manifest
from . import mcp_series as _series
from . import mcp_source as _src
from .mcp_render import _brief, _entries, _rank_entry, _strict_number
from .mcp_source import Source, ToolError, _integer, _ranges

TOP_K_DEFAULT = 10
TOP_K_MOST = 32
PEERS_LISTED = 64
ATTEMPTS_LISTED = 16
EVALUATIONS_LISTED = 16
INCIDENTS_LISTED = 16
BUCKETS = ("non_finite", "zero_baseline_rise", "finite_ratio", "no_previous_step", "unchanged_zero")
MISSING_CURRENT = "missing_current"
METRIC_FIELDS = (("grad_norm", "grad_norms"), ("update_rms", "update_rms"), ("weight_norm", "weight_norms"))
LAYER_COMPANIONS = ("std", "zero_frac")
STEP_METRICS = ("training_loss", "scalars", "lr", "grad_norm", "clip_grad_norm", "step_skipped")
UNASSOCIATED = "unassociated_no_verified_checkpoint_match"
STORED_ROWS = "stored_rows_only"

SCOPE_WORDS = ("Every number here is from rank {rank}'s own records, and nothing is combined from another rank:"
               " `rank_local_shard` marks a parameter whose values are over this rank's slice of it, as its slice label"
               " says, `unsharded` a value of a run of one rank, and `unknown` one whose records do not say which it is.")
STORED_WORDS = ("Only stored rows are counted: the store keeps an attempt's training row only when its step is above the"
                " last it kept for that attempt, so a step written again is not stored, and a row the store did not"
                " keep, or a row sent again and answered as replayed, is no second write of this step.")
STORE_REFUSAL_WORDS = (" The store keeps an attempt's training row only when its step is above the last it kept for that"
                       " attempt, so a training step written again is not stored and cannot be read here.")


def as_number(value: Any) -> float | None:
    """A recorded value as a float, NaN and the infinities included (also as the strings the capture writes for them),
    or None for no value: absent, a bool, other text, anything else, or an integer too large for a float."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        try:
            return float(value)
        except OverflowError:
            return None
    if isinstance(value, float):
        return value
    if value in ("nan", "inf", "-inf"):
        return float(value)
    return None


def _entry(name: str, current: Any, previous: Any) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    c = as_number(current)
    if c is None:
        return None
    p = as_number(previous)
    entry: dict[str, Any] = {"name": name, "value": c}
    if p is not None:
        entry["previous"] = p
    if not math.isfinite(c):
        return (0, 0 if math.isnan(c) else 1, name), {**entry, "bucket": BUCKETS[0]}
    if p is None or not math.isfinite(p):
        return (3, -abs(c), name), {**entry, "bucket": BUCKETS[3]}
    entry["delta"] = c - p
    if p == 0:
        if c == 0:
            return (4, name), {**entry, "bucket": BUCKETS[4]}
        return (1, -abs(c), name), {**entry, "bucket": BUCKETS[1]}
    ratio = abs(c) / abs(p)
    entry["ratio"] = ratio
    return (2, -ratio, -abs(c - p), -abs(c), name), {**entry, "bucket": BUCKETS[2]}


def _ranked(current: Mapping[str, Any] | None,
            previous: Mapping[str, Any] | None) -> tuple[list[dict[str, Any]], list[str]]:
    """Every name of the current or the previous values ranked in the five buckets, and apart from them, by name, the
    names with no current value. `previous` None: there is no prior row to compare with."""
    current = current or {}
    before = previous or {}
    keyed, missing = [], []
    for name in set(current) | set(before):
        made = _entry(name, current.get(name), before.get(name))
        if made is None:
            missing.append(name)
        else:
            keyed.append(made)
    keyed.sort(key=lambda pair: pair[0])
    return [entry for _, entry in keyed], sorted(missing)


def _prior(rows: list[Mapping[str, Any]], index: int) -> int | None:
    """The place in `rows` (one attempt's training rows in the order written) of the prior step of `rows[index]`: among
    the rows written before it, the last write of the greatest step below its step; None when there is none."""
    step = int(rows[index]["step"])
    best: int | None = None
    for place in range(index):
        found = int(rows[place]["step"])
        if found < step and (best is None or found >= int(rows[best]["step"])):
            best = place
    return best


def _parameter_metric(row: Mapping[str, Any]) -> str | None:
    for metric, field in METRIC_FIELDS:
        if isinstance(row.get(field), Mapping) and row[field]:
            return metric
    return None


def _metric_values(row: Mapping[str, Any] | None, field: str) -> Mapping[str, Any] | None:
    if row is None:
        return None
    found = row.get(field)
    return found if isinstance(found, Mapping) else None


def _layer_values(row: Mapping[str, Any] | None, stat: str) -> dict[str, Any] | None:
    layers = _metric_values(row, "layers")
    if layers is None:
        return None
    return {name: stats.get(stat) if isinstance(stats, Mapping) else None for name, stats in layers.items()}


def _shown(value: Any) -> Any:
    number = as_number(value)
    return None if number is None else _strict_number(number)


def _label(rows: list[Mapping[str, Any]], index: int) -> dict[str, Any] | None:
    """The attempt's newest slice label written at or before `rows[index]`."""
    for row in reversed(rows[: index + 1]):
        found = _ev_whole.label_of(row)
        if found is not None:
            return found
    return None


def _parameter_scope(name: str, label: Mapping[str, Any] | None, world_size: int | None) -> str:
    """`rank_local_shard` for a parameter the slice label names as sliced or as sharded and not combinable, unless its
    reason is that its layout could not be read; `unsharded` in a run of one rank; else `unknown`."""
    if label is not None:
        if name in label["params"]:
            return "rank_local_shard"
        reason = label["not_combined"].get(name)
        if reason is not None:
            return "unknown" if reason == _ev_whole.LAYOUT_NOT_READ_WORDS else "rank_local_shard"
    return "unsharded" if world_size == 1 else "unknown"


def _companion(entry: dict[str, Any], name: str, current: Any, previous: Any) -> None:
    """A companion of a layer or a parameter alike: its value where the row has one, with its value at the prior step
    (`prev_<name>`) beside it where that row has one too."""
    if (value := _shown(current)) is not None:
        entry[name] = value
        if (before := _shown(previous)) is not None:
            entry[f"prev_{name}"] = before


def _changes(kind: str, row: Mapping[str, Any], prior: Mapping[str, Any] | None, top_k: int,
             label: Mapping[str, Any] | None, world_size: int | None) -> dict[str, Any]:
    """One ranked list: `layer` by abs_max with std and zero_frac beside it, `parameter` by the first metric the row
    carries with the other two beside it; each against `prior` for the same metric alone."""
    plural = "layers" if kind == "layer" else "parameters"
    key = "module" if kind == "layer" else "parameter"
    if kind == "layer":
        metric: str | None = "abs_max"
        current, previous = _layer_values(row, "abs_max"), _layer_values(prior, "abs_max")
    else:
        metric = _parameter_metric(row)
        field = dict(METRIC_FIELDS).get(metric or "")
        current = _metric_values(row, field) if field else None
        previous = _metric_values(prior, field) if field else None
    if current is None and kind == "parameter":
        previous = None
    ranked, missing = _ranked(current, previous) if metric is not None else ([], [])
    pool = ranked if ranked else [{"name": name, "bucket": MISSING_CURRENT} for name in missing]
    top = []
    for found in pool[:top_k]:
        name = found["name"]
        entry: dict[str, Any] = {key: name, "rank_bucket": found["bucket"]}
        if "value" in found:
            entry[metric] = _strict_number(found["value"])
        if "previous" in found:
            entry[f"prev_{metric}"] = _strict_number(found["previous"])
        if "ratio" in found:
            entry[f"{metric}_ratio"] = _strict_number(found["ratio"])
        if "delta" in found:
            entry[f"{metric}_delta"] = _strict_number(found["delta"])
        if kind == "layer":
            for stat in LAYER_COMPANIONS:
                _companion(entry, stat, (_layer_values(row, stat) or {}).get(name),
                           (_layer_values(prior, stat) or {}).get(name))
            entry["sharding_scope"] = "unsharded" if world_size == 1 else "unknown"
        else:
            for other, other_field in METRIC_FIELDS:
                if other != metric:
                    _companion(entry, other, (_metric_values(row, other_field) or {}).get(name),
                               (_metric_values(prior, other_field) or {}).get(name))
            entry["sharding_scope"] = _parameter_scope(name, label, world_size)
        top.append(entry)
    total = len(ranked) + len(missing)
    return {f"{plural}_total": total, f"{plural}_returned": len(top), f"{plural}_omitted": total - len(top),
            "missing_current": len(missing), "shed_for_size": 0, "top_k_requested": top_k,
            "previous_step": None if prior is None else int(prior["step"]), "ranked_by": metric, "top": top}


def _saves(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return _data.record_saves(row)


def _position(save: Mapping[str, Any], row: Mapping[str, Any]) -> int | None:
    """The step a save followed: -1 for one taken before its session's first step, the carrier's step for one that does
    not say."""
    if "after_step" in save and save["after_step"] is None:
        return -1
    position = save.get("after_step", row["step"])
    return position if type(position) is int else None


def _prior_save(history: Mapping[str, Any], attempt: Any, rows: list[Mapping[str, Any]], index: int,
                first_step: Any) -> dict[str, Any]:
    """The attempt's own save taken latest before the step ran (by the step it followed, which is below the step), with
    the step whose record logged it, which can be after the step; else the save the attempt's newest load written at
    or before the row started from, with the attempt whose records logged that save, if any did."""
    step = int(rows[index]["step"])
    best: tuple[int, dict[str, Any]] | None = None
    for row in rows:
        for save in _saves(row):
            place = _position(save, row)
            if place is not None and place < step and (best is None or place >= best[0]):
                best = (place, {"saved_after_step": None if place == -1 else place,
                                "logged_at_step": int(row["step"]), "attempt": attempt})
    if best is not None:
        return {"nearest_prior_save": best[1]}
    loaded = next((int(row["step"]) for row in rows[: index + 1] if _data._load(row) is not None), None)
    in_force = _save_in_force(history, attempt)
    if in_force is not None:
        if loaded is not None and loaded == first_step:
            return {"nearest_prior_save": {**in_force, "via_load": True}}
        return {"nearest_prior_save": in_force,
                "note": f"Attempt {attempt} recorded no load where it began, at step {first_step}; this is the save in"
                        " force there, from which the resume checks judge it."}
    if loaded is not None:
        return {"nearest_prior_save": None,
                "note": f"Attempt {attempt} recorded no save before step {step}, and the save its load at step {loaded}"
                        f" started from is not in this rank's records before step {first_step}, where its training rows"
                        " begin. No other save is used."}
    return {"nearest_prior_save": None,
            "note": f"Attempt {attempt} recorded no save before step {step} and no load; its training rows begin at step"
                    f" {first_step}. No save of another attempt is used."}


def _fed(rows: list[Mapping[str, Any]]) -> list[tuple[int, Mapping[str, Any]]]:
    """One attempt's rows as the judge feeds them to its resume state (`RankJudge._second`): in the order written when
    the steps never go back, else by step in the order written; a step met twice in a row fed once, as its last write."""
    steps = [int(row["step"]) for row in rows]
    places = range(len(rows))
    if any(later < earlier for earlier, later in zip(steps, steps[1:])):
        places = sorted(places, key=steps.__getitem__)
    fed: list[tuple[int, Mapping[str, Any]]] = []
    for place in places:
        if fed and fed[-1][0] == steps[place]:
            fed[-1] = (steps[place], rows[place])
        else:
            fed.append((steps[place], rows[place]))
    return fed


def _save_in_force(history: Mapping[str, Any], attempt: Any) -> dict[str, Any] | None:
    """The save the judge's resume checks take as in force where `attempt` began: the rank's earlier attempts fed, in
    order, to the judge's own `data_checks.ResumeState`, and its `save_in_force` asked at the attempt's first step, with
    the attempt and the step of the record that logged that save. None where the judge places none: the rank's first
    attempt, an attempt that begins at or before the run's first step (a restart of the numbering), or no save kept
    below the step."""
    state = _data.ResumeState(None)
    logged: dict[int, tuple[Any, int]] = {}
    kept: list[Any] = []
    started = False
    for span in history["spans"]:
        number = span["attempt"]
        for step, row in _fed(list(history["training"].get(number, ()))):
            if number == attempt:
                found = state.save_in_force(step) if started and step > state.run_start else None
                if found is None or id(found) not in logged:
                    return None
                made, at = logged[id(found)]
                return {"saved_after_step": found[0] if found[0] >= 0 else None, "logged_at_step": at, "attempt": made}
            before = {id(save) for save in state.saves}
            state.row(number, step, row)
            started = True
            for save in state.saves:
                if id(save) not in before:
                    logged[id(save)] = (number, step)
                    kept.append(save)
    return None


def _probe(attempt: Any, rows: list[Mapping[str, Any]], index: int, first_step: Any) -> dict[str, Any]:
    step = int(rows[index]["step"])
    for row in reversed(rows[: index + 1]):
        if row.get("probe") is not None and int(row["step"]) <= step:
            found = int(row["step"])
            return {"probe_step": found, "attempt": attempt, "steps_before_target": step - found,
                    "note": f"The last probe of this attempt at or before step {step} ran at step {found}; its values"
                            f" describe step {found}, not step {step}." if found != step else
                            f"The last probe of this attempt at or before step {step} ran at that step."}
    return {"probe_step": None, "attempt": attempt,
            "note": f"Attempt {attempt} wrote no probe at or before step {step}; its training rows begin at step"
                    f" {first_step}. No probe of another attempt is used."}


def _evaluations(history: Mapping[str, Any], attempt: Any, step: int) -> tuple[list[dict[str, Any]], int]:
    found = sorted((r for r in history["scalar_only"].get(attempt, ()) if int(r["step"]) == step),
                   key=lambda r: r.get("seq") if type(r.get("seq")) is int else 0)
    listed = [{"step": step, "seq": r.get("seq"),
               "names": sorted(map(str, r["scalars"])) if isinstance(r.get("scalars"), Mapping) else [],
               "association": UNASSOCIATED} for r in found[:EVALUATIONS_LISTED]]
    return listed, len(found) - len(listed)


def _named_attempt(entry: Mapping[str, Any], rank: int) -> Any:
    """The attempt an incident names for `rank`: in a group shown by another rank's incident, the group's batch of
    `rank`; else the incident's own `attempt`, else its batch's; None when it names none."""
    incident = entry["incident"]
    group = entry.get("group")
    if isinstance(group, Mapping) and group.get("incident_rank") != rank:
        for member in group.get("batches_by_rank") or ():
            if isinstance(member, Mapping) and member.get("rank") == rank and type(member.get("attempt")) is int:
                return member["attempt"]
        return None
    if type(incident.get("attempt")) is int:
        return incident["attempt"]
    batch = incident.get("batch")
    return batch["attempt"] if isinstance(batch, Mapping) and type(batch.get("attempt")) is int else None


def _incidents(opened: Mapping[str, Any], rank: int, attempt: Any, step: int, stands: bool) -> tuple[list[dict[str, Any]], int]:
    listed = []
    for entry in _entries(opened):
        incident = entry["incident"]
        if incident.get("step") != step or entry.get("run_level"):
            continue
        group = entry.get("group")
        if isinstance(group, Mapping) and rank not in (group.get("ranks") or ()):
            continue
        named = _named_attempt(entry, rank)
        if named != attempt and not (named is None and stands):
            continue
        listed.append({**_brief(entry, rank),
                       "lookup": {"tool": "get_incident", "arguments": {"id": entry["id"], "rank": rank}}})
    return listed[:INCIDENTS_LISTED], max(0, len(listed) - INCIDENTS_LISTED)


def _held(source: Source) -> tuple[str, Path, list[int], int | None, str] | None:
    """What `Source.rank_records` reads, before it reads a rank: the kind of records (`capture` or `store`), where they
    are, the ranks that have records there, the rank the path names and how the refusal names the place."""
    kind, where, own_rank = source.locate()
    if kind == "evidence":
        document = source.document(where)
        beside = source._records_beside(where, document)
        if beside is None:
            return None
        where, kind = beside, "store" if beside.is_dir() else "capture"
        if kind == "store" and _src._run_folder(where)[1] is not None:
            where, own_rank = _src._run_folder(where)
        if own_rank is None:
            own_rank = _src._judged_rank(document)
        _src._own(where)
    if kind == "capture":
        every, _ = source.capture(where)
        return kind, where, sorted({_src._rank_of(r) for r in every}), own_rank, f"the capture {where}"
    return kind, where, sorted(_src._discover_rank_folders(where)), own_rank, f"the run folder {where}"


def _world_size(where: Path, run_id: Any) -> int | None:
    found = _manifest.find_manifest(where, run_id if isinstance(run_id, str) else None)
    size = found.get("world_size") if isinstance(found, Mapping) else None
    return size if _manifest._valid_world_size(size) else None


def _flag(arguments: Mapping[str, Any], name: str) -> bool:
    value = arguments.get(name, True)
    if value is None:
        return True
    if not isinstance(value, bool):
        raise ToolError(f"`{name}` must be true or false.")
    return value


def _not_judged(opened: Mapping[str, Any], rank: int, step: int) -> str | None:
    """The sentence for a step the incidents this answer read do not reach: a store's rank whose judged report stops
    below the step, that has none, or whose report is not current (the run's view gives none of its incidents), or
    saved evidence, which does not say through which step it judged; None for
    evidence built from the records this answer read."""
    tail = " so this step's incidents are not known, and the empty list is not a finding that the step is clean."
    if opened["shape"] == "all_ranks":
        detection = _rank_entry(opened["evidence"], rank).get("detection") or {}
        through = detection.get("report_last_step")
        if type(through) is not int:
            return f"No judged report of rank {rank} reaches step {step}: no report of this rank has been judged yet," + tail
        if step > through:
            return (f"No judged report of rank {rank} reaches step {step}: its report was judged through step {through},"
                    + tail)
        if detection.get("judged") is not True:
            return (f"Rank {rank}'s stored report is not current ({detection.get('state')}): none of its incidents is"
                    " given as the run's," + tail)
        return None
    if opened["source"]["kind"] == "evidence":
        return (f"The incidents here are those of the saved evidence {opened['source']['path']}, which does not say through which"
                f" step it judged, and the records beside it can be newer than it; step {step} may not be judged,"
                + tail)
    return None


def _as_sent(source: Source, answer: dict[str, Any]) -> dict[str, Any]:
    """The answer as the server sends it: made strict, then cleaned by the server's sanitizer with this call's own paths
    and the names of the evidence (`mcp_protocol._answer_tool`), which can make a name longer than it was."""
    from . import mcp_protocol as _protocol

    found: list[frozenset[str]] = []

    def names() -> frozenset[str]:
        if not found:
            try:
                found.append(_protocol._incident_names(answer, *getattr(_src._CALL, "evidence", ())))
            except Exception:  # noqa: BLE001  as the server does: without the names every assignment is read as one
                found.append(frozenset())
        return found[0]

    return _protocol._private(_protocol._strict(_protocol.with_notes(answer)), _protocol._own_paths(source), names)


def _least_cut(states: int, apply: Callable[[int], None], sent_fits: Callable[[], bool]) -> None:
    """Applies the least of the cuts 0 to `states - 1` after which the answer fits, or the greatest when none does: 0
    cuts nothing and each cuts more than the one before, so the answer as sent never grows from one to the next, and a
    binary search needs fewer than 3 + log2(states) size checks."""
    apply(0)
    if states <= 1 or sent_fits():
        return
    low, high = 1, states - 1
    apply(high)
    if not sent_fits():
        return
    while low < high:
        middle = (low + high) // 2
        apply(middle)
        if sent_fits():
            high = middle
        else:
            low = middle + 1
    apply(low)


def _shed(source: Source, answer: dict[str, Any], fits: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    """A copy of the answer, cut until `fits` holds for it AS IT IS SENT (`_as_sent`), in stages: entries left out from
    the end of the longer ranked list, the parameters' on a tie, down to one entry each; then the evaluations and the
    incidents at the step from the end; then the other attempts at the step; then the logged values. Each stage keeps
    as much as fits (`_least_cut`), and every count says what the copy holds. The copy is deep, so nothing the source
    keeps (a record's logged values, the evidence's incidents) is changed, and the same call gives the same reply. Only
    what no stage can cut (one entry's own size, a name longer than the reply) is left to the generic cut of every
    reply."""
    answer = copy.deepcopy(answer)

    def sent_fits() -> bool:
        return fits(_as_sent(source, answer))

    blocks = [(answer[key], plural) for key, plural in (("layer_changes", "layers"), ("parameter_changes", "parameters"))
              if key in answer]
    if blocks:
        base = {plural: (block["top"], block[f"{plural}_returned"], block[f"{plural}_omitted"], block["shed_for_size"])
                for block, plural in blocks}
        kept = {plural: len(base[plural][0]) for _, plural in blocks}
        order = [dict(kept)]
        while True:
            longer = max(kept, key=lambda name: (kept[name], name == "parameters"))
            if kept[longer] <= 1:
                break
            kept[longer] -= 1
            order.append(dict(kept))

        def ranked(index: int) -> None:
            for block, plural in blocks:
                top, returned, omitted, shed = base[plural]
                count = order[index][plural]
                block["top"] = top[:count]
                block[f"{plural}_returned"] = count
                block[f"{plural}_omitted"] = omitted + returned - count
                block["shed_for_size"] = shed + returned - count

        _least_cut(len(order), ranked, sent_fits)
    for key in ("evaluations_at_step", "incidents_at_step"):
        if answer.get(key):
            whole, before = answer[key], answer.get(f"{key}_omitted", 0)

            def listed(index: int, key: str = key, whole: list = whole, before: int = before) -> None:
                answer[key] = whole[:len(whole) - index]
                if before + index:
                    answer[f"{key}_omitted"] = before + index
                else:
                    answer.pop(f"{key}_omitted", None)

            _least_cut(len(whole) + 1, listed, sent_fits)
    location = answer.get("location") or {}
    if location.get("attempts_at_step"):
        every, before = location["attempts_at_step"], location.get("attempts_at_step_omitted", 0)
        others = [place for place, entry in enumerate(every) if entry["attempt"] != location.get("attempt")]

        def attempts(index: int) -> None:
            gone = set(others[len(others) - index:]) if index else set()
            location["attempts_at_step"] = [entry for place, entry in enumerate(every) if place not in gone]
            if before + index:
                location["attempts_at_step_omitted"] = before + index
            else:
                location.pop("attempts_at_step_omitted", None)

        _least_cut(len(others) + 1, attempts, sent_fits)
    metrics = answer.get("step_metrics") or {}
    if isinstance(metrics.get("scalars"), dict) and metrics["scalars"]:
        items = list(metrics["scalars"].items())

        def logged(index: int) -> None:
            metrics["scalars"] = dict(items[:len(items) - index])
            if index:
                metrics["scalars_omitted"] = index
            else:
                metrics.pop("scalars_omitted", None)

        _least_cut(len(items) + 1, logged, sent_fits)
    return answer


def get_step_context(source: Source, arguments: Mapping[str, Any],
                     fits: Callable[[dict[str, Any]], bool] = lambda _: True) -> dict[str, Any]:
    """One training-step occurrence of one rank, as the tool answers it (the module docstring says what it holds)."""
    if arguments.get("step") is None:
        raise ToolError("`step` is required: the training step to read, as an incident's `step` gives it.")
    step = _integer(arguments, "step", minimum=0)
    rank = _integer(arguments, "rank", minimum=0)
    attempt = _integer(arguments, "attempt", minimum=0)
    occurrence = _integer(arguments, "occurrence", minimum=1)
    top_k = _integer(arguments, "top_k", minimum=1, maximum=TOP_K_MOST) or TOP_K_DEFAULT
    with_layers, with_parameters = _flag(arguments, "include_layers"), _flag(arguments, "include_parameters")
    requested = {"rank": rank, "attempt": attempt, "occurrence": occurrence}
    held = _held(source)
    if held is None:
        raise ToolError(
            f"get_step_context reads one step's own records, and the evidence file {source.path} has none beside it:"
            " its samples are not a step's records, so none is given in their place. Start the server on the .jsonl"
            " capture or the run folder, or with --records, to read a step.")
    kind, where, ranks, own_rank, what = held
    if rank is not None and rank not in ranks:
        run_id = where.name if kind == "store" else next(
            (r.get("run_id") for r in source.capture(where)[0]), None)
        size = _world_size(where, run_id)
        if size is not None and rank >= size or not ranks:
            _src._pick_rank(rank, own_rank, ranks, what)
        answer: dict[str, Any] = {
            "records": str(where), "requested": requested, "location": {"rank": rank, "step": step},
            "available": False, "rank_status": "missing",
            "reason": f"rank {rank} has no records in {where}; the ranks with records there are {_ranges(ranks)}."
                      " Nothing of another rank is given in its place.",
            "known_peer_ranks": ranks[:PEERS_LISTED]}
        if len(ranks) > PEERS_LISTED:
            answer["known_peer_ranks_omitted"] = len(ranks) - PEERS_LISTED
        if kind == "store" or source.locate()[0] == "evidence" and source.document(source.locate()[1]).get(
                "view") == _ev_common.ALL_RANKS_VIEW:
            answer["look_next"] = [{"tool": "get_all_ranks_status", "arguments": {}}]
        return answer
    records = source.rank_records(rank, history=True)
    if records is None:
        raise ToolError(f"get_step_context reads one step's own records, and {source.path} has none beside it.")
    resolved, _, origin, _ = records
    history = source.attempt_history(resolved)
    picked = origin["rank"]
    spans = history["spans"]
    if attempt is not None and not any(span["attempt"] == attempt for span in spans):
        raise ToolError(f"rank {picked} has no attempt {attempt} in {origin['records']}. Its attempts, in the order"
                        f" {_series._order_said(history['order'])}, are {_series._attempts_said(spans)}. No other"
                        " attempt is read in its place.")
    at_step = []
    for span in spans:
        written = sum(1 for row in history["training"].get(span["attempt"], ()) if int(row["step"]) == step)
        if written:
            cut = span.get("superseded_from_step")
            entry = {"attempt": span["attempt"], "occurrences": written}
            if cut is not None:
                entry["superseded_from_step"] = cut
                if step >= cut:
                    entry["rolled_back"] = True
            at_step.append(entry)
    if attempt is None:
        standing = [e for e in at_step if not e.get("rolled_back")]
        if not standing:
            rolled = [str(e["attempt"]) for e in at_step]
            said = (f": attempt{'s' if len(rolled) > 1 else ''} {', '.join(rolled)} wrote it, and a later attempt"
                    " rolled it back") if rolled else ""
            raise ToolError(f"no training row of rank {picked} at step {step} is in the run as it stands{said}. No other"
                            " step or attempt is read in its place.")
        located = standing[-1]
    else:
        located = next((e for e in at_step if e["attempt"] == attempt), None)
        if located is None:
            span = next(s for s in spans if s["attempt"] == attempt)
            wrote = ("it wrote no training row" if span["first_step"] is None else
                     f"its training rows run from step {span['first_step']} to step {span['last_step']}")
            raise ToolError(f"attempt {attempt} of rank {picked} wrote no training row at step {step}: {wrote}. No other"
                            " attempt is read in its place.")
    chosen = located["attempt"]
    store = kind == "store"
    count = located["occurrences"]
    if occurrence is not None and occurrence > count:
        raise ToolError(f"attempt {chosen} of rank {picked} holds {count} training row{'s' if count != 1 else ''} at"
                        f" step {step}, so it has no occurrence {occurrence}: occurrences are numbered from 1 in the"
                        " order written. No other row is read in its place." + (STORE_REFUSAL_WORDS if store else ""))
    rows = history["training"][chosen]
    places = [i for i, row in enumerate(rows) if int(row["step"]) == step]
    index = places[(occurrence or count) - 1]
    row = rows[index]
    prior_place = _prior(rows, index)
    prior = None if prior_place is None else rows[prior_place]
    span = next(s for s in spans if s["attempt"] == chosen)
    location: dict[str, Any] = {"rank": picked, "attempt": chosen, "step": step, "occurrence": occurrence or count,
                                "occurrences_at_step": count}
    if "superseded_from_step" in located:
        location["superseded_from_step"] = located["superseded_from_step"]
    if located.get("rolled_back"):
        location["rolled_back"] = True
    if store:
        location["occurrences_counted"] = STORED_ROWS
        location["occurrences_note"] = STORED_WORDS
    location["previous_step_in_attempt"] = None if prior is None else int(prior["step"])
    places_listed, left = _series._listed_attempts(at_step, chosen)
    location["attempts_at_step"] = [at_step[i] for i in places_listed]
    if left:
        location["attempts_at_step_omitted"] = left
    answer = {**origin, "requested": requested, "location": location,
              "step_metrics": {key: value for key, value in row.items() if key in STEP_METRICS and value is not None},
              "batch_context": _ev_common._incident_batch(row)}
    world_size = _world_size(where, row.get("run_id"))
    label = _label(rows, index)
    if with_layers:
        answer["layer_changes"] = _changes("layer", row, prior, top_k, label, world_size)
    if with_parameters:
        answer["parameter_changes"] = _changes("parameter", row, prior, top_k, label, world_size)
    answer["scope_note"] = SCOPE_WORDS.format(rank=picked)
    answer["checkpoint_context"] = _prior_save(history, chosen, rows, index, span["first_step"])
    answer["probe_context"] = _probe(chosen, rows, index, span["first_step"])
    evaluations, more = _evaluations(history, chosen, step)
    answer["evaluations_at_step"] = evaluations
    if more:
        answer["evaluations_at_step_omitted"] = more
    stands = not located.get("rolled_back")
    opened = source.open(picked)
    if not source._records_current(Path(origin["records"]), picked, resolved):
        raise ToolError("The records changed while looking up incidents. Call get_step_context again.")
    incidents, more = _incidents(opened, picked, chosen, step, stands)
    answer["incidents_at_step"] = incidents
    if more:
        answer["incidents_at_step_omitted"] = more
    unjudged = None if not stands else _not_judged(opened, picked, step)
    if unjudged is not None and not incidents:
        answer["incidents_note"] = unjudged
    if not stands:
        holder = next((e["attempt"] for e in at_step if not e.get("rolled_back")), None)
        held_by = f"attempt {holder} holds step {step}" if holder is not None else f"no attempt holds step {step}"
        answer["incidents_note"] = (
            f"This row is history a later attempt rolled back. The detectors judged the run as it stands, in which"
            f" {held_by}; only the kinds that read every attempt's rows can name attempt {chosen} at this step, and"
            " any such incident is listed here; an empty list is not a finding that this row is clean.")
    return _shed(source, answer, fits)
