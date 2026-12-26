"""Read TrainCheck's violations into TensorQuill's evidence.

TrainCheck (OSDI '25) infers training invariants from a clean reference run and checks a
target run against them. It is a separate tool with its own way of instrumenting PyTorch,
and it needs a reference run that TensorQuill does not. TensorQuill does not embed or
re-implement it: this reads the compact `violations_summary.json` that `traincheck-check`
writes (one per checked trace, under its results directory) and shows the violated
invariants as one incident beside TensorQuill's own, so an engineer or agent reads a
single `evidence.json`. Running both tools in one process has not been tried, since each
patches PyTorch's API; run TensorQuill in the job and TrainCheck as it documents.

The format read is the one TrainCheck's `build_violations_summary` writes (read in the
sibling checkout at `7a62cbb`):

    {"first_violation_step": int | null,
     "distinct_invariants_violated": int,
     "violations": [{"display_name": str, "relation_type": str,
                     "first_step": int | null, "last_step": int | null,
                     "occurrences": int}, ...]}

TrainCheck counts steps by its own iteration counter (`meta_vars.step`), which matches
TensorQuill's optimizer steps only when the loop steps the optimizer once per iteration
and both started from the same step.
"""

from __future__ import annotations

from .jsontext import loads as _json_loads
from pathlib import Path
from typing import Any, Mapping

SUMMARY_NAME = "violations_summary.json"
SHOWN = 10
LABEL = 200


def _step(value: Any) -> int | None:
    """A step as TrainCheck writes one: an integer, not a boolean (Python's `True` is an `int`)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def read_traincheck(source: str | Path) -> dict[str, Any]:
    """Merge the TrainCheck summaries at `source`: one `violations_summary.json`, or a
    results directory holding one or more (`traincheck-check` writes one per trace).

    `distinct_invariants_violated` is, for one summary, TrainCheck's own count: each violation
    it lists is one failed result, one invariant, so two listed under one name are two (its
    names are not unique). For several summaries it is the fewest invariants that explain the
    files: a summary names no invariant otherwise, so an invariant is known by its whole name
    alone, though the name shown is cut to `LABEL` characters, and a name counts as many times
    as the most any one summary lists it. The same invariant violated in two traces is then
    counted once, and two invariants of one name violated in different traces only are counted
    as one; the incident's sentences say "at least" there.

    The first violation step is the earliest of every summary's
    `first_violation_step` and every violation's own `first_step` (lane V5, Nov 19, 2026: with
    the summary's null, the incident was dated at the fallback step though a violation had one).

    Raises `FileNotFoundError` when there is none and `ValueError` when a file is not
    in the format above (a boolean is not taken for a number), also when its
    `distinct_invariants_violated` is not the number of violations it lists: TrainCheck writes
    both from one list, so neither is read over the other. A violation's step or count that is
    not an integer is read as unknown (None).
    """
    path = Path(source)
    if path.is_dir():
        files = sorted([*path.glob(SUMMARY_NAME), *path.glob(f"*/{SUMMARY_NAME}")])
        if not files:
            raise FileNotFoundError(f"no {SUMMARY_NAME} in {path} or its sub-folders")
    elif path.is_file():
        files = [path]
    else:
        raise FileNotFoundError(f"{path} does not exist")
    violations: list[dict[str, Any]] = []
    counted: dict[str, int] = {}
    firsts: list[int] = []
    for file in files:
        try:
            document = _json_loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"{file} is not readable JSON: {error}") from error
        if (
            not isinstance(document, dict)
            or not isinstance(document.get("violations"), list)
            or _step(document.get("distinct_invariants_violated")) is None
            or (document.get("first_violation_step") is not None and _step(document["first_violation_step"]) is None)
        ):
            raise ValueError(f"{file} is not a TrainCheck violations summary")
        if document["distinct_invariants_violated"] != len(document["violations"]):
            raise ValueError(f"{file} is not a TrainCheck violations summary")
        if document.get("first_violation_step") is not None:
            firsts.append(document["first_violation_step"])
        listed: dict[str, int] = {}
        for entry in document["violations"]:
            if not isinstance(entry, dict) or "display_name" not in entry:
                raise ValueError(f"{file} has a violation without a display_name")
            name = str(entry["display_name"])
            listed[name] = listed.get(name, 0) + 1
            first = _step(entry.get("first_step"))
            if first is not None:
                firsts.append(first)
            violations.append(
                {
                    "display_name": name[:LABEL],
                    "relation_type": entry.get("relation_type"),
                    "first_step": first,
                    "last_step": _step(entry.get("last_step")),
                    "occurrences": _step(entry.get("occurrences")),
                }
            )
        for name, times in listed.items():
            counted[name] = max(counted.get(name, 0), times)
    violations.sort(key=lambda v: (v["first_step"] is None, v["first_step"] if v["first_step"] is not None else 0))
    return {
        "files": [str(f) for f in files],
        "distinct_invariants_violated": sum(counted.values()),
        "first_violation_step": min(firsts) if firsts else None,
        "violations": violations,
    }


def traincheck_incident(summary: dict[str, Any], *, step: int) -> dict[str, Any] | None:
    """The incident for a summary, or None when TrainCheck found no violation.

    The incident's `step` is TrainCheck's first violation step; `step` here is the fallback
    (the last step TensorQuill recorded) for a violation with no step information.
    """
    if not summary["distinct_invariants_violated"]:
        return None
    first = summary["first_violation_step"]
    return {
        "kind": "traincheck_violation",
        "step": first if first is not None else step,
        "distinct_invariants_violated": summary["distinct_invariants_violated"],
        "violations": summary["violations"][:SHOWN],
        "source": summary["files"],
        "note": "step is TrainCheck's own iteration count",
    }


def _from_several(incident: Mapping[str, Any]) -> bool:
    """Whether the incident was read from more than one summary (its `source` names several files). Its
    `distinct_invariants_violated` is then the fewest invariants that explain the files, and every sentence that
    gives it says "at least": the incident summary's line, the guidance's summary and the guidance's fact."""
    files = incident.get("source")
    return isinstance(files, list) and len(files) > 1


def _lists_every_violation(incident: Mapping[str, Any]) -> bool:
    """Whether the incident's `violations` hold every violation its summaries list: fewer than `SHOWN`, so the list
    was not cut, and none fewer than its count, which no summary this reader takes can give."""
    listed, count = incident.get("violations"), incident.get("distinct_invariants_violated")
    return isinstance(listed, list) and len(listed) < SHOWN and _whole(count) and count <= len(listed)


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


_STEPS_KEPT = ("The steps given are those of the violations the incident keeps; it may not keep every violation, and"
               " one it does not keep may be earlier or later")


def _names(incident: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each name the incident's `violations` carry, once, in the order first listed, with what the violations of that
    name the incident keeps give together: `first_step`, the earliest; `last_step`, the latest; `occurrences`, their
    sum, or None where none gives one; `every_count`, whether each gives one; `every_step`, whether each gives both
    steps; `relation_type`, the one they give, or the list of each they give. The incident summary's line and the
    guidance's summary give a name from this alone. Where the incident does not keep every violation
    (`_lists_every_violation`), one it does not keep may add to each. A violation that is not an object or has no name
    of text is passed over; a step that is not an integer, a count that is not an integer of 0 or more and a relation
    that is not text are read as not given."""
    named: dict[str, list[Mapping[str, Any]]] = {}
    listed = incident.get("violations")
    for entry in listed if isinstance(listed, list) else ():
        if isinstance(entry, Mapping) and isinstance(entry.get("display_name"), str):
            named.setdefault(entry["display_name"], []).append(entry)
    out = []
    for name, entries in named.items():
        firsts = [v["first_step"] for v in entries if _whole(v.get("first_step"))]
        lasts = [v["last_step"] for v in entries if _whole(v.get("last_step"))]
        counts = [v["occurrences"] for v in entries if _whole(v.get("occurrences")) and v["occurrences"] >= 0]
        relations: list[Any] = []
        for v in entries:
            relation = v.get("relation_type") if isinstance(v.get("relation_type"), str) else None
            if relation not in relations:
                relations.append(relation)
        out.append({"display_name": name, "first_step": min(firsts, default=None),
                    "last_step": max(lasts, default=None), "occurrences": sum(counts) if counts else None,
                    "every_count": len(counts) == len(entries),
                    "every_step": all(_whole(v.get("first_step")) and _whole(v.get("last_step")) for v in entries),
                    "relation_type": relations[0] if len(relations) == 1 else relations})
    return out
