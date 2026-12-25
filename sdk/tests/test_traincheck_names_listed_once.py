"""The count of TrainCheck summaries in the guidance's fact that gives it, read from more than one summary.

The count's fact says "at least" where the incident summary's line and the guidance's summary say it, and one summary
reads as before. The summaries are written as TrainCheck's `build_violations_summary` writes them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import tensorquill
from tensorquill import evidence_guidance as guide

from _guidance_cases import contract_problems, marked, wording_problems

RECORDS = [{"run_id": "r", "step": s, "grad_norm": 1.0} for s in range(9)]
COUNT_FACT = "distinct invariants violated, over every file read"


def _violation(name: str, first: int, last: int | None = None) -> dict:
    return {"display_name": name, "relation_type": "APIContainRelation", "first_step": first,
            "last_step": first if last is None else last, "occurrences": 1}


def _write(path: Path, violations: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"first_violation_step": min(v["first_step"] for v in violations),
                                "distinct_invariants_violated": len(violations), "violations": violations}),
                    encoding="utf-8")


def _traces(folder: Path, *traces: list[dict]) -> dict:
    for number, violations in enumerate(traces):
        _write(folder / f"trace_{number}" / "violations_summary.json", violations)
    return tensorquill.build_evidence(RECORDS, traincheck=folder)


def _line(evidence: dict) -> str:
    [line] = [text for text in tensorquill.incident_summary(evidence).splitlines() if "TrainCheck" in text]
    return line


def _guidance(evidence: dict) -> dict:
    [index] = [i for i, hit in enumerate(evidence["incidents"]) if hit["kind"] == "traincheck_violation"]
    found = guide._read_guidance(evidence, sanitize=str)[index]
    assert contract_problems(found) == []
    assert wording_problems(guide._read_guidance(evidence, sanitize=marked)[index]) == []
    return found


@pytest.mark.parametrize("traces, label, at_least", [
    (1, COUNT_FACT, False),
    (2, COUNT_FACT + ", at least", True),
], ids=["one_summary", "two_summaries"])
def test_the_count_fact_says_at_least_where_the_summary_line_and_the_observed_line_do(tmp_path, traces, label, at_least):
    evidence = _traces(tmp_path / "results", *([_violation("a", 3), _violation("b", 4)] for _ in range(traces)))
    observed = _guidance(evidence)["observed"]
    [fact] = [f for f in observed["facts"] if f["source_field"] == "distinct_invariants_violated"]
    assert fact == {"label": label, "value": 2, "source_field": "distinct_invariants_violated"}
    assert ("at least 2" in _line(evidence)) is at_least
    assert ("at least 2" in observed["summary"]) is at_least
