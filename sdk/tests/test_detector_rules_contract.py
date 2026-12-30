"""Activation drift and MoE imbalance cases run through the Python detectors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorquill import evidence as ev

FOLDER = Path(__file__).parent / "fixtures" / "rules"
DOCUMENT = json.loads((FOLDER / "cases.json").read_text())
CASES = DOCUMENT["cases"]


def of(part):
    return [(name, body) for name, body in CASES.items() if body["part"] == part]


def _incident(evidence, kind):
    found = next((dict(i) for i in evidence["incidents"] if i["kind"] == kind), None)
    if found is not None:
        found.pop("class", None)
    return json.loads(json.dumps(found))


@pytest.mark.parametrize("name,body", of("activation_drift"), ids=[n for n, _ in of("activation_drift")])
def test_a_drift_case_gives_what_the_page_expects(name, body):
    evidence = ev.build_evidence(body["records"])
    expected = body["expected"]
    assert _incident(evidence, "activation_drift") == expected["incident"], name
    check = evidence["kind_checks"]["activation_drift"]
    assert (check["records_needed"], check["enough_history"]) == (expected["records_needed"], expected["enough_history"]), name


@pytest.mark.parametrize("name,body", of("moe_imbalance"), ids=[n for n, _ in of("moe_imbalance")])
def test_an_imbalance_case_gives_what_the_page_expects(name, body):
    evidence = ev.build_evidence(body["records"])
    expected = body["expected"]
    assert _incident(evidence, "moe_imbalance") == expected["incident"], name
    # The public function gives the same sample the incident is built from.
    hit = ev.first_incident(evidence)
    assert (hit and {k: hit[k] for k in expected["incident"] if k != "kind"}) == (
        expected["incident"] and {k: v for k, v in expected["incident"].items() if k != "kind"}), name
    check = evidence["kind_checks"]["moe_imbalance"]
    assert check.get("starting_state", []) == expected["starting_state"], name
    if expected["starting_state"]:
        assert check["enough_history"] is False, name
