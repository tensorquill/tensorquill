"""The cases of `STEP_AND_EVIDENCE_CONTRACT.md`: skipped steps, unread gradients, a rank with no
peer, a rank silent after its capture stopped, and a checkpoint whose model state is not found.

The Python detectors run the pinned cases here. The other record cases run in test_step_and_evidence_rules.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorquill import evidence as ev

DOCUMENT = json.loads((Path(__file__).parent / "fixtures" / "behaviour" / "cases.json").read_text())
CASES = DOCUMENT["cases"]
PINS = [(name, body) for name, body in CASES.items() if body["status"] == "pin"]


def _numbers(value):
    """The strings "nan" and "inf" back as numbers: JSON has none."""
    if isinstance(value, dict):
        return {k: _numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_numbers(v) for v in value]
    return float(value) if value in ("nan", "inf", "-inf") else value


def _found(detector, records, kind=None):
    """What a case's `detector` answers: a batch-form function's incident, or with `build_evidence` the
    evidence's first incident of the case's `kind` (None for none)."""
    if detector == "build_evidence":
        return next((i for i in ev.build_evidence(records)["incidents"] if i["kind"] == kind), None)
    return getattr(ev, detector)(records)


@pytest.mark.parametrize("name,body", PINS, ids=[n for n, _ in PINS])
def test_a_pin_is_what_the_python_detectors_do_today(name, body):
    found = _found(body["detector"], _numbers(body["records"]), body.get("kind"))
    expected = dict(body["expected"])
    if not expected.pop("fires"):
        assert found is None
        return
    assert found is not None, "the detector raised nothing"
    assert {key: found.get(key) for key in expected} == expected
