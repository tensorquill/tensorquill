"""The shared cases of what the readers keep of a run's progress status (`watchdog.json`) and what they name as not read
(`fixtures/status_types/cases.json`, written by `make_cases.py` beside it), which the page's own reader of a status is
held to as well (`server/tests/page/status-read.test.mjs`): the Python reader gives every case, and the file is what
its generator writes, so neither side's table of types can change without the other's test failing."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from tensorquill import evidence_status

HERE = Path(__file__).parent / "fixtures" / "status_types"
DOCUMENT = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
CASES = DOCUMENT["cases"]


def _generator():
    spec = importlib.util.spec_from_file_location("status_types_make_cases", HERE / "make_cases.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("case", CASES, ids=[case["case"] for case in CASES])
def test_the_python_reader_keeps_and_names_what_the_case_says(case):
    """`read_watchdog` keeps the status the case keeps and names what it names, the status's `incidents` without the
    entries the readers do not list (`_not_read_shape`), which add the name `incidents`."""
    read = evidence_status.read_watchdog(copy.deepcopy(case["given"]))
    if case["kept"] is None:
        assert read is None and case["names"] == []
        return
    kept = json.loads(json.dumps(dict(read)))
    names = set(read.not_read)
    if isinstance(kept.get("incidents"), list):
        listed = [entry for entry in kept["incidents"] if evidence_status._not_read_shape(entry) is None]
        names |= {"incidents"} if len(listed) < len(kept["incidents"]) else set()
        kept["incidents"] = listed
    assert kept == case["kept"]
    assert sorted(names) == case["names"]


def test_the_case_file_is_what_its_generator_writes():
    assert _generator().text() == (HERE / "cases.json").read_text(encoding="utf-8")


def test_the_cases_try_every_name_and_hold_the_undamaged_statuses():
    """Every name of the readers' vocabulary is given by some case, and the undamaged statuses (three of the shared
    cases of other rules and three a real server wrote) are kept whole with no name."""
    vocabulary = {*evidence_status._STATUS_FIELDS, "pauses", "run_state.reasons", "ranks[]", "ranks[].rank",
                  *(f"ranks[].{key}" for key in evidence_status._RANK_FIELDS)}
    assert len(vocabulary) == 52
    assert {name for case in CASES for name in case["names"]} == vocabulary
    whole = [case for case in CASES if "shared cases" in case["case"] or "real server" in case["case"]]
    assert len(whole) == 6
    assert all(case["kept"] == case["given"] and case["names"] == [] for case in whole)
