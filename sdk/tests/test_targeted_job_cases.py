"""The cases a targeted CI job's pytest command selects each have a reviewed disposition in that job."""
import json
import re
import shlex

import pytest

from test_ci_workflow import SDK, job

TARGETED = ["frameworks", "olmo-core", "torchtitan"]


def _ids(value):
    """Every test id a value read from an inventory names."""
    if isinstance(value, str):
        return {value} if value.startswith("tests/") and "::" in value else set()
    found = set()
    for inner in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
        found |= _ids(inner)
    return found


def test_every_job_with_a_group_of_reviewed_cases_is_read_here():
    workflow = (SDK.parent / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert sorted(set(re.findall(r"CASES_GROUP: ([a-z-]+)", workflow))) == TARGETED


@pytest.mark.parametrize("name", TARGETED)
def test_a_targeted_job_s_command_selects_only_cases_the_job_has_reviewed(name):
    """A targeted job's check fails on every test in its report that its group does not require and its step does not
    name as an expected skip. A command that names a whole test file selects every test of that file, so a file added
    to the command without its cases fails the job on every commit, and nothing said so before a push: the documents'
    test file was added to the OLMo-core job's command with one of its 56 cases in the group. This holds the command
    against the two inventories: every case they name that the command selects, by its file, its function or itself,
    is required by the job's group or written in the job as an expected skip. A case no inventory names is not seen
    here, and the job's own check stays the exact one."""
    text = job(name)
    command = next(line for line in text.splitlines() if "--junitxml=" in line)
    named = {word for word in shlex.split(command) if word.startswith("tests/")}
    known = set()
    for inventory in ("required_cases.json", "coverage.json"):
        known |= _ids(json.loads((SDK / "ci" / inventory).read_text(encoding="utf-8")))
    selected = {case for case in known if {case, case.split("[", 1)[0], case.split("::", 1)[0]} & named}
    assert len(selected) >= len(named), (len(selected), sorted(named))
    required = set(json.loads((SDK / "ci/required_cases.json").read_text(encoding="utf-8"))[name])
    expected = {word for block in text.split("EXPECTED_SKIPS: |")[1:] for word in block.split("        run:")[0].split()}
    unreviewed = sorted(selected - required - expected)
    assert not unreviewed, f"{len(unreviewed)} cases the {name} job runs without a disposition, such as {unreviewed[:3]}"
