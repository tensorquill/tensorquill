"""Exercise the coverage commands on small, independent reports."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from test_ci_workflow import SDK, WORKFLOW, job


def junit(tmp_path, cases, required):
    xml = tmp_path / "cases.xml"
    xml.write_text("<testsuite>" + "".join(cases) + "</testsuite>")
    command = textwrap.dedent(WORKFLOW.split("  CASES_CHECK: |\n")[1].split("\njobs:")[0])
    env = dict(os.environ, CASES_REPORT=str(xml), REQUIRED_CASES=required)
    return subprocess.run([sys.executable, "-c", command], env=env, capture_output=True, text=True)


def test_experiment_reports_count_each_case_once(tmp_path):
    row = '<testcase file="one.py" name="test_one"/>'
    assert junit(tmp_path, [row], "one.py::test_one").returncode == 0
    duplicate = junit(tmp_path, [row, row], "one.py::test_one")
    assert duplicate.returncode == 1 and "one.py::test_one" in duplicate.stdout
