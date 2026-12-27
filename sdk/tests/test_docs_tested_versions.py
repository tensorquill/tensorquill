"""The cell lists of the workflow's changes job (SHORT_CELLS at every gate, FULL_CELLS every night), read from the
workflow for `test_ci_workflow.py`, which holds what they cover; and the framework job's pins, which cover every
library of the two framework extras."""
import re
import textwrap
import tomllib
from pathlib import Path

SDK = Path(__file__).resolve().parents[1]
WORKFLOW = SDK.parent / ".github/workflows/ci.yml"


def cell_lists(text=None):
    """SHORT_CELLS and FULL_CELLS, as the changes job's script defines them."""
    text = WORKFLOW.read_text(encoding="utf-8") if text is None else text
    script = text.split("        id: decide\n", 1)[1].split("        run: |\n", 1)[1].split("\n          event = ", 1)[0]
    found = {}
    exec(textwrap.dedent(script), found)
    return found["SHORT_CELLS"], found["FULL_CELLS"]


def requirement(spec):
    match = re.match(r"([A-Za-z0-9][A-Za-z0-9._-]*)(.*)", spec.replace(" ", ""))
    return match.group(1), match.group(2)


def test_the_framework_job_pins_every_library_of_the_lightning_and_huggingface_extras():
    extras = tomllib.loads((SDK / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    pins = dict(line.split("==") for line in (SDK / "packaging/framework-pins.txt").read_text(encoding="utf-8").split())
    assert all(name in pins for extra in ("lightning", "huggingface") for name, _ in map(requirement, extras[extra]))
