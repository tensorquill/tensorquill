"""What the pages promise of the public names and of old runs, and the checks that hold it: both front pages say it
in place of "can change without notice", the section of `README.md` that lists what is public names what the code
has, no `py.typed` marker ships (the type check of the public names is not clean), and the workflow's griffe step
compares the public names with the release tag's once the tag exists and cannot pass in silence then."""

import os
import re
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from tensorquill import mcp_tools

SDK = Path(__file__).resolve().parents[1]
ROOT = SDK.parent
PACKAGE = SDK / "src/tensorquill"
HEADING = "## What is public, and how a name is retired"
WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def _section():
    readme = (SDK / "README.md").read_text(encoding="utf-8")
    assert readme.count(HEADING) == 1
    return readme.split(HEADING, 1)[1].split("\n## ", 1)[0]


@pytest.mark.parametrize("front_page", ["README.md", "sdk/README.md"])
def test_each_front_page_states_the_promise_in_place_of_change_without_notice(front_page):
    text = (ROOT / front_page).read_text(encoding="utf-8")
    warning = text.split("> **In development.**", 1)[1].split("\n\n", 1)[0]
    assert "without notice" not in text
    assert "#what-is-public-and-how-a-name-is-retired" in warning
    assert "kept through every 0.1.x release and retired only as" in warning
    assert "a run recorded with 0.1.0 or later stays readable and comparable by every later 0.x version" in warning
    assert "A server's store and the protocol between the SDK and the server are not covered." in warning


def test_the_section_states_the_retirement_rule_and_what_old_runs_keep():
    section = _section()
    for sentence in (
        "using it gives a notice through `tensorquill.warn_safely`, a `RuntimeWarning` that never raises",
        "it keeps working through that whole minor release and its patch releases",
        "It is removed in a later minor release at the earliest, and never in a patch release.",
        "can be read and compared by every later 0.x version",
        "never filled in from the machine that reads it",
        "(its Parquet parts, its ledger and its SQLite catalog) and the protocol between the SDK and the server",
        "`python -m tensorquill serve --records <folder>`",
        "that holds through 0.1.x",
        "The package ships no `py.typed` marker in 0.1.0, so a type checker reads it as untyped.",
        "the server program's own flags and its HTTP API",
        "its hardware proof has not been run on this release",
    ):
        assert sentence in section, sentence


def test_the_section_names_every_integration_module_and_the_tools_by_their_number():
    section = _section()
    modules = sorted(p.stem for p in (PACKAGE / "integrations").glob("*.py") if not p.stem.startswith("_"))
    listed = re.search(r"under `tensorquill.integrations` \(([^)]*)\)", section)[1]
    assert sorted(re.findall(r"`(\w+)`", listed)) == modules
    assert f"the MCP server's {WORDS[len(mcp_tools.TOOLS) - 1]} tools" in section


def test_the_section_names_the_helpers_the_inventory_finds():
    from _public_api import interfaces

    helpers = sorted("tensorquill." + key[3:] for key, d in interfaces(PACKAGE).items() if d.category == "helper")
    listed = re.search(r"helpers: (.*?);\n", _section())[1]
    assert sorted(re.findall(r"`([\w.]+)`", listed)) == helpers


def test_no_py_typed_marker_is_in_the_package_or_can_reach_the_wheel():
    """The marker goes in only with a clean type check of the public names; 0.1.0 has none."""
    assert sorted(p.relative_to(SDK) for p in PACKAGE.rglob("py.typed")) == []
    build = tomllib.loads((SDK / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["hatch"]["build"]
    assert build["targets"]["wheel"] == {"packages": ["src/tensorquill"]}
    assert "py.typed" not in (SDK / "hatch_build.py").read_text(encoding="utf-8")
    assert "py.typed" not in (SDK / "pyproject.toml").read_text(encoding="utf-8")


def _package_job():
    text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    return text.split("\n  package:\n", 1)[1].split("\n\n  ", 1)[0]


def _griffe_step():
    job = _package_job()
    step = job.split("- name: The public Python names against the release tag (griffe)", 1)[1].split("\n      - ", 1)[0]
    script = step.split("        run: |\n", 1)[1]
    return step, "\n".join(line[10:] for line in script.splitlines())


def test_the_package_job_checks_out_every_commit_and_tag_and_pins_the_dev_griffe():
    job = _package_job()
    checkout = job.split("- uses: actions/checkout@", 1)[1].split("\n      - ", 1)[0]
    assert "fetch-depth: 0" in checkout
    dev = tomllib.loads((SDK / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]["dev"]
    pinned = [spec for spec in dev if spec.startswith("griffe")]
    step, _ = _griffe_step()
    assert len(pinned) == 1 and pinned[0].startswith("griffe==")
    assert re.findall(r"griffe==[\w.]+", step) == pinned
    assert "continue-on-error" not in step and "working-directory: ${{ github.workspace }}" in step


def _run_step(tmp_path, *, tag, griffe_exit):
    """The step's script under bash -eo pipefail, as the runner runs it, with `git` and `python` stood in."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "griffe-calls.txt"
    for name, body in (
        ("git", f'[ "$1 $2 $3" = "rev-parse -q --verify" ] && [ "$4" = "refs/tags/v0.1.0" ] || exit 9\nexit {0 if tag else 1}'),
        ("python", f'[ "$1 $2 $3" = "-m pip install" ] && exit 0\nprintf "%s\\n" "$*" >> "{calls}"\nexit {griffe_exit}'),
    ):
        path = bin_dir / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    _, script = _griffe_step()
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    done = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script], env=env,
                          capture_output=True, text=True, timeout=60, cwd=tmp_path)
    return done, calls.read_text().splitlines() if calls.exists() else []


def test_with_the_tag_present_the_step_fails_when_griffe_finds_a_breakage(tmp_path):
    done, calls = _run_step(tmp_path, tag=True, griffe_exit=1)
    assert done.returncode != 0
    assert calls == ["sdk/ci/check_public_names.py v0.1.0"]


def test_with_the_tag_present_and_nothing_broken_the_step_passes(tmp_path):
    done, calls = _run_step(tmp_path, tag=True, griffe_exit=0)
    assert done.returncode == 0 and len(calls) == 1


def test_without_the_tag_the_step_says_so_in_one_line_and_checks_nothing(tmp_path):
    done, calls = _run_step(tmp_path, tag=False, griffe_exit=1)
    assert done.returncode == 0 and calls == []
    assert done.stdout == "The tag v0.1.0 does not exist yet: nothing was checked against it.\n"


def _commit(repo, message):
    for args in (["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", message]):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.mark.parametrize("renamed, fails", [("__init__.py", True), ("evidence_common.py", False)])
def test_the_check_fails_on_a_public_name_and_not_on_an_internal_one(tmp_path, renamed, fails):
    """griffe reports every name without an underscore in every module; the check fails only on the names the page
    lists as public, and prints the others."""
    package = tmp_path / "sdk/src/tensorquill"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('__all__ = ["shown"]\n\n\ndef shown():\n    pass\n')
    (package / "evidence_common.py").write_text("def inside():\n    pass\n")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    _commit(tmp_path, "release")
    subprocess.run(["git", "tag", "v0.1.0"], cwd=tmp_path, check=True)
    path = package / renamed
    path.write_text(path.read_text().replace("shown", "renamed").replace("inside", "renamed"))
    done = subprocess.run([sys.executable, str(SDK / "ci/check_public_names.py"), "v0.1.0"], cwd=tmp_path,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == (1 if fails else 0), done.stdout + done.stderr
    assert "Public object was removed" in done.stdout
