"""packaging/installed_layouts.py, the check of one installer and one layout, on a wheel the test makes.

The wheel holds this tree's package and, in place of the program, a shell script that answers `protocol` and
`--version` as the program does; pip installs it from a folder the test makes, with no index. Nothing here needs the
server binary, torch, pyarrow or the network; uv is stood in for where a test needs one.
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

SDK = Path(__file__).resolve().parents[1]
SCRIPT = SDK / "packaging" / "installed_layouts.py"
PACKAGE = SDK / "src" / "tensorquill"
VERSION = re.search(r'^__version__ = "([^"]+)"$', (PACKAGE / "__init__.py").read_text(encoding="utf-8"), re.M).group(1)
PROTOCOL = re.search(r"^PROTOCOL = (\d+)$", (PACKAGE / "judge.py").read_text(encoding="utf-8"), re.M).group(1)
INFO = f"tensorquill-{VERSION}.dist-info"

spec = importlib.util.spec_from_file_location("installed_layouts_under_test", SCRIPT)
layouts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layouts)

needs_posix = pytest.mark.skipif(os.name == "nt", reason="the stand-in program is a shell script")


def stand_in_wheel(folder: Path, *, program: bool = True, unrecorded: str | None = None,
                   protocol: str = PROTOCOL, version: str = VERSION, program_version: str = VERSION,
                   extra: dict[str, bytes] | None = None, left_out: str | None = None) -> Path:
    """A tensorquill wheel of this tree's package, with a shell script for the program that answers `protocol` and
    `--version` with `program_version`; `version` is the wheel's (its name's, its metadata's and its dist-info's),
    `unrecorded` a file the wheel holds and its RECORD does not list, `extra` files it holds and lists beside the
    package, and `left_out` a file of the package it neither holds nor lists."""
    info_name = f"tensorquill-{version}.dist-info"
    files = {f"tensorquill/{name}": (PACKAGE / name).read_bytes() for name in sorted(layouts.tree_files(PACKAGE))
             if name != left_out}
    files.update(extra or {})
    files[f"{info_name}/METADATA"] = (f"Metadata-Version: 2.4\nName: tensorquill\nVersion: {version}\n"
                                      "Requires-Dist: pyarrow>=17\n\n").encode()
    files[f"{info_name}/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: false\nTag: py3-none-any\n"
    files[f"{info_name}/entry_points.txt"] = (b"[console_scripts]\ntensorquill = tensorquill.evidence:main\n"
                                              b"tensorquill-mcp = tensorquill.mcp_server:main\n")
    script = f"tensorquill-{version}.data/scripts/tensorquill-server"
    if program:
        files[script] = (f'#!/bin/sh\ncase "$1" in\n  protocol) echo {protocol} ;;\n'
                         f'  --version) echo "tensorquill-server {program_version}" ;;\n  *) exit 3 ;;\nesac\n').encode()
    record = io.StringIO()
    writer = csv.writer(record, lineterminator="\n")
    for name, data in files.items():
        writer.writerow([name, layouts.record_hash(data), len(data)])
    writer.writerow([f"{info_name}/RECORD", "", ""])
    folder.mkdir(parents=True)
    path = folder / f"tensorquill-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as wheel:
        for name, data in files.items():
            info = zipfile.ZipInfo(name)
            info.external_attr = (0o100755 if name == script else 0o100644) << 16  # pip reads a regular file's mode
            wheel.writestr(info, data)
        if unrecorded:
            wheel.writestr(unrecorded, b"")
        wheel.writestr(f"{info_name}/RECORD", record.getvalue())
    return folder


def layout_check(wheels: Path, work: Path, layout: str, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", str(SCRIPT), "--wheels", str(wheels), "--layout", layout,
                           "--work", str(work), "--keep", *(extra or ("--installer", "pip"))],
                          capture_output=True, text=True, timeout=600)


def failed(result: subprocess.CompletedProcess) -> str:
    """The one FAILED line, which names the layout, the installer and the check."""
    (line,) = [line for line in result.stdout.splitlines() if line.startswith("installed_layouts: FAILED: ")]
    return line


@needs_posix
@pytest.mark.parametrize("layout", ["venv", "prefix", "target"])
def test_each_layout_installed_with_pip_passes_its_offline_checks(tmp_path, layout):
    """Each check gives its line; with --prefix and --target, serve refuses with the one line that names where the
    wheel put the program and the variable, and with the variable set to that program it accepts it."""
    work = tmp_path / "work"
    result = layout_check(stand_in_wheel(tmp_path / "wheels"), work, layout)
    assert result.returncode == 0, result.stdout + result.stderr
    for name in layouts.CHECKS:
        assert f"\ninstalled_layouts: pip {layout}: {name}: " in result.stdout, (name, result.stdout)
    program = work.resolve() / layout / "bin" / "tensorquill-server"
    if layout != "venv":
        assert (f"program: serve exits 2 with: python -m tensorquill serve: tensorquill-server was not found: the "
                f"tensorquill wheel installed it at {program}, where serve does not look (beside this interpreter or "
                f"on PATH, as an install with --prefix or --target leaves it); set TENSORQUILL_SERVER_BIN to "
                f"{program}; with TENSORQUILL_SERVER_BIN set to it, serve accepts it and stops at pyarrow, not "
                f"installed\n") in result.stdout, result.stdout
    else:
        assert f"program: serve starts {program}, beside the interpreter; serve accepts it" in result.stdout
    assert f"serve: not run: pyarrow is not installed in this layout\ninstalled_layouts: PASSED: pip {layout}\n" in \
        result.stdout


@needs_posix
@pytest.mark.parametrize("layout", ["venv", "prefix", "target"])
def test_a_wheel_without_the_program_fails_the_program_check(tmp_path, layout):
    result = layout_check(stand_in_wheel(tmp_path / "wheels", program=False), tmp_path / "work", layout)
    assert result.returncode == 1
    assert failed(result).startswith(f"installed_layouts: FAILED: layout {layout}, installer pip, check program: "), \
        result.stdout


@needs_posix
@pytest.mark.parametrize("layout", ["venv", "prefix", "target"])
def test_the_pure_wheel_in_each_layout_gives_the_one_line_of_a_wheel_without_the_program(tmp_path, layout):
    """The py3-none-any wheel, offered alone, installs no program, and serve says so in its documented line."""
    result = layout_check(stand_in_wheel(tmp_path / "wheels", program=False), tmp_path / "work", layout,
                          "--installer", "pip", "--any")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (f"\ninstalled_layouts: pip {layout} py3-none-any: program: serve exits 2 with: python -m tensorquill serve: "
            "tensorquill-server was not found: this platform's tensorquill wheel has no built tensorquill-server (only "
            "the wheels for Linux x86-64 and arm64 and for macOS arm64 carry one, and an install for editing has none); "
            "build one from the repository with cargo build --release --manifest-path server/Cargo.toml and set "
            "TENSORQUILL_SERVER_BIN to its server/target/release/tensorquill-server; no program in ") in result.stdout, \
        result.stdout
    for name in layouts.CHECKS:
        assert f"\ninstalled_layouts: pip {layout} py3-none-any: {name}: " in result.stdout, (name, result.stdout)


@needs_posix
def test_the_pure_wheel_cell_fails_on_a_wheel_that_holds_the_program(tmp_path):
    result = layout_check(stand_in_wheel(tmp_path / "wheels"), tmp_path / "work", "target", "--installer", "pip",
                          "--any")
    assert result.returncode == 1
    assert failed(result).startswith("installed_layouts: FAILED: layout target, installer pip, wheel py3-none-any, "
                                     "check program: "), result.stdout


@needs_posix
@pytest.mark.parametrize("layout", ["venv", "target"])
def test_a_program_of_another_protocol_fails_the_program_check(tmp_path, layout):
    """serve refuses a program that answers another protocol before it looks for pyarrow."""
    result = layout_check(stand_in_wheel(tmp_path / "wheels", protocol="7"), tmp_path / "work", layout)
    assert result.returncode == 1
    assert failed(result).startswith(f"installed_layouts: FAILED: layout {layout}, installer pip, check program: "), \
        result.stdout
    assert f"tensorquill-server speaks protocol 7 and this tensorquill needs protocol {PROTOCOL}" in result.stdout


@needs_posix
def test_a_package_in_the_working_folder_that_shadows_the_install_fails_the_import_check(tmp_path):
    """A pass of a checkout's package is told from a pass of the installed files: the folder the checks run in holds
    a copy of the tree's package, which Python imports first, and the import check names it."""
    work = tmp_path / "work"
    shutil.copytree(PACKAGE, work / "proj" / "tensorquill", ignore=shutil.ignore_patterns("__pycache__"))
    result = layout_check(stand_in_wheel(tmp_path / "wheels"), work, "prefix")
    assert result.returncode == 1
    shadow = work.resolve() / "proj" / "tensorquill" / "__init__.py"
    assert failed(result).startswith("installed_layouts: FAILED: layout prefix, installer pip, check import: "
                                     f"tensorquill was imported from {shadow}"), result.stdout


@needs_posix
def test_a_wheel_holding_a_file_its_record_does_not_list_fails_the_record_check(tmp_path):
    result = layout_check(stand_in_wheel(tmp_path / "wheels", unrecorded="tensorquill/notes.py"), tmp_path / "work",
                          "target")
    assert result.returncode == 1
    assert failed(result).startswith("installed_layouts: FAILED: layout target, installer pip, check record: "
                                     f"tensorquill-{VERSION}-py3-none-any.whl holds files its RECORD does not list "
                                     "['tensorquill/notes.py']"), result.stdout


@needs_posix
@pytest.mark.parametrize("layout", ["venv", "prefix", "target"])
def test_torch_imported_at_startup_fails_the_import_check(tmp_path, layout):
    """Import the stand-in before tensorquill even if the interpreter provides its own sitecustomize.
    A venv processes .pth files in site-packages. Prefix and target are added through PYTHONPATH."""
    hook = "startup.pth" if layout == "venv" else "sitecustomize.py"
    wheels = stand_in_wheel(tmp_path / "wheels", extra={"torch/__init__.py": b"", hook: b"import torch\n"})
    result = layout_check(wheels, tmp_path / "work", layout)
    assert result.returncode == 1
    assert failed(result).startswith(f"installed_layouts: FAILED: layout {layout}, installer pip, check import: "
                                     "tensorquill was imported from "), result.stdout
    assert failed(result).endswith(", torch imported: True"), result.stdout


@needs_posix
def test_a_wheel_of_another_version_than_its_package_fails_the_version_check(tmp_path):
    result = layout_check(stand_in_wheel(tmp_path / "wheels", version="0.0.9"), tmp_path / "work", "venv")
    assert result.returncode == 1
    assert failed(result) == ("installed_layouts: FAILED: layout venv, installer pip, check version: __version__ "
                              f"{VERSION}, metadata 0.0.9, tensorquill-0.0.9-py3-none-any.whl 0.0.9"), result.stdout


@needs_posix
def test_a_program_of_another_version_fails_the_protocol_check(tmp_path):
    """serve stops at pyarrow before it reads the program's version, so only the protocol check, which asks the
    program for its protocol and its --version, sees it."""
    result = layout_check(stand_in_wheel(tmp_path / "wheels", program_version="0.0.9"), tmp_path / "work", "venv")
    assert result.returncode == 1
    assert failed(result) == ("installed_layouts: FAILED: layout venv, installer pip, check protocol: the program "
                              f"answers protocol {PROTOCOL} and 'tensorquill-server 0.0.9'; the package's protocol is "
                              f"{PROTOCOL} and its version {VERSION}"), result.stdout


@needs_posix
def test_a_wheel_without_a_module_of_the_tree_fails_the_record_check(tmp_path):
    """The wheel and its RECORD agree, and pip installs what they list; the installed package still lacks a reader of
    the source tree."""
    result = layout_check(stand_in_wheel(tmp_path / "wheels", left_out="readers/lightning.py"), tmp_path / "work",
                          "target")
    assert result.returncode == 1
    assert failed(result).startswith("installed_layouts: FAILED: layout target, installer pip, check record: the "
                                     "installed package is not the source tree's "), result.stdout
    assert failed(result).endswith(": missing ['readers/lightning.py'], not in the tree []"), result.stdout


def test_an_installed_program_that_is_not_the_wheels_fails_the_record_check(tmp_path):
    """The installed RECORD names the wheel's hash for the program, and the file at its place holds other bytes."""
    wheel = stand_in_wheel(tmp_path / "wheels") / f"tensorquill-{VERSION}-py3-none-any.whl"
    site, program = tmp_path / "site", tmp_path / "bin" / "tensorquill-server"
    script = f"tensorquill-{VERSION}.data/scripts/tensorquill-server"
    installed = io.StringIO()
    writer = csv.writer(installed, lineterminator="\n")
    with zipfile.ZipFile(wheel) as z:
        for row in layouts.rows(z.read(f"{INFO}/RECORD").decode()):
            if row[0] == script:
                program.parent.mkdir(parents=True)
                program.write_bytes(z.read(script))
                row = ["../bin/tensorquill-server", *row[1:]]
            elif row[0] != f"{INFO}/RECORD":
                (site / row[0]).parent.mkdir(parents=True, exist_ok=True)
                (site / row[0]).write_bytes(z.read(row[0]))
            writer.writerow(row)
    (site / INFO / "RECORD").write_text(installed.getvalue(), encoding="utf-8")
    assert layouts.check_record(wheel, site / INFO, site, program, None).startswith(f"{len(z.namelist())} files of ")
    program.write_bytes(program.read_bytes() + b"# not the wheel's\n")
    with pytest.raises(layouts.Failed) as refused:
        layouts.check_record(wheel, site / INFO, site, program, None)
    assert refused.value.check == "record", refused.value
    assert refused.value.reason == f"the installed program {program} is not the wheel's {script}"


@needs_posix
@pytest.mark.parametrize("refused", [False, True], ids=["checked", "refused-inside-the-checkout"])
def test_a_work_folder_the_check_did_not_make_is_kept_without_keep(tmp_path, refused):
    """Without --keep only a work folder the check made itself is deleted: one it was given that was there before,
    with the user's files in it, is left, also when the check refused it for being inside the checkout."""
    script = SCRIPT
    if refused:
        checkout = tmp_path / "checkout"
        (checkout / "sdk" / "packaging").mkdir(parents=True)
        (checkout / "sdk" / "pyproject.toml").write_text("", encoding="utf-8")
        script = checkout / "sdk" / "packaging" / SCRIPT.name
        shutil.copyfile(SCRIPT, script)
        work = checkout / "mine"
    else:
        work = tmp_path / "mine"
    work.mkdir()
    (work / "notes.txt").write_text("mine\n", encoding="utf-8")
    wheels = stand_in_wheel(tmp_path / "wheels")
    result = subprocess.run([sys.executable, "-I", str(script), "--wheels", str(wheels), "--installer", "pip",
                             "--layout", "target", "--work", str(work)], capture_output=True, text=True, timeout=600)
    if refused:
        assert failed(result) == ("installed_layouts: FAILED: layout target, installer pip, check install: the work "
                                  f"folder {work.resolve()} is inside the checkout {checkout.resolve()}"), result.stdout
    else:
        assert result.returncode == 0, result.stdout + result.stderr
    assert (work / "notes.txt").read_text(encoding="utf-8") == "mine\n"
    made = subprocess.run([sys.executable, "-I", str(script), "--wheels", str(tmp_path / "none"), "--installer", "pip",
                           "--layout", "target", "--work", str(tmp_path / "made")], capture_output=True, text=True,
                          timeout=600)
    assert made.returncode == 1 and not (tmp_path / "made").exists(), made.stdout


@pytest.mark.parametrize("line,where", [
    ("../outside.py", "work/outside.py"),
    ("../../bin/tensorquill-server", "bin/tensorquill-server"),
], ids=["listed-outside", "left-above-target"])
def test_a_file_installed_outside_the_layout_fails_the_contained_check(tmp_path, line, where):
    """A RECORD line outside the layout fails; pip --target's lines above the layout pass only when the file is in
    the layout's bin and not at the place the line names."""
    layout = tmp_path / "work" / "target"
    (layout / INFO).mkdir(parents=True)
    (layout / INFO / "RECORD").write_text(f"tensorquill/__init__.py,,\n{line},,\n", encoding="utf-8")
    (layout / "bin").mkdir()
    (layout / "bin" / "tensorquill-server").write_text("", encoding="utf-8")
    (tmp_path / where).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / where).write_text("", encoding="utf-8")
    with pytest.raises(layouts.Failed) as refused:
        layouts.contained(layout, layout, layout / INFO, tmp_path / "bin")
    assert refused.value.check == "contained" and line in str(refused.value), refused.value
    (tmp_path / where).unlink()
    if line.startswith("../../bin/"):
        assert layouts.contained(layout, layout, layout / INFO, tmp_path / "bin").startswith("every file")


def test_the_record_check_takes_the_file_uv_leaves_in_the_dist_info_folder_and_no_unknown_one(tmp_path):
    """uv writes a file of its own, uv_cache.json, into the dist-info folder and lists it in the installed RECORD, as
    every installer lists INSTALLER: it is no fault. Another file listed there that the wheel does not hold still is."""
    wheel = stand_in_wheel(tmp_path / "wheels") / f"tensorquill-{VERSION}-py3-none-any.whl"
    site, program = tmp_path / "site", tmp_path / "bin" / "tensorquill-server"
    script = f"tensorquill-{VERSION}.data/scripts/tensorquill-server"
    installed = io.StringIO()
    writer = csv.writer(installed, lineterminator="\n")
    with zipfile.ZipFile(wheel) as z:
        for row in layouts.rows(z.read(f"{INFO}/RECORD").decode()):
            if row[0] == script:
                program.parent.mkdir(parents=True)
                program.write_bytes(z.read(script))
                row = ["../bin/tensorquill-server", *row[1:]]
            elif row[0] != f"{INFO}/RECORD":
                (site / row[0]).parent.mkdir(parents=True, exist_ok=True)
                (site / row[0]).write_bytes(z.read(row[0]))
            writer.writerow(row)

    def with_file(name):
        (site / INFO / name).write_bytes(b"{}")
        (site / INFO / "RECORD").write_text(f"{installed.getvalue()}{INFO}/{name},{layouts.record_hash(b'{}')},2\n",
                                            encoding="utf-8")

    with_file("uv_cache.json")
    assert layouts.check_record(wheel, site / INFO, site, program, None).startswith(f"{len(z.namelist())} files of ")
    with_file("uv_other.json")
    with pytest.raises(layouts.Failed) as refused:
        layouts.check_record(wheel, site / INFO, site, program, None)
    assert refused.value.check == "record", refused.value
    assert refused.value.reason == f"the installed RECORD lists {INFO}/uv_other.json, which is no file of {wheel.name}"


@needs_posix
def test_the_uv_cell_run_with_pip_fails_the_installer_check(tmp_path):
    """A uv that is pip under the name (as a step that ran pip in the uv cell would be) leaves INSTALLER saying pip."""
    uv = tmp_path / "uv"
    uv.write_text(f"#!{sys.executable}\nimport subprocess, sys\nargs = sys.argv[1:]\n"
                  "assert args[:3] == ['pip', 'install', '--python'], args\n"
                  "rest = [a for a in args[4:] if a != '--no-cache']\n"
                  "sys.exit(subprocess.call([sys.executable, '-m', 'pip', 'install', *rest]))\n", encoding="utf-8")
    uv.chmod(0o755)
    result = layout_check(stand_in_wheel(tmp_path / "wheels"), tmp_path / "work", "target", "--installer", "uv",
                          "--uv", str(uv))
    assert result.returncode == 1
    assert failed(result) == ("installed_layouts: FAILED: layout target, installer uv, check installer: the installed "
                              "INSTALLER says 'pip', not 'uv'"), result.stdout


def test_the_layout_check_needs_the_standard_library_only():
    """It runs before anything is installed beside the interpreter that runs it, as packaging/installed_package.py
    does, whose step 6 it imports for the live serve."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    names = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
             for alias in node.names}
    names |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert names - set(sys.stdlib_module_names) == {"installed_package"}, names


def test_the_installed_job_checks_every_layout_with_pip_and_with_one_exact_uv_on_each_runner():
    """The `installed` job of the wheels workflow keeps the first step's records, installs uv at one exact version
    named at the job's top, and runs every layout with each installer, for the platform's wheel and for the
    py3-none-any one, each cell with pyarrow from PyPI and the live serve where there is a program; the runners include
    Linux arm64, so its wheel too is checked in every layout."""
    workflow = (SDK.parent / ".github" / "workflows" / "server-wheels.yml").read_text(encoding="utf-8")
    job = re.split(r"\n  [\w-]+:\n", workflow.split("\n  installed:\n", 1)[1], maxsplit=1)[0]
    (version,) = re.findall(r'\n    env:\n      UV_VERSION: "([^"]*)"\n', job)
    assert re.fullmatch(r"\d+\.\d+\.\d+", version), f"uv is installed as {version!r}, not one exact version"
    assert 'python -m pip install "uv==$UV_VERSION"' in job
    assert set(re.findall(r"- runner: (\S+)", job)) == {"ubuntu-latest", "macos-15", "ubuntu-24.04-arm"}
    assert '--work "$RUNNER_TEMP/installed" --keep' in job
    step = job.split("- name: Each layout, installed with pip and with uv", 1)[1]
    assert "for wheel in platform any; do" in step and 'if [ "$wheel" = any ]; then kind=(--any); fi' in step
    assert "for installer in pip uv; do" in step and "for layout in venv prefix target; do" in step
    assert ('python sdk/packaging/installed_layouts.py --wheels wheels --installer "$installer" --layout "$layout" '
            '${kind[@]+"${kind[@]}"} \\\n'
            '                  --requirements --records "$RUNNER_TEMP/installed/proj/tensorquill-out"') in step
    assert "|| failed=1" in step and 'exit "$failed"' in step
