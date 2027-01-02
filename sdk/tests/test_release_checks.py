"""Lane U8 (Nov 19, 2026): release checks that could not fail.

- X05: `sdk/packaging/check_archives.py` passed a wheel with its METADATA removed.
- RS18: `server/packaging/check_wheel.py` (`sdk/packaging/check_wheel.py` since the one distribution) read only the
  platform field of a wheel's file name.
- X04: `sdk/examples/benchmark_detectors.py` deleted a `--store` of another shape, with whatever
  else was in it; `server/examples/simulated_ranks.sh` deleted an earlier result directory of the
  same label and exited 0 after its load client or summary failed.

Ticket 16 (Dec 17, 2026), one distribution: the checks hold a platform wheel that carries the program and a
`py3-none-any` wheel that holds none, one version in Cargo.toml, the package and the wheel's metadata (and what the
program reports), no requirement on `tensorquill-server`, and the set of files the upload job is given.

Every archive here is built by the test, and every delete path runs only inside the test's own
temporary directories. Nothing needs the server binary, torch or pyarrow.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SDK = ROOT / "sdk"
CHECK_ARCHIVES = SDK / "packaging" / "check_archives.py"
CHECK_WHEEL = SDK / "packaging" / "check_wheel.py"
DRIVER = ROOT / "server" / "examples" / "simulated_ranks.sh"
LICENSES = {name: (SDK / name).read_bytes() for name in ("LICENSE-MIT", "THIRD-PARTY-LICENSES")}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- X05: the SDK's wheel and sdist ---------------------------------------------------------

SDK_METADATA = (
    "Metadata-Version: 2.4\nName: tensorquill\nVersion: 0.0.1\nLicense-Expression: MIT\n"
    "License-File: LICENSE-MIT\nLicense-File: THIRD-PARTY-LICENSES\nRequires-Dist: pyarrow>=17\n"
    "Provides-Extra: torch\nRequires-Dist: torch>=2.6; extra == \"torch\"\n\nThe description.\n"
)
SDIST_CRATE = ("hatch_build.py", "rust-toolchain.toml", "server/Cargo.toml", "server/Cargo.lock", "server/src/main.rs",
               "server/ui/index.html")
SDK_INFO = "tensorquill-0.0.1.dist-info"
PACKAGE_FILES = ("tensorquill/integrations/__init__.py", "tensorquill/integrations/_progress.py",
                 "tensorquill/integrations/accelerator.py",
                 "tensorquill/integrations/huggingface.py", "tensorquill/integrations/lightning.py",
                 "tensorquill/integrations/olmo_core.py", "tensorquill/integrations/torchtitan.py",
                 "tensorquill/integrations/unsloth.py",
                 "tensorquill/readers/__init__.py",
                 "tensorquill/readers/_routers.py", "tensorquill/readers/accelerate.py",
                 "tensorquill/readers/flash_attn.py", "tensorquill/readers/flex_attention.py",
                 "tensorquill/readers/huggingface.py",
                 "tensorquill/readers/lightning.py", "tensorquill/readers/megatron.py",
                 "tensorquill/readers/olmo_core.py", "tensorquill/readers/optimizer.py",
                 "tensorquill/readers/adam.py", "tensorquill/readers/peft.py", "tensorquill/readers/unsloth.py",
                 "tensorquill/readers/inkling.py", "tensorquill/readers/inspect_ai.py",
                 "tensorquill/readers/lm_eval.py", "tensorquill/readers/_evaluation.py",
                 "tensorquill/readers/torchao.py", "tensorquill/readers/torchdata.py",
                 "tensorquill/readers/torchtitan.py", "tensorquill/readers/transformer_engine.py",
                 "tensorquill/readers/transformer_engine_attention.py",
                 "tensorquill/guide/benign_causes.md", "tensorquill/guide/compare.md", "tensorquill/guide/core.md",
                 "tensorquill/guide/incident.md", "tensorquill/guide/kinds.md", "tensorquill/guide/not_checked.md",
                 "tensorquill/guide/ranks.md", "tensorquill/guide/records.md", "tensorquill/guide/series.md",
                 "tensorquill/guide/setup.md", "tensorquill/guide/stalls.md", "tensorquill/guide/updates.md")


def files_under(folder: Path) -> list[str]:
    """Every file under `folder` but bytecode and Finder's .DS_Store, which the build leaves out."""
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()
                  and "__pycache__" not in path.parts and path.name != ".DS_Store"
                  and path.suffix not in (".pyc", ".pyo"))


# Every file of the package, and of the crate folders the sdist carries, as the source tree holds them.
PACKAGE = tuple(f"tensorquill/{name}" for name in files_under(SDK / "src" / "tensorquill"))
CRATE = tuple(f"{folder}/{name}" for folder in ("server/src", "server/ui") for name in files_under(ROOT / folder))


def sdk_archives(folder: Path, metadata: list[str] | None = None, text: str = SDK_METADATA,
                 sdist_files: tuple[str, ...] = SDIST_CRATE, left_out: tuple[str, str] = ("", ""),
                 added: tuple[str, str] = ("", ""), licenses: dict | None = None) -> Path:
    """A wheel and an sdist shaped as `python -m build` writes them, each with every file of the package (and the
    sdist with the crate); `metadata` lists the paths the wheel holds the metadata record at (default: the one right
    place); `left_out` names an archive ("wheel" or "sdist") and one file of PACKAGE it lacks; `added` an archive
    and a path inside it that the source tree does not hold; `licenses` maps "wheel", "sdist" or "sdist-server" (the
    crate's folder in the sdist) to the license files held there (default: the tree's two)."""
    folder.mkdir(parents=True)
    with zipfile.ZipFile(folder / "tensorquill-0.0.1-py3-none-any.whl", "w") as wheel:
        for name in PACKAGE:
            if left_out != ("wheel", name):
                wheel.writestr(name, "")
        if added[0] == "wheel":
            wheel.writestr(added[1], "")
        for path in [f"{SDK_INFO}/METADATA"] if metadata is None else metadata:
            wheel.writestr(path, text)
        wheel.writestr(f"{SDK_INFO}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        wheel.writestr(f"{SDK_INFO}/entry_points.txt", "[console_scripts]\ntensorquill = tensorquill.evidence:main\n"
                                                       "tensorquill-mcp = tensorquill.mcp_server:main\n")
        for name, data in {"wheel": LICENSES, **(licenses or {})}["wheel"].items():
            wheel.writestr(f"{SDK_INFO}/licenses/{name}", data)
        wheel.writestr(f"{SDK_INFO}/RECORD", "")
    with tarfile.open(folder / "tensorquill-0.0.1.tar.gz", "w:gz") as sdist:
        licenses = {"wheel": LICENSES, "sdist": LICENSES, "sdist-server": LICENSES, **(licenses or {})}
        files = {**licenses["sdist"], "README.md": b"readme", "pyproject.toml": b"[project]",
                 "PKG-INFO": SDK_METADATA.encode(), ".gitignore": b"",
                 **{f"server/{name}": data for name, data in licenses["sdist-server"].items()},
                 **{name: b"" for name in CRATE if name not in SDIST_CRATE}, **{name: b"x" for name in sdist_files},
                 **{f"src/{name}": b"" for name in PACKAGE if left_out != ("sdist", name)}}
        if added[0] == "sdist":
            files[added[1]] = b""
        for name, data in files.items():
            info = tarfile.TarInfo(f"tensorquill-0.0.1/{name}")
            info.size = len(data)
            sdist.addfile(info, io.BytesIO(data))
    return folder


def check_archives(folder: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", str(CHECK_ARCHIVES), str(folder)], capture_output=True, text=True,
                          timeout=60)


def test_sdk_archives_as_built_pass(tmp_path):
    result = check_archives(sdk_archives(tmp_path / "dist"))
    assert result.returncode == 0 and result.stdout.endswith("archive contents OK\n"), result.stdout


@pytest.mark.parametrize("missing", SDIST_CRATE)
def test_an_sdist_without_what_cargo_builds_the_program_from_fails(tmp_path, missing):
    folder = sdk_archives(tmp_path / "dist", sdist_files=tuple(name for name in SDIST_CRATE if name != missing))
    result = check_archives(folder)
    assert result.returncode == 1 and f"FAIL: sdist: {missing} missing" in result.stdout, result.stdout


def test_the_archives_list_every_file_of_the_package_s_folders():
    """PACKAGE_FILES here and in check_archives.py are one list, and it names every file of the two folders and every
    topic file of the guide (`get_guide` answers from them, so an archive without one cannot serve that topic)."""
    checker = CHECK_ARCHIVES.read_text(encoding="utf-8")
    written = ast.literal_eval(checker.split("PACKAGE_FILES = ", 1)[1].split("\nSDIST_CRATE", 1)[0])
    on_disk = sorted(path.relative_to(SDK / "src").as_posix() for folder, pattern in (
        ("integrations", "*.py"), ("readers", "*.py"), ("guide", "*.md"))
                     for path in (SDK / "src" / "tensorquill" / folder).glob(pattern))
    assert list(PACKAGE_FILES) == written and sorted(written) == on_disk, (written, on_disk)


@pytest.mark.parametrize("archive", ["wheel", "sdist"])
@pytest.mark.parametrize("missing", PACKAGE_FILES)
def test_an_archive_without_a_file_of_the_package_s_folders_fails(tmp_path, archive, missing):
    result = check_archives(sdk_archives(tmp_path / "dist", left_out=(archive, missing)))
    where = missing if archive == "wheel" else f"src/{missing}"
    assert result.returncode == 1 and result.stdout.count("FAIL: ") == 1, result.stdout
    assert f"FAIL: {archive}: {where} missing" in result.stdout, result.stdout


@pytest.mark.parametrize("extra", ["server/target/release/tensorquill-server", "server/tests/ingest.rs", "tests/test_x.py"])
def test_an_sdist_with_build_output_or_tests_fails(tmp_path, extra):
    result = check_archives(sdk_archives(tmp_path / "dist", sdist_files=(*SDIST_CRATE, extra)))
    assert result.returncode == 1 and f"sdist: ships tensorquill-0.0.1/{extra}" in result.stdout, result.stdout



@pytest.mark.parametrize("archive", ["wheel", "sdist"])
def test_an_archive_without_a_module_of_the_package_outside_its_folders_fails(tmp_path, archive):
    """A module that is neither an integration nor a reader, left out of one archive, fails the check by name."""
    missing = "tensorquill/evidence_guidance.py"
    assert missing in PACKAGE and missing not in PACKAGE_FILES
    result = check_archives(sdk_archives(tmp_path / "dist", left_out=(archive, missing)))
    where = missing if archive == "wheel" else f"src/{missing}"
    assert result.returncode == 1 and result.stdout.count("FAIL: ") == 1, result.stdout
    assert f"FAIL: {archive}: {where} missing" in result.stdout, result.stdout


@pytest.mark.parametrize("archive,extra", [
    ("wheel", "tensorquill/draft.md"),
    ("sdist", "src/tensorquill/draft.md"),
    ("sdist", "CHANGELOG.md"),
    ("sdist", "notes/draft.md"),
    ("sdist", "server/ui/draft.md"),
    ("sdist", "server/src/draft.rs"),
])
def test_an_archive_with_a_file_the_source_tree_does_not_hold_fails(tmp_path, archive, extra):
    """Each archive holds the source tree's files and nothing else: a file the tree does not hold (a note, a local
    changelog, build output) fails the check by name."""
    result = check_archives(sdk_archives(tmp_path / "dist", added=(archive, extra)))
    assert result.returncode == 1 and result.stdout.count("FAIL: ") == 1, result.stdout
    assert f"FAIL: {archive}: ships {extra}, which is no file of the source tree" in result.stdout, result.stdout

def script_function(path: Path, name: str):
    """One function of a packaging script, read without running the script."""
    node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {"subprocess": subprocess, "Path": Path}
    exec(compile(ast.Module([node], []), str(path), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("git", [True, False], ids=["git-checkout", "no-checkout"])
@pytest.mark.parametrize("script", [CHECK_ARCHIVES, SDK / "packaging" / "installed_layouts.py"],
                         ids=["check_archives", "installed_layouts"])
def test_the_source_trees_files_are_what_git_tracks_or_outside_a_checkout_every_file_but_bytecode(tmp_path, script,
                                                                                                 git):
    """In a checkout the tree's files are those git tracks, so a file left in the folder untracked is no file of the
    tree; outside one (an unpacked sdist, a copy) they are every file there but bytecode and .DS_Store."""
    folder = tmp_path / "tree" / "src"
    for name in ("a.py", "sub/b.py", "notes.md", "__pycache__/a.cpython-311.pyc", "sub/c.pyc", ".DS_Store"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"")
    if git:
        env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        subprocess.run(["git", "init", "-q", str(tmp_path / "tree")], check=True, env=env, timeout=60)
        subprocess.run(["git", "-C", str(tmp_path / "tree"), "add", "src/a.py", "src/sub/b.py"], check=True, env=env,
                       timeout=60)
    expected = {"a.py", "sub/b.py"} if git else {"a.py", "sub/b.py", "notes.md"}
    assert script_function(script, "tree_files")(folder) == expected


NOTICE = "THIRD-PARTY-LICENSES"
ANOTHER_NOTICE = {**LICENSES, NOTICE: LICENSES[NOTICE].replace(b"MIT", b"MlT", 1)}
WITHOUT_NOTICE = {"LICENSE-MIT": LICENSES["LICENSE-MIT"]}


@pytest.mark.parametrize("licenses,message", [
    ({"wheel": WITHOUT_NOTICE}, f"wheel: {NOTICE} missing"),
    ({"sdist": WITHOUT_NOTICE}, f"sdist: {NOTICE} missing"),
    ({"sdist-server": WITHOUT_NOTICE}, f"sdist: server/{NOTICE} missing"),
    ({"wheel": ANOTHER_NOTICE, "sdist": ANOTHER_NOTICE}, f"wheel: {NOTICE} differs from the tree's sdk/{NOTICE}"),
    ({"sdist": ANOTHER_NOTICE}, f"{NOTICE} differs between the wheel and the sdist"),
    ({"sdist-server": ANOTHER_NOTICE}, f"sdist: server/{NOTICE} differs from the tree's server/{NOTICE}"),
], ids=["wheel-without", "sdist-without", "sdist-crate-without", "both-another", "sdist-another",
        "sdist-crate-another"])
def test_an_archive_without_the_notice_or_with_another_copy_of_it_fails(tmp_path, licenses, message):
    """THIRD-PARTY-LICENSES, the licences of the crates compiled into the program, is at the top of both archives
    and in the sdist's crate folder, each byte for byte the tree's."""
    result = check_archives(sdk_archives(tmp_path / "dist", licenses=licenses))
    assert result.returncode == 1 and f"FAIL: {message}\n" in result.stdout, result.stdout


# --- RS18 and the one distribution: a built wheel, and the set the upload job is given ---------------------------

check_wheel_module = _load("lane_u8_check_wheel", CHECK_WHEEL)
VERSION = check_wheel_module.crate_version()
MANYLINUX = "manylinux2014_x86_64.manylinux_2_17_x86_64"  # auditwheel's compressed tag set
PROJECT = tomllib.loads((SDK / "pyproject.toml").read_text(encoding="utf-8"))["project"]
PYTHON_FLOOR = PROJECT["requires-python"]
EXTRAS = tuple(sorted(PROJECT["optional-dependencies"]))


def program_text(protocol: str = "8", version: str = VERSION) -> bytes:
    """A stand-in for the program: answers `protocol` and `--version` as the real one does."""
    return (f'#!/bin/sh\nif [ "$1" = protocol ]; then echo {protocol}; exit 0; fi\n'
            f'if [ "$1" = --version ]; then echo "tensorquill-server {version}"; exit 0; fi\nexit 2\n').encode()


def stand_in_package(version: str) -> dict:
    """The two package files the stand-in wheels hold, as the release set's sdist holds them too."""
    return {"tensorquill/__init__.py": f'"""TensorQuill."""\n__version__ = "{version}"\n'.encode(),
            "tensorquill/judge.py": b"PROTOCOL = 8\n"}


def tensorquill_wheel(folder: Path, file_name: str | None = None, *, platform: str = "any", name: str = "tensorquill",
                      version: str = VERSION, dist_info: str | None = None, tags: list[str] | None = None,
                      records: tuple[str, ...] = ("METADATA", "WHEEL"), program: bool | None = None,
                      written: str | None = None, requires: tuple[str, ...] = ("pyarrow>=17",),
                      program_bytes: bytes | None = None, metadata_lines: tuple[str, ...] = (),
                      python_floor: str | None = PYTHON_FLOOR, extras: tuple[str, ...] = EXTRAS,
                      package_extra: dict | None = None, licenses: dict | None = None,
                      license_files: tuple[str, ...] = tuple(LICENSES)) -> Path:
    """A tensorquill wheel as hatchling and the hook write it (auditwheel's name for a Linux one), with one field
    changeable: `program` puts the program in (default: for a platform wheel only), `written` is the
    `__version__` in the package's __init__.py (default: the wheel's version), `package_extra` adds files to the
    package, `licenses` replaces the license files (default: the tree's two) and `license_files` the METADATA lines
    that name them."""
    folder.mkdir(parents=True, exist_ok=True)
    dist_info = dist_info or f"tensorquill-{version}.dist-info"
    tags = tags or [f"py3-none-{p}" for p in platform.split(".")]
    path = folder / (file_name or f"tensorquill-{version}-py3-none-{platform}.whl")
    with zipfile.ZipFile(path, "w") as wheel:
        for member, data in {**stand_in_package(written or version), **(package_extra or {})}.items():
            wheel.writestr(member, data)
        for record in records:
            if record == "METADATA":
                wheel.writestr(f"{dist_info}/METADATA", f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n"
                                                        "License-Expression: MIT\n"
                                                        + "".join(f"License-File: {n}\n" for n in license_files)
                                                        + ("" if python_floor is None
                                                           else f"Requires-Python: {python_floor}\n")
                                                        + "".join(f"Provides-Extra: {e}\n" for e in extras)
                                                        + "".join(f"{line}\n" for line in metadata_lines)
                                                        + "".join(f"Requires-Dist: {r}\n" for r in requires) + "\n")
            else:
                wheel.writestr(f"{dist_info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: false\n"
                                                     + "".join(f"Tag: {t}\n" for t in tags))
        wheel.writestr(f"{dist_info}/entry_points.txt", "[console_scripts]\ntensorquill = tensorquill.evidence:main\n"
                                                         "tensorquill-mcp = tensorquill.mcp_server:main\n")
        for license_name, data in (LICENSES if licenses is None else licenses).items():
            wheel.writestr(f"{dist_info}/licenses/{license_name}", data)
        if program if program is not None else platform != "any":
            info = zipfile.ZipInfo(f"{dist_info[: -len('.dist-info')]}.data/scripts/tensorquill-server")
            info.external_attr = 0o755 << 16
            wheel.writestr(info, program_bytes if program_bytes is not None else program_text(version=version))
    return path


@pytest.fixture
def no_objdump(monkeypatch):
    """The program in these wheels is a stand-in, so the GLIBC reading (Linux CI has objdump) and the reading of its
    header are off."""
    monkeypatch.setattr(check_wheel_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(check_wheel_module, "machine_problem", lambda head, platform: None)


@pytest.fixture
def runs_here(monkeypatch):
    """The stand-in program, a shell script, is run whatever this machine is."""
    if os.name == "nt":
        pytest.skip("the stand-in program is a shell script")
    monkeypatch.setattr(check_wheel_module, "runs_here", lambda platform: True)


@pytest.mark.parametrize("platform,checked_as", [
    ("any", "any"),
    (MANYLINUX, "manylinux_2_17_x86_64"),
    ("macosx_11_0_arm64", "macosx_arm64"),
])
def test_the_release_wheels_names_pass(tmp_path, capsys, no_objdump, runs_here, platform, checked_as):
    path = tensorquill_wheel(tmp_path, platform=platform)
    check_wheel_module.check_wheel(path, checked_as)
    out = capsys.readouterr().out
    assert out.endswith(f"{path.name}: ok ({checked_as}, {path.stat().st_size} bytes)\n"), out
    if checked_as != "any":
        assert f"the program reports protocol 8 and tensorquill-server {VERSION}" in out


@pytest.mark.parametrize("file_name,message", [
    ("wrongproject-{v}-py3-none-any.whl", "file name distribution 'wrongproject' is not METADATA's Name"),
    ("tensorquill-9.9-py3-none-any.whl", "file name version '9.9' is not METADATA's Version"),
    ("tensorquill-{v}-1-py3-none-any.whl", "file name has the build tag 1"),
    ("tensorquill-{v}-cp311-none-any.whl", "file name interpreter tags ['cp311'] disagree with WHEEL's ['py3']"),
    ("tensorquill-{v}-py3-cp311-any.whl", "file name ABI tags ['cp311'] disagree with WHEEL's ['none']"),
    ("tensorquill-{v}-py3-none-manylinux_2_17_x86_64.whl",
     "file name platform tags ['manylinux_2_17_x86_64'] disagree with WHEEL's ['any']"),
    ("tensorquill-{v}-py3-none.whl", "not a wheel file name"),
    # The audit's wheel: every field but the platform is wrong, and it printed `ok (any)`.
    ("wrongproject-9.9-cp311-cp311-any.whl", "file name distribution 'wrongproject'"),
])
def test_each_field_of_the_file_name_is_compared(tmp_path, file_name, message):
    path = tensorquill_wheel(tmp_path, file_name.format(v=VERSION))
    with pytest.raises(SystemExit) as refused:
        check_wheel_module.check_wheel(path, "any")
    assert message in str(refused.value), refused.value


def test_the_audits_wheel_fails_from_the_command_line(tmp_path):
    path = tensorquill_wheel(tmp_path, "wrongproject-9.9-cp311-cp311-any.whl")
    result = subprocess.run([sys.executable, "-I", str(CHECK_WHEEL), "wheel", str(path), "any"], capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 1 and "ok (any" not in result.stdout, result
    assert "file name distribution 'wrongproject'" in result.stderr


@pytest.mark.filterwarnings("ignore:Duplicate name")
@pytest.mark.parametrize("change,message", [
    ({"dist_info": "other-0.0.1.dist-info"}, "dist-info directory other-0.0.1.dist-info does not match"),
    ({"dist_info": "tensorquill-0.0.2.dist-info"}, "dist-info directory tensorquill-0.0.2.dist-info"),
    ({"records": ("WHEEL",)}, "expected exactly one tensorquill-{v}.dist-info/METADATA, found 0"),
    ({"records": ("METADATA", "WHEEL", "WHEEL")}, "expected exactly one tensorquill-{v}.dist-info/WHEEL, found 2"),
    ({"records": ("METADATA", "METADATA", "WHEEL")}, "expected exactly one tensorquill-{v}.dist-info/METADATA, found 2"),
    # WHEEL claims two platforms, the file name one: the name is a smaller set than the wheel says.
    ({"platform": "manylinux_2_17_x86_64", "tags": ["py3-none-manylinux_2_17_x86_64", "py3-none-manylinux2014_x86_64"]},
     "file name platform tags ['manylinux_2_17_x86_64'] disagree"),
])
def test_the_name_must_match_the_wheels_own_records(tmp_path, no_objdump, change, message):
    platform = change.get("platform", "any")
    path = tensorquill_wheel(tmp_path, **change)
    with pytest.raises(SystemExit) as refused:
        check_wheel_module.check_wheel(path, platform)
    assert message.format(v=VERSION) in str(refused.value), refused.value


@pytest.mark.parametrize("platform,checked_as,change,message", [
    # The program left out of a platform wheel (as TENSORQUILL_BUILD_SKIP_SERVER=1 builds) and put in the pure one.
    (MANYLINUX, "manylinux_2_17_x86_64", {"program": False}, "expected the program tensorquill-{v}.data/scripts/"),
    ("macosx_11_0_arm64", "macosx_arm64", {"program": False}, "expected the program tensorquill-{v}.data/scripts/"),
    ("any", "any", {"program": True}, "must hold no program, found ['tensorquill-{v}.data/scripts/tensorquill-server']"),
    # The three versions made to differ: the metadata and Cargo.toml, the package and the metadata, the program.
    ("any", "any", {"version": "9.9.9"}, "Version 9.9.9 is not Cargo.toml's {v}"),
    ("any", "any", {"written": "9.9.9"}, "tensorquill/__init__.py says __version__ 9.9.9, METADATA Version {v}"),
    ("macosx_11_0_arm64", "macosx_arm64", {"program_bytes": program_text(version="9.9.9")},
     "the program reports 'tensorquill-server 9.9.9', not tensorquill-server {v}"),
    ("macosx_11_0_arm64", "macosx_arm64", {"program_bytes": program_text(protocol="7")},
     "the program speaks protocol 7 and the package's judge.py says 8"),
    # A requirement on tensorquill-server put back, of every install or of an extra.
    ("any", "any", {"requires": ("tensorquill-server<0.2,>=0.1.0", "pyarrow>=17")}, "requires ['tensorquill-server"),
    ("any", "any", {"requires": ("pyarrow>=17", 'tensorquill-server; extra == "server"')}, "requires ['tensorquill-server"),
    ("any", "any", {"requires": ("pyarrow>=17", "torch>=2.6")}, "requires ['pyarrow>=17', 'torch>=2.6'] of every install"),
    ("any", "any", {"requires": ('torch>=2.6; extra == "torch"',)}, "requires [] of every install, not pyarrow alone"),
    # The metadata the owner has not chosen, and a licence said twice.
    ("any", "any", {"metadata_lines": ("Author: someone",)}, "Author is set"),
    ("any", "any", {"metadata_lines": ("Classifier: License :: OSI Approved :: MIT License",)},
     "has a License classifier"),
])
def test_what_one_distribution_must_hold_is_checked(tmp_path, no_objdump, runs_here, platform, checked_as, change,
                                                    message):
    path = tensorquill_wheel(tmp_path, platform=platform, **change)
    with pytest.raises(SystemExit) as refused:
        check_wheel_module.check_wheel(path, checked_as)
    assert message.format(v=VERSION) in str(refused.value), refused.value


@pytest.mark.parametrize("change,message", [
    ({"python_floor": ">=3.10"}, f"Requires-Python is ['>=3.10'], not pyproject.toml's {PYTHON_FLOOR!r}"),
    ({"python_floor": None}, f"Requires-Python is [], not pyproject.toml's {PYTHON_FLOOR!r}"),
    ({"extras": tuple(e for e in EXTRAS if e != "mcp")}, f"are not pyproject.toml's {sorted(EXTRAS)}"),
    ({"extras": (*EXTRAS, "server")}, f"are not pyproject.toml's {sorted(EXTRAS)}"),
], ids=["older-floor", "no-floor", "extra-left-out", "extra-added"])
def test_a_wheel_whose_python_floor_or_extras_are_not_the_projects_fails(tmp_path, change, message):
    path = tensorquill_wheel(tmp_path, **change)
    with pytest.raises(SystemExit) as refused:
        check_wheel_module.check_wheel(path, "any")
    assert message in str(refused.value), refused.value


def test_a_program_of_another_machine_is_not_given_to_objdump(tmp_path, monkeypatch, capsys):
    """The upload job checks the arm64 Linux wheel on an x86-64 runner, whose objdump may not read an arm64 program;
    the build job read its symbol versions on its own machine, and manylinux_tag.py reads them on any."""
    monkeypatch.setattr(check_wheel_module.shutil, "which", lambda name: "/usr/bin/objdump")
    monkeypatch.setattr(check_wheel_module, "runs_here", lambda platform: False)

    def newest_glibc(program):
        raise AssertionError("objdump was run on a program of another machine")

    monkeypatch.setattr(check_wheel_module, "newest_glibc", newest_glibc)
    monkeypatch.setattr(check_wheel_module, "machine_problem", lambda head, platform: None)
    path = tensorquill_wheel(tmp_path, platform="manylinux2014_aarch64.manylinux_2_17_aarch64")
    check_wheel_module.check_wheel(path, "manylinux_2_17_aarch64")
    assert "the program is not run on this machine" in capsys.readouterr().out


# The first bytes of a program as the ELF and Mach-O formats lay them out: ELF class 2 (64-bit), data 1 (little-endian),
# e_machine at offset 18 (62 x86-64, 183 AArch64); Mach-O 64-bit magic 0xfeedfacf, cputype at offset 4.
ELF_X86_64 = b"\x7fELF\x02\x01" + bytes(12) + (62).to_bytes(2, "little") + bytes(44)
ELF_AARCH64 = b"\x7fELF\x02\x01" + bytes(12) + (183).to_bytes(2, "little") + bytes(44)
MACHO_ARM64 = (0xFEEDFACF).to_bytes(4, "little") + (0x0100000C).to_bytes(4, "little") + bytes(56)
MACHO_X86_64 = (0xFEEDFACF).to_bytes(4, "little") + (0x01000007).to_bytes(4, "little") + bytes(56)
UNIVERSAL = (0xCAFEBABE).to_bytes(4, "big") + bytes(60)


@pytest.mark.parametrize("platform,head,ok", [
    ("manylinux_2_17_x86_64", ELF_X86_64, True),
    ("manylinux_2_17_x86_64", ELF_AARCH64, False),
    ("manylinux_2_17_aarch64", ELF_AARCH64, True),
    ("manylinux_2_17_aarch64", ELF_X86_64, False),
    ("macosx_arm64", MACHO_ARM64, True),
    ("macosx_arm64", MACHO_X86_64, False),
    ("macosx_arm64", ELF_AARCH64, False),
    ("macosx_arm64", UNIVERSAL, False),
    ("macosx_arm64", program_text(), False),
], ids=["x86_64", "x86_64-holds-aarch64", "aarch64", "aarch64-holds-x86_64", "macos", "macos-holds-x86_64",
        "macos-holds-elf", "macos-holds-universal", "macos-holds-script"])
def test_the_program_is_of_the_machine_its_wheel_is_tagged_for(platform, head, ok):
    problem = check_wheel_module.machine_problem(head, platform)
    assert (problem is None) == ok, problem


def test_a_macos_wheel_holding_an_x86_64_program_fails_without_running_it(tmp_path, monkeypatch):
    monkeypatch.setattr(check_wheel_module, "runs_here", lambda platform: False)
    path = tensorquill_wheel(tmp_path, platform="macosx_11_0_arm64", program_bytes=MACHO_X86_64)
    with pytest.raises(SystemExit) as refused:
        check_wheel_module.check_wheel(path, "macosx_arm64")
    assert "the program is Mach-O x86-64, not Mach-O arm64" in str(refused.value), refused.value


def release(folder: Path, *, skip: str = "", extra: tuple[str, ...] = (), sdist_package: dict | None = None) -> Path:
    """The files the upload job is given: every platform's wheel, the pure one and the sdist, but `skip`; the sdist
    holds the stand-in package the wheels hold, and `sdist_package` besides."""
    sdist_package = sdist_package or {}
    for platform in (MANYLINUX, "manylinux2014_aarch64.manylinux_2_17_aarch64", "macosx_11_0_arm64", "any"):
        if platform != skip:
            tensorquill_wheel(folder, platform=platform)
    with tarfile.open(folder / f"tensorquill-{VERSION}.tar.gz", "w:gz") as sdist:
        for name, data in {**stand_in_package(VERSION), **sdist_package}.items():
            info = tarfile.TarInfo(f"tensorquill-{VERSION}/src/{name}")
            info.size = len(data)
            sdist.addfile(info, io.BytesIO(data))
    for name in extra:
        (folder / name).write_bytes(b"x")
    return folder


def test_the_release_set_passes_and_prints_each_size(tmp_path, capsys, no_objdump, runs_here):
    folder = release(tmp_path / "dist")
    check_wheel_module.check_release(folder)
    out = capsys.readouterr().out
    for path in folder.iterdir():
        assert f"{path.name}: {path.stat().st_size} bytes" in out
    assert out.endswith(f"the release set of tensorquill {VERSION} is ok\n")


@pytest.mark.parametrize("skip,extra,message", [
    ("macosx_11_0_arm64", (), "expected one macosx_arm64 wheel, found []"),
    ("", (f"tensorquill_server-{VERSION}-py3-none-any.whl",), "would upload a distribution named tensorquill-server"),
    ("", (f"tensorquill-server-{VERSION}.tar.gz",), "would upload a distribution named tensorquill-server"),
    ("", ("tensorquill-0.0.0.tar.gz",), "expected the wheels and one sdist"),
])
def test_a_release_set_that_misses_a_platform_or_holds_a_server_distribution_fails(tmp_path, no_objdump, runs_here,
                                                                                     skip, extra, message):
    with pytest.raises(SystemExit) as refused:
        check_wheel_module.check_release(release(tmp_path / "dist", skip=skip, extra=extra))
    assert message in str(refused.value), refused.value


def test_a_release_set_with_a_platform_wheel_built_without_the_program_fails(tmp_path, no_objdump, runs_here):
    folder = release(tmp_path / "dist", skip="macosx_11_0_arm64")
    tensorquill_wheel(folder, platform="macosx_11_0_arm64", program=False)
    with pytest.raises(SystemExit) as refused:
        check_wheel_module.check_release(folder)
    assert "macosx_11_0_arm64.whl: expected the program" in str(refused.value), refused.value


@pytest.mark.parametrize("change,message", [
    ({"licenses": WITHOUT_NOTICE}, f"{NOTICE} is not in the wheel"),
    ({"licenses": ANOTHER_NOTICE}, f"{NOTICE} differs from the tree's sdk/{NOTICE}"),
    ({"license_files": ("LICENSE-MIT",)}, "License-File lines are ['LICENSE-MIT']"),
], ids=["without", "another", "not-named"])
@pytest.mark.parametrize("platform", ["any", MANYLINUX])
def test_a_wheel_without_the_notice_or_with_another_copy_of_it_fails(tmp_path, no_objdump, runs_here, platform,
                                                                       change, message):
    """Every wheel names and carries THIRD-PARTY-LICENSES, the pure one too: it is one distribution with one
    metadata, and the file says it is for the program the platform wheels carry."""
    path = tensorquill_wheel(tmp_path, platform=platform, **change)
    with pytest.raises(SystemExit) as refused:
        check_wheel_module.check_wheel(path, platform.split(".")[-1])
    assert message in str(refused.value), refused.value


@pytest.mark.parametrize("where,files,message", [
    ("sdist", {"tensorquill/notes.py": b"x = 1\n"}, "missing ['tensorquill/notes.py']"),
    ("wheel", {"tensorquill/notes.py": b"x = 1\n"}, "not in the sdist ['tensorquill/notes.py']"),
    ("wheel", {"tensorquill/judge.py": b"PROTOCOL = 8\nDRAFT = True\n"}, "other bytes ['tensorquill/judge.py']"),
], ids=["sdist-holds-more", "wheel-holds-more", "other-bytes"])
def test_a_release_set_whose_wheel_holds_another_package_than_the_sdist_fails(tmp_path, no_objdump, runs_here,
                                                                               where, files, message):
    """Each wheel of the set holds the sdist's package files, byte for byte: the platform wheels are built from it in
    other jobs, so this is where a file one of them left out, added or changed is seen."""
    if where == "sdist":
        folder = release(tmp_path / "dist", sdist_package=files)
    else:
        folder = release(tmp_path / "dist", skip="macosx_11_0_arm64")
        tensorquill_wheel(folder, platform="macosx_11_0_arm64", package_extra=files)
    with pytest.raises(SystemExit) as refused:
        check_wheel_module.check_release(folder)
    assert "its package is not the sdist's" in str(refused.value) and message in str(refused.value), refused.value


def test_a_file_over_pypis_limit_fails(tmp_path, monkeypatch, no_objdump, runs_here):
    folder = release(tmp_path / "dist")
    biggest = max(folder.iterdir(), key=lambda path: path.stat().st_size)
    monkeypatch.setattr(check_wheel_module, "MAX_BYTES", biggest.stat().st_size - 1)
    with pytest.raises(SystemExit) as refused:
        check_wheel_module.check_release(folder)
    assert f"['{biggest.name}'] over PyPI's limit" in str(refused.value), refused.value


# --- X04: the detector benchmark's --store --------------------------------------------------

sys.path.insert(0, str(SDK / "examples"))
import benchmark_detectors as bd  # noqa: E402  (its module level is the standard library only)

SHAPE = {"blocks": 2, "experts": 4, "top_k": 1}


@pytest.fixture
def no_capture(monkeypatch):
    """Building a store trains a model; these tests only need to know whether one was built."""
    built = []
    monkeypatch.setattr(bd, "capture_template", lambda **shape: {"shape": shape, "attempt": 0})

    def write_store(store, template, ranks, steps, workers):
        store.mkdir(parents=True, exist_ok=True)
        (store / "template.json").write_text(json.dumps(template))
        manifest = {"ranks": ranks, "steps": steps, "shape": template["shape"]}
        (store / "manifest.json").write_text(json.dumps(manifest))
        built.append(store)
        return manifest
    monkeypatch.setattr(bd, "write_store", write_store)
    return built


def stored(store: Path, shape: dict, ranks: int = 4, steps: int = 600) -> Path:
    store.mkdir(parents=True)
    (store / "template.json").write_text(json.dumps({"shape": shape, "attempt": 0}))
    (store / "manifest.json").write_text(json.dumps({"shape": shape, "ranks": ranks, "steps": steps}))
    (store / "notes-the-user-keeps-here.txt").write_text("not the benchmark's")
    return store


@pytest.mark.parametrize("needs", [
    {"shape": {**SHAPE, "experts": 8}},  # another shape
    {"ranks": 8},  # more ranks than stored
    {"steps": 1200},  # more steps than stored
])
def test_a_store_that_does_not_fit_is_refused_and_kept(tmp_path, no_capture, needs):
    store = stored(tmp_path / "store", SHAPE)
    before = sorted(p.name for p in store.iterdir())
    with pytest.raises(SystemExit) as refused:
        bd.prepare_store(store, needs.get("shape", SHAPE), needs.get("ranks", 4), needs.get("steps", 600), 1)
    assert "Nothing was deleted" in str(refused.value)
    assert sorted(p.name for p in store.iterdir()) == before and not no_capture
    assert (store / "notes-the-user-keeps-here.txt").read_text() == "not the benchmark's"


def test_a_directory_that_is_not_a_store_is_refused_and_kept(tmp_path, no_capture):
    store = tmp_path / "somewhere"
    store.mkdir()
    (store / "results.json").write_text("{}")
    (store / "manifest.json").write_text("not json")  # with a template, an unreadable manifest is refused too
    (store / "template.json").write_text("{}")
    with pytest.raises(SystemExit) as refused:
        bd.prepare_store(store, SHAPE, 4, 600, 1)
    assert "unreadable manifest.json" in str(refused.value)
    (store / "template.json").unlink()
    with pytest.raises(SystemExit) as refused:
        bd.prepare_store(store, SHAPE, 4, 600, 1)
    assert "is not empty and holds no benchmark store" in str(refused.value)
    assert sorted(p.name for p in store.iterdir()) == ["manifest.json", "results.json"] and not no_capture


def test_a_new_or_empty_store_is_built_and_a_fitting_one_reused(tmp_path, no_capture):
    for store in (tmp_path / "new", tmp_path / "empty"):
        if store.name == "empty":
            store.mkdir()
        _, manifest = bd.prepare_store(store, SHAPE, 4, 600, 1)
        assert manifest["ranks"] == 4 and no_capture[-1] == store
    big = stored(tmp_path / "big", SHAPE, ranks=8, steps=1200)
    template, manifest = bd.prepare_store(big, SHAPE, 4, 600, 1)
    assert manifest["ranks"] == 8 and no_capture[-1] != big


# --- X04: the simulated-ranks driver --------------------------------------------------------

needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
# The driver measures with macOS's `/usr/bin/time -l` and `sysctl vm.swapusage`; it is a macOS script.
needs_macos = pytest.mark.skipif(sys.platform != "darwin" or shutil.which("nc") is None,
                                 reason="the driver's measurements are macOS's (/usr/bin/time -l, sysctl)")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def fake_build(tmp_path: Path, client: str) -> Path:
    """Stand-ins for the release build: a server that listens until SIGTERM and writes its PID,
    and a load client running `client` (shell)."""
    bins = tmp_path / "bin"
    (bins / "examples").mkdir(parents=True)
    server = bins / "tensorquill-server"
    server.write_text(f"""#!/bin/bash
exec {sys.executable} -I -c '
import os, signal, socket, sys
host, port = sys.argv[sys.argv.index("--listen") + 1].rsplit(":", 1)
listener = socket.socket(); listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
listener.bind((host, int(port))); listener.listen()
open(os.environ["FAKE_PID_FILE"], "w").write(str(os.getpid()))
print("listening", flush=True)
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
while True:
    listener.accept()[0].close()
' "$@"
""")
    (bins / "examples" / "live_streams").write_text(f"#!/bin/bash\n{client}\n")
    for program in (server, bins / "examples" / "live_streams"):
        program.chmod(0o755)
    return bins


def drive(tmp_path: Path, bins: Path, out: Path, label: str = "r2") -> subprocess.CompletedProcess:
    source = tmp_path / "source"
    (source / "runs" / "bench" / "rank=0" / "attempt=0").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OUT=str(out), BIN_DIR=str(bins), PORT=str(free_port()),
               FAKE_PID_FILE=str(tmp_path / "server.pid"))
    return subprocess.run(["bash", str(DRIVER), label, str(source), "2"], env=env, capture_output=True, text=True,
                          timeout=120)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@needs_bash
def test_an_earlier_result_directory_is_refused_not_deleted(tmp_path):
    out = tmp_path / "results"
    earlier = out / "r2"
    earlier.mkdir(parents=True)
    (earlier / "client-first.txt").write_text("the earlier run's result")
    result = drive(tmp_path, fake_build(tmp_path, "exit 0"), out)
    assert result.returncode == 2, result
    assert "is not empty" in result.stderr and "nothing was deleted" in result.stderr
    assert (earlier / "client-first.txt").read_text() == "the earlier run's result"
    assert not (tmp_path / "server.pid").exists()  # refused before anything started


@needs_bash
@needs_macos
def test_a_failed_load_client_fails_the_run_stops_the_server_and_keeps_the_logs(tmp_path):
    out = tmp_path / "results"
    result = drive(tmp_path, fake_build(tmp_path, "echo 'client starting'; exit 3"), out)
    assert result.returncode == 3, result
    assert "the load client (first) failed (status 3); logs kept in" in result.stderr
    assert "results in" not in result.stdout
    pid = int((tmp_path / "server.pid").read_text())
    deadline = time.monotonic() + 10
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not alive(pid), "the server the driver started is still running"
    run = out / "r2"
    assert "client starting" in (run / "client-first.txt").read_text()
    assert (run / "server-first.log").exists() and (run / "store").is_dir()


@needs_bash
@needs_macos
def test_a_failed_summary_fails_the_run(tmp_path):
    out = tmp_path / "results"
    result = drive(tmp_path, fake_build(tmp_path, "echo '{not json'"), out)  # the summary reads the client's JSON line
    assert result.returncode == 1, result
    assert "the summary failed (status 1)" in result.stderr and "results in" not in result.stdout
    assert (out / "r2" / "store").is_dir()  # kept with the logs


@needs_bash
@needs_macos
def test_a_completed_run_exits_0_and_stops_the_server(tmp_path):
    out = tmp_path / "results"
    result = drive(tmp_path, fake_build(tmp_path, """echo '{"seconds": 0.1}'"""), out)
    assert result.returncode == 0, result
    assert f"results in {out / 'r2'}" in result.stdout
    assert not alive(int((tmp_path / "server.pid").read_text()))
    assert not (out / "r2" / "store").exists()  # made by this run, removed without KEEP=1
    # The same label again is refused, and the first run's results stay.
    again = drive(tmp_path, fake_build(tmp_path / "again", "exit 0"), out)
    assert again.returncode == 2 and (out / "r2" / "client-first.txt").exists()


@needs_bash
@needs_macos
def test_a_busy_port_is_refused_before_anything_is_made(tmp_path):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        source = tmp_path / "source"
        source.mkdir()
        env = dict(os.environ, OUT=str(tmp_path / "results"), BIN_DIR=str(fake_build(tmp_path, "exit 0")),
                   PORT=str(busy.getsockname()[1]), FAKE_PID_FILE=str(tmp_path / "server.pid"))
        result = subprocess.run(["bash", str(DRIVER), "r2", str(source), "2"], env=env, capture_output=True, text=True,
                                timeout=60)
    assert result.returncode == 1 and "already listens on port" in result.stderr, result
    assert not (tmp_path / "results" / "r2").exists()  # the same label can be run again at once


# --- The installed package's MCP step: get_guide from the installed files -------------------------------------------


def _installed_package_module():
    spec = importlib.util.spec_from_file_location("installed_package_check", SDK / "packaging" / "installed_package.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _mcp_step(tmp_path: Path, guide: Path, module=None) -> str:
    """Step 7 of `installed_package.py` against this checkout's server, started by a script as the installed
    `tensorquill-mcp` would be, with `guide` standing for the installed package's guide folder."""
    from test_mcp_server import child_env, dense, needs_mcp, write_capture

    needs_mcp()
    script = tmp_path / "tensorquill-mcp"
    script.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m tensorquill.mcp_server "$@"\n', encoding="utf-8")
    script.chmod(0o755)
    records = write_capture(tmp_path / "installed.rank0.jsonl", dense(12, run="installed"))
    return (module or _installed_package_module()).mcp(script, child_env(), tmp_path, records, guide)


def test_the_installed_package_check_calls_get_guide_and_reads_the_installed_topic(tmp_path):
    guide = SDK / "src" / "tensorquill" / "guide"
    said = _mcp_step(tmp_path, guide)
    assert "lists 14 tools" in said and "get_guide" in said and f"{guide / 'kinds.md'}" in said, said


def test_the_installed_package_check_fails_when_get_guide_gives_other_text_than_the_installed_file(tmp_path):
    other = tmp_path / "other-guide"
    other.mkdir()
    (other / "kinds.md").write_text("# Another text\n", encoding="utf-8")
    module = _installed_package_module()
    with pytest.raises(module.Failed, match="get_guide listed"):
        _mcp_step(tmp_path, other, module)
