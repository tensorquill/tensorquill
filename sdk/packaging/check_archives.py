"""Check what a built tensorquill sdist contains, and that its license files are the wheel's and the tree's.

    python packaging/check_archives.py <dist-dir>

The folder holds one wheel and one sdist. The sdist is the one the platform wheels are built from: it must carry the
hook, the toolchain pin and the crate cargo builds the program from (Cargo.toml, Cargo.lock, src/, the page's files in
ui/), and none of the crate's tests, examples or build output. Fails (exit 1) if tests, examples, experiments or
bytecode ship in the sdist, if it lacks exactly one PKG-INFO, if that lacks the MIT license expression or carries
author or maintainer fields the project owner has not chosen yet or a License classifier, or if a license file
(LICENSE-MIT, and THIRD-PARTY-LICENSES, the notice of the crates compiled into the program) is missing, truncated, or
differs between the two archives or from the tree's copy, and if either archive lacks one of PACKAGE_FILES (the
package's sub-folders and the modules in them, and the guide's topic files that the MCP server's `get_guide` serves).
Each archive must hold exactly the source tree's files: the wheel every file of the package and the sdist those, the
crate's src/ and ui/ and the files of SDIST_TOP; a file missing or one the tree does not hold (a note, a local changelog, build output) fails by name. The tree's files are those git
tracks in this checkout, or, outside a git checkout, every file there but bytecode and .DS_Store. The wheel itself
(its contents, metadata, requirements and console scripts) is checked by packaging/check_wheel.py, which every job
that runs this also runs on the wheel.
"""
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

LICENSES = ["LICENSE-MIT", "THIRD-PARTY-LICENSES"]
FORBIDDEN_TOP = {"tests", "test", "examples", "experiments", "docs"}
FORBIDDEN_SERVER = {"target", "tests", "examples", "fuzz", "packaging"}
PACKAGE_FILES = ["tensorquill/integrations/__init__.py", "tensorquill/integrations/_progress.py",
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
                 "tensorquill/guide/setup.md", "tensorquill/guide/stalls.md", "tensorquill/guide/updates.md"]
SDIST_CRATE = ["hatch_build.py", "rust-toolchain.toml", "server/Cargo.toml", "server/Cargo.lock", "server/src/main.rs",
               "server/ui/index.html"]
# The sdist's files outside the package and the crate's two folders; hatchling adds the .gitignore it read.
SDIST_TOP = [".gitignore", "LICENSE-MIT", "PKG-INFO", "README.md", "THIRD-PARTY-LICENSES", "hatch_build.py",
             "pyproject.toml", "rust-toolchain.toml", "server/Cargo.lock", "server/Cargo.toml", "server/LICENSE-MIT",
             "server/THIRD-PARTY-LICENSES"]
ROOT = Path(__file__).resolve().parents[2]
SOURCES = {"src/tensorquill": ROOT / "sdk" / "src" / "tensorquill", "server/src": ROOT / "server" / "src",
           "server/ui": ROOT / "server" / "ui"}
problems: list[str] = []


def check(ok: bool, message: str) -> None:
    if not ok and message not in problems:
        problems.append(message)


def tree_files(folder: Path) -> set[str]:
    """The files under `folder`, relative to it: those git tracks, or outside a git checkout every file but bytecode."""
    try:
        done = subprocess.run(["git", "-C", str(folder), "ls-files", "-z"], capture_output=True, timeout=60)
    except OSError:
        done = None
    if done is not None and done.returncode == 0:
        return {name for name in done.stdout.decode().split("\0") if name}
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()
            and "__pycache__" not in path.parts and path.name != ".DS_Store" and path.suffix not in (".pyc", ".pyo")}


def exactly(archive: str, held: set[str], expected: set[str]) -> None:
    for name in sorted(expected - held):
        check(False, f"{archive}: {name} missing")
    for name in sorted(held - expected):
        check(False, f"{archive}: ships {name}, which is no file of the source tree")


def check_metadata(text: str, where: str) -> None:
    header = text.split("\n\n", 1)[0]
    check(re.search(r"^License-Expression: MIT$", header, re.M) is not None, f"{where}: License-Expression is not 'MIT'")
    check(sorted(re.findall(r"^License-File: (.+)$", header, re.M)) == LICENSES, f"{where}: License-File lines are not exactly {LICENSES}")
    check(not re.search(r"^(Author|Author-email|Maintainer|Maintainer-email):", header, re.M), f"{where}: has author or maintainer fields")
    check(not re.search(r"^Classifier: License ::", header, re.M), f"{where}: has a License classifier")


check(all(folder.is_dir() for folder in SOURCES.values()), f"no source tree at {ROOT} to compare the archives with")
tree = {prefix: tree_files(folder) for prefix, folder in SOURCES.items() if folder.is_dir()}
package = {f"tensorquill/{name}" for name in tree.get("src/tensorquill", ())}
dist = Path(sys.argv[1])
wheels, sdists = sorted(dist.glob("*.whl")), sorted(dist.glob("*.tar.gz"))
check(len(wheels) == 1 and len(sdists) == 1, f"expected exactly one wheel and one sdist in {dist}, found {len(wheels)} and {len(sdists)}")
wheel_licenses: dict[str, bytes] = {}
sdist_licenses: dict[str, bytes] = {}

if wheels:
    with zipfile.ZipFile(wheels[0]) as z:
        names = z.namelist()
        print(f"wheel {wheels[0].name}: {len(names)} files")
        for needed in PACKAGE_FILES:
            check(needed in names, f"wheel: {needed} missing")
        exactly("wheel", {n for n in names if n.startswith("tensorquill/") and not n.endswith("/")}, package)
        for lic in LICENSES:
            member = next((n for n in names if n.endswith(f".dist-info/licenses/{lic}")), None)
            if member:
                wheel_licenses[lic] = z.read(member)

if sdists:
    with tarfile.open(sdists[0]) as t:
        names = t.getnames()
        print(f"sdist {sdists[0].name}: {len(names)} entries")
        root = names[0].split("/", 1)[0]
        for n in names:
            parts = n.split("/")
            check(parts[0] == root, f"sdist: entry outside {root}/: {n}")
            check(len(parts) < 2 or parts[1] not in FORBIDDEN_TOP, f"sdist: ships {n}")
            check(len(parts) < 3 or parts[1] != "server" or parts[2] not in FORBIDDEN_SERVER, f"sdist: ships {n}")
            check("__pycache__" not in n and not n.endswith((".pyc", ".pyo")), f"sdist: bytecode shipped: {n}")
        for needed in [*LICENSES, "README.md", "pyproject.toml", "PKG-INFO", "src/tensorquill/__init__.py",
                       *(f"src/{name}" for name in PACKAGE_FILES), *SDIST_CRATE]:
            check(f"{root}/{needed}" in names, f"sdist: {needed} missing")
        files = {m.name.split("/", 1)[1] for m in t.getmembers() if m.isfile() and "/" in m.name}
        exactly("sdist", files,
                {*SDIST_TOP, *(f"{prefix}/{name}" for prefix, names_ in tree.items() for name in names_)})
        for lic in LICENSES:
            if f"{root}/{lic}" in names:
                sdist_licenses[lic] = t.extractfile(f"{root}/{lic}").read()
            if f"{root}/server/{lic}" in names and (ROOT / "server" / lic).is_file():
                check(t.extractfile(f"{root}/server/{lic}").read() == (ROOT / "server" / lic).read_bytes(),
                      f"sdist: server/{lic} differs from the tree's server/{lic}")
        pkg_info = [n for n in names if n == f"{root}/PKG-INFO"]
        check(len(pkg_info) <= 1, f"sdist: expected exactly one {root}/PKG-INFO, found {len(pkg_info)}")
        if pkg_info:
            check_metadata(t.extractfile(f"{root}/PKG-INFO").read().decode(), "sdist PKG-INFO")

for lic in LICENSES:
    check(lic in wheel_licenses, f"wheel: {lic} missing")
    check(wheel_licenses.get(lic) == sdist_licenses.get(lic), f"{lic} differs between the wheel and the sdist")
    check(len(wheel_licenses.get(lic, b"")) > 500, f"{lic} is missing or truncated")
    if lic in wheel_licenses and (ROOT / "sdk" / lic).is_file():
        check(wheel_licenses[lic] == (ROOT / "sdk" / lic).read_bytes(),
              f"wheel: {lic} differs from the tree's sdk/{lic}")
check(b"Copyright (c) 2026 TensorQuill contributors" in wheel_licenses.get("LICENSE-MIT", b""), "LICENSE-MIT lacks the project copyright line")

if problems:
    print("\n".join(f"FAIL: {p}" for p in problems))
    sys.exit(1)
print("archive contents OK")
