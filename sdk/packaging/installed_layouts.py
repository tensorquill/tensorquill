"""Install tensorquill from a folder of its built wheels with one installer into one layout, and check the install.

    python packaging/installed_layouts.py --wheels <folder> --installer pip|uv --layout venv|prefix|target

The layouts: `venv`, a new virtual environment, installed into with its own pip or with `uv pip install --python`;
`prefix` and `target`, `--prefix DIR` and `--target DIR` of the installer, read by a new virtual environment without
pip (beside whose interpreter no program is) with DIR's library folder on PYTHONPATH. tensorquill is installed from
the folder alone (no index, no requirements), so the installer chooses among the wheels there as it would on PyPI.

Optional: --any (install the folder's py3-none-any wheel, offered alone, which holds no program), --python
<interpreter> (makes the environments and runs pip; default: the one running this), --uv <uv program> (default: the
one on PATH), --requirements (install the package's own requirements, pyarrow, from the index
after it, which the live serve needs), --records <folder> (a records folder with the rank of packaging/
installed_package.py's run, for the live serve), --work <folder> (default: a new temporary folder) and --keep (leave
it; it is deleted otherwise).

Standard library only, Python 3.11 or later. With no TENSORQUILL_* variable, PYTHONPATH or PYTHONHOME passed on, a PATH
of the system's folders alone and no installer cache, each check prints one line, `<installer> <layout>: <check>: ...`:

- install: the installer installs tensorquill from the folder into the layout;
- import: `import tensorquill`, run in a new folder, imports the installed package and no torch;
- installer: the installed INSTALLER file names that installer (uv run as pip would say pip);
- version: the package's __version__, its metadata's and the wheel's file name's are one;
- program: in a virtual environment, the program serve starts (judge.find_binary) is the one beside its interpreter;
  with --prefix or --target, `python -m tensorquill serve` exits 2 with the one line that names the program where the
  wheel put it and TENSORQUILL_SERVER_BIN; then, with that variable set to the program it named (or in the virtual
  environment, with none), serve accepts the program and stops at the next check, pyarrow, when that is not installed;
  for the py3-none-any wheel (--any), serve exits 2 with the one line that says this wheel has no program and how to
  build one, and no program is in the layout (the protocol check and the live serve are then not run);
- protocol: the program answers the installed judge's protocol, and `--version` the package's version;
- record: the wheel holds exactly the files its RECORD lists; every file the installed RECORD lists, but the
  installer's own (INSTALLER, REQUESTED, direct_url.json, uv's uv_cache.json, bytecode, the two console scripts), is
  one of the wheel's, with the wheel's hash; every file of the wheel is installed; and the installed package folder
  holds exactly the source tree's package files, byte for byte (in a checkout: those git tracks, or every file but
  bytecode);
- contained: every file the installed RECORD lists is inside the layout's folder; `pip install --target DIR` writes
  the scripts' lines as ../../bin, above DIR, and moves them into DIR/bin: each must be there and nothing at the
  place its line names;
- serve: where pyarrow is installed in the layout, `python -m tensorquill serve` on the --records folder judges the
  rank through its last step, read back through the read API, and exits 0 at SIGTERM (packaging/
  installed_package.py's step 6); where it is not, the line says the live serve was not run.

It exits 1 at the first check that fails, with one line that names the layout, the installer and the check, and 0
after the last. Not checked here: a capture, torch, the MCP server (packaging/installed_package.py runs those in a
virtual environment).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from base64 import urlsafe_b64encode
from pathlib import Path

HERE = Path(__file__).resolve()
CHECKOUT = HERE.parents[2] if len(HERE.parents) > 2 and (HERE.parents[1] / "pyproject.toml").is_file() else None
PROGRAM = "tensorquill-server"
SCRIPTS = ("tensorquill", "tensorquill-mcp")
INSTALLERS_OWN = ("INSTALLER", "REQUESTED", "direct_url.json", "uv_cache.json", "RECORD")
CHECKS = ("install", "import", "installer", "version", "program", "protocol", "record", "contained", "serve")
BINARY_ENV = "TENSORQUILL_SERVER_BIN"
SAID = "python -m tensorquill serve: "
REFUSAL = (f"{SAID}{PROGRAM} was not found: the tensorquill wheel installed it at {{path}}, where serve does not look "
           f"(beside this interpreter or on PATH, as an install with --prefix or --target leaves it); set {BINARY_ENV} "
           f"to {{path}}")
PURE = (f"{SAID}{PROGRAM} was not found: this platform's tensorquill wheel has no built {PROGRAM} (only the wheels "
        "for Linux x86-64 and arm64 and for macOS arm64 carry one, and an install for editing has none); build one "
        f"from the repository with cargo build --release --manifest-path server/Cargo.toml and set {BINARY_ENV} to its "
        "server/target/release/tensorquill-server")
NO_PYARROW = (f"{SAID}the judge reads the server's Parquet parts with pyarrow, which is not installed: "
              "pip install 'tensorquill[flight]'")

WHERE = """
import json, sys
import tensorquill
torch = "torch" in sys.modules
from importlib import metadata
from tensorquill import judge
dist = metadata.distribution("tensorquill")
try:
    import pyarrow.parquet
    pyarrow = True
except ImportError:
    pyarrow = False
print(json.dumps({"file": tensorquill.__file__, "version": tensorquill.__version__, "metadata": dist.version,
                  "torch": torch, "protocol": judge.PROTOCOL, "binary": judge.find_binary(), "pyarrow": pyarrow,
                  "requires": dist.requires or []}))
"""


class Failed(Exception):
    def __init__(self, check: str, reason: str, detail: str = ""):
        super().__init__(reason)
        self.check, self.reason, self.detail = check, reason, detail


def run(command: list, env: dict, cwd: Path, check: str, timeout: float = 600) -> subprocess.CompletedProcess:
    done = subprocess.run([str(part) for part in command], env=env, cwd=cwd, capture_output=True, text=True,
                          timeout=timeout)
    if done.returncode != 0:
        raise Failed(check, f"{Path(str(command[0])).name} {' '.join(str(c) for c in command[1:3])} ... exited "
                            f"{done.returncode}", f"{done.stdout}\n{done.stderr}")
    return done


def clean_env(work: Path) -> dict:
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("TENSORQUILL", "PIP_", "UV_")) and key not in ("PYTHONPATH", "PYTHONHOME",
                                                                                 "VIRTUAL_ENV", "PATH")}
    env.update(PATH=os.defpath, PYTHONNOUSERSITE="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_CACHE_DIR="1",
               PIP_NO_INPUT="1", UV_NO_CACHE="1", XDG_STATE_HOME=str(work / "state"),
               XDG_CACHE_HOME=str(work / "cache"))
    return env


def inside(path: Path, folder: Path) -> bool:
    try:
        Path(os.path.normpath(path)).relative_to(folder)
        return True
    except ValueError:
        return False


def record_hash(data: bytes) -> str:
    return "sha256=" + urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def rows(text: str) -> list:
    return [row for row in csv.reader(io.StringIO(text)) if row]


def tree_files(folder: Path) -> set:
    """The files under `folder`, relative to it: those git tracks, or outside a git checkout every file but bytecode."""
    try:
        done = subprocess.run(["git", "-C", str(folder), "ls-files", "-z"], capture_output=True, timeout=60)
    except OSError:
        done = None
    if done is not None and done.returncode == 0:
        return {name for name in done.stdout.decode().split("\0") if name}
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()
            and "__pycache__" not in path.parts and path.name != ".DS_Store" and path.suffix not in (".pyc", ".pyo")}


def wheel_taken(wheels: Path, info: Path) -> Path:
    """The wheel of the folder that was installed: the one whose WHEEL and METADATA are the installed ones."""
    installed = ((info / "WHEEL").read_bytes(), (info / "METADATA").read_bytes())
    found = []
    for path in sorted(wheels.glob("tensorquill-*.whl")):
        with zipfile.ZipFile(path) as wheel:
            names = set(wheel.namelist())
            if {f"{info.name}/WHEEL", f"{info.name}/METADATA"} <= names and installed == (
                    wheel.read(f"{info.name}/WHEEL"), wheel.read(f"{info.name}/METADATA")):
                found.append(path)
    if len(found) != 1:
        raise Failed("record", f"{len(found)} wheels of {wheels} have the installed WHEEL and METADATA: "
                               f"{[p.name for p in found]}")
    return found[0]


def check_record(wheel: Path, info: Path, site: Path, program: Path, tree: Path | None) -> str:
    """The `record` check: the wheel against its RECORD, the install against the wheel, the package against the tree."""
    with zipfile.ZipFile(wheel) as z:
        held = {name for name in z.namelist() if not name.endswith("/")}
        listed = {row[0]: row[1] for row in rows(z.read(f"{info.name}/RECORD").decode())}
        data = {name: z.read(name) for name in held}
    if held != set(listed):
        raise Failed("record", f"{wheel.name} holds files its RECORD does not list {sorted(held - set(listed))} "
                               f"and its RECORD lists files it does not hold {sorted(set(listed) - held)}")
    for name, digest in listed.items():
        if name != f"{info.name}/RECORD" and digest != record_hash(data[name]):
            raise Failed("record", f"{wheel.name}: {name} is not the file its RECORD's hash names")
    script = f"{info.name[: -len('.dist-info')]}.data/scripts/{PROGRAM}"
    expected = {name: digest for name, digest in listed.items()
                if name != f"{info.name}/RECORD" and name != script}
    installed = rows((info / "RECORD").read_text(encoding="utf-8"))
    seen = set()
    for row in installed:
        path = Path(os.path.normpath(site / row[0]))
        name = path.relative_to(site).as_posix() if inside(path, site) else None
        if Path(row[0]).name == PROGRAM:
            if script not in listed:
                raise Failed("record", f"the installed RECORD lists {row[0]}, and {wheel.name} holds no program")
            if row[1] != listed[script] or program.is_file() and record_hash(program.read_bytes()) != listed[script]:
                raise Failed("record", f"the installed program {program} is not the wheel's {script}")
            seen.add(script)
            continue
        if name is not None and (name in expected):
            if row[1] != expected[name] or record_hash(path.read_bytes()) != expected[name]:
                raise Failed("record", f"the installed {name} is not the wheel's")
            seen.add(name)
            continue
        own = (name is not None and (Path(name).parts[0] == info.name and Path(name).name in INSTALLERS_OWN
                                     or "__pycache__" in Path(name).parts and name.endswith(".pyc"))
               or Path(row[0]).name in SCRIPTS and Path(row[0]).parent.name in ("bin", "Scripts"))
        if not own:
            raise Failed("record", f"the installed RECORD lists {row[0]}, which is no file of {wheel.name}")
    missing = sorted(set(listed) - seen - {f"{info.name}/RECORD"})
    if missing:
        raise Failed("record", f"files of {wheel.name} not installed: {missing}")
    package = site / "tensorquill"
    on_disk = {p.relative_to(package).as_posix() for p in package.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts}
    recorded = {n[len("tensorquill/"):] for n in listed if n.startswith("tensorquill/")}
    if on_disk != recorded:
        raise Failed("record", f"the installed package folder holds {sorted(on_disk - recorded)} beyond the wheel's "
                               f"and lacks {sorted(recorded - on_disk)}")
    if tree is None:
        return f"{len(listed)} files of {wheel.name} installed as its RECORD lists them (no source tree to compare)"
    source = tree_files(tree)
    if on_disk != source:
        raise Failed("record", f"the installed package is not the source tree's {tree}: missing "
                               f"{sorted(source - on_disk)}, not in the tree {sorted(on_disk - source)}")
    changed = sorted(n for n in source if (tree / n).read_bytes() != (package / n).read_bytes())
    if changed:
        raise Failed("record", f"installed files differ from the source tree's {tree}: {changed}")
    return (f"{len(listed)} files of {wheel.name} installed as its RECORD lists them; the package's {len(source)} "
            f"files are the source tree's")


def contained(layout: Path, site: Path, info: Path, moved_from: Path | None) -> str:
    """The `contained` check: every file the installed RECORD lists is in `layout`, but for an install with pip
    --target the scripts it lists in `moved_from`, the folder above `layout` where pip's RECORD lines point, which
    must be in the layout's own bin and not there."""
    outside = []
    for row in rows((info / "RECORD").read_text(encoding="utf-8")):
        path = Path(os.path.normpath(site / row[0]))
        if inside(path, layout):
            continue
        if moved_from is not None and path.parent == moved_from:
            if path.exists() or not (layout / path.parent.name / path.name).is_file():
                raise Failed("contained", f"{row[0]} is at {path}, outside {layout}, or not in "
                                          f"{layout / path.parent.name}")
            continue
        outside.append(row[0])
    if outside:
        raise Failed("contained", f"the installed RECORD lists files outside {layout}: {outside}")
    return f"every file the RECORD lists is in {layout}"


def check(args: argparse.Namespace, work: Path, say) -> None:
    wheels = Path(args.wheels).resolve()
    if not wheels.is_dir() or not list(wheels.glob("tensorquill-*.whl")):
        raise Failed("install", f"{wheels} is not a folder holding tensorquill-*.whl")
    if CHECKOUT is not None and inside(work, CHECKOUT):
        raise Failed("install", f"the work folder {work} is inside the checkout {CHECKOUT}")
    if args.any:
        pure = sorted(wheels.glob("tensorquill-*-py3-none-any.whl"))
        if len(pure) != 1:
            raise Failed("install", f"{wheels} holds {len(pure)} py3-none-any wheels, not one")
        (work / "wheels-any").mkdir(exist_ok=True)
        shutil.copyfile(pure[0], work / "wheels-any" / pure[0].name)
        wheels = work / "wheels-any"
    env = clean_env(work)
    layout = work / args.layout
    bin_name = "Scripts" if os.name == "nt" else "bin"
    exe = "python.exe" if os.name == "nt" else "python"
    if args.layout == "venv":
        run([args.python, "-m", "venv", layout], env, work, "install")
        python = layout / bin_name / exe
    else:
        run([args.python, "-m", "venv", "--without-pip", work / "base"], env, work, "install")
        python = work / "base" / bin_name / exe
    if args.installer == "uv":
        uv = args.uv or shutil.which("uv")
        if not uv:
            raise Failed("install", "no uv program: give --uv or put uv on PATH")
        install = [uv, "pip", "install", "--python", python, "--no-cache"]
    else:
        install = [python if args.layout == "venv" else args.python, "-m", "pip", "install", "--no-cache-dir"]
    place = [] if args.layout == "venv" else [f"--{args.layout}", layout]
    if args.installer == "pip" and args.layout == "prefix":
        place.append("--ignore-installed")  # what the interpreter running pip has installed is not the prefix's
    moved_from = None
    if args.installer == "pip" and args.layout == "target":
        # pip installs --target through the home scheme and writes the scripts' RECORD lines as ../../bin, above DIR.
        moved_from = Path(os.path.normpath(layout / ".." / ".." / bin_name))
        if any((moved_from / name).exists() for name in (PROGRAM, *SCRIPTS)):
            raise Failed("install", f"{moved_from} holds a file of this install's names before it, so the check that "
                                    f"nothing is written there cannot be made; use another --work")
    run([*install, *place, "--no-index", "--no-deps", "--find-links", wheels, "tensorquill"], env, work, "install")
    say("install", f"{args.installer} installed tensorquill from {wheels} into {layout}")

    if args.layout == "venv":
        site_env = env
    else:
        found = sorted({p.parent.parent for p in layout.rglob("tensorquill/__init__.py")})
        if len(found) != 1:
            raise Failed("install", f"{len(found)} folders under {layout} hold the package: {found}")
        site_env = {**env, "PYTHONPATH": str(found[0])}
    if args.requirements:
        where = json.loads(run([python, "-c", WHERE], site_env, work, "install").stdout)
        needed = [r for r in where["requires"] if "extra ==" not in r]
        run([*install, *place, *needed], env, work, "install")
        say("install", f"{args.installer} installed its requirements {needed} from the index into {layout}")

    proj = work / "proj"
    proj.mkdir(exist_ok=True)
    where = json.loads(run([python, "-c", WHERE], site_env, proj, "import").stdout)
    if not inside(Path(where["file"]), layout) or where["torch"]:
        raise Failed("import", f"tensorquill was imported from {where['file']}, torch imported: {where['torch']}")
    say("import", f"tensorquill from {where['file']}, torch not imported")

    site = Path(where["file"]).parent.parent
    info = next(iter(site.glob("tensorquill-*.dist-info")), None)
    installer = info / "INSTALLER" if info is not None else None
    written = installer.read_text(encoding="utf-8").strip() if installer and installer.is_file() else None
    if written != args.installer:
        raise Failed("installer", f"the installed INSTALLER says {written!r}, not {args.installer!r}")
    say("installer", f"{info.name}/INSTALLER says {written}")

    wheel = wheel_taken(wheels, info)
    named = wheel.name.split("-")[1]
    if not where["version"] == where["metadata"] == named:
        raise Failed("version", f"__version__ {where['version']}, metadata {where['metadata']}, {wheel.name} {named}")
    say("version", f"{named}, the same in __version__, the metadata and {wheel.name}")

    program = layout / bin_name / (PROGRAM + (".exe" if os.name == "nt" else ""))
    tree = CHECKOUT / "sdk" / "src" / "tensorquill" if CHECKOUT else None
    serve = [python, "-m", "tensorquill", "serve", "--records", proj / "records", "--store", proj / "store",
             "--http-listen", "127.0.0.1:0"]
    (proj / "records").mkdir(exist_ok=True)
    if args.any:
        said = subprocess.run([str(c) for c in serve], env=site_env, cwd=proj, capture_output=True, text=True,
                              timeout=120)
        tags = [line.split(":", 1)[1].strip() for line in (info / "WHEEL").read_text(encoding="utf-8").splitlines()
                if line.startswith("Tag:")]
        if tags != ["py3-none-any"] or said.returncode != 2 or said.stderr != PURE + "\n" or program.exists():
            raise Failed("program", f"the wheel taken is tagged {tags}; serve exited {said.returncode} without the one "
                                    f"line of a wheel with no program, or {program} is there",
                         f"expected:\n{PURE}\nstderr:\n{said.stderr}")
        say("program", f"serve exits 2 with: {said.stderr.strip()}; no program in {program.parent}")
        say("protocol", "not run: the py3-none-any wheel holds no program")
        say("record", check_record(wheel, info, site, program, tree))
        say("contained", contained(layout, site, info, moved_from))
        say("serve", "not run: the py3-none-any wheel holds no program")
        return
    if args.layout == "venv":
        if where["binary"] is None or Path(where["binary"]) != program or not program.is_file():
            raise Failed("program", f"serve would start {where['binary']}, not the installed {program}")
        found = f"serve starts {program}, beside the interpreter"
        named_env = site_env
    else:
        refused = subprocess.run([str(c) for c in serve], env=site_env, cwd=proj, capture_output=True, text=True,
                                 timeout=120)
        expected = REFUSAL.format(path=program)
        if refused.returncode != 2 or refused.stderr != expected + "\n" or not program.is_file():
            raise Failed("program", f"serve exited {refused.returncode} without the one line that names {program} and "
                                    f"{BINARY_ENV}", f"expected:\n{expected}\nstderr:\n{refused.stderr}")
        found = f"serve exits 2 with: {refused.stderr.strip()}"
        named_env = {**site_env, BINARY_ENV: str(program)}
    if not where["pyarrow"]:
        accepted = subprocess.run([str(c) for c in serve], env=named_env, cwd=proj, capture_output=True, text=True,
                                  timeout=120)
        if accepted.returncode != 2 or accepted.stderr != NO_PYARROW + "\n":
            raise Failed("program", "serve did not accept the program and stop at pyarrow",
                         f"expected:\n{NO_PYARROW}\nexit {accepted.returncode}, stderr:\n{accepted.stderr}")
        found += f"; {'with ' + BINARY_ENV + ' set to it, ' if args.layout != 'venv' else ''}serve accepts it and" \
                 f" stops at pyarrow, not installed"
    say("program", found)

    spoken = run([program, "protocol"], env, proj, "protocol").stdout.strip()
    reported = run([program, "--version"], env, proj, "protocol").stdout.strip()
    if spoken != str(where["protocol"]) or reported != f"{PROGRAM} {where['version']}":
        raise Failed("protocol", f"the program answers protocol {spoken} and {reported!r}; the package's protocol is "
                                 f"{where['protocol']} and its version {where['version']}")
    say("protocol", f"the program answers protocol {spoken}, the package's, and {reported}")

    say("record", check_record(wheel, info, site, program, tree))
    say("contained", contained(layout, site, info, moved_from))

    if not where["pyarrow"]:
        say("serve", "not run: pyarrow is not installed in this layout")
        return
    if not args.records:
        raise Failed("serve", "pyarrow is installed and no --records folder was given for the live serve")
    sys.path.insert(0, str(HERE.parent))
    import installed_package

    records = Path(args.records).resolve()
    lines = [json.loads(line) for line in (records / f"{installed_package.RUN}.rank0.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    last = max(line["step"] for line in lines if "step" in line and line.get("record") != "scalars")
    try:
        said = installed_package.serve_and_read(python, named_env, proj, records, where["protocol"], last)
    except installed_package.Failed as error:
        first, _, rest = str(error).partition("\n")
        raise Failed("serve", first, rest) from None
    say("serve", f"{said}; serve stopped, exit 0")


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--wheels", required=True)
    parser.add_argument("--installer", required=True, choices=["pip", "uv"])
    parser.add_argument("--layout", required=True, choices=["venv", "prefix", "target"])
    parser.add_argument("--any", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--uv")
    parser.add_argument("--requirements", action="store_true")
    parser.add_argument("--records")
    parser.add_argument("--work")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    fresh = not args.work or not Path(args.work).exists()
    work = Path(args.work).resolve() if args.work else Path(tempfile.mkdtemp(prefix="tensorquill-layouts-")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    cell = f"{args.installer} {args.layout}{' py3-none-any' if args.any else ''}"
    named = f"layout {args.layout}, installer {args.installer}{', wheel py3-none-any' if args.any else ''}"
    passed = []

    def say(name: str, text: str) -> None:
        if name in CHECKS and name not in passed:
            passed.append(name)
        print(f"installed_layouts: {cell}: {name}: {text}", flush=True)

    say("work", str(work))
    try:
        check(args, work, say)
    except Failed as error:
        print(f"installed_layouts: FAILED: {named}, check {error.check}: {error.reason}", flush=True)
        if error.detail:
            print(error.detail.rstrip(), flush=True)
        return 1
    except (subprocess.SubprocessError, OSError, ValueError) as error:
        check_name = next((name for name in CHECKS if name not in passed), CHECKS[-1])
        print(f"installed_layouts: FAILED: {named}, check {check_name}: {type(error).__name__}: {error}", flush=True)
        return 1
    finally:
        if not args.keep and fresh:
            shutil.rmtree(work, ignore_errors=True)
    print(f"installed_layouts: PASSED: {cell}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
