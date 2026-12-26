"""Print, one a line, the constraints that hold Lightning, Transformers and Accelerate at the lowest version the
lightning and huggingface extras of sdk/pyproject.toml accept: `lightning>=2.4` gives `lightning==2.4`. The
frameworks-floor job of .github/workflows/ci.yml installs with them, so these versions are written in pyproject.toml
alone. A requirement of those extras that is not a plain `name>=version` is refused by name, so a changed extra is read
again by hand rather than run at a version nobody chose.

Usage: python packaging/framework_floors.py [PYPROJECT]   (sdk/pyproject.toml when none is given)
"""
import re
import sys
import tomllib
from pathlib import Path

EXTRAS = ("lightning", "huggingface")


def floors(pyproject):
    extras = tomllib.loads(Path(pyproject).read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    found = []
    for extra in EXTRAS:
        for spec in extras[extra]:
            match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)>=([0-9]+(?:\.[0-9]+)*)", spec.replace(" ", ""))
            if not match:
                raise SystemExit(f"the {extra} extra's requirement {spec!r} is not a plain name>=version, so its floor cannot be read")
            found.append(f"{match.group(1)}=={match.group(2)}")
    return found


def main(argv):
    path = argv[1] if len(argv) > 1 else Path(__file__).resolve().parents[1] / "pyproject.toml"
    for line in floors(path):
        print(line)


if __name__ == "__main__":
    main(sys.argv)
