"""The versions the pages say CI tests are the ones it runs. The sentences are rendered here from the cell lists of the
workflow's changes job (SHORT_CELLS at every gate, FULL_CELLS every night) and must stand in sdk/README.md and
sdk/RUN_ON_YOUR_JOB.md word for word, so a change of the lists without the pages fails; the extras table's versions are
the floors sdk/pyproject.toml declares and the pins of sdk/packaging/framework-pins.txt."""
import re
import textwrap
import tomllib
from pathlib import Path

SDK = Path(__file__).resolve().parents[1]
WORKFLOW = SDK.parent / ".github/workflows/ci.yml"
NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def cell_lists(text=None):
    """SHORT_CELLS and FULL_CELLS, as the changes job's script defines them."""
    text = WORKFLOW.read_text(encoding="utf-8") if text is None else text
    script = text.split("        id: decide\n", 1)[1].split("        run: |\n", 1)[1].split("\n          event = ", 1)[0]
    found = {}
    exec(textwrap.dedent(script), found)
    return found["SHORT_CELLS"], found["FULL_CELLS"]


def key(version):
    return tuple(int(part) for part in version.split("."))


def ordered(versions):
    return sorted(set(versions), key=key)


def joined(words, separator=", "):
    """A, B and C; with separator "; ", A; B; and C."""
    if len(words) == 1:
        return words[0]
    return separator.join(words[:-1]) + ("; and " if separator == "; " else " and ") + words[-1]


def span(versions):
    """The first and last of three or more consecutive minor versions of one major, else None."""
    keys = [key(version) for version in versions]
    if len(keys) >= 3 and len({k[0] for k in keys}) == 1 and [k[1] for k in keys] == list(range(keys[0][1], keys[-1][1] + 1)):
        return versions[0], versions[-1]
    return None


def torch_words(versions):
    found = span(versions)
    return f"every PyTorch minor version from {found[0]} to {found[1]}" if found else "PyTorch " + joined(versions)


def python_words(versions):
    found = span(versions)
    return f"Python {found[0]} to {found[1]}" if found else "Python " + joined(versions)


def readme_sentences(short, full):
    """What sdk/README.md says under Install of the versions CI tests, from the two cell lists."""
    gate = [(cell["python"], cell["torch"]) for cell in short]
    night = [(cell["python"], cell["torch"]) for cell in full]
    gate_python = ordered(python for python, _ in gate)
    within = ordered(python for python, _ in night if key(python) <= key(gate_python[-1]))
    beyond = ordered(python for python, _ in night if key(python) > key(gate_python[-1]))
    text = (f"CI runs the tests on CPU builds: {torch_words(ordered(torch for _, torch in night))} every night, and "
            f"{joined(ordered(torch for _, torch in gate))} at every gate; {python_words(within)} every night, and "
            f"{joined(gate_python)} at every gate, as the pairs "
            f"{joined([f'Python {python} with PyTorch {torch}' for python, torch in gate])}. Each night's pairs are "
            + joined([f"Python {python} with {torch_words(ordered(t for p, t in night if p == python))}" for python in within], "; ")
            + ".")
    for python in beyond:
        torches = ordered(t for p, t in night if p == python)
        count = sum(1 for p, _ in night if p == python)
        text += (f" Python {python} is tested in {NUMBERS.get(count, count)} nightly cell{'s' if count > 1 else ''}, "
                 f"with PyTorch {joined(torches)}, and at no gate.")
    return text


def guide_sentence(short, full):
    """What sdk/RUN_ON_YOUR_JOB.md says of the PyTorch builds CI tests."""
    gate = ordered(cell["torch"] for cell in short)
    night = ordered(cell["torch"] for cell in full)
    return f"CI runs the tests on CPU builds of PyTorch {joined(gate)} for every change, and on {torch_words(night)} every night"


def test_the_readme_says_which_python_and_pytorch_versions_ci_tests_as_the_cell_lists_give_them():
    readme = (SDK / "README.md").read_text(encoding="utf-8")
    install = readme.split("## Install\n", 1)[1].split("\n## ", 1)[0]
    expected = readme_sentences(*cell_lists())
    assert expected in " ".join(install.split()), expected
    assert "is supported" not in install


def test_the_guide_says_which_pytorch_builds_ci_tests_as_the_cell_lists_give_them():
    guide = (SDK / "RUN_ON_YOUR_JOB.md").read_text(encoding="utf-8")
    expected = guide_sentence(*cell_lists())
    assert expected in " ".join(guide.split()), expected


def test_the_rendered_sentences_change_when_a_cell_list_loses_a_version():
    short, full = cell_lists()
    before = readme_sentences(short, full), guide_sentence(short, full)
    fewer = [cell for cell in full if cell != {"python": "3.12", "torch": "2.12"}]
    assert len(fewer) == len(full) - 1
    after = readme_sentences(short, fewer), guide_sentence(short, fewer)
    assert after[0] != before[0] and after[1] != before[1]
    assert "every PyTorch minor version from 2.6 to 2.15 every night" in before[0]
    assert "every PyTorch minor version" not in after[1]


def extras_table():
    readme = (SDK / "README.md").read_text(encoding="utf-8")
    block = readme.split("\n| Extra |", 1)[1].split("\n\n", 1)[0]
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in ("| Extra |" + block).splitlines()]
    return rows[0], rows[2:]


def requirement(spec):
    match = re.match(r"([A-Za-z0-9][A-Za-z0-9._-]*)(.*)", spec.replace(" ", ""))
    return match.group(1), match.group(2)


def test_the_extras_table_gives_each_extras_declared_floor_and_the_framework_jobs_pin():
    """The third column is each requirement's lower bound in sdk/pyproject.toml, the fourth the version
    sdk/packaging/framework-pins.txt pins for the framework job at every gate; a dash where there is none."""
    head, rows = extras_table()
    assert head == ["Extra", "Brings", "Lowest version accepted (`pyproject.toml`)",
                    "Version the framework job pins at every gate (`packaging/framework-pins.txt`)"], head
    extras = tomllib.loads((SDK / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    pins = dict(line.split("==") for line in (SDK / "packaging/framework-pins.txt").read_text(encoding="utf-8").split())
    named = []
    for row in rows:
        extra = row[0].strip("`")
        named.append(extra)
        specs = [requirement(spec) for spec in extras[extra]]
        floors = [f"`{name}` {low}" for name, rest in specs for low in re.findall(r">=([0-9][0-9.]*)", rest)]
        pinned = [f"`{name}` {pins[name]}" for name, _ in specs if name in pins]
        assert row[2:] == [", ".join(floors) or "-", ", ".join(pinned) or "-"], row
    assert {"lightning", "huggingface"} <= set(named)
    assert all(name in pins for extra in ("lightning", "huggingface") for name, _ in map(requirement, extras[extra]))
