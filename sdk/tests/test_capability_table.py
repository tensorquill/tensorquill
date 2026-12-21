"""Check SDK documentation against the Python sources, including uninstalled extras."""

import ast
import re
from pathlib import Path
import shutil

import pytest

SDK = Path(__file__).resolve().parents[1]
PACKAGE = SDK / "src/tensorquill"


def copy_package(tmp_path):
    return shutil.copytree(PACKAGE, tmp_path / "tensorquill", ignore=shutil.ignore_patterns("__pycache__"))


def change(path, before, after):
    source = path.read_text()
    assert before in source
    path.write_text(source.replace(before, after, 1))


def test_session_members_are_discovered_on_both_paths(tmp_path):
    from _public_api import session_api

    package = copy_package(tmp_path)
    for file, cls in (("capture.py", "Session"), ("disabled.py", "DisabledSession")):
        change(package / file, f"class {cls}:", f"""
class Base:
    def inherited(self): pass

class {cls}(Base):
    size = 1
    __slots__ = ("slot",)

    @property
    def available(self): return True

    def observe(self):
        here = self
        here.history: list = []
        self.first, self.second = (1, 2)
        setattr(self, 'status', True)
""")
    names = session_api(package)
    for name in ("inherited", "size", "slot", "available", "observe", "history", "first", "second",
                 "status", "manifest", "next_step", "record_microbatches"):
        assert f"s.{name}" in names
    assert "s._closed" not in names
    change(package / "disabled.py", "size = 1", "disabled_only = size = 1")
    with pytest.raises(ValueError, match="disabled_only"):
        session_api(package)
    change(package / "disabled.py", "disabled_only = size = 1", "size = 1")
    change(package / "capture.py", "setattr(self, 'status'", "setattr(self, unknown")
    with pytest.raises(ValueError, match="setattr"):
        session_api(package)
    change(package / "capture.py", "setattr(self, unknown", "setattr(self, 'status'")
    path = package / "capture.py"
    path.write_text(path.read_text() + "\nOther = Session\nOther.observe_more = helper\n")
    with pytest.raises(ValueError, match="observe_more"):
        session_api(package)


def test_init_and_reader_options_are_discovered_from_definitions(tmp_path):
    from _public_api import options

    package = copy_package(tmp_path)
    change(package / "capture.py", "def init(\n    model: nn.Module,",
           "def init(\n    model: nn.Module, extra=None,")
    change(package / "capture.py", "    project: str | None = None,\n    name:",
           "    switch=True, project: str | None = None,\n    name:")
    change(package / "preflight.py", "def scan(", "def scan(extra_readers, ")
    change(package / "readers/_routers.py", "    path: str", "    extra: int\n    path: str")
    names = options(package)
    assert {"tq.init.model", "tq.init.extra", "tq.init.switch", "tq.scan.extra_readers",
            "rr.Layout.extra", "tq.Session.gradient_readers", "rr.register.entries"} <= names.keys()
    change(package / "capture.py", "    switch=True,", "    ")
    assert "tq.init.switch" not in options(package)
    change(package / "capture.py", ") -> Session | DisabledSession:",
           "    **kwargs,\n) -> Session | DisabledSession:")
    with pytest.raises(ValueError, match="variadic"):
        options(package)


def test_reader_and_integration_additions_need_rows(tmp_path):
    from _public_api import interfaces

    package = copy_package(tmp_path)
    (package / "readers/new.py").write_text("""
class Reader:
    def __init__(self, model, *, mode): pass

def select(*, how):
    class Local: pass
""")
    nested = package / "integrations/more"
    nested.mkdir()
    (nested / "new.py").write_text("""
if available:
    class TensorQuillCallback: pass
""")
    (nested / "__init__.py").write_text("from .new import TensorQuillCallback as Callback")
    names = interfaces(package)
    assert {"r.new.Reader", "r.new.Reader.mode", "r.new.select", "r.new.select.how",
            "i.more.new.TensorQuillCallback", "i.more.Callback", "i.huggingface.TensorQuillCallback",
            "rr.Entry", "rr.LINEAR", "rr.register", "tq.probe.AttentionReader"} <= names.keys()
    assert not any(name.endswith(".Local") for name in names)


def test_eager_lazy_and_typing_exports_agree_with_the_table(tmp_path):
    from _public_api import exports

    package = copy_package(tmp_path)
    root = package / "__init__.py"
    root.write_text(root.read_text() + "\ndef eager(): pass\n")
    with pytest.raises(ValueError, match="eager"):
        exports(package)
    change(root, "__all__ = [", '__all__ = ["eager",')
    assert "tq.eager" in exports(package)
    change(root, "_LAZY = {", '_LAZY = {"extra": ".data",')
    with pytest.raises(ValueError, match="extra"):
        exports(package)
    change(root, "import batch_hash,", "import extra, batch_hash,")
    change(root, "__all__ = [", '__all__ = ["extra",')
    with pytest.raises(ValueError, match="extra"):
        exports(package)
    data = package / "data.py"
    data.write_text(data.read_text() + "\ndef extra(): pass\n")
    assert "tq.extra" in exports(package)
    valid = root.read_text()
    for before, after, error in (
        ("import extra,", "import missing,", "typing"),
        ('"extra": ".data",', '"extra": ".data", "extra": ".data",', "duplicate"),
        ('["extra",', '["extra","extra",', "duplicate"),
        ("if name in _LAZY:", "if name == 'other': return 1\n    if name in _LAZY:", "__getattr__"),
    ):
        change(root, before, after)
        with pytest.raises(ValueError, match=error):
            exports(package)
        root.write_text(valid)


def test_one_well_formed_capability_table_is_required():
    section = """### What the training integrations record

| Capability | Public call for a plain loop | Named reader where applicable | Integrations that wire it | Existing plain-loop test |
|---|---|---|---|---|
| One | [`tq.init(model)`](link) and `s.close()` | — | Core | `tests/test_loop.py::test_loop` |
"""
    row = section.splitlines()[-1]
    assert list(table(section + "\n```\n" + section + "```\n")) == [tuple(c.strip() for c in row[1:-1].split("|"))]
    assert list(table(section.replace("One", r"One \| two")))
    for bad in ("", section * 2, "```\n" + section + "```", section + row,
                section.replace("Capability", "Other"), section.replace("---|", "x|", 1),
                section.replace("| One", "One"), section.replace("One", "One | Two"),
                section.replace("Core", " "), section.replace("`s.close()`", "`s.close()"),
                section.replace(row, ""), section + "\nOops\n" + row.replace("One", "Two")):
        with pytest.raises(ValueError):
            list(table(bad))
    assert spans("[Open](tq.init) and [`s.close()`](link)") == ["s.close()"]


HEADING = "### What the training integrations record"
COLUMNS = ("Capability", "Public call for a plain loop", "Named reader where applicable",
           "Integrations that wire it", "Existing plain-loop test")
LINK = re.compile(r"\[([^\[\]]+)\]\([^()\s]+\)")


def spans(cell):
    text = LINK.sub(r"\1", cell)
    parts = text.split("`")
    if len(parts) % 2 != 1 or any(not x.strip() for x in parts[1::2]) or any(
        ch in part for part in parts[::2] for ch in "[]<>"
    ):
        raise ValueError(f"unsupported Markdown in {cell!r}")
    return parts[1::2]


def _visible(markdown):
    fence = ""
    for line in re.sub(r"<!--.*?-->", "", markdown, flags=re.S).splitlines():
        line = line.strip()
        if fence:
            if line.startswith(fence) and not line.strip(fence[0]):
                fence = ""
        elif match := re.match(r"^`{3,}|^~{3,}", line):
            fence = match[0]
        else:
            yield line


def table(markdown):
    lines = list(_visible(markdown))
    if lines.count(HEADING) != 1 or sum(bool(re.match(r"^\|\s*Capability\s*\|", l)) for l in lines) != 1:
        raise ValueError(f"README.md needs exactly one Capability table under {HEADING}")
    start = lines.index(HEADING) + 1
    stop = next((i for i in range(start, len(lines)) if lines[i].startswith("#")), len(lines))
    rows = [i for i in range(start, stop) if "|" in lines[i]]
    if len(rows) < 3 or len(rows) != rows[-1] - rows[0] + 1:
        raise ValueError("README.md missing or interrupted capability table")
    labels = set()
    for position, i in enumerate(rows):
        line = lines[i]
        cells = tuple(c.strip().replace(r"\|", "|") for c in re.split(r"(?<!\\)\|", line[1:-1]))
        if not line.startswith("|") or not line.endswith("|") or len(cells) != len(COLUMNS) or not all(cells):
            raise ValueError(f"README.md malformed row or empty cell: {line}")
        if position == 0:
            if tuple(" ".join(c.split()) for c in cells) != COLUMNS:
                raise ValueError(f"README.md expected {COLUMNS}, found {cells}")
        elif position == 1:
            if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                raise ValueError(f"README.md invalid table separator: {line}")
        else:
            if cells[0] in labels:
                raise ValueError(f"README.md duplicate capability {cells[0]}")
            labels.add(cells[0])
            for cell in cells:
                spans(cell)
            yield cells


def test_every_capability_cites_a_real_plain_loop_test(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    path = tests / "test_optional.py"
    path.write_text("""
import absent_framework
# def test_comment(): ...
s = 'def test_text(): ...'

@pytest.mark.parametrize('arg', [1, 2])
def test_ok(arg):
    def test_nested(): pass

class TestChecks:
    def test_method(self): pass

class TestEmpty: pass
class TestOff:
    __test__ = False
    def test_hidden(self): pass

def test_shadowed(): pass
test_shadowed = None
""")
    (tests / "test_other.py").write_text("def test_other(): pass")
    check = references(tmp_path)
    prefix = "tests/test_optional.py::"
    valid = f"`{prefix}test_ok`"
    check("sample", valid + f" [`{prefix}TestChecks::test_method`](here)")
    check("shared", valid)
    for name in ("test_comment", "test_text", "test_nested", "test_shadowed", "test_deleted",
                 "test_other", "TestEmpty::test_method", "TestChecks::test_gone",
                 "TestOff::test_hidden", "test_ok[1]", "test_method"):
        with pytest.raises(ValueError, match="sample"):
            check("sample", valid + f" `{prefix}{name}`")
    for bad in ("", "see above", valid + valid, "tests/test_missing.py::test_ok",
                "`tests/test_missing.py::test_ok`", "`tests/../tests/test_optional.py::test_ok`",
                f"`{path}::test_ok`", valid + " test_missing"):
        with pytest.raises(ValueError, match="sample"):
            check("sample", bad)


def _tests(node):
    found = set()
    bound = set()
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = item.name
            if name not in bound:
                if isinstance(item, ast.ClassDef):
                    if isinstance(node, ast.Module) and name.startswith("Test"):
                        found.update(name + "::" + method for method in _tests(item))
                elif name.startswith("test_") and not any(
                    ast.unparse(d).split("(")[0].endswith("fixture") for d in item.decorator_list
                ):
                    found.add(name)
            else:
                found = {key for key in found if key.split("::")[0] != name}
            bound.add(name)
        else:
            for child in ast.walk(item):
                if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
                    if child.id == "__test__":
                        return set()
                    bound.add(child.id)
                    found = {key for key in found if key.split("::")[0] != child.id}
    if isinstance(node, ast.ClassDef) and bound.intersection({"__init__", "__new__"}):
        return set()
    return found


def references(sdk):
    root = (sdk / "tests").resolve()
    cache = {}

    def check(label, cell):
        where = f"README.md {label}, {COLUMNS[-1]}"
        targets = spans(cell)
        if (not targets or len(set(targets)) != len(targets)
                or re.sub(r"`[^`]+`", "", LINK.sub(r"\1", cell)).strip()):
            raise ValueError(f"{where}: expected distinct test references, got {cell!r}")
        for target in targets:
            path, _, name = target.partition("::")
            file = (sdk / path).resolve()
            if (not re.fullmatch(r"tests/(?:\w+/)*test_\w+\.py", path)
                    or not file.is_relative_to(root) or not file.is_file()):
                raise ValueError(f"{where}: invalid test file {target}")
            if file not in cache:
                cache[file] = _tests(ast.parse(file.read_bytes(), filename=str(file)))
            if name not in cache[file]:
                raise ValueError(f"{where}: no such test {target}, cite the base definition")
    return check
