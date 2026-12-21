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
        setattr(self, 'new' + '_name', 1)
        self.__dict__.update(published=True)
        vars(self)['visible'] = True
        here = other
        here.unrelated = 0
        class Inner:
            def work(self): self.unrelated = 0
""")
    names = session_api(package)
    for name in ("inherited", "size", "slot", "available", "observe", "history", "first", "second",
                 "status", "new_name", "published", "visible", "manifest", "next_step", "record_microbatches"):
        assert f"s.{name}" in names
    assert not names.keys() & {"s._closed", "s.unrelated", "s.new"}
    change(package / "disabled.py", "size = 1", "disabled_only = size = 1")
    with pytest.raises(ValueError, match="disabled_only"):
        session_api(package)
    change(package / "disabled.py", "disabled_only = size = 1", "size = 1")
    change(package / "capture.py", "setattr(self, 'status'", "setattr(self, unknown")
    with pytest.raises(ValueError, match="setattr"):
        session_api(package)
    change(package / "capture.py", "setattr(self, unknown", "setattr(self, 'status'")
    path = package / "capture.py"
    change(path, "    size = 1", "    locals()['fresh'] = 1")
    with pytest.raises(ValueError, match="namespace"):
        session_api(package)
    change(path, "    locals()['fresh'] = 1", "    size = 1")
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
    change(package / "preflight.py", "*, routers:", "*, extra_check=None, routers:")
    change(package / "readers/_routers.py", "    path: str", "    extra: int\n    path: str")
    change(package / "data.py", "def sampler_info(loader: Any)", "def sampler_info(loader: Any, *, extra_readers)")
    change(package / "router_registry.py", "def register(entry: Entry, *,", "def register(entry: Entry, *, priority=0,")
    names = options(package)
    assert "tq.scan.extra_check" in names
    assert {"tq.init.model", "tq.init.extra", "tq.init.switch", "tq.scan.extra_readers",
            "rr.Layout.extra", "tq.Session.gradient_readers", "rr.register.entries", "tq.sampler_info.extra_readers", "rr.register.priority"} <= names.keys()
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
    (package / "integrations/__init__.py").write_text(
        "from tensorquill.integrations.lightning import TensorQuillCallback as WatchLightning")
    change(package / "capture_updates.py", "class SGDReader(UpdateReader):",
           "class SGDReader(UpdateReader):\n    def __init__(self, *, mode=True): pass")
    names = interfaces(package)
    assert {"i.WatchLightning", "tq.capture_updates.SGDReader.mode", "r.new.Reader", "r.new.Reader.mode", "r.new.select", "r.new.select.how",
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
    for dynamic in ('_LAZY["later"] = ".data"', 'globals()["unlisted"] = object()'):
        root.write_text(valid + "\n" + dynamic)
        with pytest.raises(ValueError, match="dynamic"):
            exports(package)


def test_one_well_formed_capability_table_is_required():
    section = """### What the training integrations record

| Capability | Public call for a plain loop | Named reader where applicable | Integrations that wire it | Existing plain-loop test |
|---|---|---|---|---|
| One | [`tq.init(model)`](link) and `s.close()` | — | Core | `tests/test_loop.py::test_loop` |
"""
    row = section.splitlines()[-1]
    assert list(table(section + "\n```\n" + section + "```\n")) == [tuple(c.strip() for c in row[1:-1].split("|"))]
    assert list(table(section.replace("One", r"One \| two")))
    for bad in ("", section * 2, section.replace("\n|", "\n    |"),
                section.replace("\n| One", "\n```\n```\n| One"), "```\n" + section + "```", section + row,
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
    for line in re.sub(r"<!--.*?-->", lambda m: "\n" * m[0].count("\n"), markdown, flags=re.S).splitlines():
        if line.expandtabs(4).startswith("    "):
            yield ""
            continue
        line = line.strip()
        if fence:
            yield ""
            if line.startswith(fence) and not line.strip(fence[0]):
                fence = ""
        elif match := re.match(r"^`{3,}|^~{3,}", line):
            fence = match[0]
            yield ""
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
def test_rebound(): pass
from helpers import ignore as test_rebound
def test_hidden(): pass
test_hidden.__test__ = False
""")
    (tests / "test_other.py").write_text("def test_other(): pass")
    check = references(tmp_path)
    prefix = "tests/test_optional.py::"
    valid = f"`{prefix}test_ok`"
    check("sample", valid + f" [`{prefix}TestChecks::test_method`](here)")
    check("shared", valid)
    for name in ("test_comment", "test_text", "test_nested", "test_shadowed", "test_hidden", "test_rebound", "test_deleted",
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
                    hidden = child.id
                elif isinstance(child, ast.alias):
                    hidden = child.asname or child.name.split(".")[0]
                elif (isinstance(child, ast.Attribute) and child.attr == "__test__"
                      and isinstance(child.ctx, ast.Store)):
                    hidden = ast.unparse(child.value).replace(".", "::")
                else:
                    continue
                if hidden == "__test__":
                    return set()
                bound.add(hidden)
                found = {key for key in found if key != hidden and not key.startswith(hidden + "::")}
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


def test_the_capability_table_covers_the_public_api():
    from _public_api import inventory

    readme = (SDK / "README.md").read_text(encoding="utf-8")
    api = inventory(PACKAGE)
    check_table(readme, api, SDK)
    for reader in ("`s.close()`", "`r.megatron.MegatronGradientReader`"):
        with pytest.raises(ValueError, match="detached reader"):
            check_table(readme.replace("| — |", f"| {reader} |", 1), api, SDK)


def _access(token):
    if setting := re.fullmatch(r"(\w+)=(?:True|False|\"\w+\")?", token):
        return "tq.init." + setting[1], None
    try:
        expr = ast.parse(token.replace("…", "..."), mode="eval").body
    except SyntaxError as error:
        raise ValueError(f"invalid public call {token}") from error
    call = expr if isinstance(expr, ast.Call) else None
    key = ast.unparse(call.func if call else expr)
    if not re.fullmatch(r"(?:s|tq|rr|r|i|Router|Entry|Layout)(?:\.\w+)+", key):
        raise ValueError(f"unsupported public name {token}")
    if key.startswith("Router."):
        key = "tq." + key
    if key.startswith(("Layout.", "Entry.")):
        key = "rr." + key
    return key, call


def _method_signatures(file):
    return {node.lineno: node.args for node in ast.walk(ast.parse(file.read_bytes()))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _check_arguments(where, key, call, args):
    positional = [arg.arg for arg in args.posonlyargs + args.args][1:]
    keywords = {kw.arg for kw in call.keywords}
    if unknown := keywords - {arg.arg for arg in args.args + args.kwonlyargs}:
        raise ValueError(f"{where}: unknown arguments on {key}: {unknown}")
    if any(isinstance(a, ast.Constant) and a.value is Ellipsis for a in call.args):
        return
    required = set(positional[:len(positional) - len(args.defaults)])
    required.update(a.arg for a, default in zip(args.kwonlyargs, args.kw_defaults) if default is None)
    if missing := required - set(positional[:len(call.args)]) - keywords:
        raise ValueError(f"{where}: {key} missing required arguments {sorted(missing)}")


def _reader_placement(label, readers, plain):
    for key in readers:
        if key.startswith("s."):
            raise ValueError(f"README.md {label}: detached reader {key}")
        if key.startswith("tq.Session.") and "tq.init." + key.split(".")[-1] not in plain:
            raise ValueError(f"README.md {label}: detached reader option {key}")
        if key.startswith(("r.", "tq.capture_updates.", "tq.probe.")):
            match = re.search(r"(Gradient|Dataset|Attention|Checkpoint|Update)Reader$", key)
            family = match[1].lower() if match else None
            if key.startswith("tq.capture_updates.") or key.endswith(".SkipStepAdamWReader"):
                family = "update"
            if family and f"tq.init.{family}_readers" not in plain:
                if key == "tq.capture_updates.UpdateReader" and "tq.init.scaler" in plain:
                    continue
                raise ValueError(f"README.md {label}: detached reader {key}")


def check_table(markdown, api, sdk):
    check = references(sdk)
    covered = set()
    forms = set()
    parameters = {}
    for label, plain, readers, integrations, tests in table(markdown):
        check(label, tests)
        row = set()
        calls = {}
        plain_names = set()
        for column, cell in enumerate((plain, readers, integrations), 1):
            where = f"README.md {label}, {COLUMNS[column]}"
            tokens = spans(cell)
            if not tokens and (column == 1 or column == 2 and cell != "—"):
                raise ValueError(f"{where}: no public name in {cell}")
            for token in tokens:
                key, call = _access(token)
                if key not in api or key.startswith("i.") != (column == 3) or key.startswith("r.") and column != 2:
                    raise ValueError(f"{where}: stale or misplaced {key}")
                row.add(key)
                if call is None:
                    continue
                if api[key].category in ("attribute", "property", "reader field"):
                    raise ValueError(f"{where}: {key} is not callable")
                keywords = {kw.arg for kw in call.keywords}
                calls[key] = keywords
                if key == "tq.init" and any(ast.unparse(a) == "model" for a in call.args):
                    row.add("tq.init.model")
                if key.startswith("s."):
                    file = sdk / "src/tensorquill" / api[key].file
                    if file not in parameters:
                        parameters[file] = _method_signatures(file)
                    _check_arguments(where, key, call, parameters[file][api[key].line])
                elif column != 3:
                    for keyword in keywords:
                        option = f"{key}.{keyword}"
                        if option not in api:
                            raise ValueError(f"{where}: unknown option {option}")
                        row.add(option)
            if column == 1:
                plain_names = row.copy()
            if column == 2:
                _reader_placement(label, {_access(t)[0] for t in tokens}, plain_names)
        if not re.search(r"\b(?:[LHAOT]|[Cc]ore|[Ll]oop|After capture)\b", integrations):
            raise ValueError(f"README.md {label}: missing integration support or conditions")
        if "auto_step=False" in spans(plain) and "lr" in calls.get("s.step", ()) and "s.record_step" in calls:
            forms.add("manual step")
        if "s.log" in calls:
            forms.add("scalar log" if "step" in calls["s.log"] else "current log")
        if (row & {"tq.init.scaler", "s.record_microbatches", "s.not_a_step", "s.checkpoint_files"}
                or "step" in calls.get("s.log", ())):
            if missing := set("LHAOT") - set(re.findall(r"\b[LHAOT]\b", integrations)):
                raise ValueError(f"README.md {label}: missing integration conditions for {missing}")
        covered.update(row)
    if missing := api.keys() - covered:
        raise ValueError("README.md missing public names: " + ", ".join(
            f"{key} ({api[key].file}:{api[key].line})" for key in sorted(missing)))
    if missing := {"manual step", "scalar log", "current log"} - forms:
        raise ValueError(f"README.md missing distinct call forms: {sorted(missing)}")


def test_the_block_convention_explains_nested_containers():
    row = next(line for line in (SDK / "README.md").read_text().splitlines()
               if line.startswith("| Repeated blocks on a model |"))
    assert "If a `ModuleDict` directly contains a `ModuleList` or `ModuleDict`, TensorQuill looks inside instead." in row


def test_the_mask_convention_allows_padding_at_every_position():
    row = next(line for line in (SDK / "README.md").read_text().splitlines()
               if line.startswith("| Batch `attention_mask` and optional pad ID |"))
    assert ("Every value in an additive mask must be zero or at most −1000, "
            "with at least one value at most −1000.") in row


def test_install_requirements_match_the_project_metadata():
    import tomllib

    project = tomllib.loads((SDK / "pyproject.toml").read_text())["project"]
    install = (SDK / "README.md").read_text().split("## Install\n", 1)[1].split("\n## ", 1)[0]
    [dependency] = project["dependencies"]
    name = re.match(r"[\w.-]+", dependency)[0]
    assert f"The only required Python dependency is `{name}`." in install
    assert "Supported platform wheels include the server program." in install
    hook = ast.parse((SDK / "hatch_build.py").read_bytes())
    initialize = next(n for n in ast.walk(hook) if isinstance(n, ast.FunctionDef) and n.name == "initialize")
    assert any(isinstance(n, ast.Assign) and ast.unparse(n) == "build_data['shared_scripts'][str(program)] = PROGRAM"
               for n in initialize.body)
    assert any(isinstance(n, ast.Assign) and ast.unparse(n) == "PROGRAM = 'tensorquill-server'" for n in hook.body)
