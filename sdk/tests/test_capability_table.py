"""Check SDK documentation against the Python sources, including uninstalled extras."""

import ast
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
