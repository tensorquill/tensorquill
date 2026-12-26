"""Choose the capture and compile tests that the torch-nightly job of .github/workflows/ci.yml runs on PyTorch's nightly
build, by one rule, and print them one a line. A test file under tests/ is chosen when its name begins test_capture or
test_compile, or when it calls `<something>.compile(...)` other than `re.compile(...)`, read with ast: `torch.compile(
model)` and `model.compile()` alike. Each file goes to standard output; the reason for each and the count go to standard
error, so the job's log shows them. It exits with 1, saying so, when the rule finds no file.

Usage: python ci/compile_tests.py [TESTS]   (sdk/tests when none is given)
"""
import ast
import sys
from pathlib import Path


def reason(path):
    if path.name.startswith(("test_capture", "test_compile")):
        return "by its name"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr == "compile" and not (isinstance(node.func.value, ast.Name) and node.func.value.id == "re")]
    if calls:
        first = min(calls, key=lambda node: node.lineno)
        return f"calls {ast.unparse(first.func)}() at line {first.lineno}"
    return None


def chosen(tests):
    tests = Path(tests)
    found = {}
    for path in sorted(tests.rglob("test_*.py")):
        why = reason(path)
        if why:
            found[path.relative_to(tests.parent).as_posix()] = why
    return found


def main(argv):
    tests = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parents[1] / "tests"
    found = chosen(tests)
    if not found:
        print(f"::error::no test file under {tests} is named test_capture* or test_compile* or calls .compile(): "
              "the rule finds nothing to run", file=sys.stderr)
        return 1
    print(f"{len(found)} capture and compile test files, by name or by a .compile( call:", file=sys.stderr)
    for name, why in found.items():
        print(f"  {name}: {why}", file=sys.stderr)
        print(name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
