"""The inventory of native tests names every test function in the server's sources."""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEST = re.compile(r"#\[(?:tokio::)?test[^\]]*\]\s*(?:#\[[^\]]*\]\s*)*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z0-9_]+)\s*\(")


def test_every_test_function_of_the_server_is_named_in_the_native_inventory():
    """CI's server job fails when a Rust test runs that `sdk/ci/native_cases.json` does not name (`check_native.py`
    there), and nothing said so before a push. This walks `server/src` and `server/tests` for test functions and
    requires each name to end an entry of the inventory. A test that a macro writes is not found by the walk, and a
    name the inventory holds too many is not seen: the job's own check stays the exact one."""
    inventory = json.loads((REPO / "sdk/ci/native_cases.json").read_text(encoding="utf-8"))
    named = {re.split(r"::| ", entry)[-1] for group in ("default", "ignored", "local", "local_ignored")
             for entry in inventory[group]}
    found = {}
    for folder in ("server/src", "server/tests"):
        for source in sorted((REPO / folder).rglob("*.rs")):
            for name in TEST.findall(source.read_text(encoding="utf-8")):
                found.setdefault(name, source.relative_to(REPO).as_posix())
    assert len(found) > 1000, f"the walk found {len(found)} test functions, too few to mean anything"
    missing = {name: where for name, where in found.items() if name not in named}
    assert not missing, f"test functions that no entry of sdk/ci/native_cases.json names: {missing}"
