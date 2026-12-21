"""Match native successes and intentional ignores by test name and Rust target."""
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


def nextest(xml, log):
    passed = [case.attrib["classname"] + " " + case.attrib["name"]
              for case in ET.parse(xml).iter("testcase")
              if not any(child.tag in {"failure", "error", "skipped"} for child in case)]
    # Nextest omits ignored tests from JUnit. Its CI profile prints each on stderr.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", log)
    ignored = re.findall(r"^\s*SKIP\s+\[.*?\]\s+\(.*?\) (.+)$", plain, re.M)
    return passed, ignored


def local(log):
    return (re.findall(r"^test (.+) \.\.\. ok$", log, re.M),
            re.findall(r"^test (.+) \.\.\. ignored(?:, .*)?$", log, re.M))


def page(log):
    return [line[5:] for line in log.splitlines() if line.startswith("ok   ")]


def differences(group, expected, actual):
    observed = Counter(actual)
    for name in sorted(set(expected) | observed.keys()):
        if observed[name] != int(name in expected):
            yield f"{group}: {name} expected {int(name in expected)}, reported {observed[name]}"


if __name__ == "__main__":
    required = json.loads(Path(__file__).with_name("native_cases.json").read_text(encoding="utf-8"))
    group = sys.argv[1]
    log = sys.stdin.read()
    if group == "page":
        observed = {"page": page(log)}
    elif group == "default":
        passed, ignored = nextest(sys.argv[2], log)
        observed = {"default": passed, "ignored": ignored}
    elif group == "local":
        passed, ignored = local(log)
        observed = {"local": passed, "local_ignored": ignored}
    else:
        sys.exit(f"Unknown test group {group}")
    errors = [error for key, names in observed.items() for error in differences(key, required[key], names)]
    for error in errors:
        print(error)
    raise SystemExit(bool(errors))
