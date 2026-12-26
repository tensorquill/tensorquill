"""The command line's verbs and flags, `serve`'s own flags and the MCP server's tools with their inputs, as 0.1.0
made them public: each is held against the list kept beside the 0.1.0 recording
(`fixtures/compat_0_1_0/public_commands.json`) in both directions, read from the parsers the commands build and
from the tool list the server gives, and the pages name every verb and every tool."""

import argparse
import json
import re
import sys
from pathlib import Path
from unittest import mock

import pytest

from tensorquill import evidence, evidence_report, judge, mcp_server, mcp_tools, runs, send

SDK = Path(__file__).resolve().parents[1]
FROZEN = SDK / "tests/fixtures/compat_0_1_0/public_commands.json"


class _Built(Exception):
    pass


def _parser(call):
    """The parser `call` builds, taken where it would parse: nothing after that runs."""
    built = []

    def take(self, *args, **kwargs):
        built.append(self)
        raise _Built

    with mock.patch.object(argparse.ArgumentParser, "parse_args", take), \
            mock.patch.object(argparse.ArgumentParser, "parse_known_args", take):
        with pytest.raises(_Built):
            call()
    return built[-1]


def _path_form():
    with mock.patch.object(sys, "argv", ["tensorquill", "records.jsonl"]):
        evidence._main()


COMMANDS = {
    "tensorquill <input>": _path_form,
    "tensorquill runs": lambda: runs.main("runs", []),
    "tensorquill compare": lambda: runs.main("compare", []),
    "tensorquill send": lambda: send.main([]),
    "tensorquill report": lambda: evidence_report._main([]),
    "tensorquill-mcp": lambda: mcp_server.main([]),
}


def _flags(parser):
    """Each option string, and each positional by the name `--help` gives it."""
    return sorted(s for action in parser._actions if not isinstance(action, argparse._HelpAction)
                  for s in (action.option_strings or [action.metavar or action.dest]))


def command_line():
    """{command: its flags and positionals}, from the parsers, and `serve`'s own two flags."""
    found = {name: _flags(_parser(call)) for name, call in COMMANDS.items()}
    found["tensorquill serve"] = sorted(_serve_flags())
    return found


def _serve_flags():
    """`serve` parses its own two flags by hand and passes every other flag to the server program."""
    held = set()
    rest, interval = judge._server_args(["--judge-interval", "7", "--records", "folder"])
    if rest == ["--records", "folder"] and interval == 7.0:
        held.add("--judge-interval")
    if judge._flag_value(["--thresholds", "t.json"], "--thresholds") == (True, "t.json"):
        held.add("--thresholds")
    return held


def tool_inputs():
    """{tool: its input properties with their JSON types, and the required ones}."""
    found = {}
    for tool in mcp_tools.TOOLS:
        schema = tool["inputSchema"]
        found[tool["name"]] = {
            "properties": {name: prop.get("type", sorted(json.dumps(x, sort_keys=True) for x in prop.get("anyOf", ())))
                           for name, prop in sorted(schema.get("properties", {}).items())},
            "required": sorted(schema.get("required", ())),
        }
    return found


def surface():
    return {"command_line": command_line(), "mcp_tools": tool_inputs()}


def test_the_command_line_and_the_tools_are_those_0_1_0_made_public():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    now = surface()
    for part in ("command_line", "mcp_tools"):
        for name in frozen[part].keys() | now[part].keys():
            assert name in now[part], f"{part}: {name} is public in 0.1.0 and gone now"
            assert name in frozen[part], f"{part}: {name} is new and not in the list"
            assert now[part][name] == frozen[part][name], f"{part}: {name} differs from 0.1.0"


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_each_flag_is_in_its_commands_help(name):
    parser = _parser(COMMANDS[name])
    text = parser.format_help()
    for flag in _flags(parser):
        assert flag in text, (name, flag)


def test_the_readme_tool_table_names_the_tool_list_in_its_order():
    readme = (SDK / "README.md").read_text(encoding="utf-8")
    section = readme.split("## For a coding agent: a read-only MCP server", 1)[1].split("\n## ", 1)[0]
    assert re.findall(r"^\| `(\w+)` \|", section, re.M) == [tool["name"] for tool in mcp_tools.TOOLS]


def test_the_readme_names_every_verb():
    readme = (SDK / "README.md").read_text(encoding="utf-8")
    for name in command_line():
        if not name.endswith(">"):
            assert re.search(rf"{re.escape(name)}\b", readme), name


def test_serves_usage_lists_its_own_flags_as_0_1_0_did():
    """`serve` parses its own flags by hand and passes every other one to the server program, so its own are read from
    its usage, before the server's flags (`--ui` is the server's, named there): a flag of its own added or gone there is
    named. A flag it parses and does not list is not seen."""
    own = judge.USAGE.split("The server's own flags follow", 1)[0]
    listed = sorted(flag for flag, words in re.findall(r"^  (--[\w-]+)[^\n]*?\s{2,}(\S.*)$", own, re.M)
                    if not words.startswith("the server's flag"))
    assert listed == json.loads(FROZEN.read_text(encoding="utf-8"))["command_line"]["tensorquill serve"]
