"""The guide the MCP server's `get_guide` serves: one Markdown file a topic under `tensorquill/guide/`, and the tool that
serves it.

What the tool must do: give each topic as its packaged file, at most 10,000 bytes of answer a topic and 12,000 for the
core topic (`sdk/AGENT_INSTRUCTIONS.md` beside it at most 12,000 too); list the topics with no topic; refuse a topic outside the
list with the list; keep the topic names of `mcp_guide.TOPICS`, of the tool's enum, of the folder's files and of the
answer with no topic one set in one order; and read no run: the same answer on any path, and nothing written, started
or connected while it answers. The guide's words are not held here.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tensorquill import mcp_guide, mcp_protocol, mcp_server
from tensorquill.mcp_tools import TOOLS

GUIDE = Path(mcp_guide.__file__).parent / "guide"
AGENT_PAGE = Path(__file__).resolve().parents[1] / "AGENT_INSTRUCTIONS.md"
TOPIC_CEILING = 10_000
CORE_CEILING = 12_000


def guide_file(topic: str) -> Path:
    return GUIDE / f"{topic}.md"


def ask(source: mcp_server.Source, arguments: dict, request_id: object = 1) -> tuple[bool, object]:
    """`get_guide` through `tools/call`, as the server answers it: (is_error, the answer's JSON or the error's words)."""
    line = json.dumps({"jsonrpc": "2.0", "id": request_id, "method": "tools/call",
                       "params": {"name": "get_guide", "arguments": arguments}}).encode()
    result = json.loads(mcp_protocol.handle_line(source, line))["result"]
    text = result["content"][0]["text"]
    return result["isError"], (text if result["isError"] else json.loads(text))


def the_tool() -> dict:
    return next(tool for tool in TOOLS if tool["name"] == "get_guide")


@pytest.mark.parametrize("topic", mcp_guide.TOPICS)
def test_each_topic_s_answer_is_within_its_ceiling(tmp_path, topic):
    """12,000 bytes for `core`, 10,000 for each other topic, measured on the answer as JSON."""
    error, answer = ask(mcp_server.Source(tmp_path / "absent.jsonl"), {"topic": topic})
    assert not error, answer
    ceiling = CORE_CEILING if topic == "core" else TOPIC_CEILING
    assert len(json.dumps(answer, ensure_ascii=False).encode("utf-8")) <= ceiling


def test_the_core_page_is_at_most_12000_bytes():
    assert len(AGENT_PAGE.read_bytes()) <= CORE_CEILING


def test_the_topic_names_are_one_set_in_one_order_in_the_code_the_enum_the_folder_and_the_answer(tmp_path):
    enum = the_tool()["inputSchema"]["properties"]["topic"]["enum"]
    folder = sorted(path.stem for path in GUIDE.glob("*.md"))
    error, listed = ask(mcp_server.Source(tmp_path / "absent.jsonl"), {})
    assert not error, listed
    assert list(enum) == list(mcp_guide.TOPICS)
    assert folder == sorted(mcp_guide.TOPICS)
    assert [entry["topic"] for entry in listed["topics"]] == list(mcp_guide.TOPICS)
    assert len(set(mcp_guide.TOPICS)) == len(mcp_guide.TOPICS)


def test_the_tool_takes_one_optional_topic_and_only_reads():
    tool = the_tool()
    schema = tool["inputSchema"]
    assert list(schema["properties"]) == ["topic"] and not schema.get("required")
    assert schema["additionalProperties"] is False
    assert tool["annotations"]["readOnlyHint"] is True and tool["annotations"]["destructiveHint"] is False


@pytest.mark.parametrize("topic", mcp_guide.TOPICS)
def test_each_topic_comes_back_byte_for_byte_as_its_file(tmp_path, topic):
    error, answer = ask(mcp_server.Source(tmp_path / "absent.jsonl"), {"topic": topic})
    assert not error, answer
    assert answer == {"topic": topic, "text": guide_file(topic).read_text(encoding="utf-8")}


def test_with_no_topic_each_topic_is_listed_with_its_heading(tmp_path):
    error, answer = ask(mcp_server.Source(tmp_path / "absent.jsonl"), {"topic": None})
    assert not error, answer
    assert answer == {"topics": [
        {"topic": topic, "about": guide_file(topic).read_text(encoding="utf-8").split("\n", 1)[0].removeprefix("# ").strip()}
        for topic in mcp_guide.TOPICS]}
    assert set(answer) == {"topics"}


@pytest.mark.parametrize("topic", ["faults", "Core", "core.md", "../core", "", 3, ["kinds"]])
def test_a_topic_outside_the_list_is_refused_with_the_list(tmp_path, topic):
    error, words = ask(mcp_server.Source(tmp_path / "absent.jsonl"), {"topic": topic})
    assert error is True
    assert f"The topics are: {', '.join(mcp_guide.TOPICS)}." in words


def test_an_argument_other_than_topic_is_refused(tmp_path):
    error, words = ask(mcp_server.Source(tmp_path / "absent.jsonl"), {"topic": "core", "rank": 0})
    assert error is True and "takes no argument named 'rank'" in words


def test_the_answer_is_the_same_on_any_path_and_carries_no_run_state(tmp_path):
    from test_mcp_bounded_replies import all_ranks, rank_evidence

    (tmp_path / "ranks").mkdir()
    sources = [mcp_server.Source(tmp_path / "absent" / "run.jsonl"),
               mcp_server.Source(rank_evidence(tmp_path, incidents=2, layers=2)),
               mcp_server.Source(all_ranks(tmp_path / "ranks", incidents=2, ranks=2, layers=2))]
    for arguments in ({}, {"topic": "core"}, {"topic": "updates"}):
        answers = [ask(source, arguments) for source in sources]
        assert all(answer == answers[0] for answer in answers), arguments
        assert not answers[0][0], answers[0]
        assert set(answers[0][1]) in ({"topics"}, {"topic", "text"})


_SEEN: list[tuple[str, tuple]] = []
_RECORDING: list[bool] = []


def _record(event: str, args: tuple) -> None:
    if _RECORDING and event in ("open", "subprocess.Popen", "os.system", "socket.connect", "os.remove", "os.rename"):
        _SEEN.append((event, args))


def test_a_call_opens_only_the_guide_files_and_writes_starts_and_connects_nothing(tmp_path):
    if not _RECORDING and not getattr(_record, "added", False):
        sys.addaudithook(_record)
        _record.added = True
    source = mcp_server.Source(tmp_path / "run.jsonl")
    before = sorted(path.name for path in tmp_path.iterdir())
    _SEEN.clear()
    _RECORDING.append(True)
    try:
        answers = [ask(source, arguments) for arguments in ({}, *({"topic": topic} for topic in mcp_guide.TOPICS))]
    finally:
        _RECORDING.clear()
    assert all(not error for error, _ in answers), [words for error, words in answers if error]
    assert sorted(path.name for path in tmp_path.iterdir()) == before
    others = [(event, args) for event, args in _SEEN
              if event != "open" or not isinstance(args[0], (str, bytes, Path)) or Path(os.fsdecode(args[0])).parent != GUIDE
              or any(c in str(args[1] or "r") for c in "wax+")]
    assert not others, others[:5]
    assert {Path(os.fsdecode(args[0])).stem for event, args in _SEEN} == set(mcp_guide.TOPICS)


def test_import_tensorquill_does_not_import_the_guide_module():
    code = "import sys, tensorquill; print('tensorquill.mcp_guide' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"
