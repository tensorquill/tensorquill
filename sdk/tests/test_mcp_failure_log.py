"""What the MCP server writes on its standard error, the host's log of the server, when a tool fails inside: the
frames of the failure, then one line of the error's type and its words as the reply gives them, cleaned. A private
path or a credential that reached the error's words never stands there raw, and neither do the words of an error
chained to it, which the log leaves out. The reply is as it was, and the server answers the next request.

The planted text is held in a name and never written on the line that raises, since the frames show each line.
"""

from __future__ import annotations

import pytest

from tensorquill import mcp_protocol, mcp_tools
from tensorquill.mcp_source import Source

from test_mcp_process_life import HELLO, call, child, piped
from test_mcp_server import needs_mcp

PRIVATE = "/home/planted-person/proj/run.jsonl"
SECRET = "password=notreal-1234"
WITH_A_PATH = f"cannot read module {PRIVATE} at layer blocks.0"
WITH_A_SECRET = f"cannot read module {PRIVATE}: token {SECRET} at layer blocks.0"


def _fail(source, arguments):
    raise RuntimeError(_fail.words)


def _call(tmp_path, monkeypatch, capsys, failing) -> tuple[dict, str]:
    """list_runs answered with its handler replaced by `failing`: the reply and what was written on standard error."""
    monkeypatch.setitem(mcp_tools._HANDLERS, "list_runs", failing)
    capsys.readouterr()
    reply = mcp_protocol.call_tool(Source(tmp_path / "absent.jsonl"), 1, {"name": "list_runs", "arguments": {}})
    return reply, capsys.readouterr().err


def _failed(text: str) -> dict:
    return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": text}], "isError": True}}


@pytest.mark.parametrize("words, shown", [
    (WITH_A_PATH, "cannot read module <redacted:private_path>"),
    (WITH_A_SECRET, "<redacted:credential>"),
    ("ordinary words about step 3", "ordinary words about step 3"),
], ids=["private-path", "credential", "ordinary"])
def test_a_failure_inside_a_tool_logs_its_frames_and_its_words_as_the_reply_gives_them(tmp_path, monkeypatch, capsys,
                                                                                       words, shown):
    monkeypatch.setattr(_fail, "words", words, raising=False)
    reply, log = _call(tmp_path, monkeypatch, capsys, _fail)
    assert reply == _failed(f"list_runs failed inside the server (RuntimeError: {shown}). The server is still running.")
    assert PRIVATE not in log and "planted-person" not in log and "notreal-1234" not in log, log
    assert any(line.strip().startswith("File ") and line.rstrip().endswith(", in _fail") for line in log.splitlines()), log
    assert log.splitlines()[-1] == f"RuntimeError: {shown}", log


def _caused(source, arguments):
    try:
        raise OSError(_caused.words)
    except OSError as inner:
        raise RuntimeError("could not read the run") from inner


def _during(source, arguments):
    try:
        raise OSError(_caused.words)
    except OSError:
        raise RuntimeError("could not read the run")  # noqa: B904  the error chained without `from`


@pytest.mark.parametrize("failing", [_caused, _during], ids=["cause", "context"])
def test_the_words_of_an_error_chained_to_the_failure_are_not_logged(tmp_path, monkeypatch, capsys, failing):
    """The log shows the frames of the error the tool raised and its own words; the error it was raised from or
    while handling is left out, frames and words."""
    monkeypatch.setattr(_caused, "words", f"cannot open {PRIVATE} {SECRET}", raising=False)
    reply, log = _call(tmp_path, monkeypatch, capsys, failing)
    assert reply == _failed("list_runs failed inside the server (RuntimeError: could not read the run)."
                            " The server is still running.")
    assert "planted-person" not in log and "notreal-1234" not in log and "OSError" not in log, log
    assert any(line.rstrip().endswith(f", in {failing.__name__}") for line in log.splitlines()), log
    assert log.splitlines()[-1] == "RuntimeError: could not read the run", log


def test_the_server_answers_the_next_call_after_a_failure_inside_a_tool(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(_fail, "words", WITH_A_SECRET, raising=False)
    original = mcp_tools._HANDLERS["list_runs"]
    reply, _ = _call(tmp_path, monkeypatch, capsys, _fail)
    assert reply["result"]["isError"] is True
    reply, log = _call(tmp_path, monkeypatch, capsys, original)
    assert reply["result"]["isError"] is False and log == "", (reply, log)


def test_over_stdio_a_failure_inside_a_tool_logs_no_planted_text_and_the_next_call_is_answered(tmp_path):
    """The real server: the first call of list_incidents fails with a planted path and credential, the second
    answers. Standard error holds the frames and the cleaned words, and neither planted text."""
    needs_mcp()
    handler = f"""
        state["running"] += 1
        words = {WITH_A_SECRET!r}
        if state["running"] == 1:
            raise RuntimeError(words)
        return original(source, arguments)
    """
    replies, log, code, _ = piped(child(handler), HELLO + [call(2), call(3)], tmp_path)
    assert code == 0, (code, log[-1500:])
    by_id = {reply["id"]: reply for reply in replies}
    assert by_id[2]["result"]["content"][0]["text"] == ("list_incidents failed inside the server (RuntimeError:"
                                                        " <redacted:credential>). The server is still running.")
    assert by_id[2]["result"]["isError"] is True and by_id[3]["result"]["isError"] is False, replies
    assert "planted-person" not in log and "notreal-1234" not in log, log[-3000:]
    assert any(line.rstrip().endswith(", in handler") for line in log.splitlines()), log[-3000:]
    assert "RuntimeError: <redacted:credential>" in log.splitlines(), log[-3000:]
