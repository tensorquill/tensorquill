"""Exercise both ends of the private pipe without a server installation."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from tensorquill import mcp_reader, mcp_server
from tensorquill.mcp_source import Source, ToolError


_HELPER = """
import json, sys, time

def send(obj):
    data = json.dumps(obj).encode()
    sys.stdout.buffer.write(len(data).to_bytes(4, "big") + data)
    sys.stdout.buffer.flush()

def partial(size):
    sys.stdout.buffer.write(size.to_bytes(4, "big") + b'{')
    sys.stdout.buffer.flush()

case = sys.argv[1]
if case == "hang":
    time.sleep(15)
send({"reader": True if case == "bad_hello" else 1})
while header := sys.stdin.buffer.read(4):
    request = json.loads(sys.stdin.buffer.read(int.from_bytes(header, "big")))
    n = request["request_id"]
    if case == "timeout":
        partial(5)
        time.sleep(15)
    if case == "size":
        send({"request_id": n, "result": {"value": "x" * 2098176}})
        break
    if case == "eof":
        partial(10)
        break
    if case == "wrong_id":
        n = True
    if case in ("unexpected", "invalid_selection"):
        send({"request_id": n, "error": "/private/error" if case == "unexpected" else case})
    else:
        send({"request_id": n, "result": request["selectors"]})
"""


def helper(monkeypatch, case):
    started = []
    start = subprocess.Popen

    def launch(argv, **kwargs):
        child = start([sys.executable, "-B", "-c", _HELPER, case], **kwargs)
        started.append((argv, child))
        return child

    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", sys.executable)
    monkeypatch.setattr(subprocess, "Popen", launch)
    return started


def test_one_preopened_reader_serves_guarded_calls_and_stops_on_eof(tmp_path, monkeypatch):
    started = helper(monkeypatch, "echo")
    folder = tmp_path / "run" / "rank=0"
    folder.mkdir(parents=True)
    source = Source(folder)
    assert not started

    def probe(source, arguments):
        return source.reader.request("list_measurements", {"rank": 0, "limit": 2})

    monkeypatch.setitem(mcp_server._HANDLERS, "list_runs", probe)

    def answer():
        reply = mcp_server.call_tool(source, 1, {"name": "list_runs"})
        assert reply["result"]["isError"] is False
        return reply["result"]["content"][0]["text"]

    with mcp_reader.session(source):
        (argv, child), = started
        assert list(map(str, argv)) == [sys.executable, "mcp-reader", "--run", str(folder.parent), "--rank", "0"]
        with ThreadPoolExecutor(max_workers=3) as pool:
            assert list(pool.map(lambda _: answer(), range(6))) == ['{"rank":0,"limit":2}'] * 6
    assert len(started) == 1 and source.reader is None
    assert child.returncode == 0 and child.stdin.closed and child.stdout.closed


@pytest.mark.parametrize("case", ["bad_hello", "hang", "timeout", "size", "eof", "wrong_id", "unexpected"])
def test_failed_start_or_interrupted_frame_is_reaped_and_never_reissued(tmp_path, monkeypatch, case):
    started = helper(monkeypatch, case)
    if case == "hang":
        monkeypatch.setattr(mcp_reader, "_START", .5)
    if case == "timeout":
        monkeypatch.setattr(mcp_reader, "_WAIT", .5)
    source = Source(tmp_path)
    with mcp_reader.session(source):
        if case in ("bad_hello", "hang"):
            assert source.reader is None
        else:
            for _ in range(2):
                with pytest.raises(ToolError, match="^unavailable:") as error:
                    source.reader.request("list_measurements", {})
                assert "/private" not in str(error.value)
        (_, child), = started
        assert child.returncode is not None and child.stdin.closed and child.stdout.closed
        reply = mcp_server.call_tool(source, 1, {"name": "get_guide", "arguments": {"topic": "core"}})
        assert reply["result"]["isError"] is False


def test_no_search_of_working_directory_or_path_and_no_capture_startup(tmp_path, monkeypatch):
    from tensorquill import judge

    started = helper(monkeypatch, "echo")
    monkeypatch.delenv("TENSORQUILL_SERVER_BIN")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", os.curdir)
    (tmp_path / "tensorquill-server").symlink_to(sys.executable)
    monkeypatch.setattr(judge, "_beside_interpreter", lambda: None)
    with mcp_reader.session(Source(tmp_path)):
        assert not started
    monkeypatch.setattr(judge, "_beside_interpreter", lambda: sys.executable)
    with mcp_reader.session(Source(tmp_path / "capture.jsonl", records=tmp_path)):
        assert not started
    with mcp_reader.session(Source(tmp_path)):
        assert len(started) == 1


def test_reader_selection_error_does_not_poison_the_channel(tmp_path, monkeypatch):
    started = helper(monkeypatch, "invalid_selection")
    source = Source(tmp_path)
    with mcp_reader.session(source):
        for _ in range(2):
            with pytest.raises(ToolError, match="^invalid_selection:"):
                source.reader.request("list_measurements", {})
        (_, child), = started
        assert child.poll() is None


def test_shutdown_interrupts_a_pending_pipe_request_without_waiting_for_its_timeout(tmp_path, monkeypatch):
    import threading

    started = helper(monkeypatch, "timeout")
    monkeypatch.setattr(mcp_reader, "_WAIT", 4)
    source = Source(tmp_path)
    waiting = threading.Event()
    with ThreadPoolExecutor(max_workers=2) as pool, mcp_reader.session(source):
        (_, child), = started
        read = child.stdout.read

        def reading(size):
            if size == 5:
                waiting.set()
            return read(size)

        monkeypatch.setattr(child.stdout, "read", reading)
        request = pool.submit(source.reader.request, "list_measurements", {})
        assert waiting.wait(timeout=2)
        pool.submit(source.reader.close).result(timeout=2)
        with pytest.raises(ToolError, match="^unavailable:"):
            request.result(timeout=1)
        assert child.returncode is not None and child.stdin.closed and child.stdout.closed


def test_a_noncanonical_rank_folder_never_opens_a_different_sibling(tmp_path, monkeypatch):
    started = helper(monkeypatch, "echo")
    for name in ("rank=0", "rank=00"):
        (tmp_path / name).mkdir()
    with mcp_reader.session(Source(tmp_path / "rank=00")):
        assert not started
    with mcp_reader.session(Source(tmp_path / "rank=0")):
        assert len(started) == 1


def test_oversized_private_request_is_refused_before_writing(tmp_path, monkeypatch):
    helper(monkeypatch, "echo")
    source = Source(tmp_path)
    with mcp_reader.session(source):
        with pytest.raises(ToolError, match="^invalid_selection:"):
            source.reader.request("list_measurements", {"q": "μ" * 8192})
        assert source.reader.request("list_measurements", {"limit": 1}) == {"limit": 1}


def test_session_end_discards_output_cursors_even_without_the_measurement_helper(tmp_path):
    from tensorquill import mcp_access, mcp_paging

    source = Source(tmp_path / "capture.jsonl")
    snapshot = mcp_access.Snapshot("capture", "v1")

    def fetch(query, token):
        return mcp_paging.Page(snapshot, mcp_access.Coverage("scanning"), {}, {}, [], token="private")

    with mcp_reader.session(source):
        pager = mcp_paging.for_source(source)
        first = pager.read(snapshot, "list_outputs", {}, lambda _: True, fetch)
        arguments = first["pagination"]["next_call"]["arguments"]
        assert arguments["cursor"]
    with pytest.raises(ToolError, match="stale_continuation"):
        pager.read(snapshot, "list_outputs", arguments, lambda _: True, fetch)
