"""The SDK owns tool lifetimes. A scripted helper exercises pipe ordering without a network."""

import asyncio
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from tensorquill import mcp_reader, mcp_server
from tensorquill.mcp_source import Source, ToolError

from test_mcp_server import needs_mcp


_HELPER = r"""
import json
import sys
import time

trace, case = sys.argv[1:]

def send(obj):
    data = json.dumps(obj).encode()
    sys.stdout.buffer.write(len(data).to_bytes(4, 'big') + data)
    sys.stdout.buffer.flush()

def receive():
    head = sys.stdin.buffer.read(4)
    if not head:
        sys.exit(0)
    data = sys.stdin.buffer.read(int.from_bytes(head, 'big'))
    with open(trace, 'ab') as log:
        log.write(data + b'\n')
    return json.loads(data)

send({"reader": 1})
while True:
    msg = receive()
    n = msg['request_id']
    if n == 1 and case != 'startup':
        send({'request_id': n, 'error': 'unavailable'})
    elif case in ('duplicate', 'nonfinite'):
        raw = (b'{"request_id":1,"request_id":2,"result":{}}' if case == 'duplicate'
               else b'{"request_id":2,"result":{"step":NaN}}')
        sys.stdout.buffer.write(len(raw).to_bytes(4, 'big') + raw)
        sys.stdout.buffer.flush()
    elif case == 'fragment':
        send({'request_id': n, 'result': {'wide': '9007199254740993', 'markers': ['nan', 'inf', '-inf'],
                                          'id': msg['selectors']['id']}})
    elif case == 'store_changed':
        send({'request_id': n, 'error': case})
    elif case == 'late' and n == 3:
        send({'request_id': 2, 'result': {'wrong': True}})
    elif case == 'startup' and n == 1 or case in ('cancel', 'late', 'stuck') and n == 2:
        if case == 'stuck':
            time.sleep(20)
        cancel = receive()
        assert cancel == {'op': 'cancel', 'request_id': n, 'selectors': {}}
        send({'request_id': n, 'result': {'discard': True}})
    else:
        send({'request_id': n, 'result': {'received': n}})
"""


def scripted(tmp_path, monkeypatch, case):
    path = tmp_path / "trace"
    launched = []

    def launch(argv, **kwargs):
        child = subprocess.Popen([sys.executable, "-B", "-c", _HELPER, str(path), case], **kwargs)
        launched.append((argv, child))
        return child

    def trace():
        return [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []

    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", sys.executable)
    stub = SimpleNamespace(Popen=launch, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL)
    monkeypatch.setattr(mcp_reader, "subprocess", stub)
    return launched, trace


def test_live_cli_selects_one_endpoint_without_reading_any_local_path(monkeypatch, tmp_path):
    needs_mcp()
    started, trace = scripted(tmp_path, monkeypatch, "echo")
    ids = []

    def serve(source):
        ids.append(source.live)
        with mcp_reader.session(source):
            r = source.reader
            assert r.live and not r.failed and not r.store_changed and r.capture is None
            assert r.request("live_progress", {}) == {"received": 2}
        assert source.pager is source.reader is None
        return []

    monkeypatch.setattr(mcp_server, "serve", serve)
    monkeypatch.setattr(mcp_reader.mcp_capture, "configured", lambda *_: pytest.fail("inspected the local capture"))
    mcp_server.main([str(tmp_path / "runs" / "trial.1"), "--live-port", "1"])
    mcp_server.main([str(tmp_path / "other.jsonl"), "--live-port", "65535", "--live-run", "x" * 255])
    assert ids == [(1, "trial.1"), (65535, "x" * 255)]
    for (port, name), (argv, child) in zip(ids, started, strict=True):
        assert argv[1:] == ["mcp-reader", "--live-port", str(port), "--run-id", name]
        assert child.returncode == 0 and child.stdin.closed and child.stdout.closed
    assert [x["op"] for x in trace()] == ["live_status", "live_progress"] * 2


def test_live_ambiguity_is_rejected_before_launch(monkeypatch):
    needs_mcp()
    monkeypatch.setattr(mcp_server, "serve", lambda *_: pytest.fail("ambiguous startup"))
    for args in [
        ["local", "--live-port", "2"], ["runs/a", "--live-run", "a"],
        ["runs/a", "--live-port", "2", "--live-run", "b"],
        ["runs/a/rank=1", "--live-port", "2", "--live-run", "a"],
        ["runs/a", "--live-port", "2", "--selection", "file"],
        ["runs/a", "--live-port", "2", "--live-port", "3"],
        ["local", "--live-run", "a", "--live-run", "b", "--live-port", "2"],
        *(["local", "--live-port", "2", "--live-run", run] for run in ("", ".", "..", "a/b", "a?b", "á", "x" * 256)),
        *(["runs/a", "--live-port", port] for port in ("0", "65536", "+3", "1_2", "localhost:2")),
    ]:
        with pytest.raises(SystemExit) as exc:
            mcp_server.main(args)
        assert exc.value.code == 2


def live(path):
    return Source(path, live=(3899, "remote"))


def test_live_start_timeout_cancels_the_probe_and_keeps_the_pinned_process(monkeypatch, tmp_path):
    started, trace = scripted(tmp_path, monkeypatch, "startup")
    monkeypatch.setattr(mcp_reader, "_START", .6)
    source = live(tmp_path)
    with mcp_reader.session(source):
        assert source.reader.request("live_status", {}) == {"received": 2}
        assert len(started) == 1 and not source.reader.failed
    assert [m["op"] for m in trace()] == ["live_status", "cancel", "live_status"]


def test_store_change_is_permanent_after_an_unavailable_probe(monkeypatch, tmp_path):
    started, trace = scripted(tmp_path, monkeypatch, "store_changed")
    source = live(tmp_path)
    with mcp_reader.session(source):
        r = source.reader
        assert not r.failed and not r.store_changed
        for _ in range(2):
            with pytest.raises(ToolError, match="^stale_selection:"):
                r.request("live_progress", {})
        assert r.store_changed
    assert len(started) == 1 and len(trace()) == 2


async def run_with_worker(monkeypatch, source, run):
    needs_mcp()
    import mcp.server.lowlevel

    original = mcp.server.lowlevel.Server
    handlers = {}
    workers = set()

    def install(*args, **kwargs):
        handlers.update(kwargs)
        server = original(*args, **kwargs)
        handlers["lifespan"] = server.lifespan
        return server

    def call(src, request_id, requested, margin):
        workers.add(threading.current_thread())
        try:
            value = src.reader.request("live_progress", requested["arguments"])
            return mcp_server._tool_reply(request_id, json.dumps(value), False)
        except ToolError as exc:
            return mcp_server._tool_error(request_id, str(exc), margin)

    monkeypatch.setattr(mcp.server.lowlevel, "Server", install)
    monkeypatch.setattr(mcp_server, "call_tool", call)
    server = mcp_server._sdk_server(source)

    async def answer(request_id, rank):
        ctx = SimpleNamespace(protocol_version="2025-11-25", request_id=request_id, lifespan_context=state)
        params = SimpleNamespace(name="list_outputs", arguments={"rank": rank})
        return await handlers["on_call_tool"](ctx, params)

    async with handlers["lifespan"](server) as state:
        await run(answer)
    thread, = workers
    thread.join(timeout=2)
    assert not thread.is_alive()


def run_isolated(coroutine):
    # The session Playwright fixture can keep a loop running on the pytest thread.
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coroutine).result()


async def wait_for_read(trace):
    async with asyncio.timeout(2):
        while len(trace()) < 2:
            await asyncio.sleep(.01)


@pytest.mark.parametrize("case", ["cancel", "late"])
def test_sdk_and_pipe_cancellation_target_only_the_active_operation(monkeypatch, tmp_path, case):
    started, trace = scripted(tmp_path, monkeypatch, case)
    source = live(tmp_path)

    async def run(answer):
        active = asyncio.create_task(answer("7", 1))
        await wait_for_read(trace)
        queued = asyncio.create_task(answer(9, 2))
        await asyncio.sleep(0)
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
        assert len(trace()) == 2
        active.cancel()
        with pytest.raises(asyncio.CancelledError):
            await active
        next_reply = await asyncio.wait_for(answer("7", 3), 2)
        if case == "late":
            assert next_reply.is_error and source.reader.failed
        else:
            assert not next_reply.is_error
            assert json.loads(next_reply.content[0].text) == {"received": 3}
        assert [m["request_id"] for m in trace()] == [1, 2, 2, 3]
        assert trace()[-1]["selectors"] == {"rank": 3}

    with mcp_reader.session(source):
        run_isolated(run_with_worker(monkeypatch, source, run))
    assert len(started) == 1 and started[0][1].returncode is not None


def test_live_deadline_is_for_the_whole_queued_call(monkeypatch, tmp_path):
    started, trace = scripted(tmp_path, monkeypatch, "cancel")
    source = live(tmp_path)

    async def run(answer):
        monkeypatch.setattr(mcp_reader, "_WAIT", .4)
        active = asyncio.create_task(answer(1, 1))
        await wait_for_read(trace)
        monkeypatch.setattr(mcp_reader, "_WAIT", .08)
        assert (await answer(2, 2)).is_error
        assert not active.done()
        assert (await active).is_error
        monkeypatch.setattr(mcp_reader, "_WAIT", 2.)
        assert not (await answer(3, 3)).is_error
        assert [m["op"] for m in trace()] == ["live_status", "live_progress", "cancel", "live_progress"]
        assert trace()[-1]["selectors"] == {"rank": 3}

    with mcp_reader.session(source):
        run_isolated(run_with_worker(monkeypatch, source, run))
    assert len(started) == 1


@pytest.mark.parametrize("case", ["cancel", "stuck"])
def test_session_shutdown_closes_the_live_pipe_without_waiting_for_the_reader_lock(monkeypatch, tmp_path, case):
    started, trace = scripted(tmp_path, monkeypatch, case)
    monkeypatch.setattr(mcp_reader, "_GRACE", .4)
    source = live(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with mcp_reader.session(source):
            child = started[0][1]
            request = pool.submit(source.reader.request, "live_progress", {})
            run_isolated(wait_for_read(trace))
            begin = time.monotonic()
        elapsed = time.monotonic() - begin
        assert child.stdin.closed and child.stdout.closed and child.returncode is not None
        assert elapsed < 2
        if case == "cancel":
            assert child.returncode == 0
        else:
            assert elapsed >= .35
        with pytest.raises(ToolError):
            request.result(timeout=1)


@pytest.mark.parametrize("case", ["duplicate", "nonfinite"])
def test_malformed_live_frame_poisoning_cannot_publish_an_answer(monkeypatch, tmp_path, case):
    started, trace = scripted(tmp_path, monkeypatch, case)
    source = live(tmp_path)
    with mcp_reader.session(source):
        reader = source.reader
        for _ in range(2):
            with pytest.raises(ToolError, match="^unavailable:"):
                reader.request("live_progress", {})
        assert reader.failed and started[0][1].returncode is not None
    assert len(trace()) == 2


def test_live_control_selectors_cannot_override_the_opted_in_transport(monkeypatch, tmp_path):
    _, trace = scripted(tmp_path, monkeypatch, "echo")
    source = live(tmp_path)
    with mcp_reader.session(source):
        for op, args in (("live_status", {"url": "other"}), ("live_progress", {"port": 7}),
                         ("list_measurements", {"run_id": "other"}), ("get_measurement", {"headers": {}}),
                         ("capture_begin", {}), ("cancel", {})):
            with pytest.raises(ToolError, match="^invalid_selection:"):
                source.reader.request(op, args)
        assert len(trace()) == 1
        assert source.reader.request("live_progress", {"rank": 4}) == {"received": 2}


def test_leading_dash_in_an_explicit_id_stays_data_and_fragment_evidence_stays_exact(monkeypatch, tmp_path):
    started, trace = scripted(tmp_path, monkeypatch, "fragment")
    source = Source(tmp_path, live=(42, "--capture"))
    selectors = {"rank": 4, "attempt": 5, "mode": "rows", "id": "a" * 64, "generation": "b" * 32,
                 "fragments": True, "fragment_token": "0123", "from_step": 1, "to_step": 9}
    with mcp_reader.session(source):
        assert started[0][0][-1] == "--run-id=--capture"
        result = source.reader.request("get_measurement", selectors)
    assert trace()[-1]["selectors"] == selectors
    assert result == {"wide": "9007199254740993", "markers": ["nan", "inf", "-inf"], "id": "a" * 64}


def test_live_eof_interrupts_a_read_without_losing_queued_local_tools_or_discovery(tmp_path):
    from test_mcp_process_life import HELLO, call, lines
    from test_mcp_server import child_env

    needs_mcp()
    trace = tmp_path / "trace"
    child = """
import os, sys, subprocess
from types import SimpleNamespace
from tensorquill import mcp_reader, mcp_server
original = mcp_server.call_tool
def launch(argv, **kwargs):
    return subprocess.Popen([sys.executable, '-B', '-c', sys.argv[1], sys.argv[2], 'cancel'], **kwargs)
def read(source, request_id, asked, margin):
    if asked["name"] != "list_outputs":
        return original(source, request_id, asked, margin)
    try:
        source.reader.request("live_progress", {})
    except mcp_reader.ToolError as exc:
        return mcp_server._tool_error(request_id, str(exc), margin)
    raise AssertionError
os.environ["TENSORQUILL_SERVER_BIN"] = sys.executable
mcp_reader.subprocess = SimpleNamespace(Popen=launch, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL)
mcp_server.call_tool = read
mcp_server.main(["runs/demo", "--live-port", "42"])
"""
    with subprocess.Popen([sys.executable, "-B", "-c", child, _HELPER, str(trace)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=tmp_path, env=child_env()) as process:
        try:
            process.stdin.write(lines([*HELLO, call(2, "list_outputs")]))
            process.stdin.flush()
            deadline = time.monotonic() + 30
            while not trace.exists() or len(trace.read_bytes().splitlines()) < 2:
                assert process.poll() is None and time.monotonic() < deadline
                time.sleep(.02)
            out, err = process.communicate(lines([
                call(3, "list_outputs"), call(4, "get_guide", topic="core"),
                {"jsonrpc": "2.0", "id": 5, "method": "tools/list"},
            ]), timeout=5)
        finally:
            if process.poll() is None:
                process.kill()
        assert process.returncode == 0, err[-1000:]
    replies = {reply["id"]: reply for reply in map(json.loads, out.splitlines())}
    assert replies[4]["result"]["isError"] is False
    assert replies[5]["result"]["tools"]
    assert all(json.loads(line)["request_id"] <= 2 for line in trace.read_bytes().splitlines())
