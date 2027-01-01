"""One private measurement reader for an MCP stdio session."""

from __future__ import annotations

import json
import math
import os
import secrets
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from . import mcp_access, mcp_capture, mcp_paging
from .jsontext import depth_over, loads
from .mcp_source import Source, ToolError, _run_folder


_START = 2.0
_WAIT = 10.0
_GRACE = 2.0
_OPERATION = threading.local()
UNAVAILABLE = mcp_access.NO_READER
INVALID = mcp_access._INVALID
TOO_LARGE = mcp_access._SIZE
_ERRORS = {
    "invalid_selection": INVALID,
    "stale_selection": mcp_access.STALE_SELECTION,
    "reply_too_large": TOO_LARGE,
    "unavailable": UNAVAILABLE,
}
_LIVE_KEYS = {
    "live_status": set(),
    "live_progress": {"rank"},
    "list_measurements": {"rank", "attempt", "limit", "page_token", "fragments", "q", "training",
                          "recovery", "calculations"},
    "get_measurement": {"rank", "attempt", "limit", "page_token", "fragments", "step", "seq", "ordinal",
                        "index", "buckets", "from_step", "to_step", "id", "generation", "mode", "field",
                        "resolution", "fragment_token", "calculation", "derived", *mcp_access.FORECAST},
}


def _live_reply(text):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError
        return obj

    def finite(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError
        return value

    if depth_over(text):
        raise ValueError
    return json.loads(text, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)


class LiveCall:
    """One deadline and cancellation signal, shared by all exchanges for one queued tool call."""

    def __init__(self, timeout=None):
        self.deadline = time.monotonic() + (_WAIT if timeout is None else timeout)
        self.cancelled = threading.Event()
        self.wake = threading.Event()

    def remaining(self):
        return max(0., self.deadline - time.monotonic())

    def expired(self):
        return self.cancelled.is_set() or not self.remaining()

    def cancel(self):
        self.cancelled.set()
        self.wake.set()


@contextmanager
def operation(call):
    _OPERATION.current = call
    try:
        yield
    finally:
        del _OPERATION.current


class Reader:
    """Exchange one bounded request at a time. A failed pipe stays closed."""

    def __init__(self, process, rank, *, live=False):
        self.live = live
        self.store_changed = False
        self._writes = threading.Lock()
        self._closing = threading.Lock()
        self.process = process
        self.rank = rank
        self.source = secrets.token_hex(16)
        self.generation = None
        self.capture = None
        self.lock = threading.RLock()
        self.serial = 0

    @property
    def failed(self):
        process = self.process
        return process is None or process.poll() is not None

    def close(self):
        if self.live:
            self._stop_live()
            return
        process = self.process
        if process is None:
            return
        if not self.lock.acquire(blocking=False):
            # A canceled call can still be blocked on either end of the pipe.
            process.kill()
            self.lock.acquire()
        try:
            if self.process is None:
                return
            process, self.process = self.process, None
            self.generation = None
            try:
                process.stdin.close()
            except OSError:
                pass
            process.stdout.close()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            self.lock.release()

    def _stop_live(self):
        # Closing the input lets the helper drop its socket during a blocked read.
        # Never wait on the request lock to start the grace period.
        with self._closing:
            process, self.process = self.process, None
            if process is None:
                return
            self.generation = None
            timer = threading.Timer(_GRACE, process.kill)
            timer.start()
            try:
                with self._writes:
                    try:
                        process.stdin.close()
                    except OSError:
                        pass
                process.wait()
                process.stdout.close()
            finally:
                timer.cancel()
                timer.join()

    def _watch(self, process, call, done):
        call.wake.wait(call.remaining())
        if done.is_set():
            return
        call.cancel()
        timer = threading.Timer(_GRACE, process.kill)
        timer.start()
        try:
            with self._writes:
                if call.sent and not done.is_set() and process is self.process:
                    data = json.dumps({"request_id": self.serial, "op": "cancel", "selectors": {}}).encode()
                    process.stdin.write(len(data).to_bytes(4, "big") + data)
                    process.stdin.flush()
            done.wait()
        except (OSError, ValueError):
            process.kill()
        finally:
            timer.cancel()
            timer.join()

    def _exchange(self, data=None, call=None, startup=None):
        process = self.process
        if process is None:
            raise ToolError(UNAVAILABLE)
        if call:
            call.sent = False
            call.wake.clear()
            if call.expired():
                raise ToolError(UNAVAILABLE)
            done = threading.Event()
            deadline = threading.Thread(target=self._watch, args=(process, call, done))
        else:
            seconds = _START if data is None else _WAIT
            deadline = threading.Timer(startup.remaining() if startup else seconds, process.kill)
        deadline.start()
        try:
            if data is not None:
                with self._writes:
                    if call and (call.expired() or process is not self.process):
                        raise ToolError(UNAVAILABLE)
                    process.stdin.write(len(data).to_bytes(4, "big") + data)
                    process.stdin.flush()
                    if call:
                        call.sent = True
            header = process.stdout.read(4)
            size = int.from_bytes(header, "big")
            if len(header) != 4 or not 0 < size <= 2_098_176:
                raise ValueError
            raw = process.stdout.read(size)
            if len(raw) != size:
                raise ValueError
            text = raw.decode("utf-8")
            reply = _live_reply(text) if self.live else loads(text)
            if not isinstance(reply, dict):
                raise ValueError
            return reply
        finally:
            if call:
                done.set()
                call.wake.set()
            else:
                deadline.cancel()
            deadline.join()

    def request(self, op, selectors):
        with self.lock:
            call = None
            if self.live:
                if self.store_changed:
                    raise ToolError(mcp_access.STALE_SELECTION)
                if (op not in _LIVE_KEYS or not isinstance(selectors, dict)
                        or selectors.keys() - _LIVE_KEYS[op]):
                    raise ToolError(INVALID)
                call = getattr(_OPERATION, "current", None) or LiveCall()
            self.serial += 1
            data = json.dumps({"request_id": self.serial, "op": op, "selectors": selectors},
                              separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
            if op == "capture_rows":
                if len(data) > mcp_capture.FRAME_BYTES:
                    raise ToolError(TOO_LARGE)
            elif len(data) > 16_384:
                raise ToolError(INVALID)
            try:
                reply = self._exchange(data, call)
                request_id = reply.pop("request_id", None)
                if type(request_id) is not int or request_id != self.serial:
                    raise ValueError
                if self.live and reply == {"error": "store_changed"}:
                    self.store_changed = True
                    self.generation = None
                    raise ToolError(mcp_access.STALE_SELECTION)
                if reply.keys() == {"error"} and isinstance(reply["error"], str) and reply["error"] in _ERRORS:
                    raise ToolError(_ERRORS[reply["error"]])
                if reply.keys() != {"result"} or not isinstance(reply["result"], dict):
                    raise ValueError
                if op.startswith("capture_") and reply["result"]:
                    raise ValueError
                if call and (call.expired() or self.failed):
                    raise ToolError(UNAVAILABLE)
                return reply["result"]
            except (OSError, ValueError, RecursionError):
                self.close()
                raise ToolError(UNAVAILABLE) from None


def _start(source):
    from . import judge

    path = source.path
    capture = None if source.live else mcp_capture.configured(source)
    if not source.live and capture is None and not path.is_dir():
        return None
    binary = os.environ.get(judge.BINARY_ENV) or judge._beside_interpreter()
    if not binary:
        return None
    command = [str(Path(binary).absolute()), "mcp-reader"]
    rank = None
    startup = None
    if source.live:
        port, run = source.live
        command.extend(["--live-port", str(port)])
        command.extend([f"--run-id={run}"] if run.startswith("-") else ["--run-id", run])
        startup = LiveCall(_START)
    elif capture is not None:
        command.append("--capture")
    else:
        folder, rank = _run_folder(path)
        command.extend(["--run", str(folder)])
        if rank is not None:
            if not path.samefile(folder / f"rank={rank}"):
                return None
            command.extend(["--rank", str(rank)])
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    reader = Reader(child, rank, live=bool(source.live))
    reader.capture = capture
    try:
        hello = reader._exchange(startup=startup)
        if hello != {"reader": 1} or type(hello["reader"]) is not int:
            raise ValueError
        if startup:
            with operation(startup):
                try:
                    reader.request("live_status", {})
                except ToolError:
                    # The first connection can fail before a tunnel is ready.
                    if reader.failed:
                        raise
        return reader
    except BaseException:
        reader.close()
        raise


@contextmanager
def session(source: Source):
    """Start outside the guarded tool worker. Existing tools need no helper."""
    try:
        reader = _start(source)
    except (OSError, ValueError, RuntimeError, ToolError):
        reader = None
    source.pager = mcp_paging.Pager()
    source.reader = reader
    try:
        yield
    finally:
        source.reader = None
        if reader is not None:
            reader.close()
        source.pager.clear()
        source.pager = None
