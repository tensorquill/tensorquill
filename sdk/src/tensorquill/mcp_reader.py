"""One private, offline measurement reader for an MCP stdio session."""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path

from . import mcp_access, mcp_capture, mcp_paging
from .jsontext import loads
from .mcp_source import Source, ToolError, _run_folder


_START = 2.0
_WAIT = 10.0
UNAVAILABLE = mcp_access.NO_READER
INVALID = mcp_access._INVALID
TOO_LARGE = mcp_access._SIZE
_ERRORS = {
    "invalid_selection": INVALID,
    "stale_selection": mcp_access.STALE_SELECTION,
    "reply_too_large": TOO_LARGE,
    "unavailable": UNAVAILABLE,
}


class Reader:
    """Exchange one bounded request at a time. A failed pipe stays closed."""

    def __init__(self, process, rank):
        self.process = process
        self.rank = rank
        self.source = secrets.token_hex(16)
        self.generation = None
        self.capture = None
        self.lock = threading.RLock()
        self.serial = 0

    def close(self):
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

    def _exchange(self, data=None):
        process = self.process
        if process is None:
            raise ToolError(UNAVAILABLE)
        deadline = threading.Timer(_START if data is None else _WAIT, process.kill)
        deadline.start()
        try:
            if data is not None:
                process.stdin.write(len(data).to_bytes(4, "big") + data)
                process.stdin.flush()
            header = process.stdout.read(4)
            size = int.from_bytes(header, "big")
            if len(header) != 4 or not 0 < size <= 2_098_176:
                raise ValueError
            raw = process.stdout.read(size)
            if len(raw) != size:
                raise ValueError
            reply = loads(raw.decode("utf-8"))
            if not isinstance(reply, dict):
                raise ValueError
            return reply
        finally:
            deadline.cancel()
            deadline.join()

    def request(self, op, selectors):
        with self.lock:
            self.serial += 1
            data = json.dumps({"request_id": self.serial, "op": op, "selectors": selectors},
                              separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
            if op == "capture_rows":
                if len(data) > mcp_capture.FRAME_BYTES:
                    raise ToolError(TOO_LARGE)
            elif len(data) > 16_384:
                raise ToolError(INVALID)
            try:
                reply = self._exchange(data)
                request_id = reply.pop("request_id", None)
                if type(request_id) is not int or request_id != self.serial:
                    raise ValueError
                if reply.keys() == {"error"} and isinstance(reply["error"], str) and reply["error"] in _ERRORS:
                    raise ToolError(_ERRORS[reply["error"]])
                if reply.keys() != {"result"} or not isinstance(reply["result"], dict):
                    raise ValueError
                if op.startswith("capture_") and reply["result"]:
                    raise ValueError
                return reply["result"]
            except (OSError, ValueError):
                self.close()
                raise ToolError(UNAVAILABLE) from None


def _start(source):
    from . import judge

    path = source.path
    capture = mcp_capture.configured(source)
    if capture is None and not path.is_dir():
        return None
    binary = os.environ.get(judge.BINARY_ENV) or judge._beside_interpreter()
    if not binary:
        return None
    command = [str(Path(binary).absolute()), "mcp-reader"]
    rank = None
    if capture is not None:
        command.append("--capture")
    else:
        folder, rank = _run_folder(path)
        command.extend(["--run", str(folder)])
        if rank is not None:
            if not path.samefile(folder / f"rank={rank}"):
                return None
            command.extend(["--rank", str(rank)])
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    reader = Reader(child, rank)
    reader.capture = capture
    try:
        hello = reader._exchange()
        if hello != {"reader": 1} or type(hello["reader"]) is not int:
            raise ValueError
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
