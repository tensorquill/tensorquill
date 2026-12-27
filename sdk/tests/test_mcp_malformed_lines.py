"""Lines that are not JSON-RPC requests the MCP SDK can read, on the server's real wire (Dec 4, 2026, after review;
the rule of one reply since mcp 2.4, Dec 27, 2026).

Every line gets at most one reply for its id, a request with a usable id that is refused gets exactly one error, and
the server goes on answering. Since mcp 2.4 the SDK's stdio transport answers a line that reads as a request (an
object with `id` and `method`) and one the standard library's JSON reader stops on for its limits, with its own
`-32700` or `-32600` (with a null id where the id is null, a fraction or a bool); the server then says nothing
more. Where the transport is silent the server answers as the hand-written server did: a line that is not JSON gets
-32700 with a null id; a message that is not an object, or a batch (which revision 2025-06-18 removed), -32600 with
a null id; a request with an id and no `method`, -32600 with that id. An empty line, a malformed notification and a
reply to nothing get no answer. Needs the `mcp` package (2.4 or later) and is skipped without it.
"""
from __future__ import annotations

import json
import subprocess
import sys

from test_mcp_server import child_env, needs_mcp
from test_mcp_wire_fixture import CAPTURE

HELLO = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
          "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "lines", "version": "0"}}},
         {"jsonrpc": "2.0", "method": "notifications/initialized"}]

# Each line and the one error it gets: (code, id, the start of the message, "" where the SDK's transport answers),
# or None for no answer.
LINES = [
    (b"{not json", (-32700, None, "Parse error: the line is not JSON")),
    (b"[" * 100_000 + b"]" * 100_000, (-32700, None, "")),
    (b'"text"', (-32600, None, "A message must be a JSON object.")),
    (b"[]", (-32600, None, "A batch is not accepted")),
    (b'[{"jsonrpc":"2.0","id":8,"method":"ping"}]', (-32600, None, "A batch is not accepted")),
    (b'{"id":5,"method":"ping"}', (-32600, 5, "")),
    (b'{"jsonrpc":"2.0","id":"six","method":"tools/call","params":[]}', (-32600, "six", "")),
    (b'{"jsonrpc":"2.0","id":7}', (-32600, 7, "A request needs a `method`.")),
    (b'{"jsonrpc":"2.0","id":12,"method":5}', (-32600, 12, "")),
    (b'{"jsonrpc":"2.0","id":10,"method":"x\\ud800"}', (-32700, 10, "")),
    (b'{"jsonrpc":"2.0","id":11,"method":"ping","params":{"a":' + b"1" * 5000 + b"}}", (-32700, None, "")),
    (b"", None),
    (b'{"jsonrpc":"2.0","method":"notifications/cancelled","params":[]}', None),
    (b'{"jsonrpc":"2.0","id":9,"result":{}}', None),
    (b'{"jsonrpc":"2.0","id":null,"method":"ping"}', (-32600, None, "")),
    (b'{"jsonrpc":"2.0","id":1.5,"method":"ping"}', (-32600, None, "")),
    (b'{"jsonrpc":"2.0","id":true,"method":"ping"}', (-32600, None, "")),
    (b'{"jsonrpc":"2.0","id":13,"method":"notifications/x","params":[]}', (-32600, 13, "")),
    (b'{"jsonrpc":"2.0","id":null,"method":"notifications/x","params":[]}',
     (-32600, None, "A request's `id` must be a string or an integer.")),
]


def test_each_line_that_is_not_a_readable_request_gets_its_error_or_nothing_and_the_server_goes_on(tmp_path):
    needs_mcp()
    process = subprocess.Popen([sys.executable, "-m", "tensorquill.mcp_server", str(CAPTURE)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=tmp_path, env=child_env())
    try:
        def send(line: bytes) -> None:
            process.stdin.write(line + b"\n")
            process.stdin.flush()

        send(json.dumps(HELLO[0]).encode())
        assert json.loads(process.stdout.readline())["id"] == 1
        send(json.dumps(HELLO[1]).encode())
        for n, (line, expected) in enumerate(LINES):
            send(line)
            send(json.dumps({"jsonrpc": "2.0", "id": f"after-{n}", "method": "ping"}).encode())
            replies = []
            while True:
                reply = json.loads(process.stdout.readline())
                replies.append(reply)
                if reply.get("id") == f"after-{n}":
                    break
            got = [(r["error"]["code"], r["id"], r["error"]["message"]) for r in replies[:-1]]
            assert len(got) == (0 if expected is None else 1), (line[:80], got)
            if expected is not None:
                [(code, request_id, message)] = got
                assert (code, request_id) == expected[:2] and message.startswith(expected[2]), (line[:80], got)
        process.stdin.close()
        assert process.wait(30) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(30)
        process.stdout.close()
        if not process.stdin.closed:
            process.stdin.close()
