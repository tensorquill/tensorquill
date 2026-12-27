"""The guidance served as one skill, `tensorquill-evidence`, by the Skills extension of the MCP Python SDK (SEP-2640,
`mcp.extensions.skills`, mcp 2.4), beside `get_guide` (Dec 27, 2026).

What these tests hold, against real server processes over the pipe:

- the SDK's own client (`SkillsClient`, with `read_resource`) finds one skill, `tensorquill-evidence`, gets its main
  file and reads each of its twelve files, which it verifies against the listed size and digest;
- every served file's bytes are the packaged guide file's: `references/<topic>.md` is `guide/<topic>.md`, and
  `SKILL.md` is a frontmatter of `name`, `description` (at most 1,024 characters) and `license`, then the bytes of
  `guide/core.md`; the listed SHA-256 digests and sizes are those of the packaged bytes;
- the capabilities are what the SDK's `Skills` declares, and nothing else is added beside `tools`;
- each `resources/read` line with a short id stays under a ceiling set from the guide's ceilings (the core page at most
  12,000 bytes, a topic at most 10,000) plus the frontmatter, JSON's escapes and the SDK's envelope, on every revision;
- `tools/list` and `get_guide`'s answers are byte-equal with and without the skill attached, on every revision;
- while the skill is listed and read, after a tool call has armed `_refuse_changes`, no file is written, no process
  started and no connection opened, on any thread of the server's process.

Nothing here holds a sentence of a guide file or of the skill's description. Needs the `mcp` package (2.4 or later)
and is skipped without it.
"""
from __future__ import annotations

import hashlib
import json
import queue
import subprocess
import sys
import textwrap
import threading
from importlib.resources import files
from pathlib import Path

import pytest

from tensorquill import mcp_guide

from test_mcp_guide import CORE_CEILING, TOPIC_CEILING
from test_mcp_server import Client, child_env, needs_mcp
from test_mcp_wire_fixture import CAPTURE

SKILL = "tensorquill-evidence"
MAIN = f"skill://{SKILL}/SKILL.md"
REFERENCES = {f"skill://{SKILL}/references/{topic}.md": topic for topic in mcp_guide.TOPICS if topic != "core"}
EXTENSION = "io.modelcontextprotocol/skills"

# The ceiling of a `resources/read` line with a short id: the page's ceiling, the frontmatter's for the main file, 5%
# for JSON's escapes of newlines and quotes (measured on Dec 27, 2026: at most 1.04% over the twelve files), and
# 1,000 bytes for the SDK's envelope (measured: at most about 340 bytes, on 2026-07-28).
FRONTMATTER_CEILING = 1_200
ESCAPES = 1.05
ENVELOPE = 1_000
MAIN_READ_CEILING = int((CORE_CEILING + FRONTMATTER_CEILING) * ESCAPES) + ENVELOPE
REFERENCE_READ_CEILING = int(TOPIC_CEILING * ESCAPES) + ENVELOPE

MODERN = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
          "io.modelcontextprotocol/clientInfo": {"name": "test", "version": "0"},
          "io.modelcontextprotocol/clientCapabilities": {}}
REVISIONS = ["2025-06-18", "2025-11-25", "2026-07-28"]


def packaged(topic: str) -> bytes:
    return files("tensorquill").joinpath("guide", f"{topic}.md").read_bytes()


def frontmatter_of(served: bytes) -> dict:
    """The fields of the main file's frontmatter, once its bytes are shown to be a frontmatter block, then the packaged
    `core.md` unchanged."""
    import yaml

    core = packaged("core")
    assert served.endswith(core)
    head = served[:len(served) - len(core)]
    assert head.startswith(b"---\n") and head.endswith(b"\n---\n") and len(head) <= FRONTMATTER_CEILING, head[:200]
    return yaml.safe_load(head[4:-4].decode("utf-8"))


def expected_bytes(uri: str, main: bytes) -> bytes:
    return main if uri == MAIN else packaged(REFERENCES[uri])


def _with_the_sdks_skills_client(cwd: Path) -> dict:
    """The skill seen through `mcp.Client` with `SkillsClientExtension`, in its default mode, over a child process's
    standard input and output, under `anyio.run` in a thread of its own (as `test_mcp_sdk_client.py` does)."""
    needs_mcp()
    from concurrent.futures import ThreadPoolExecutor

    import anyio
    from mcp import Client as SdkClient, StdioServerParameters
    from mcp.extensions.skills.client import SkillsClientExtension

    server = StdioServerParameters(command=sys.executable, args=["-m", "tensorquill.mcp_server", str(CAPTURE)],
                                   env=child_env(), cwd=str(cwd))

    async def session() -> dict:
        seen: dict = {}
        async with SdkClient(server, extensions=[SkillsClientExtension()]) as client:
            seen["version"] = client.protocol_version
            seen["capabilities"] = client.server_capabilities.model_dump(by_alias=True, mode="json", exclude_none=True)
            skills = client.extension(SkillsClientExtension)
            listed = await skills.list_skills()
            seen["skills"] = listed.skills
            seen["got"] = (await skills.get_skill(MAIN)).skill
            [skill] = listed.skills
            seen["files"] = {}
            for resource in skill.resources:
                seen["files"][resource.uri] = (await skills.read_file(skill, resource.uri)).content
            seen["read"] = {}
            for resource in skill.resources:
                result = await client.read_resource(resource.uri)
                seen["read"][resource.uri] = [(item.uri, item.mime_type, getattr(item, "text", None))
                                              for item in result.contents]
        return seen

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(anyio.run, session).result()


def test_the_sdks_skills_client_finds_one_skill_whose_twelve_files_are_the_packaged_guide(tmp_path):
    seen = _with_the_sdks_skills_client(tmp_path)
    assert seen["version"] == "2026-07-28"
    assert seen["capabilities"]["resources"] == {"listChanged": False, "subscribe": False}
    assert seen["capabilities"]["extensions"] == {EXTENSION: {"directoryRead": True}}
    assert set(seen["capabilities"]) == {"tools", "resources", "extensions"}

    [skill] = seen["skills"]
    assert skill.uri == MAIN and seen["got"] == skill
    assert sorted(resource.uri for resource in skill.resources) == sorted([MAIN, *REFERENCES])

    main = seen["files"][MAIN]
    fields = frontmatter_of(main)
    assert set(fields) == {"name", "description", "license"} and fields["name"] == SKILL and fields["license"] == "MIT"
    assert isinstance(fields["description"], str) and 1 <= len(fields["description"]) <= 1_024
    assert skill.frontmatter == fields
    for resource in skill.resources:
        body = expected_bytes(resource.uri, main)
        assert seen["files"][resource.uri] == body, resource.uri
        assert resource.digest == "sha256:" + hashlib.sha256(body).hexdigest() and resource.size == len(body)
        [(uri, mime_type, text)] = seen["read"][resource.uri]
        assert (uri, mime_type) == (resource.uri, "text/markdown") and text.encode("utf-8") == body


def _ask(client: Client, revision: str, request_id: int, method: str, params: dict | None = None) -> tuple[dict, int]:
    """One request on `revision` and its reply with the length of its line, newline included."""
    params = {**(params or {}), **({"_meta": MODERN} if revision == "2026-07-28" else {})}
    message = {"jsonrpc": "2.0", "id": request_id, "method": method, **({"params": params} if params else {})}
    client.send_line(json.dumps(message).encode())
    line = client.lines.get(timeout=client.WAIT)
    assert line is not None and line.endswith(b"\n"), line
    reply = json.loads(line)
    assert reply["id"] == request_id, reply
    return reply, len(line)


class Launched(Client):
    """A client on the server's module run by `launcher`, a `python -c` program (see `LAUNCH`)."""

    def __init__(self, launcher: str, *, cwd: Path, log: Path) -> None:
        needs_mcp()
        self.log = log.open("wb")
        self.process = subprocess.Popen([sys.executable, "-c", launcher, str(CAPTURE)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=self.log, cwd=cwd, env=child_env())
        self.lines = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.last_id = 0
        self.largest = 0


# The server's module run as `python -m` runs it; with `{before}` replaced by a line that makes `mcp_skill.attach`
# attach nothing, the same server with the skill left off.
LAUNCH = textwrap.dedent("""
    import runpy, sys
    from tensorquill import mcp_skill
    {before}
    sys.argv = ["tensorquill.mcp_server", *sys.argv[1:]]
    runpy.run_module("tensorquill.mcp_server", run_name="__main__", alter_sys=True)
""")
WITH_THE_SKILL = LAUNCH.replace("{before}", "")
WITHOUT_THE_SKILL = LAUNCH.replace("{before}", "mcp_skill.attach = lambda server: None")


def _open(revision: str, tmp_path: Path, name: str, launcher: str = WITH_THE_SKILL) -> Client:
    cwd = tmp_path / name
    cwd.mkdir()
    client = Launched(launcher, cwd=cwd, log=tmp_path / f"{name}.log")
    if revision == "2026-07-28":
        _ask(client, revision, 0, "server/discover")
    else:
        _ask(client, revision, 0, "initialize", {"protocolVersion": revision, "capabilities": {},
                                                 "clientInfo": {"name": "test", "version": "0"}})
        client.send_line(b'{"jsonrpc":"2.0","method":"notifications/initialized"}')
    return client


@pytest.mark.parametrize("revision", REVISIONS)
def test_each_file_read_on_the_wire_is_the_packaged_bytes_and_its_line_stays_under_its_ceiling(revision, tmp_path):
    client = _open(revision, tmp_path, "skill")
    try:
        listed, _ = _ask(client, revision, 1, "skills/list")
        [entry] = listed["result"]["skills"]
        assert entry["uri"] == MAIN
        got, _ = _ask(client, revision, 2, "skills/get", {"uri": MAIN})
        assert got["result"]["skill"] == entry
        resources, _ = _ask(client, revision, 3, "resources/list")
        assert sorted(item["uri"] for item in resources["result"]["resources"]) == sorted([MAIN, *REFERENCES])
        sizes = {}
        for n, resource in enumerate(entry["resources"], 4):
            reply, size = _ask(client, revision, n, "resources/read", {"uri": resource["uri"]})
            [content] = reply["result"]["contents"]
            body = content["text"].encode("utf-8")
            if resource["uri"] == MAIN:
                frontmatter_of(body)
            else:
                assert body == packaged(REFERENCES[resource["uri"]]), resource["uri"]
            assert resource["digest"] == "sha256:" + hashlib.sha256(body).hexdigest() and resource["size"] == len(body)
            sizes[resource["uri"]] = size
        assert sizes[MAIN] <= MAIN_READ_CEILING, sizes[MAIN]
        assert max(sizes[uri] for uri in REFERENCES) <= REFERENCE_READ_CEILING, sizes
        print(revision, json.dumps(sizes))
        assert client.close() == 0
    finally:
        client.kill()


@pytest.mark.parametrize("revision", REVISIONS)
def test_the_tool_list_and_a_guide_answer_are_byte_equal_with_and_without_the_skill(revision, tmp_path):
    lines = {}
    for name, launcher in (("with", WITH_THE_SKILL), ("without", WITHOUT_THE_SKILL)):
        client = _open(revision, tmp_path, name, launcher)
        try:
            got = []
            for n, (method, params) in enumerate((("tools/list", None),
                                                  ("tools/call", {"name": "get_guide", "arguments": {}}),
                                                  ("tools/call", {"name": "get_guide", "arguments": {"topic": "core"}}),
                                                  ("tools/call", {"name": "get_guide", "arguments": {"topic": "kinds"}}),
                                                  ("skills/list", None)), 1):
                reply, size = _ask(client, revision, n, method, params)
                got.append(json.dumps(reply, sort_keys=True))
            lines[name] = got
            assert client.close() == 0
        finally:
            client.kill()
    assert lines["with"][:4] == lines["without"][:4]
    assert '"result"' in lines["with"][4] and '"error"' in lines["without"][4]  # the skill was attached in one only


# In a child interpreter: the server built and the skill attached, driven in process by the SDK's client; an audit
# hook, armed once a tool call has armed `_refuse_changes`, records every write, process and connection on any thread
# while the skill is listed and read.
REFUSED_CHANGES = textwrap.dedent("""
    import os, sys, tempfile
    from pathlib import Path

    EVENTS, WATCH = [], [False]
    CHANGES = ("os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.chmod", "os.chown", "os.truncate", "os.link",
               "os.symlink", "os.utime", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
               "os.kill", "os.startfile", "shutil.", "subprocess.", "socket.connect", "socket.bind", "socket.sendto",
               "socket.sendmsg", "socket.getaddrinfo", "_posixsubprocess.", "pty.")

    def hook(event, args):
        if not WATCH[0]:
            return
        if event == "open":
            mode, flags = args[1], args[2]
            writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writes:
                EVENTS.append((event, str(args[:3])[:200]))
        elif event.startswith(CHANGES):
            EVENTS.append((event, str(args)[:200]))

    sys.addaudithook(hook)

    import anyio
    from mcp.client.client import Client
    from mcp.extensions.skills.client import SkillsClientExtension
    from tensorquill import mcp_protocol, mcp_server

    async def main():
        server = mcp_server._sdk_server(mcp_server.Source(Path(sys.argv[1])))
        async with Client(server, extensions=[SkillsClientExtension()]) as client:
            await client.call_tool("get_guide", {"topic": "kinds"})
            assert mcp_protocol._GUARD, "the tool call did not arm _refuse_changes"
            skills = client.extension(SkillsClientExtension)
            WATCH[0] = True
            listed = await skills.list_skills()
            [skill] = listed.skills
            await skills.get_skill(skill.uri)
            for resource in skill.resources:
                await skills.read_file(skill, resource.uri)
                await client.read_resource(resource.uri)
            WATCH[0] = False
            print(len(skill.resources), len(EVENTS), EVENTS[:5])

    anyio.run(main)
""")


def test_no_file_is_written_no_process_started_and_no_connection_opened_while_the_skill_is_read(tmp_path):
    needs_mcp()
    done = subprocess.run([sys.executable, "-c", REFUSED_CHANGES, str(CAPTURE)], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, cwd=tmp_path, env=child_env(), timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.split(" ", 2)[:2] == [str(1 + len(REFERENCES)), "0"], done.stdout
    assert list(tmp_path.iterdir()) == []

