"""The page's empty state gives two commands that make a run (`server/ui/js/views/runs.js`): the first records the
example's toy runs on the CPU, the second serves their folder with its judge. Read from the page's script and run as
written, in a folder laid out as the page says ("from the repository's sdk folder": `examples` there is this tree's), the
store the second serves lists both runs, each judged, and the command names no file of the folder as not read. Two
flags are added to the second command: `--http-listen 127.0.0.1:0`, so the test takes no fixed port (`--ui` alone takes
127.0.0.1:50052), and `--store`, since the server makes no default store under a temporary folder (`/tmp` always, where
a test's folders are) and the user's own cache folder is not the test's to write. Needs the program, pyarrow and
Transformers (the toy Llama). On an Apple M1 Pro that other jobs shared (Dec 25, 2026) the record took 7.6 s on the
CPU and the whole test 16.6 s."""

from __future__ import annotations

import http.client
import json
import re
import shlex
import signal
import subprocess
import sys
import threading
import time

import pytest

from _judge_harness import HAS_BINARY, HAS_PYARROW, SDK, alive, serve_env, servers_under
from tensorquill import evidence as ev

RUNS_JS = SDK.parent / "server" / "ui" / "js" / "views" / "runs.js"
NOT_READ = "python -m tensorquill serve: the records folder's file "


def page_commands() -> list[tuple[str, list[str]]]:
    """The page's `command(label, text)` calls, as (label, the text split as a shell splits it)."""
    found = re.findall(r'command\("([^"]*)",\s*"([^"]*)"\)', RUNS_JS.read_text(encoding="utf-8"))
    return [(label, shlex.split(text)) for label, text in found]


def get(address: str, path: str) -> tuple[int, dict]:
    host, port = address.rsplit(":", 1)
    connection = http.client.HTTPConnection(host, int(port), timeout=30)
    try:
        connection.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
        connection.putheader("Host", address)
        connection.endheaders()
        response = connection.getresponse()
        return response.status, json.loads(response.read() or b"null")
    finally:
        connection.close()


def test_the_page_names_two_commands_and_the_first_is_run_from_the_sdk_folder():
    (record_label, record), (serve_label, serve) = page_commands()
    assert "from the repository's sdk folder" in record_label
    assert record[:2] == ["python", "examples/seeded_failures.py"] and (SDK / record[1]).is_file()
    assert serve[:4] == ["python", "-m", "tensorquill", "serve"] and "--records" in serve


@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")
def test_the_page_s_two_commands_give_a_served_store_that_lists_both_runs_judged(tmp_path):
    pytest.importorskip("transformers")
    (_, record), (_, serve) = page_commands()
    folder = tmp_path / "sdk"
    folder.mkdir()
    (folder / "examples").symlink_to(SDK / "examples", target_is_directory=True)
    env = serve_env(tmp_path, HF_HOME=str(tmp_path / "hf"))
    started = time.monotonic()
    done = subprocess.run([sys.executable, *record[1:]], cwd=folder, env=env, capture_output=True, text=True,
                          timeout=600)
    seconds = time.monotonic() - started
    assert done.returncode == 0 and "All cases passed" in done.stdout, done.stdout + done.stderr
    written = sorted(path.name for path in (folder / record[record.index("--out") + 1]).iterdir())
    store = tmp_path / "store"
    command = [sys.executable, *serve[1:], "--http-listen", "127.0.0.1:0", "--store", str(store)]
    process = subprocess.Popen(command, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out: list[str] = []
    err: list[str] = []

    def keep(stream, into):
        for line in iter(stream.readline, ""):
            into.append(line.rstrip("\n"))
        stream.close()

    threads = [threading.Thread(target=keep, args=(process.stdout, out), daemon=True),
               threading.Thread(target=keep, args=(process.stderr, err), daemon=True)]
    for thread in threads:
        thread.start()
    said = lambda: "\n".join(["stdout:", *out, "stderr:", *err])  # noqa: E731
    server = None
    try:
        deadline = time.monotonic() + 60
        while not any(line.startswith("tensorquill-server http on ") for line in out):
            assert process.poll() is None and time.monotonic() < deadline, said()
            time.sleep(0.1)
        address = next(line for line in out if line.startswith("tensorquill-server http on ")).split()[-1]
        server = servers_under(process.pid)
        deadline = time.monotonic() + 60
        while (get(address, "/v1/status")[1].get("records") or {}).get("listings", 0) < 1:
            assert process.poll() is None and time.monotonic() < deadline, said()
            time.sleep(0.2)
        records = get(address, "/v1/status")[1]["records"]
        assert records["ranks"] > 0, (
            f"the page's commands gave no run: the folder the first wrote ({written}) holds no file the server reads; "
            f"records {records}\n{said()}")
        expected = {"seeded-grad_spike", "seeded-stalled_weights"}

        def judged() -> bool:
            runs = {run["run_id"] for run in get(address, "/v1/runs")[1]["runs"]}
            return runs == expected and all(
                ev.read_server_report(store / "runs" / run / "rank=0")["state"] == "current" for run in expected)

        deadline = time.monotonic() + 240
        while not judged():
            assert process.poll() is None and time.monotonic() < deadline, (
                f"the page's commands gave no run judged within 240 s: /v1/runs lists "
                f"{get(address, '/v1/runs')[1]['runs']}\n{said()}")
            time.sleep(0.5)
        time.sleep(5)  # the judge looks every 2 s: a line said at a later look is caught
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
        code = process.wait(60)
        for thread in threads:
            thread.join(5)
    assert code == 0, said()
    assert not [pid for pid in server or [] if alive(pid)], "the server outlived the command"
    assert not [line for line in err if line.startswith(NOT_READ) or "files of the records folder are not read" in line], \
        said()
    print(f"the record took {seconds:.1f} s; the folder holds {written}")
