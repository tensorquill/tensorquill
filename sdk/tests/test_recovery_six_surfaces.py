"""Recovery of a two-rank run, investigated on six surfaces: the evidence command, the report's JSON and its Markdown,
the MCP server, the real server over HTTP and the page it serves. Each surface is compared with
fixtures/recovery/expected.json, written from what the fixtures plant, and never with another surface.

The runs are the known-update rollback (fixtures/known_update/recovery_fixture.py, each rank's two sessions in
processes of their own by make_recovery.py) with what each case adds:

- late: the first session starts at 11501 with a probe every 500 of its steps, so its probe is at 12000; the second
  logs two evaluations of steps of its own choosing, 12000 and 20000, after its last step. Read through
  `serve --records`.
- hostile: the run's name, group, tags and config hold a signed URL, a private path, a script, a Markdown link and an
  80,000-character label; two watched side modules and the loss term are named with a script and a Markdown link;
  320 layers are watched. Read through `serve --records`; the page's runs listing is also read again while the
  read API fails, and once more after it answers.
- stopped: rank 0's second session writes through a subclass of the shipped file sink whose write fails from 12479;
  its rows reach `serve --listen` by DoPut with the SDK's own sender.
- delayed: the rollback as it is, sent by DoPut to the bare server with no judge, read on every surface, then judged
  by `serve` over the same store and read again.
- long-series (fixtures/known_update/long_fixture.py): 50,000 steps of one rank with an off-stride spike, read by
  the MCP server's series.
- again (a module fixture of its own): the rollback, then a third session on each rank that loads the same save and
  runs 12476 to 12482 once more; one `serve --records` runs through all three sessions.
- names (a module fixture of its own): the rollback with a signed URL or a private path in names the script gives.

Every run is made once, by the module fixture, and every wait is on a condition with a deadline.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

import pytest

from _judge_harness import BINARY, HAS_BINARY, HAS_PYARROW, SDK as HARNESS_SDK, SERVE, Served, judged, serve_env, \
    stored_rows

HERE = Path(__file__).resolve().parent
SDK = HERE.parent
SRC = SDK / "src"
FIX = HERE / "fixtures" / "known_update"
with open(HERE / "fixtures" / "recovery" / "expected.json", encoding="utf-8") as _file:
    EXPECTED = json.load(_file)
RUN = EXPECTED["run_id"]
LAST = EXPECTED["last_step"]
CASES = ("hostile", "late", "stopped", "delayed")
MORE = ("drift",)
SERVER_MARKS = (pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built"),
                pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed"))


def served(test):
    """The marks of every test here but the local sink failure check."""
    for mark in SERVER_MARKS:
        test = mark(test)
    return test


def _env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TENSORQUILL") or k == "TENSORQUILL_SERVER_BIN"}
    env.update(PYTHONPATH=str(SRC), PYTHONDONTWRITEBYTECODE="1", **extra)
    return env


def _start(*args, cwd: Path, **extra: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-B", *map(str, args)], cwd=cwd, env=_env(**extra),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _finish(process: subprocess.Popen) -> str:
    out, err = process.communicate(timeout=600)
    assert process.returncode == 0, err[-3000:]
    return out


def _until(done, what: str, timeout: float = 180.0) -> None:
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, f"no {what} within {timeout} s"
        time.sleep(0.1)


def _get(address: str, path: str) -> tuple[int, object]:
    try:
        with urlopen(f"http://{address}{path}", timeout=30) as reply:
            return reply.status, json.loads(reply.read() or b"null")
    except HTTPError as refused:
        return refused.code, refused.read().decode("utf-8", "replace")


class Streamed(Served):
    """`python -m tensorquill serve --listen 127.0.0.1:0 --store <store> --ui`, as a user starts it for a live run;
    the fixture's sessions send to `endpoint` by DoPut with the SDK's own sender."""

    def __init__(self, base: Path, store: Path) -> None:
        self.base, self.records, self.store = base, None, store
        self.reads = base / f"reads-{time.monotonic_ns()}.jsonl"
        command = [*SERVE, "serve", "--listen", "127.0.0.1:0", "--store", str(store), "--flush-seconds", "0.2",
                   "--watchdog-seconds", "0.3", "--http-listen", "127.0.0.1:0", "--judge-interval", "0.3", "--ui"]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                        env=serve_env(base, TENSORQUILL_JUDGE_READS=str(self.reads)), cwd=HARNESS_SDK)
        self.out: list[str] = []
        self.err: list[str] = []
        self.address: str | None = None
        self._started = threading.Event()
        threading.Thread(target=self._read, args=(self.process.stdout, self.out, True), daemon=True).start()
        threading.Thread(target=self._read, args=(self.process.stderr, self.err, False), daemon=True).start()
        assert self._started.wait(60) and self.address is not None, self.said()
        listening = "tensorquill-server listening on "
        self.wait_for(lambda: any(line.startswith(listening) for line in self.out), "the Flight listener", 60)
        self.endpoint = "grpc://127.0.0.1:" + next(l for l in self.out if l.startswith(listening)).rsplit(":", 1)[1]
        self.wait_for(lambda: self.intake_on(), "the judge intake to come on")


class Bare:
    """The server program alone, with no judge: Flight on loopback, the read API and the page."""

    def __init__(self, base: Path, store: Path) -> None:
        self.lines: list[str] = []
        self.process = subprocess.Popen([str(BINARY), "--listen", "127.0.0.1:0", "--store", str(store),
                                         "--http-listen", "127.0.0.1:0", "--ui"], stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, env=serve_env(base))
        threading.Thread(target=self._read, daemon=True).start()
        _until(lambda: self._said("listening on ") and self._said("http on "), "address of the bare server", 60)
        self.endpoint = "grpc://127.0.0.1:" + self._said("listening on ").rsplit(":", 1)[1]
        self.address = self._said("http on ").split()[-1]

    def _read(self) -> None:
        for line in self.process.stdout:
            self.lines.append(line.rstrip("\n"))

    def _said(self, lead: str) -> str | None:
        return next((line for line in self.lines if line.startswith("tensorquill-server " + lead)), None)

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=60)


@pytest.fixture(scope="module")
def runs(tmp_path_factory, request):
    """Every case written by the fixture's own processes, then read by every surface at one point."""
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

    root = tmp_path_factory.mktemp("recovery")
    folders = {case: root / case for case in CASES + MORE}
    for folder in folders.values():
        folder.mkdir()
    (root / "long" / "records").mkdir(parents=True)
    streamed = bare = None
    started = []
    try:
        streamed = Streamed(folders["stopped"], folders["stopped"] / "store")
        bare = Bare(folders["delayed"], folders["delayed"] / "store")
        make = FIX / "make_recovery.py"
        started = [_start(make, "hostile", folders["hostile"], cwd=root),
                   _start(make, "late", folders["late"], cwd=root),
                   _start(make, "drift", folders["drift"], cwd=root),
                   _start(make, "stopped", folders["stopped"], streamed.endpoint, cwd=root,
                          XDG_STATE_HOME=str(folders["stopped"] / "state"),
                          XDG_CACHE_HOME=str(folders["stopped"] / "cache")),
                   _start(make, "rollback", folders["delayed"], bare.endpoint, "1", cwd=root),
                   _start(FIX / "long_fixture.py", root / "long" / "records", cwd=root)]
        for process in started:
            _finish(process)
        out = {case: {"attempts": _attempts(folder)} for case, folder in folders.items()}
        with _playwright(request, sync_playwright) as playwright:
            browser = playwright.chromium.launch()
            try:
                out["delayed"].update(_delayed(folders["delayed"], bare, browser))
                out["delayed"]["attempts"] = _attempts(folders["delayed"])
                bare = None
                out["stopped"].update(_stopped(folders["stopped"], streamed, browser))
                for case in ("hostile", "late", "drift"):
                    out[case].update(_folder(case, folders[case], browser, out[case]["attempts"]))
            finally:
                browser.close()
        out["long"] = _long(root / "long")
        return out
    finally:
        for process in started:
            if process.poll() is None:
                process.kill()
                process.communicate()
        if streamed is not None:
            streamed.stop()
        if bare is not None:
            bare.stop()


def _playwright(request, sync_playwright):
    """The pytest-playwright plugin's session Playwright where the plugin is loaded, else one of this module's own: the
    plugin's stays open to the session's end once a test has asked for it, and the sync API refuses to start another
    beside it in the same thread."""
    from contextlib import nullcontext

    if request.config.pluginmanager.hasplugin("playwright"):
        return nullcontext(request.getfixturevalue("playwright"))
    return sync_playwright()


def _attempts(folder: Path) -> dict:
    found = {}
    for path in folder.glob("planted.rank*.session*.json"):
        planted = json.loads(path.read_text(encoding="utf-8"))
        found[(planted["rank"], planted["session"])] = planted["attempt"]
    return found


def _readers(folder: Path, source: Path, tag: str) -> dict:
    """The evidence command (`--rank all --guidance -o`) and the report (JSON and Markdown) of `source`."""
    out_folder = folder / f"readers-{tag}"
    out_folder.mkdir()
    cli = _start("-m", "tensorquill", source, "--rank", "all", "--guidance", "-o", out_folder / "cli.json",
                 cwd=folder)
    report = _start("-m", "tensorquill", "report", source, "-o", str(out_folder) + "/", cwd=folder)
    got = {"cli_text": _finish(cli)}
    _finish(report)
    got["cli"] = json.loads((out_folder / "cli.json").read_text(encoding="utf-8"))
    got["cli_raw"] = (out_folder / "cli.json").read_text(encoding="utf-8")
    got["report"] = json.loads((out_folder / f"{RUN}.report.json").read_text(encoding="utf-8"))
    got["report_raw"] = (out_folder / f"{RUN}.report.json").read_text(encoding="utf-8")
    got["md"] = (out_folder / f"{RUN}.report.md").read_text(encoding="utf-8")
    return got


def _http(address: str) -> dict:
    run = quote(RUN, safe="")
    paths = {"runs": "/v1/runs", "run": f"/v1/runs/{run}", "incidents": f"/v1/runs/{run}/incidents",
             "status": f"/v1/runs/{run}/status", "rank0": f"/v1/runs/{run}/ranks/0/report",
             "rank1": f"/v1/runs/{run}/ranks/1/report"}
    return {name: _get(address, path) for name, path in paths.items()}


def _look(page) -> dict:
    """What a view holds: its words, and every node a text of the run could have become."""
    return {"text": page.locator("body").inner_text(),
            "scripts": page.eval_on_selector_all("script", "els => els.map(e => e.textContent)"),
            "handlers": page.eval_on_selector_all("*", "els => els.flatMap(e => Array.from(e.attributes)"
                                                       ".filter(a => a.name.startsWith('on')).map(a => a.name))"),
            "js_links": page.eval_on_selector_all("a", "els => els.map(e => e.getAttribute('href') || '')"
                                                       ".filter(h => h.trim().toLowerCase().startsWith('javascript'))"),
            "images": page.locator('img:not(.brand > img[src="./ui/icon.svg"])').count()}


def _page(browser, address: str, words: str, incident: bool = False) -> dict:
    """The run's view once it holds `words`, and with `incident` the view of its non_finite incident."""
    from playwright.sync_api import expect

    page = browser.new_page()
    dialogs: list[str] = []
    page.on("dialog", lambda dialog: (dialogs.append(dialog.message), dialog.dismiss()))
    try:
        page.goto(f"http://{address}/#/runs/{quote(RUN, safe='')}")
        _shows(page, words)
        got = {"run": _look(page)}
        page.locator("#setup").press("Enter")
        lines = page.locator("dialog[open] ul.setup-lines li")
        expect(lines.first).to_be_visible(timeout=30_000)
        got["setup"] = lines.all_text_contents()
        got["drawer"] = _look(page)
        got["hrefs"] = page.eval_on_selector_all("a", "els => els.map(e => e.getAttribute('href') || '')")
        page.keyboard.press("Escape")
        expect(page.locator("#setup")).to_be_focused()
        got["rows"] = _incident_rows(page, got if incident else None)
        got["dialogs"] = dialogs
        return got
    finally:
        page.close()


def _shows(page, words: str, shown: bool = True) -> None:
    """Wait for the expected evidence to appear or disappear."""
    from playwright.sync_api import expect

    body = expect(page.locator("body"))
    (body.to_contain_text if shown else body.not_to_contain_text)(words, timeout=60_000)


def _interrupted(browser, address: str) -> dict:
    """The runs listing read, then read again (its clock moved on) while every read of the API fails, then again once
    it answers."""
    from playwright.sync_api import expect

    page = browser.new_page()
    dialogs: list[str] = []
    page.on("dialog", lambda dialog: (dialogs.append(dialog.message), dialog.dismiss()))
    try:
        page.clock.install()
        page.goto(f"http://{address}/")
        expect(page.locator("main")).to_contain_text(RUN, timeout=60_000)
        got = {"before": _look(page)}
        failed: list[str] = []
        page.route("**/v1/**", lambda route: (failed.append(route.request.url), route.abort()))
        page.clock.fast_forward(EXPECTED["interrupted_read"]["listing_ms"])
        _shows(page, EXPECTED["interrupted_read"]["during"])
        got["during"], got["failed"] = _look(page), list(failed)
        page.unroute("**/v1/**")
        page.clock.fast_forward(EXPECTED["interrupted_read"]["retry_ms"] * 1.25)
        _shows(page, EXPECTED["interrupted_read"]["during"], shown=False)
        got["after"], got["dialogs"] = _look(page), dialogs
        return got
    finally:
        page.close()


def _mcp(path: Path, cwd: Path, steps: tuple = (), summary: bool = False, provenance: bool = False) -> dict:
    """The MCP server over `path`: the incident list walked page by page to its end by its own continuations, the
    status of every rank, and the step context of rank 0 at each of `steps` (step, attempt)."""
    from test_mcp_server import Client

    client = Client(path, cwd=cwd, log=cwd / f"mcp-{time.monotonic_ns()}.log")
    out: dict = {"pages": [], "context": {}}
    try:
        client.initialize()
        page = client.call("list_incidents", limit=1)
        out["pages"].append(page)
        while page["pagination"]["next_call"]:
            following = page["pagination"]["next_call"]
            page = client.call(following["tool"], **following["arguments"])
            out["pages"].append(page)
        out["status"] = client.call("get_all_ranks_status")
        if summary:
            out["summary"] = client.call("get_run_summary")
        if provenance:
            out["summary_with_provenance"] = client.call("get_run_summary", include_provenance=True)
        for step, attempt in steps:
            out["context"][(step, attempt)] = client.call("get_step_context", step=step, rank=0, attempt=attempt)
    finally:
        client.process.stdin.close()
        client.process.wait(timeout=60)
    out["largest"] = client.largest
    return out


def _stored_through(store: Path, attempts) -> bool:
    """Whether each rank's stored rows of its attempt in `attempts` (rank: attempt) reach the last step."""
    return (store / "runs" / RUN).exists() and all(
        (attempt, LAST) in stored_rows(store, RUN, rank) for rank, attempt in attempts.items())


def _read_store(folder: Path, address: str, browser, words: str, tag: str) -> dict:
    store = folder / "store"
    return {"http": _http(address), "page": _page(browser, address, words), "mcp": _mcp(store / "runs" / RUN, folder),
            **_readers(folder, store / "runs" / RUN, tag)}


def _delayed(folder: Path, bare: Bare, browser) -> dict:
    """One store, four times: the first sessions' rows stored by the bare server and read before any judge ran; the
    judge over them; the second sessions' rows stored by the bare server again, beside the judge's report of the first
    attempt through the same last step, and read; the judge again, and the store read once more."""
    store = folder / "store"
    first = {rank: _attempts(folder)[(rank, 1)] for rank in (0, 1)}
    _until(lambda: _stored_through(store, first), "the first sessions' rows through the last step")
    before = _read_store(folder, bare.address, browser, EXPECTED["before_judging"]["page_verdict"], "before")
    bare.stop()
    judge = Streamed(folder, store)
    try:
        judge.wait_for(lambda: judged(store, RUN, {0: LAST, 1: LAST}), "the first attempt judged", 240)
    finally:
        judge.stop()
    bare = Bare(folder, store)
    try:
        _finish(_start(FIX / "make_recovery.py", "rollback", folder, bare.endpoint, "2", cwd=folder.parent))
        second = {rank: _attempts(folder)[(rank, 2)] for rank in (0, 1)}
        _until(lambda: _stored_through(store, second), "the second sessions' rows through the last step")
        earlier = _read_store(folder, bare.address, browser, EXPECTED["earlier_attempt"]["page_words"][1], "earlier")
    finally:
        bare.stop()
    judge = Streamed(folder, store)
    try:
        judge.wait_for(lambda: judged(store, RUN, {0: LAST, 1: LAST}), "the second attempt judged", 240)
        after = _read_store(folder, judge.address, browser, "12,480", "after")
    finally:
        judge.stop()
    return {"before": before, "earlier": earlier, "after": after}


def _stopped(folder: Path, streamed: Streamed, browser) -> dict:
    store = folder / "store"
    stop = EXPECTED["stopped"]
    streamed.wait_for(lambda: judged(store, RUN, {stop["rank"]: stop["after_step"], 1 - stop["rank"]:
                                                  stop["other_rank_last_step"]}), "both ranks judged", 240)
    got = {"http": _http(streamed.address), "page": _page(browser, streamed.address, stop["page_words"]),
           "mcp": _mcp(store / "runs" / RUN, folder), **_readers(folder, folder / "records", "records")}
    got["live"] = _live(folder, streamed, browser)
    return got


def _live(folder: Path, streamed: Streamed, browser) -> dict:
    """A run still training, its own view read, then read again (its clock moved on by one poll) while every read of
    the API fails, then again once it answers; the run's session is closed after."""
    from playwright.sync_api import expect

    want = EXPECTED["interrupted_live"]
    (folder / "live").mkdir()
    live = subprocess.Popen([sys.executable, "-B", str(FIX / "live_fixture.py"), want["run_id"], str(want["steps"])],
                            cwd=folder, env=_env(TENSORQUILL_ENDPOINT=streamed.endpoint,
                                                 TENSORQUILL_DIR=str(folder / "live"), RANK="0", WORLD_SIZE="1",
                                                 XDG_STATE_HOME=str(folder / "state"),
                                                 XDG_CACHE_HOME=str(folder / "cache")),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    page = browser.new_page()
    dialogs: list[str] = []
    page.on("dialog", lambda dialog: (dialogs.append(dialog.message), dialog.dismiss()))
    try:
        _until(lambda: any(r.get("run_id") == want["run_id"] and r.get("state") == want["state"]
                           for r in (_get(streamed.address, "/v1/runs")[1] or {}).get("runs", [])), "the live run")
        page.clock.install()
        page.goto(f"http://{streamed.address}/#/runs/{quote(want['run_id'], safe='')}")
        expect(page.locator("#checked-head")).to_be_visible(timeout=60_000)
        got = {"before": _look(page)}
        failed: list[str] = []
        page.route("**/v1/**", lambda route: (failed.append(route.request.url), route.abort()))
        page.clock.fast_forward(want["poll_ms"])
        _shows(page, want["during"])
        got["during"], got["failed"] = _look(page), list(failed)
        page.unroute("**/v1/**")
        page.clock.fast_forward(EXPECTED["interrupted_read"]["retry_ms"] * 1.25)
        _shows(page, want["during"], shown=False)
        got["after"], got["dialogs"] = _look(page), dialogs
        got["state_after"] = next(r.get("state") for r in _get(streamed.address, "/v1/runs")[1]["runs"]
                                  if r.get("run_id") == want["run_id"])
        return got
    finally:
        page.close()
        try:
            live.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            live.kill()
            live.communicate()


def _folder(case: str, folder: Path, browser, attempts: dict) -> dict:
    got = _readers(folder, folder / "records", "records")
    store = folder / "store"
    server = Served(folder, folder / "records", store, "--ui")
    try:
        server.wait_for(lambda: judged(store, RUN, {0: LAST, 1: LAST}), "both ranks judged", 240)
        got["http"] = _http(server.address)
        got["page"] = _page(browser, server.address, "12,480", incident=True)
        if case == "hostile":
            got["interrupted"] = _interrupted(browser, server.address)
            got["manifest_bytes"] = (folder / "records" / f"{RUN}.run.json").stat().st_size
            got["manifest_capture"] = json.loads((folder / "records" / f"{RUN}.run.json").read_text(
                encoding="utf-8"))["capture"]
        got["mcp"] = _mcp(store / "runs" / RUN, folder, tuple(
            (EXPECTED["late"]["probe_from_step"], attempts[(0, session)]) for session in (1, 2)),
            summary=case in (*MORE, "names"), provenance=case == "drift")
    finally:
        server.stop()
    return got


def _long(folder: Path) -> dict:
    from test_mcp_server import Client

    path = folder / "records" / f"{EXPECTED['long']['run_id']}.rank0.jsonl"
    out: dict = {"readers": _long_readers(folder, path), "http": _long_http(folder)}
    client = Client(path, cwd=folder, log=folder / "mcp.log")
    try:
        client.initialize()
        for points in EXPECTED["long"]["points"]:
            out[points] = client.call("get_series", name="loss", rank=0, max_points=points)
        spike = EXPECTED["long"]["spike"][0]
        out["lookup"] = client.call("get_series", name="loss", rank=0, start=spike - 3, end=spike + 3)
    finally:
        client.process.stdin.close()
        client.process.wait(timeout=60)
    out["largest"] = client.largest
    return out


def _long_readers(folder: Path, path: Path) -> dict:
    """The evidence command and the report of the long series' records file."""
    out_folder = folder / "readers"
    out_folder.mkdir()
    cli = _start("-m", "tensorquill", path, "--guidance", "-o", out_folder / "cli.json", cwd=folder)
    report = _start("-m", "tensorquill", "report", path, "-o", str(out_folder) + "/", cwd=folder)
    _finish(cli)
    _finish(report)
    run = EXPECTED["long"]["run_id"]
    return {"cli": json.loads((out_folder / "cli.json").read_text(encoding="utf-8")),
            "report": json.loads((out_folder / f"{run}.report.json").read_text(encoding="utf-8"))}


def _stored_step(address: str, path: str):
    status, body = _get(address, path)
    return ((body if status == 200 and isinstance(body, dict) else {}).get("stored_through") or {}).get("step")


def _long_http(folder: Path) -> dict:
    """The server program over the long series' records folder: the loss as one series of at most the expected points,
    and every stored row walked page by page by its own continuations."""
    run, want = quote(EXPECTED["long"]["run_id"], safe=""), EXPECTED["retention"]
    lines: list[str] = []
    process = subprocess.Popen([str(BINARY), "--records", str(folder / "records"), "--store", str(folder / "store"),
                                "--flush-seconds", "0.2", "--http-listen", "127.0.0.1:0"], stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, text=True, env=serve_env(folder))
    threading.Thread(target=lambda: [lines.append(line.rstrip("\n")) for line in process.stdout], daemon=True).start()
    try:
        _until(lambda: any(line.startswith("tensorquill-server http on ") for line in lines), "the long series' server")
        address = next(line for line in lines if line.startswith("tensorquill-server http on ")).split()[-1]
        series = f"/v1/runs/{run}/ranks/0/series?kind=scalar&name=loss&points={want['http_series_points']}"
        _until(lambda: _stored_step(address, series) == EXPECTED["long"]["last_step"], "the long series stored")
        out = {"series": _get(address, series), "pages": []}
        token = ""
        while True:
            status, page = _get(address, f"/v1/runs/{run}/ranks/0/rows?columns=step&page_size="
                                         f"{want['http_rows_page_size']}" + (f"&page_token={token}" if token else ""))
            out["pages"].append((status, page))
            token = page.get("next_page_token") if status == 200 else None
            if not token:
                return out
    finally:
        process.terminate()
        process.wait(timeout=60)


def _ordinal(got: dict, rank: int, attempt) -> int | None:
    """Which session of `rank` took `attempt` as its number: 1 or 2 (None for neither)."""
    return next((session for (r, session), number in got["attempts"].items() if r == rank and number == attempt), None)


def _view(runs: dict, case: str) -> dict:
    """What every surface said of a case at its one point: the delayed case once judged."""
    return {**runs[case]["after"], "attempts": runs[case]["attempts"]} if case == "delayed" else runs[case]


def _want(case: str, grouped: bool = False) -> list:
    """The planted findings as [kind, rank, attempt, step]. `grouped`: a surface that lists one entry for the ranks
    that show a kind at a step gives the attempt of the lowest of them alone (None for the others)."""
    findings = EXPECTED["findings"][case]
    out = []
    for kind, rank, attempt, step in findings:
        lowest = min(r for k, r, _, s in findings if (k, s) == (kind, step))
        out.append([kind, rank, attempt if not grouped or rank == lowest else None, step])
    return sorted(out)


def _ranks_of(text) -> list[int]:
    """The ranks of an MCP incident's `on_ranks` ("0-1", "0,2", "3")."""
    out = []
    for part in str(text).split(","):
        low, _, high = part.partition("-")
        out += range(int(low), int(high or low) + 1)
    return out


def _page_rows(got: dict, rows: dict) -> list:
    return sorted([i["kind"], i["rank"], _ordinal(got, i["rank"], i["attempt"]), i["step"]] for i in rows.values())


def _found(got: dict, surface: str) -> list:
    if surface == "cli":
        found = []
        for group in got["cli"]["incident_groups"]:
            incident = group["incident"]
            attempt = incident.get("attempt", incident.get("batch", {}).get("attempt"))
            if attempt is None and incident.get("changes"):
                attempt = incident["changes"][0]["attempt"]
            found += [[incident["kind"], rank, _ordinal(got, rank, attempt) if rank == group["incident_rank"] else None,
                       group["step"]] for rank in group["ranks"]]
        return sorted(found)
    if surface == "report":
        return sorted([i["kind"], rank, _ordinal(got, rank, i["attempt"]) if rank == i["rank"] else None, i["step"]]
                      for i in got["report"]["incidents"] for rank in i["guidance"]["location"]["ranks"])
    if surface == "http":
        return sorted([i["kind"], rank, _ordinal(got, rank, i["attempt"]), i["step"]]
                      for rank in (0, 1) for i in got["http"][f"rank{rank}"][1]["incidents"])
    return sorted([i["kind"], rank, i["step"]] for page in got["mcp"]["pages"] for i in page["incidents"]
                  for rank in _ranks_of(i["on_ranks"]))


PLANTED = {"hostile": "rollback", "late": "rollback", "delayed": "rollback", "stopped": "stopped"}


def test_a_failed_sink_preserves_the_resumed_prefix_without_the_later_loss(tmp_path):
    from tensorquill import evidence

    records = tmp_path / "records"
    records.mkdir()
    for session in (1, 2):
        _finish(_start(FIX / "recovery_fixture.py", "stopped", session, tmp_path / f"planted.rank0.session{session}.json",
                       cwd=tmp_path, RANK="0", LOCAL_RANK="0", WORLD_SIZE="2", TENSORQUILL_DIR=str(records)))
    attempts = _attempts(tmp_path)
    stop = EXPECTED["stopped"]
    current = attempts[(stop["rank"], stop["attempt"])]
    rows = evidence.load_records(records / f"{RUN}.rank0.jsonl", all_attempts=True)
    assert rows[-1]["step"] == stop["after_step"]
    previous = attempts[(stop["rank"], 1)]
    start, resume = (EXPECTED["attempt_rows"][session]["first_step"] for session in ("1", "2"))
    assert [(r["attempt"], r["step"]) for r in evidence.resolve_attempts(rows)] == [
        (previous if step < resume else current, step) for step in range(start, stop["after_step"] + 1)
    ]
    assert [(i["kind"], i["step"]) for i in evidence.build_evidence(rows)["incidents"]] == [
        (kind, step) for kind, rank, _, step in EXPECTED["findings"]["stopped"] if rank == stop["rank"]
    ]


# The findings of every case on every surface: each with its rank, attempt and step, and nothing else. The delayed
# case is read once judged, and its earlier attempt reached the same last step as the later one.

@served
@pytest.mark.parametrize("surface", ["cli", "report", "mcp", "http", "page"])
@pytest.mark.parametrize("case", CASES)
def test_the_planted_findings_on_every_surface(runs, case, surface):
    got, planted = _view(runs, case), PLANTED[case]
    if surface in ("cli", "report"):
        assert _found(got, surface) == _want(planted, grouped=True)
    elif surface == "http":
        assert _found(got, surface) == _want(planted)
    elif surface == "mcp":
        assert _found(got, surface) == sorted([k, r, s] for k, r, _, s in EXPECTED["findings"][planted])
        assert [len(page["incidents"]) for page in got["mcp"]["pages"]] == [1] * len(got["mcp"]["pages"])
        assert got["mcp"]["pages"][-1]["pagination"]["next_call"] is None
    else:
        assert len(got["page"]["rows"]) == len(EXPECTED["findings"][planted])
        assert _page_rows(got, got["page"]["rows"]) == _want(planted)


@served
def test_the_store_holds_both_attempts_through_the_same_last_step_once_judged(runs):
    got = _view(runs, "delayed")
    rows = {(a["rank"], _ordinal(got, a["rank"], a["attempt"])): a for a in got["report"]["attempts"]}
    for rank in (0, 1):
        for ordinal, want in EXPECTED["attempt_rows"].items():
            assert {key: rows[(rank, int(ordinal))].get(key) for key in want} == want, (rank, ordinal)


# A store no judge has read: every surface says so and none reads it as clean.

@served
@pytest.mark.parametrize("surface", ["cli", "report", "mcp", "http", "page"])
def test_a_store_no_judge_has_read_claims_nothing(runs, surface):
    before, want = runs["delayed"]["before"], EXPECTED["before_judging"]
    if surface == "cli":
        assert want["cli"] in before["cli_text"] and before["cli"]["incident_groups"] == []
    elif surface == "report":
        assert before["report"]["incidents"] == []
        assert before["report"]["scope"]["ranks_stale_or_unjudged"] == want["report_ranks_unjudged"]
        assert f'"why": "{want["report_freshness_why"]}"' in json.dumps(before["report"])
    elif surface == "mcp":
        assert [page["incidents"] for page in before["mcp"]["pages"]] == [[]]
        assert before["mcp"]["status"]["run_state"]["state"] == want["run_state"]
    elif surface == "http":
        assert before["http"]["status"][0] == 200
        assert before["http"]["status"][1]["run_state"]["state"] == want["run_state"]
        assert before["http"]["incidents"][1]["incidents"] == []
        assert before["http"]["rank0"][0] == 404
        assert json.loads(before["http"]["rank0"][1])["error"]["message"] == want["rank_report_refused"]
    else:
        text = before["page"]["run"]["text"]
        assert want["page_verdict"] in text and want["page_incidents"] in text and not before["page"]["rows"]


# The judge's report of the first attempt through the last step, beside the second attempt's rows through the same
# step: no surface takes it as the run's.

@served
@pytest.mark.parametrize("surface", ["cli", "report", "mcp", "http", "page"])
def test_a_report_of_the_earlier_attempt_through_the_same_step_is_not_current(runs, surface):
    earlier, want = runs["delayed"]["earlier"], EXPECTED["earlier_attempt"]
    if surface == "cli":
        assert (earlier["cli"]["judged_ranks"], earlier["cli"]["unknown_ranks"]) == ([], want["ranks"])
        assert earlier["cli"]["incident_groups"] == []
    elif surface == "report":
        attempts = runs["delayed"]["attempts"]
        assert [(s["rank"], s["state"], s["reason"]) for s in earlier["report"]["scope"]["rank_states"]] == [
            (rank, want["rank_state"], want["rank_reason"].format(first=attempts[(rank, 1)], second=attempts[(rank, 2)]))
            for rank in want["ranks"]]
        assert earlier["report"]["scope"]["ranks_stale_or_unjudged"] == want["ranks"]
        assert [(r["rank"], r["why"]) for r in earlier["report"]["progress"]["ranks"]] == [
            (rank, want["run_freshness_why"]) for rank in want["ranks"]]
        assert earlier["report"]["incidents"] == []
    elif surface == "mcp":
        assert earlier["mcp"]["status"]["run_state"]["state"] == want["run_state"]
        assert [page["incidents"] for page in earlier["mcp"]["pages"]] == [[]]
    elif surface == "http":
        assert earlier["http"]["status"][1]["run_state"]["state"] == want["run_state"]
    else:
        assert all(words in earlier["page"]["run"]["text"] for words in want["page_words"]), earlier["page"]["run"]["text"]


# A capture stopped by its sink, its rows sent by DoPut: the rank is judged on its stored steps and named stopped.

@served
@pytest.mark.parametrize("surface", ["cli", "report", "mcp", "http", "page"])
def test_the_stopped_capture_on_every_surface(runs, surface):
    got, stop = runs["stopped"], EXPECTED["stopped"]
    if surface == "cli":
        assert (got["cli"]["judged_ranks"], got["cli"]["unknown_ranks"]) == ([1 - stop["rank"]], [stop["rank"]])
        assert got["cli"]["capture_stopped"] == {str(stop["rank"]): {"reason": stop["reason"], "step": stop["after_step"]}}
        assert got["cli"]["last_step"] == {"min": stop["other_rank_last_step"], "max": stop["other_rank_last_step"]}
    elif surface == "report":
        [said] = [s for s in got["report"]["scope"]["rank_states"] if s["state"] == stop["rank_state"]]
        assert said["rank"] == stop["rank"]
        assert stop["reason"] in said["reason"] and str(stop["after_step"]) in said["reason"]
    elif surface == "mcp":
        [said] = [r for r in got["mcp"]["pages"][0]["run_state"]["reasons"] if r["code"] == stop["rank_state"]]
        assert (said["ranks"], said["reasons"], said["steps"]) == (
            [stop["rank"]], {str(stop["rank"]): stop["reason"]}, {str(stop["rank"]): stop["after_step"]})
    elif surface == "http":
        [rank] = [r for r in got["http"]["status"][1]["ranks"] if r["rank"] == stop["rank"]]
        assert rank["state"] == stop["rank_state"] and stop["reason"] in json.dumps(rank)
    else:
        assert stop["page_words"] in got["page"]["run"]["text"]


# Late data: a probe of the first attempt at 12000 and evaluations logged for steps 12000 and 20000.

@served
@pytest.mark.parametrize("surface", ["cli", "report", "mcp", "http", "page"])
def test_late_evaluations_never_move_the_last_step(runs, surface):
    got = runs["late"]
    if surface == "cli":
        assert got["cli"]["last_step"] == {"min": LAST, "max": LAST}
    elif surface == "report":
        assert max(a["last_step"] for a in got["report"]["attempts"]) == LAST
    elif surface == "mcp":
        assert got["mcp"]["status"]["last_step"] == {"min": LAST, "max": LAST}
    elif surface == "http":
        assert [got["http"][f"rank{rank}"][1]["last_step"] for rank in (0, 1)] == [LAST, LAST]
    else:
        assert f"{LAST:,}" in got["page"]["run"]["text"]


@served
def test_the_late_evaluations_are_reported_as_evaluations_of_the_second_attempt(runs):
    got, late = runs["late"], EXPECTED["late"]
    evaluations = got["report"]["checkpoints_and_evaluations"]["evaluations"]
    assert sorted((e["rank"], _ordinal(got, e["rank"], e["attempt"]), e["step"], e["names"], e["association"])
                  for e in evaluations) == [
        (rank, late["evaluation_attempt"], step, [late["evaluation_name"]], late["evaluation_association"])
        for rank in (0, 1) for step, _ in late["evaluations"]]


def _probe(answer):
    """The part of an answer that says which probe it used (the dict holding `probe_step`)."""
    if isinstance(answer, dict):
        if "probe_step" in answer:
            return answer
        answer = list(answer.values())
    for inner in answer if isinstance(answer, list) else ():
        found = _probe(inner)
        if found is not None:
            return found
    return None


@served
def test_the_probe_at_12000_is_used_for_the_first_attempt_alone(runs):
    got, late = runs["late"], EXPECTED["late"]
    first = _probe(got["mcp"]["context"][(late["probe_from_step"], got["attempts"][(0, late["probe_attempt"])])])
    assert (first["probe_step"], first["steps_before_target"]) == (
        late["probe_step"], late["probe_from_step"] - late["probe_step"])
    second = _probe(got["mcp"]["context"][(late["probe_from_step"], got["attempts"][(0, 2)])])
    assert second["probe_step"] is None


# Hostile text where a training script can pass it, 320 layers and an oversized label.

def _text(got: dict, surface: str) -> str:
    if surface == "page":
        looks = [got["page"]["run"], got["page"]["drawer"], got["page"]["incident"],
                 *(got["interrupted"][k] for k in ("before", "during", "after") if "interrupted" in got)]
        return "".join(look["text"] for look in looks)
    mcp = [got["mcp"]["pages"], got["mcp"]["status"], list(got["mcp"]["context"].values())]
    return {"cli_text": got["cli_text"], "cli_json": got["cli_raw"], "report_json": got["report_raw"],
            "report_md": got["md"], "mcp": json.dumps(mcp, ensure_ascii=False),
            "http": json.dumps(got["http"], ensure_ascii=False)}[surface]


@served
@pytest.mark.parametrize("surface", ["cli_text", "cli_json", "report_json", "report_md", "mcp", "http", "page"])
def test_no_secret_of_the_run_s_labels_on_any_surface(runs, surface):
    text, hostile = _text(runs["hostile"], surface), EXPECTED["hostile"]
    assert [secret for secret in hostile["secrets"] if secret in text] == []
    longest = max((len(m.group(0)) for m in re.finditer(f"(?:{re.escape(hostile['oversized_piece'])})+", text)), default=0)
    assert longest <= hostile["oversized_most_bytes"]


@served
def test_the_markdown_report_holds_the_run_s_text_as_text(runs):
    from markdown_it import MarkdownIt

    def walk(tokens):
        for token in tokens:
            yield token
            yield from walk(token.children or [])

    tokens = list(walk(MarkdownIt().parse(runs["hostile"]["md"])))
    assert [t.content for t in tokens if t.type in ("html_inline", "html_block")] == []
    assert [t.attrs.get("href") for t in tokens if t.type == "link_open"
            and "javascript" in str(t.attrs.get("href")).lower()] == []
    assert "<script" not in MarkdownIt().render(runs["hostile"]["md"])


@served
def test_the_page_holds_the_run_s_text_as_text_also_while_a_read_fails(runs):
    got = runs["hostile"]
    looks = {"run": got["page"]["run"], "drawer": got["page"]["drawer"], "incident": got["page"]["incident"],
             **{k: got["interrupted"][k] for k in ("before", "during", "after")}}
    for name, look in looks.items():
        assert [s for s in look["scripts"] if "alert" in s] == [], name
        assert look["handlers"] == [] and look["js_links"] == [] and look["images"] == 0, name
    assert got["page"]["dialogs"] == [] and got["interrupted"]["dialogs"] == []


@served
def test_an_interrupted_read_shows_the_last_known_state_then_the_page_recovers(runs):
    got, during = runs["hostile"]["interrupted"], EXPECTED["interrupted_read"]["during"]
    assert during not in got["before"]["text"]
    assert during in got["during"]["text"] and RUN in got["during"]["text"] and got["failed"]
    assert during not in got["after"]["text"] and RUN in got["after"]["text"]


@served
def test_320_layers_and_an_oversized_label_stay_within_the_manifest_s_bound_and_every_layer_is_read(runs):
    got, hostile = runs["hostile"], EXPECTED["hostile"]
    assert got["manifest_bytes"] <= hostile["manifest_ceiling_bytes"]
    for session in (1, 2):
        answer = got["mcp"]["context"][(EXPECTED["late"]["probe_from_step"], got["attempts"][(0, session)])]
        assert answer["layer_changes"]["layers_total"] == hostile["layers_watched"], session


@served
@pytest.mark.parametrize("case", ["hostile", "late", "stopped", "long"])
def test_every_mcp_line_is_within_the_wire_ceiling(runs, case):
    largest = runs[case]["largest"] if case == "long" else runs[case]["mcp"]["largest"]
    assert 0 < largest <= EXPECTED["mcp_wire_ceiling_bytes"]


# The 50,000-step series.

@served
def test_the_thinned_series_keeps_the_off_stride_spike_and_its_lookup_finds_it(runs):
    got, want = runs["long"], EXPECTED["long"]
    step, value = want["spike"]
    for points in want["points"]:
        reply = got[points]
        assert reply["recorded"] == {"first_step": want["first_step"], "last_step": want["last_step"],
                                     "steps": want["steps"]}, points
        assert reply["values"]["value"][reply["steps"].index(step)] == value, points
        assert reply["over_range"]["value"]["max_step"] == step, points
        assert reply["over_range"]["value"]["min_step"] == want["first"][0], points
    lookup = got["lookup"]
    assert lookup["values"]["value"][lookup["steps"].index(step)] == value


# Two attempts on machines of their own, and a dataset named from step 12480 of the second alone. A surface that gives
# the run's setup gives the newest attempt's machine and the earlier attempt's; one that gives datasets dates the
# late one from the step that carried it; a surface that gives neither says where they are or holds none.

def _machine(hardware: dict) -> dict:
    return {"cpu_count": hardware["cpu_count"]["value"], "machine": hardware["machine"]["value"]}


@served
@pytest.mark.parametrize("surface", ["cli", "report", "md", "mcp", "http", "page"])
def test_the_machines_of_two_attempts_on_every_surface_that_gives_the_setup(runs, surface):
    got, want = runs["drift"], EXPECTED["drift"]
    newest, earlier = want["machines"][str(want["newest_session"])], want["machines"]["1"]
    if surface in ("report", "mcp"):
        summary = got["report"] if surface == "report" else got["mcp"]["summary_with_provenance"]
        hardware = summary["provenance"]["hardware"]
        assert _machine(hardware) == newest
        assert [_machine(before["hardware"]) for before in hardware["attempt_drift"]["value"]] == [earlier]
    elif surface == "http":
        status, run = got["http"]["run"]
        assert status == 200
        assert _machine(run["manifest"]["hardware"]) == newest
        assert [_machine(before["hardware"]) for before in run["manifest"]["earlier_attempts"]] == [earlier]
    elif surface == "page":
        lines = got["page"]["setup"]
        assert {f"hardware.cpu_count.value: {newest['cpu_count']}", f"hardware.machine.value: {newest['machine']}",
                want["page_earlier_start"]} <= set(lines)
        assert not any(earlier["machine"] in line for line in lines)
    else:
        text = got["cli_raw"] if surface == "cli" else got["md"]
        assert not any(machine["machine"] in text for machine in (newest, earlier))
        if surface == "md":
            setup = got["md"].split("## 2. ", 1)[1].split("\n## ", 1)[0]
            assert setup.rstrip().endswith("more entries are in the JSON")


@served
@pytest.mark.parametrize("surface", ["cli", "report", "md", "mcp", "http", "page"])
def test_a_dataset_named_late_is_dated_from_the_step_that_carried_it(runs, surface):
    got, want = runs["drift"], EXPECTED["drift"]["dataset"]
    if surface == "mcp":
        said = got["mcp"]["summary"]["provenance"]["datasets"]
        assert {key: said.get(key) for key in EXPECTED["drift"]["not_given"]["mcp_dataset"]} == EXPECTED["drift"][
            "not_given"]["mcp_dataset"]
        assert want["name"] not in json.dumps(got["mcp"]["summary"])
    elif surface == "report":
        found = got["report"]["provenance"]["datasets"]["value"]
        assert [(d["rank"], _ordinal(got, d["rank"], d["attempt"]), d["name"]["value"], d["revision"]["value"],
                 d["origin"], d["first_observed_step"], d["last_observed_step"]) for d in found] == [
            (rank, want["session"], want["name"], want["revision"], want["origin"], want["first_step"],
             want["last_step"]) for rank in want["ranks"]]
    elif surface == "cli":
        seen = {(group["incident"]["step"], ref["ref"].get("dataset_revision")) for group in got["cli"]["incident_groups"]
                for ref in ((group.get("incident") or {}).get("batch") or {}).get("references") or ()}
        assert want["revision"] in {revision for _, revision in seen}
        assert all((revision == want["revision"]) == (step >= want["first_step"]) for step, revision in seen), seen
        assert want["name"] not in got["cli_raw"]
    else:
        text = {"md": got["md"], "http": json.dumps(got["http"]), "page": "\n".join(got["page"]["setup"])}[surface]
        assert want["name"] not in text


# Each source under its own retention limits: the report's declared layer list of the 320 layers, the Markdown's
# setup tree, and the 50,000-step series over HTTP (series points, row pages), in the evidence and in the report.

@served
def test_the_report_keeps_a_prefix_of_the_declared_layers_within_its_bounds_and_counts_the_rest(runs):
    want = EXPECTED["retention"]
    provenance = runs["hostile"]["report"]["provenance"]
    layers = provenance["capture"]["layers"]
    kept = layers["value"]
    first = want["layers_order_first"]
    assert len(kept) < want["layers_declared"] and kept[:len(first)] == first[:len(kept)]
    assert len(kept) <= want["layer_names_most"] and layers["reason_code"] == want["layers_cut_reason"]
    assert len(kept) + provenance["manifest_ledger"]["counts"][want["layers_cut_count_key"]] == want["layers_declared"]
    assert {"source": "manifest.capture.layers", "reason_code": want["layers_cut_reason"]}.items() <= next(
        o for o in provenance["omissions_and_redactions"] if o["source"] == "manifest.capture.layers").items()
    assert len(json.dumps(runs["hostile"]["manifest_capture"], ensure_ascii=False, separators=(",", ":")).encode()
               ) <= want["capture_block_bytes"]


@served
def test_the_markdown_setup_tree_keeps_its_line_budget_and_names_the_rest(runs):
    want = EXPECTED["retention"]
    setup = runs["hostile"]["md"].split("## 2. ", 1)[1].split("\n## ", 1)[0]
    items = [line for line in setup.splitlines() if line.lstrip().startswith("- ")]
    rest = [line for line in items if line.strip().endswith(want["md_rest_words"])]
    assert rest and len(items) - len(rest) == want["md_tree_lines"]
    assert re.fullmatch(r"- \d+ " + re.escape(want["md_rest_words"]), items[-1])


@served
def test_the_markdown_says_the_declared_layer_list_was_cut(runs):
    [line] = [line for line in runs["hostile"]["md"].splitlines() if line.strip().startswith("- `layers`:")]
    assert EXPECTED["retention"]["layers_cut_reason"] in line


@served
@pytest.mark.parametrize("read", ["series", "rows"])
def test_the_long_series_over_http_within_its_points_and_its_pages(runs, read):
    want, long = EXPECTED["retention"], EXPECTED["long"]
    got = runs["long"]["http"]
    if read == "series":
        status, series = got["series"]
        points = [tuple(point) for point in series["points"]]
        assert status == 200 and len(points) <= want["http_series_points"] and series["of"] == want["long_rows"]
        assert {tuple(long["spike"]), tuple(long["first"]), (long["last_step"], long["other_value"])} <= set(points)
    else:
        assert all(status == 200 for status, _ in got["pages"])
        sizes = [len(page["rows"]) for _, page in got["pages"]]
        assert max(sizes) <= want["http_rows_page_size"] and sum(sizes) == want["long_rows"]
        assert sorted(row["step"] for _, page in got["pages"] for row in page["rows"]) == list(range(want["long_rows"]))
        assert got["pages"][-1][1].get("next_page_token") is None


@served
@pytest.mark.parametrize("surface", ["cli", "report"])
def test_the_long_series_is_read_whole_by_the_evidence_and_the_report(runs, surface):
    want, long = EXPECTED["retention"], EXPECTED["long"]
    got = runs["long"]["readers"]
    if surface == "cli":
        trend = got["cli"]["gradient_trend"]
    else:
        trend = got["report"]["learning_and_numerics"]["carried"]["gradient_trend"]
        assert got["report"]["progress"]["freshness"]["judged_to_step"] == long["last_step"]
    assert (trend["points"], trend["first_step"], trend["last_step"]) == (
        want["evidence_trend_points"], long["first_step"], long["last_step"])


# A tracker run beside the training: its link (a signed URL) is never read, so no surface gives a link to it, and
# the labels it gives (a private path, a signed URL) reach every surface without their secret parts.

@served
@pytest.mark.parametrize("surface", ["cli", "report", "md", "mcp", "http", "page"])
def test_a_tracker_s_signed_link_and_private_labels_on_every_surface(runs, surface):
    got, want = runs["drift"], EXPECTED["tracker"]
    text = {"cli": lambda: got["cli_raw"], "report": lambda: got["report_raw"], "md": lambda: got["md"],
            "mcp": lambda: json.dumps([got["mcp"]["pages"], got["mcp"]["status"], got["mcp"]["summary"]]),
            "http": lambda: json.dumps(got["http"]),
            "page": lambda: json.dumps([got["page"]["run"], got["page"]["incident"], got["page"]["setup"],
                                        got["page"]["hrefs"]])}[surface]()
    assert [secret for secret in want["secrets"] if secret in text] == []
    assert want["link"] not in text
    if surface == "page":
        assert len([href for href in got["page"]["hrefs"] if want["link_host"] in href]) == want["links_to_the_tracker"]


# The interrupted read on a run's own view while the run trains: the view keeps what it last read, led by the words
# that say it is the last known, and says which read failed and when the last good one was; then it recovers.

@served
def test_an_interrupted_read_of_an_active_run_s_own_view_keeps_the_last_known_and_recovers(runs):
    got, want = runs["stopped"]["live"], EXPECTED["interrupted_live"]
    assert want["run_id"] in got["before"]["text"] and want["lead"] not in got["before"]["text"]
    assert any(f"/v1/runs/{want['run_id']}" in url for url in got["failed"])
    assert want["during"] in got["during"]["text"] and want["lead"] in got["during"]["text"]
    assert want["run_id"] in got["during"]["text"]
    assert want["during"] not in got["after"]["text"] and want["lead"] not in got["after"]["text"]
    assert got["state_after"] == want["state"]
    for look in ("before", "during", "after"):
        assert (got[look]["handlers"], got[look]["js_links"], got[look]["images"]) == ([], [], 0), look
    assert got["dialogs"] == []


# Names the script gives that hold a signed URL or a private path: each is recorded cleaned where it enters the
# capture, so no surface holds the secret.

@pytest.fixture(scope="module")
def names(tmp_path_factory, request):
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

    folder = tmp_path_factory.mktemp("names")
    _finish(_start(FIX / "make_recovery.py", "names", folder, cwd=folder))
    got = {"attempts": _attempts(folder)}
    with _playwright(request, sync_playwright) as playwright:
        browser = playwright.chromium.launch()
        try:
            got.update(_folder("names", folder, browser, got["attempts"]))
        finally:
            browser.close()
    return got


@served
@pytest.mark.parametrize("surface", ["cli_text", "cli_json", "report_json", "report_md", "mcp", "http", "page"])
def test_no_secret_in_a_name_the_script_gave_on_any_surface(names, surface):
    text = _text(names, surface)
    if surface == "page":
        text += json.dumps([names["page"]["run"], names["page"]["incident"], names["page"]["setup"],
                            names["page"]["hrefs"]], ensure_ascii=False)
    elif surface == "mcp":
        text += json.dumps(names["mcp"]["summary"], ensure_ascii=False)
    assert [secret for secret in EXPECTED["names"]["secrets"] if secret in text] == []


# Another rollback: a third session loads the same save and runs the same steps once more, so that attempts 1 and 2
# are both replaced from 12476 and attempt 3 stands. The server runs through all three sessions; attempt 2's page
# address and MCP continuation are taken while attempt 2 is the run's, and read again once attempt 3 has replaced it.

def _incident_rows(page, got=None) -> dict:
    """Open each row in its own document and read the safe fields for this exact occurrence."""
    from playwright.sync_api import expect
    from test_known_update_six_surfaces import _open_incident

    hrefs = page.locator("a.incident-row").evaluate_all("rows => rows.map(row => row.getAttribute('href'))")
    rows = {}
    for href in hrefs:
        record = rows[href] = _open_incident(page, href)
        if got is not None and record["kind"] == "non_finite":
            got["incident"] = _look(page)
        page.go_back()
        expect(page.locator("#checked-head")).to_be_visible(timeout=30_000)
    assert len(rows) == len(hrefs)
    return rows


def _answers(path: Path, cwd: Path, calls: list) -> list:
    """Each of `calls` ([tool, arguments]) answered by one MCP server over `path`: the answer, or {"error": its text}."""
    from test_mcp_server import Client

    client = Client(path, cwd=cwd, log=cwd / f"mcp-{time.monotonic_ns()}.log")
    out = []
    try:
        client.initialize()
        for tool, arguments in calls:
            result = client.result(tool, **arguments)
            text = result["content"][0]["text"]
            out.append({"error": text} if result["isError"] else json.loads(text))
    finally:
        client.process.stdin.close()
        client.process.wait(timeout=60)
    return out


@pytest.fixture(scope="module")
def again(tmp_path_factory, request):
    api = pytest.importorskip("playwright.sync_api")
    expect, sync_playwright = api.expect, api.sync_playwright

    folder = tmp_path_factory.mktemp("again")
    store, make, step = folder / "store", FIX / "make_recovery.py", EXPECTED["again"]["context_step"]
    for session in (1, 2):
        _finish(_start(make, "again", folder, "", str(session), cwd=folder))
    got: dict = {}
    with _playwright(request, sync_playwright) as playwright:
        browser = playwright.chromium.launch()
        server = Served(folder, folder / "records", store, "--ui")
        try:
            server.wait_for(lambda: judged(store, RUN, {0: LAST, 1: LAST}), "attempt 2 judged", 240)
            page = browser.new_page()
            base = f"http://{server.address}/"
            page.goto(base + f"#/runs/{RUN}")
            _shows(page, "12,480")
            got["before"] = {"rows": _incident_rows(page), "mcp": _mcp(store / "runs" / RUN, folder)}
            _finish(_start(make, "again", folder, "", "3", cwd=folder))
            got["attempts"] = attempts = _attempts(folder)
            third = {rank: attempts[(rank, 3)] for rank in (0, 1)}
            server.wait_for(lambda: _stored_through(store, third) and judged(store, RUN, {0: LAST, 1: LAST}),
                            "attempt 3 judged", 240)
            got.update(_readers(folder, folder / "records", "records"))
            got["store"] = _readers(folder, store / "runs" / RUN, "store")
            got["http"] = _http(server.address)
            [old] = [href for href, row in got["before"]["rows"].items() if row["kind"] == "non_finite"]
            page.goto(base + old)
            expect(page.locator("h1.headline")).to_have_text("No incident of this run has this identity now.", timeout=30_000)
            expect(page.locator("details.raw")).to_have_count(0)
            got["old_view"] = page.locator("main").inner_text()
            page.go_back()
            _shows(page, "12,480")
            got["rows"] = _incident_rows(page)
            assert old not in got["rows"]
            page.close()
            other = browser.new_page()
            other.goto(base + old)
            expect(other.locator("h1.headline")).to_have_text("This local selection is unavailable.")
            expect(other.locator("details.raw")).to_have_count(0)
            other.close()
            got["mcp"] = _mcp(store / "runs" / RUN, folder)
            following = got["before"]["mcp"]["pages"][0]["pagination"]["next_call"]
            got["calls"] = _answers(store / "runs" / RUN, folder, [
                [following["tool"], following["arguments"]],
                *(["get_step_context", {"step": step, "rank": 0, "attempt": attempts[(0, session)]}]
                  for session in (1, 2, 3)),
                ["get_step_context", {"step": step, "rank": 0}]])
        finally:
            server.stop()
            browser.close()
    return got


@served
def test_another_rollback_gives_each_attempt_its_position_in_the_records_report(again):
    """The records report's `attempts`: attempts 1 and 2 of each rank replaced from 12476, attempt 3 active."""
    want = EXPECTED["again"]["positions"]
    for rank in (0, 1):
        said = [a for a in again["report"]["attempts"] if a["rank"] == rank]
        assert [(_ordinal(again, rank, a["attempt"]), {key: a.get(key) for key in want["1"]}) for a in said] == [
            (int(session), position) for session, position in want.items()], rank


@served
def test_another_rollback_gives_each_attempt_its_position_in_the_markdown(again):
    want = EXPECTED["again"]["positions"]
    for rank in (0, 1):
        for session, position in want.items():
            [line] = [line for line in again["md"].splitlines() if line.startswith(
                f"- **Rank** `{rank}`, **attempt** `{again['attempts'][(rank, int(session))]}`:")]
            assert f"steps `{position['first_step']}` to `{position['last_step']}`" in line, line
            replaced = (f"superseded from step `{position['superseded_from_step']}`, "
                        f"`{position['superseded_rows']}` rows rolled back")
            assert (replaced in line, "superseded" in line) == ((position["status"] != "active",) * 2), line


@served
def test_another_rollback_s_step_context_answers_for_the_attempt_asked(again):
    """MCP `get_step_context` at 12480 of rank 0 for attempts 1, 2 and 3, then with no attempt: each answer is of the
    attempt asked (attempt 3 for none), and names where a later attempt replaced it."""
    want = EXPECTED["again"]["positions"]
    for session, answer in zip(("1", "2", "3", "3"), again["calls"][1:]):
        location = answer["location"]
        assert location["attempt"] == again["attempts"][(0, int(session))], answer
        assert location.get("superseded_from_step") == want[session]["superseded_from_step"], location
        assert location.get("rolled_back", False) == (want[session]["superseded_from_step"] is not None), location


@served
def test_another_rollback_s_stored_report_lays_out_three_attempts_and_names_what_it_does_not_hold(again):
    report, want = again["store"]["report"], EXPECTED["again"]
    for rank in (0, 1):
        said = [a for a in report["attempts"] if a["rank"] == rank]
        assert [(_ordinal(again, rank, a["attempt"]), {key: a.get(key) for key in ("first_step", "last_step")})
                for a in said] == [(int(session), rows) for session, rows in want["stored_rows"].items()], rank
        assert [key for a in said for key in a if key in ("status", "superseded_from_step")] == []
    assert [(item["field"], item["reason"]) for item in report["source_limitations"]
            if item["field"] == want["store_limitation"]["field"]] == [tuple(want["store_limitation"].values())]


@served
@pytest.mark.parametrize("surface", ["cli", "report", "mcp", "http", "page"])
def test_another_rollback_s_findings_on_every_surface(again, surface):
    """Attempt 3's non_finite at 12480 on rank 0 (attempt 2's at that step was rolled back with it). Attempt 3 draws
    attempt 2's batches, the run's history it resumes against, so its resume matches; attempt 2's resume at 12476,
    against attempt 1's history, stays a finding of attempt 2 on both ranks. MCP's list names the attempt of the
    non_finite incident's batch, and each row of the page its attempt in the opened finding: each is read."""
    if surface in ("cli", "report"):
        assert _found(again, surface) == _want("again", grouped=True)
    elif surface == "http":
        assert _found(again, surface) == _want("again")
    elif surface == "mcp":
        assert _found(again, surface) == sorted([k, r, s] for k, r, _, s in EXPECTED["findings"]["again"])
        batches = [[i["kind"], rank, _ordinal(again, rank, i["batch"]["attempt"]), i["step"]]
                   for page in again["mcp"]["pages"] for i in page["incidents"] if i["kind"] == "non_finite"
                   for rank in _ranks_of(i["on_ranks"])]
        assert batches == [want for want in _want("again") if want[0] == "non_finite"]
    else:
        assert len(again["rows"]) == len(EXPECTED["findings"]["again"])
        assert _page_rows(again, again["rows"]) == _want("again")


def _started(attempt: int) -> str:
    """An attempt that is a start time in ms, as the page says it (logic/ranks.js attemptWords)."""
    return "the attempt started " + datetime.fromtimestamp(attempt / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M:%S") + " UTC"


@served
def test_a_page_address_taken_for_the_second_attempt_never_opens_the_third_s(again):
    """The page's address of attempt 2's non_finite incident, taken while attempt 2 was the run's, opened once attempt
    3 replaced it: it says attempt 2's finding was replaced and opens no incident in its place, never attempt 3's."""
    second, third = again["attempts"][(0, 2)], again["attempts"][(0, 3)]
    assert _page_rows(again, again["before"]["rows"]) == _want("rollback")
    assert _page_rows(again, again["rows"]) == _want("again")
    assert f"It named a finding of {_started(second)}, which was replaced" in again["old_view"], again["old_view"]
    assert f"now belongs to {_started(third)}" in again["old_view"], again["old_view"]


@served
def test_an_mcp_continuation_taken_for_the_second_attempt_answers_for_it(again):
    """The MCP continuation of attempt 2's incident list, taken while attempt 2 was the run's and called once attempt
    3 replaced it: it refuses, says the list changed, or answers for attempt 2. Only an answer that says the list
    changed may give an incident of another attempt: one that does not say so gives no incident whose batch names an
    attempt other than 2."""
    second, answer = again["attempts"][(0, 2)], again["calls"][0]
    assert "error" in answer or answer["pagination"].get("snapshot_changed_since_cursor") is True or all(
        incident.get("batch", {}).get("attempt") in (None, second) for incident in answer["incidents"]), answer
