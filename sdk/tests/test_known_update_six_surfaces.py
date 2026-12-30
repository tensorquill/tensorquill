"""A known update of a two-rank run, investigated on six surfaces: the evidence command, the report's JSON and its
Markdown, the MCP server, the real server over HTTP and the page it serves. Each surface is compared with
fixtures/known_update/expected.json, written from what the fixture's plain training loop plants, and never with
another surface.

The fixture (fixtures/known_update/make_fixture.py) runs each rank's two sessions in processes of their own: the first
steps from 12470 and saves after 12475, the second loads that save and steps from 12476 again. The cases: a clean
control; a rollback whose second session draws other batches and records a training loss that is not finite at 12480
while it logs a finite 1.842; the same with one microbatch of that step recorded without its reference; the same with
each rank's second session written to a file whose name sorts before the first's; rank 1 withheld; and the optional
`blocks.23.mlp` left out of the watched layers.

Each case's rows reach the real server by the route the expected file names (`routes`). The clean control, the
rollback and the withheld rank go as a live run's rows go: `python -m tensorquill serve --listen` runs with the judge
and the page, and the sessions send to it by DoPut with the SDK's own sender (`TENSORQUILL_ENDPOINT`). The server reads
a folder's `<run_id>.rank<N>.jsonl` files alone, so the case whose second sessions wrote files of their own reaches it
in two passes of its folder reader over one store, each rank's second session first under the rank file's name, then
its first, and the judge after both; the other two cases go through `serve --records`. Every surface that says what was
checked is held against the state of each kind that the plant and the kinds' documented needs give (`kinds`,
`kind_states`), and every surface that shows an incident's class, timing, guidance or next check against the plant. The clean control and the rollback are also trained by
Lightning (`TensorQuillCallback`), each rank's sessions in processes of their own, and compared with the same file.

Every surface reads one point: the records once every session has ended, and the store once it holds every session's
attempt and the judge's report of every recorded rank is current through the last step for the later attempt; HTTP,
the page and MCP read the store then, while the server runs. The server's status names a rank that never wrote only
after the watchdog's time (its `--silent-seconds`, short here); the test waits for that, with a deadline, and checks that no
status before it claims the rank healthy.
"""

from __future__ import annotations

import json
from collections import Counter
import os
import re
import subprocess
import sys
import threading
import time
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import unquote

import pytest

from _judge_harness import BINARY, HAS_BINARY, HAS_PYARROW, SDK as HARNESS_SDK, SERVE, Served, serve_env

HERE = Path(__file__).resolve().parent
SDK = HERE.parent
FIX = HERE / "fixtures" / "known_update"
SRC = SDK / "src"
with open(FIX / "expected.json", encoding="utf-8") as _f:
    EXPECTED = json.load(_f)
RUN = EXPECTED["run_id"]
LAST = EXPECTED["last_step"]
BAD = EXPECTED["bad_step"]
LAYER = EXPECTED["optional_layer"]
CASES = list(EXPECTED["cases"])
FAILING = [case for case in CASES if EXPECTED["cases"][case]["incidents"]]
TWIN = ["clean", "rollback"]
WATCHDOG = ("--silent-seconds", "1", "--silent-factor", "0")

SERVER_MARKS = (pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built"),
                pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed"))


def served(test):
    """The marks of every test here but the Lightning twin's and the local rollback checks,
    which need no server program."""
    for mark in SERVER_MARKS:
        test = mark(test)
    return test


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TENSORQUILL") or k == "TENSORQUILL_SERVER_BIN"}
    env.update(PYTHONPATH=str(SRC), PYTHONDONTWRITEBYTECODE="1")
    return env


def _start(*args: str, cwd: Path, env: dict | None = None) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-B", *args], cwd=cwd, env={**_env(), **(env or {})},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


class Streamed(Served):
    """`python -m tensorquill serve --listen 127.0.0.1:0 --store <store>`, as a user starts it for a live run: the
    program listens for Flight on loopback, the judge runs beside it and `--ui` serves the page. The fixture's
    sessions send to `endpoint` by DoPut with the SDK's own sender (`TENSORQUILL_ENDPOINT`)."""

    def __init__(self, base: Path, store: Path, *extra: str) -> None:
        self.base, self.records, self.store = base, None, store
        self.reads = base / f"reads-{time.monotonic_ns()}.jsonl"
        command = [*SERVE, "serve", "--listen", "127.0.0.1:0", "--store", str(store), "--flush-seconds", "0.2",
                   "--watchdog-seconds", "0.3", "--http-listen", "127.0.0.1:0", "--judge-interval", "0.3", *extra]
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


def _finish(process: subprocess.Popen) -> str:
    out, err = process.communicate(timeout=300)
    assert process.returncode == 0, err[-3000:]
    return out


@pytest.fixture(scope="module")
def cases(tmp_path_factory, request):
    """Each case written by the fixture's own processes, then read by every surface at one point."""
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

    root = tmp_path_factory.mktemp("known-update")
    folders = {case: root / case for case in CASES}
    streamed: dict = {}
    try:
        for case, folder in folders.items():
            if EXPECTED["routes"][case] == "sender":
                folder.mkdir()
                streamed[case] = Streamed(folder, folder / "store", "--ui", *WATCHDOG)
        _generate(root, folders, streamed)
        return _read_cases(folders, streamed, lambda: _playwright(request, sync_playwright))
    finally:
        for server in streamed.values():
            server.stop()


def _playwright(request, sync_playwright):
    """The pytest-playwright plugin's session Playwright where the plugin is loaded, else one of this module's own: the
    plugin's stays open to the session's end once a test has asked for it, and the sync API refuses to start another
    beside it in the same thread."""
    from contextlib import nullcontext

    if request.config.pluginmanager.hasplugin("playwright"):
        return nullcontext(request.getfixturevalue("playwright"))
    return sync_playwright()


def _generate(root: Path, folders: dict, streamed: dict) -> None:
    """Every case's sessions, those of a streamed case with its server's endpoint as TENSORQUILL_ENDPOINT and the
    server's state folder (where its sender token is), all started at once; on a failure the others are stopped."""
    processes = []
    try:
        for case, folder in folders.items():
            env = {} if case not in streamed else {
                "TENSORQUILL_ENDPOINT": streamed[case].endpoint, "XDG_STATE_HOME": str(folder / "state"),
                "XDG_CACHE_HOME": str(folder / "cache")}
            processes.append(_start(str(FIX / "make_fixture.py"), case, str(folder), cwd=root, env=env))
        for process in processes:
            _finish(process)
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.communicate()


def _read_cases(folders: dict, streamed: dict, sync_playwright) -> dict:
    out = {}
    for case, folder in folders.items():
        attempts = {}
        for path in folder.glob("planted.rank*.session*.json"):
            planted = json.loads(path.read_text(encoding="utf-8"))
            attempts[(planted["rank"], planted["session"])] = planted["attempt"]
        records = folder / "records"
        cli = _start("-m", "tensorquill", str(records), "--rank", "all", "--guidance", "-o", str(folder / "cli.json"),
                     cwd=folder)
        report = _start("-m", "tensorquill", "report", str(records), "-o", str(folder) + "/", cwd=folder)
        out[case] = {"attempts": attempts, "cli_text": _finish(cli)}
        _finish(report)
        out[case]["cli"] = json.loads((folder / "cli.json").read_text(encoding="utf-8"))
        out[case]["report"] = json.loads((folder / f"{RUN}.report.json").read_text(encoding="utf-8"))
        out[case]["md"] = (folder / f"{RUN}.report.md").read_text(encoding="utf-8")
        out[case]["records"] = _records(records, EXPECTED["cases"][case]["ranks_recorded"])
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            for case, folder in folders.items():
                out[case].update(_served(case, folder, browser, out[case]["attempts"], streamed.get(case)))
        finally:
            browser.close()
    return out


def _records(records: Path, ranks) -> dict:
    """Each rank's records of the run, in the order written."""
    return {rank: [json.loads(line) for line in (records / f"{RUN}.rank{rank}.jsonl").read_text(encoding="utf-8")
                   .splitlines()] for rank in ranks}


@pytest.fixture(scope="module")
def twin(tmp_path_factory):
    """The clean control and the rollback trained by Lightning (`make_fixture.py <case> <out> lightning`), each rank's
    sessions in processes of their own, read by the evidence command and the report, beside the plain loop's records
    of the same cases, written again here so that no server program is needed."""
    root = tmp_path_factory.mktemp("known-update-lightning")
    folders = {case: root / case for case in TWIN}
    plain = {case: root / f"plain-{case}" for case in TWIN}
    runs = [(case, folder, ["lightning"]) for case, folder in folders.items()] + [
        (case, folder, []) for case, folder in plain.items()]
    processes = []
    try:
        for case, folder, loop in runs:
            processes.append(_start(str(FIX / "make_fixture.py"), case, str(folder), *loop, cwd=root))
        for process in processes:
            _finish(process)
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=60)
    out = {}
    for case, folder in folders.items():
        attempts = {}
        for path in folder.glob("planted.rank*.session*.json"):
            planted = json.loads(path.read_text(encoding="utf-8"))
            attempts[(planted["rank"], planted["session"])] = planted["attempt"]
        records = folder / "records"
        cli = _start("-m", "tensorquill", str(records), "--rank", "all", "--guidance", "-o", str(folder / "cli.json"),
                     cwd=folder)
        report = _start("-m", "tensorquill", "report", str(records), "-o", str(folder) + "/", cwd=folder)
        out[case] = {"attempts": attempts, "cli_text": _finish(cli)}
        _finish(report)
        out[case]["cli"] = json.loads((folder / "cli.json").read_text(encoding="utf-8"))
        out[case]["report"] = json.loads((folder / f"{RUN}.report.json").read_text(encoding="utf-8"))
        out[case]["records"] = _records(records, EXPECTED["cases"][case]["ranks_recorded"])
        out[case]["manifest"] = json.loads((records / f"{RUN}.run.json").read_text(encoding="utf-8"))
        out[case]["loop"] = "lightning"
        out[case]["plain_records"] = _records(plain[case] / "records", EXPECTED["cases"][case]["ranks_recorded"])
    return out


def _served(case: str, folder: Path, browser, attempts: dict, streamed=None) -> dict:
    """The store the real server keeps of the case's records, read over HTTP, on the page it serves and (later) by
    MCP, at one settled point: every recorded rank's store holds each of its sessions' attempts, the judge's report is
    current through the last step for the later attempt, and the watchdog has had its time. The rows reach the server
    by the case's route (`routes`): DoPut from the sessions' own sender (already sent while they ran), the folder
    reader (`serve --records`), or two passes of the bare program's folder reader with the judge after both. At the
    deadline the surfaces are read as they stand, and `not_arrived` says what did not arrive."""
    from tensorquill.evidence_records import stored_attempt_order
    from tensorquill.evidence_status import read_server_report

    want = EXPECTED["cases"][case]
    store = folder / "store"
    records = folder / "records"
    if EXPECTED["routes"][case] == "folder_two_passes":
        for number in (1, 2):
            records = folder / "served" / f"pass{number}"
            _folder_pass(folder, records, store, want["ranks_recorded"], number)
    served = streamed or Served(folder, records, store, "--ui", *WATCHDOG)
    got: dict = {"statuses": []}
    if case == "order":
        got["passes"] = folder / "served"

    def missing() -> list[str]:
        """What has not arrived, rank by rank: the attempts the plant wrote and the store does not hold, and a
        judge's report that is not current through the last step for the later attempt."""
        said = []
        for rank in want["ranks_recorded"]:
            planted = [attempts[(rank, 1)], attempts[(rank, 2)]]
            held = stored_attempt_order(store / "runs" / RUN / f"rank={rank}")[0] or []
            if sorted(held) != sorted(planted):
                said.append(f"rank {rank}: the store holds attempts {held}, the plant wrote {planted}")
            look = read_server_report(store / "runs" / RUN / f"rank={rank}")
            report = look["report"] or {}
            if (look["state"], report.get("attempt"), report.get("last_step")) != ("current", planted[1], LAST):
                said.append(f"rank {rank}: the judge's report is {look['state']} for attempt {report.get('attempt')} "
                            f"through {report.get('last_step')}, not current for attempt {planted[1]} through {LAST}")
        return said

    try:
        deadline = time.monotonic() + 90

        def settled() -> bool:
            status = served.get(f"/v1/runs/{RUN}/status")[1]
            got["statuses"].append(status)
            return (not missing() and status.get("missing_ranks") == want["ranks_missing"]
                    and all(r["state"] == "finished" for r in status["ranks"])) or time.monotonic() > deadline
        served.wait_for(settled, "every recorded rank judged and the watchdog's time passed", timeout=120)
        got["not_arrived"] = missing()
        got["http"] = {r: served.get(f"/v1/runs/{RUN}/ranks/{r}/report")[1] for r in want["ranks_recorded"]}
        got["http_incidents"] = served.get(f"/v1/runs/{RUN}/incidents")[1]
        got["http_status"] = got["statuses"][-1]
        got["server_status"] = served.get("/v1/status")[1]
        got["page"] = _page(served, browser, case)
        got["mcp"] = _mcp(store / "runs" / RUN, folder, {"attempts": attempts})
    finally:
        assert served.stop() == 0
    got["stored_order"] = {r: stored_attempt_order(store / "runs" / RUN / f"rank={r}")[0] for r in want["ranks_recorded"]}
    got["attempts_json"] = {r: json.loads((store / "runs" / RUN / f"rank={r}" / "attempts.json").read_text(
        encoding="utf-8")) for r in want["ranks_recorded"] if (store / "runs" / RUN / f"rank={r}" / "attempts.json").exists()}
    return got


def _folder_pass(base: Path, records: Path, store: Path, ranks, held: int) -> None:
    """One pass of the bare program's folder reader (`tensorquill-server --records`, no judge) over `store`, stopped
    once every rank's attempts.json holds `held` attempts and every records file of the folder is read to its end."""
    process = subprocess.Popen([str(BINARY), "--records", str(records), "--store", str(store), "--flush-seconds", "0.2"],
                               env=serve_env(base), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if all(_held(store, r) == held and _read_to_end(store, records / f"{RUN}.rank{r}.jsonl") for r in ranks):
                break
            time.sleep(0.2)
        else:
            raise AssertionError(f"the folder reader did not store {records} within 120 s")
    finally:
        process.terminate()
        _, err = process.communicate(timeout=60)
    assert process.returncode == 0, err.decode(errors="replace")[-2000:]


def _held(store: Path, rank: int) -> int:
    path = store / "runs" / RUN / f"rank={rank}" / "attempts.json"
    try:
        return len(json.loads(path.read_text(encoding="utf-8"))["attempts"])
    except (OSError, ValueError, KeyError):
        return 0


def _read_to_end(store: Path, path: Path) -> bool:
    try:
        saved = json.loads((store / "folder" / f"{path.name}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return saved.get("offset") == path.stat().st_size


def _open_incident(page, href):
    """Follow the link in the document that owns it. A private pointer cannot be decoded from its URL."""
    from playwright.sync_api import expect

    page.locator(f'a.incident-row[href="{href}"]').click()
    raw = page.locator("details.raw pre")
    expect(raw).to_be_attached(timeout=30_000)
    record = json.loads(raw.text_content())
    if "/local/" in href:
        assert re.fullmatch(r"#/runs/" + RUN + r"/local/[a-f0-9-]{36}", href)
    else:
        assert unquote(href) == (f"#/runs/{RUN}/incidents/rank{record['rank']}:{record['kind']}:"
                                 f"{record['step']}~attempt={record['attempt']}")
    return record


def _page(served, browser, case: str) -> dict:
    """The served page in a real browser: the run's incident list, then each incident's own page."""
    from playwright.sync_api import expect

    served.wait_for(lambda: f"the page: http://{served.address}/" in served.said(), "the page's address", timeout=60)
    base = f"http://{served.address}/"
    got = {"incidents": {}}
    page = browser.new_page()
    try:
        page.set_default_timeout(60_000)
        page.goto(base + f"#/runs/{RUN}")
        try:
            expect(page.locator("#checked-head")).to_be_visible(timeout=60_000)
        except AssertionError:  # no run page: the page test reads what the page shows instead
            got["shown"], got["hrefs"], got["run_main"] = False, [], page.locator("body").inner_text()
            return got
        got["shown"] = True
        for summary in page.locator(".observation-notes > summary, .rows .related > summary").all():
            summary.click()
        got["rows"] = []
        for row in page.locator("a.incident-row").all():
            badge = row.locator(".incident-class")
            shape = row.locator("svg.shape").first
            if badge.count():
                expect(shape).to_have_attribute("aria-hidden", "true")
                label = badge.inner_text()
            else:
                label = shape.get_attribute("aria-label")
            assert label
            expect(row).to_have_accessible_name(re.compile("^" + re.escape(label)))
            got["rows"].append((row.get_attribute("href"), label, row.inner_text()))
        got["hrefs"] = [href for href, _, _ in got["rows"]]
        got["run_main"] = page.locator("main").inner_text()
        lists = page.locator("section[aria-labelledby=checked-head] .checked-lists > div")
        got["checked"] = {
            "count": page.locator("#checked-head .count").inner_text(),
            "fired": [item.inner_text().split("\n")[0] for item in lists.nth(0).locator(":scope > ul > li").all()],
            "clear": [item.inner_text() for item in lists.nth(1).locator(":scope > ul > li").all()],
            "not_checked": [(item.locator(".why-head").inner_text(), item.locator(".kinds").inner_text())
                            for item in lists.nth(2).locator("li").all()],
            "groups": [heading.inner_text() for heading in lists.nth(2).locator("h4").all()],
        }
        if case in ("clean", "no_layer"):
            page.locator('.areas a[href$="/curves"]').click()
            search = page.locator("#metric-search")
            search.fill(LAYER)
            search.press("Enter")
            expect(page.locator(".metric-applied")).to_contain_text(LAYER)
            results = page.locator(".metric-results")
            expect(results).to_be_enabled()
            expect(results.locator("#metric-next")).to_be_disabled()
            expect(results.locator('[data-family="parameter"]').first).to_contain_text(LAYER)
            got["layers"] = results.locator('[data-family="layer"] small bdi').all_text_contents()
        for href in got["hrefs"]:
            if href == f"#/runs/{RUN}/ranks":
                continue
            record = _open_incident(page, href)
            headline = page.locator("h1.headline")
            step = record["step"]
            expect(headline).to_contain_text(re.compile(f"{step:,}|{step}"), timeout=30_000)
            if record["kind"] == "non_finite":
                expect(page.locator(".at-step table")).to_be_visible(timeout=30_000)
            for summary in page.locator(".guidance details > summary").all():
                summary.click()
            got["incidents"][href] = {"headline": headline.inner_text(), "main": page.locator("main").inner_text(),
                                      "raw": record}
            page.go_back()
            expect(page.locator("#checked-head")).to_be_visible(timeout=30_000)
    finally:
        page.close()
    return got


def _mcp(run_folder: Path, cwd: Path, got: dict) -> dict:
    """The MCP server over the store's run folder: the incident list, each incident with its guidance and the calls
    that follow it, the status of every rank, the run summary and the step context of rank 0 at 12480 in each
    attempt."""
    from test_mcp_server import Client

    client = Client(run_folder, cwd=cwd, log=cwd / "mcp.log")
    out: dict = {"incident": {}, "ctx": {}}
    try:
        client.initialize()
        out["list"] = client.call("list_incidents")
        out["status"] = client.call("get_all_ranks_status")
        out["summary"] = client.call("get_run_summary")
        for entry in out["list"].get("incidents", []):
            for rank in _ranks_of(entry["on_ranks"]) if str(entry["on_ranks"])[:1].isdigit() else ():
                out["incident"][(entry["id"], rank)] = client.call("get_incident", id=entry["id"], rank=rank)
        for (rank, session), attempt in got["attempts"].items():
            if rank == 0:
                out["ctx"][session] = _answer(client.result("get_step_context", step=BAD, rank=0, attempt=attempt))
    finally:
        client.process.stdin.close()
        client.process.wait(timeout=60)
    return out


def _answer(result: dict) -> dict:
    """A tool's answer, or the error it gave in its place (`refused`)."""
    text = result["content"][0]["text"]
    return {"refused": text} if result["isError"] else json.loads(text)


def _ranks_of(text: str) -> list[int]:
    """The ranks of an MCP incident's `on_ranks` ("0-1", "0,2", "3")."""
    out = []
    for part in str(text).split(","):
        low, _, high = part.partition("-")
        out += range(int(low), int(high or low) + 1)
    return out


def _attempt(got: dict, rank: int, ordinal: int) -> int:
    """The number the session that ran `ordinal`th on `rank` took as its attempt (the fixture wrote it down)."""
    return got["attempts"][(rank, ordinal)]


def _want(case: str, got: dict, grouped: bool = False) -> list[tuple]:
    """The expected incidents as (kind, rank, attempt, step), one per rank. `grouped`: a surface that lists one entry
    for the ranks that show the same kind at the same step gives the attempt of the lowest of them alone (None for
    the others)."""
    items = EXPECTED["cases"][case]["incidents"]
    out = []
    for item in items:
        lowest = min(other["rank"] for other in items if (other["kind"], other["step"]) == (item["kind"], item["step"]))
        shown = not grouped or item["rank"] == lowest
        out.append((item["kind"], item["rank"], _attempt(got, item["rank"], item["attempt"]) if shown else None,
                    item["step"]))
    return sorted(out)


def _planted(case: str) -> dict:
    [item] = [i for i in EXPECTED["cases"][case]["incidents"] if i["kind"] == "non_finite"]
    return item


def _want_facts(case: str, got: dict) -> dict:
    item = _planted(case)
    return {"attempt": _attempt(got, 0, item["attempt"]), "training_loss": item["training_loss"],
            "layers": item["layers"], "gradients": item["gradients"], "references": item["batch"]["references"],
            "train_batches": item["batch"]["train_batches"], "logged_loss": item["logged_loss"]}


def _facts(incident: dict, attempt) -> dict:
    return {"attempt": attempt, "training_loss": incident["training_loss"], "layers": incident["layers"],
            "gradients": incident["gradients"], "references": incident["batch"].get("references", []),
            "train_batches": incident["batch"]["train_batches"], "logged_loss": incident["scalars"]["loss"]["value"]}


def _check_guidance(guidance: dict, case: str, got: dict, rank: int = 0) -> None:
    """The guidance form of the planted kind, placed where the plant is: its rank, its attempt, step 12480, first
    affected where detected, and a next check that names step 12480 and the microbatches the second attempt recorded.
    The catalog's own words (its hypotheses for the kind) show the form is the catalog's entry, unchanged."""
    from tensorquill import evidence_guidance

    item = _planted(case)
    want = item["guidance"]
    location = guidance["location"]
    assert guidance["kind"] == want["kind"] == item["kind"]
    assert (location["rank"], location["attempt"], location["step"]) == (
        want["location"]["rank"], _attempt(got, rank, want["location"]["attempt"]), want["location"]["step"])
    assert {key: guidance["timing"][key] for key in want["timing"]} == want["timing"]
    assert location["microbatch"]["references"] == item["batch"]["references"]
    assert location["microbatch"]["train_batches"] == item["batch"]["train_batches"]
    every = want["next_check"]["microbatches"] == "every microbatch of the step is referenced"
    assert (location["microbatch"]["incomplete_reasons"] == []) is every
    action = guidance["next_check"]["action"]
    assert f"step {want['next_check']['step']}" in action and str(_attempt(got, rank, 1)) not in action
    assert ("references are listed for only some of them" in action) is not every
    catalog = evidence_guidance._HYPOTHESES[(guidance["kind"], guidance["category"])]
    assert [(h["id"], h["statement"]) for h in guidance["hypotheses"]["items"]] == [
        (f"{guidance['kind']}.{name}", words) for name, words in catalog]


# The expected file.

def _kind_map(case: str, view: str, loop: str = "plain") -> dict:
    """The state of each kind as the plant and the kinds' documented needs give it (`kinds`, `kind_states`), as a
    surface of `view` states it: `records` for a records folder read (the evidence command, the report), `rank` for
    one rank's report from the judge (it does not state the run-level kinds), `store` for the run read from the
    server's store (MCP, the page), where the server's status is the file the status kinds are read from."""
    states = EXPECTED["kind_states"]
    checked = set(states["checked_by_records"]) | (set(states["twin_checked"]) if loop == "lightning" else set())
    if view == "store":
        two = len(EXPECTED["cases"][case]["ranks_recorded"]) > 1
        checked |= set(states["checked_from_the_status_with_two_ranks" if two else "checked_from_the_status"])
    kinds = [k for k in EXPECTED["kinds"] if view != "rank" or k not in states["run_level"]]
    return {k: "checked" if k in checked else "not_configured" for k in kinds}


def _records_of(kind: str, loop: str = "plain") -> int:
    """How many records a kind's rule has read: every step of the run, but where the twin's records say otherwise."""
    return (EXPECTED["lightning_differences"]["records_of"] if loop == "lightning" else {}).get(
        kind, EXPECTED["kind_states"]["records"])


def _short_of_history(loop: str = "plain") -> dict:
    """Each checked kind whose rule has had fewer records than the table says it needs: {kind: records needed}."""
    states = EXPECTED["kind_states"]
    checked = set(states["checked_by_records"]) | (set(states["twin_checked"]) if loop == "lightning" else set())
    return {k: EXPECTED["kinds"][k]["records_needed"] for k in checked
            if (EXPECTED["kinds"][k]["records_needed"] or 0) > _records_of(k, loop)}


def _needs(kinds) -> dict:
    """What each kind is judged from, in the table's words, or in the product's own words where those differ from
    the table's (`needs_said`, each with the source line that words it)."""
    said = EXPECTED["kind_states"]["needs_said"]
    return {k: said.get(k, EXPECTED["kinds"][k]["needs"]) for k in kinds}


def _undecided(case: str) -> set:
    """The kinds whose state on the store the documents do not give for this case (`not_derivable`)."""
    return set(EXPECTED["kind_states"]["not_derivable"].get(case, {}))


def _item(case: str, kind: str, step: int) -> dict:
    """The expected incident of this kind at this step (the ranks that show it share its class, timing and check)."""
    if kind in [i["kind"] for i in _run_wide(case)]:
        return {"kind": kind, "step": EXPECTED["cases"][case].get("watchdog", {}).get("step", step),
                "class": EXPECTED["kinds"][kind]["class"]}
    [item, *_] = [i for i in EXPECTED["cases"][case]["incidents"] if (i["kind"], i["step"]) == (kind, step)]
    return item


def _run_wide(case: str) -> list:
    return EXPECTED["cases"][case].get("watchdog", EXPECTED["watchdog_when_every_rank_wrote"])["incidents"]


def _next_check_words_hold(text: str, kind: str, case: str) -> bool:
    """The next check of an incident of this kind: the planted non-finite step's, or the product's sentence."""
    if kind == "non_finite":
        return _next_check_holds(text, case)
    return EXPECTED["incident_guidance"]["next_check_action"][kind] in text


def _check_class_timing_next(guidance: dict, kind: str, step: int, case: str) -> None:
    """One incident's guidance: the class, first affected and detected at its own step, and its next check."""
    item = _item(case, kind, step)
    assert (guidance["kind"], guidance["location"]["step"]) == (kind, item["step"]), guidance["location"]
    assert guidance["class"] == item["class"], (kind, guidance["class"])
    timing = guidance["timing"]
    assert (timing["first_affected_step"], timing["detected_at_step"], timing["lag_kind"]) == (
        item["step"], item["step"], EXPECTED["incident_guidance"]["lag_kind"]), (kind, timing)
    assert _next_check_words_hold(guidance["next_check"]["action"], kind, case), guidance["next_check"]


def _comparison(got: dict, rank: int) -> dict:
    """One rank's load and what it compared of the checkpoint, from the plant: the second session loads the save at
    its first step, 12476, and gives the model's state, whose 50 tensors (24 blocks of a 4 by 4 layer and the head,
    a weight and a bias each, every one trainable) are all in it."""
    plant = EXPECTED["checkpoint_comparison"]
    return {"resumes": plant["resumes"], "entries": [{**plant["entry"], "rank": rank, "attempt": _attempt(got, rank, 2)}]}


def _comparisons(got: dict, case: str) -> list:
    return [{"rank": rank, "checkpoint_tensors": _comparison(got, rank)} for rank in EXPECTED["cases"][case]["ranks_recorded"]]


def _trend_holds(trends: list, case: str) -> None:
    """Each recorded rank's gradient-norm series spans the run's steps: one point a judged step, 12470 to 12482."""
    first = EXPECTED["attempt_rows"]["first_session"]["first_step"]
    assert [(t["rank"], t["gradient_trend"]["points"], t["gradient_trend"]["first_step"], t["gradient_trend"]["last_step"])
            for t in trends] == [(rank, EXPECTED["kind_states"]["records"], first, LAST)
                                 for rank in EXPECTED["cases"][case]["ranks_recorded"]]


def _timing_words(step: int, thousands: bool = False) -> str:
    shown = f"{step:,}" if thousands else str(step)
    return f"first affected step {shown}; detected at step {shown}"


def _next_check_holds(text: str, case: str) -> bool:
    """A next check names the step and says references are listed for only some microbatches exactly where they are."""
    partial = _want_facts_of(case)["guidance"]["next_check"]["microbatches"].startswith("only some")
    return f"step {BAD}" in text and ("references are listed for only some of them" in text) is partial


def _want_facts_of(case: str) -> dict:
    [incident] = [i for i in EXPECTED["cases"][case]["incidents"] if i["kind"] == "non_finite"]
    return incident


@pytest.fixture(scope="module")
def rollback_records(tmp_path_factory):
    from tensorquill import evidence

    folder = tmp_path_factory.mktemp("local-rollback")
    records = folder / "records"
    records.mkdir()
    attempts = {}
    for session in (1, 2):
        planted = folder / f"session{session}.json"
        _finish(_start(str(FIX / "known_update_fixture.py"), "rollback", str(session), str(planted), cwd=folder,
                       env={"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2", "TENSORQUILL_DIR": str(records)}))
        attempts[(0, session)] = json.loads(planted.read_text())["attempt"]
    rows = evidence.load_records(records / f"{RUN}.rank0.jsonl", all_attempts=True)
    return {"attempts": attempts, "rows": rows, "evidence": evidence.build_evidence(rows)}


def test_the_resumed_backward_loss_fires_despite_a_finite_logged_loss(rollback_records):
    got = rollback_records
    [finding] = [i for i in got["evidence"]["incidents"] if i["kind"] == "non_finite"]
    assert finding["step"] == BAD
    assert _facts(finding, finding["batch"]["attempt"]) == _want_facts("rollback", got)


def test_the_restart_keeps_the_saved_prefix_and_checks_the_loaded_model(rollback_records):
    from tensorquill import evidence

    got = rollback_records
    first, second = (_attempt(got, 0, n) for n in (1, 2))
    assert first != second
    start = EXPECTED["attempt_rows"]["first_session"]["first_step"]
    resumed = EXPECTED["attempt_rows"]["second_session"]["first_step"]
    assert [(r["step"], r["attempt"]) for r in evidence.resolve_attempts(got["rows"])] == [
        (step, first if step < resumed else second) for step in range(start, LAST + 1)
    ]
    assert got["evidence"]["checkpoint_tensors"] == _comparison(got, 0)


# Every case on every surface: the incidents, each with its rank, attempt and step, and nothing else.

@pytest.mark.parametrize("case", CASES)
@served
def test_the_evidence_command(cases, case):
    _check_the_evidence_command(cases[case], case)


def _check_the_evidence_command(got: dict, case: str) -> None:
    found = []
    for group in got["cli"]["incident_groups"]:
        incident = group["incident"]
        for rank in group["ranks"]:
            attempt = incident.get("attempt", incident.get("batch", {}).get("attempt"))
            if attempt is None and incident.get("changes"):
                attempt = incident["changes"][0]["attempt"]
            found.append((incident["kind"], rank, attempt if rank == group["incident_rank"] else None, group["step"]))
    assert sorted(found) == _want(case, got, grouped=True)
    assert got["cli"]["judged_ranks"] == EXPECTED["cases"][case]["ranks_recorded"]
    assert got["cli"]["unknown_ranks"] == EXPECTED["cases"][case]["ranks_missing"]
    assert got["cli"]["last_step"] == {"min": LAST, "max": LAST}
    checks = got["cli"]["kind_checks"]
    loop = got.get("loop", "plain")
    want = _kind_map(case, "records", loop)
    assert {k: v["value"] for k, v in checks.items()} == want
    assert {k: v.get("needs") for k, v in checks.items()} == _needs(want)
    assert {k: v["records_needed"] for k, v in checks.items()
            if v["value"] == "checked" and v["enough_history"] is False} == _short_of_history(loop)
    counts = [list(want.values()).count(value) for value in ("checked", "not_configured")]
    [line] = [line for line in got["cli_text"].splitlines() if " of 44 kinds checked" in line]
    assert line.startswith(f"{counts[0]} of 44 kinds checked") and line.endswith(f", {counts[1]} not configured"), line
    for kind, needed in _short_of_history(loop).items():
        assert f"{kind} {_records_of(kind, loop)} of {needed}" in line, line
    _trend_holds(got["cli"]["gradient_trend_by_rank"], case)
    assert got["cli"]["checkpoint_tensors_by_rank"] == _comparisons(got, case)
    assert f"through step {LAST}" in got["cli_text"].splitlines()[0], got["cli_text"][:300]
    for group in got["cli"]["incident_groups"]:
        assert group["class"] == _item(case, group["kind"], group["step"])["class"], group
    blocks = got["cli_text"].split("\nGuidance ")[1:]
    assert len(blocks) == len(got["cli"]["incident_groups"]), got["cli_text"]
    shown = {(w[0], w[3]): w[1] for w in _want(case, got, grouped=True) if w[2] is not None}
    for block in blocks:
        head = re.match(r"\d+ of \d+: (\w+) \((\w+)\), rank (\d+), .*step (\d+)", block)
        kind, step = head[1], int(head[4])
        assert head[2] == _item(case, kind, step)["class"], head[0]
        assert int(head[3]) == shown[(kind, step)], head[0]
        assert f"  Timing: {_timing_words(step)}; lag {EXPECTED['incident_guidance']['lag_kind']}" in block, block
        [check] = [line for line in block.splitlines() if line.startswith("  Next check: ")]
        assert _next_check_words_hold(check, kind, case), check
    if case not in FAILING:
        return
    [group] = [g for g in got["cli"]["incident_groups"] if g["kind"] == "non_finite"]
    assert _facts(group["incident"], group["incident"]["batch"]["attempt"]) == _want_facts(case, got)
    text = got["cli_text"]
    assert f"Batch for rank 0, attempt {_want_facts(case, got)['attempt']}, step {BAD}." in text
    tail = text[text.index(f"NaN or Inf at step {BAD}"):].splitlines()
    assert tail[1].strip() == "Rule proven: caught a planted failure on CPU only." and _planted(case)["proven"] == "cpu"


@pytest.mark.parametrize("case", CASES)
@served
def test_the_report_json(cases, case):
    _check_the_report_json(cases[case], case)


def _check_the_report_json(got: dict, case: str) -> None:
    report = got["report"]
    found = sorted((i["kind"], rank, i["attempt"] if rank == i["rank"] else None, i["step"])
                   for i in report["incidents"] for rank in i["guidance"]["location"]["ranks"])
    assert found == _want(case, got, grouped=True)
    assert sorted({(i["kind"], i["class"]) for i in report["incidents"]}) == sorted(
        {(i["kind"], i["class"]) for i in EXPECTED["cases"][case]["incidents"]})
    assert report["scope"]["ranks_covered"] == EXPECTED["cases"][case]["ranks_recorded"]
    assert report["scope"]["ranks_missing"] == EXPECTED["cases"][case]["ranks_missing"]
    loop = got.get("loop", "plain")
    want = _kind_map(case, "records", loop)
    coverage = report["coverage"]
    assert {c["check"]: c["detail"] for c in coverage["optional_not_configured"]} == _needs(
        k for k, v in want.items() if v == "not_configured")
    assert {c["check"]: (c["records"], c["records_needed"]) for c in coverage["warming_up_or_pending"]} == {
        k: (_records_of(k, loop), n) for k, n in _short_of_history(loop).items()}
    assert coverage["degraded_required_checks"] == []
    rows = {(a["rank"], a["attempt"]): a for a in report["attempts"]}
    assert len(rows) == 2 * len(EXPECTED["cases"][case]["ranks_recorded"])
    for rank in EXPECTED["cases"][case]["ranks_recorded"]:
        for ordinal, session in ((1, "first_session"), (2, "second_session")):
            row, wanted = rows[(rank, _attempt(got, rank, ordinal))], EXPECTED["attempt_rows"][session]
            vary = EXPECTED["attempt_row_keys_that_vary"]
            assert {k: v for k, v in row.items() if k not in vary} == {"rank": rank, **wanted}, (rank, ordinal, row)
    for incident in report["incidents"]:
        _check_class_timing_next(incident["guidance"], incident["kind"], incident["step"], case)
    if case not in FAILING:
        return
    [incident] = [i for i in report["incidents"] if i["kind"] == "non_finite"]
    assert _facts(incident["record"], incident["attempt"]) == _want_facts(case, got)
    assert incident["proven"] == _planted(case)["proven"]
    assert incident["guidance"]["coverage_limits"]["proven_tier"] == _planted(case)["proven"]
    _check_guidance(incident["guidance"], case, got)


@pytest.mark.parametrize("case", CASES)
@served
def test_the_report_names_each_save_after_12475_and_the_load_before_12476(cases, case):
    """Each recorded rank's first attempt saved after step 12475 and its second loaded a save before its first step,
    12476: the report's checkpoints name both, each with its attempt. Which save the load came from is not held
    here."""
    got = cases[case]
    plant = EXPECTED["saves_and_loads"]
    found = sorted((c["rank"], c["event"], c["attempt"], c["step"], c.get("saved_after_step"))
                   for c in got["report"]["provenance"]["checkpoints"]["value"] if c["event"] in ("save", "load"))
    want = sorted(item for rank in EXPECTED["cases"][case]["ranks_recorded"] for item in (
        (rank, "save", _attempt(got, rank, plant["save"]["session"]), plant["save"]["step"], plant["save"]["saved_after_step"]),
        (rank, "load", _attempt(got, rank, plant["load"]["session"]), plant["load"]["step"])))
    assert [row[:4] for row in found] == [row[:4] for row in want], found
    assert [row[4] for row in found if row[1] == "save"] == [row[4] for row in want if row[1] == "save"], found
    assert {c["rank"]: c["tensors"] for c in got["report"]["provenance"]["checkpoints"]["value"] if c["event"] == "load"} == {
        rank: EXPECTED["checkpoint_comparison"]["report_load_tensors"] for rank in EXPECTED["cases"][case]["ranks_recorded"]}


@pytest.mark.parametrize("case", CASES)
@served
def test_the_report_markdown(cases, case):
    from markdown_it import MarkdownIt

    got = cases[case]
    found = []
    for token in MarkdownIt().parse(got["md"]):
        line = re.fullmatch(r"\*\*Kind:\*\* `(\w+)` · \*\*Class:\*\* `(\w+)` · \*\*Rank:\*\* `(\d+)` · "
                            r"\*\*Attempt:\*\* `(\d+)` · \*\*Step:\*\* `(\d+)`", token.content) \
            if token.type == "inline" else None
        if line:
            found.append((line[1], line[2], int(line[3]), int(line[4]), int(line[5])))
    classes = {i["kind"]: i["class"] for i in EXPECTED["cases"][case]["incidents"]}
    assert sorted(found) == sorted((w[0], classes[w[0]], *w[1:]) for w in _want(case, got, grouped=True)
                                   if w[2] is not None)
    if case == "no_layer":
        assert f"`{LAYER}`" not in got["md"]
    md = got["md"]
    want = _kind_map(case, "records")
    off = [k for k, v in want.items() if v == "not_configured"]
    short = _short_of_history()
    assert f"- **Optional measurements not configured:** `{len(off)}`" in md
    block = md[md.index("- **Optional measurements not configured:**"):].split("\n- ", 1)[0]
    listed = re.findall(r"^  - `(\w+)`: `(.*)`$", block, re.M)
    more = re.findall(r"^  - (\d+) more entries are in the JSON", block, re.M)
    assert listed and dict(listed) == {k: n for k, n in _needs(off).items() if k in dict(listed)}
    assert len(listed) + sum(int(n) for n in more) == len(off)
    assert f"- **Warming up or pending:** `{len(short)}`" in md
    warm = md[md.index("- **Warming up or pending:**"):].split("\n- ", 1)[0]
    assert sorted(re.findall(r"^  - `(\w+)`: ", warm, re.M)) == sorted(short)
    assert "- **Degraded or unavailable required checks:** `0`" in md
    rows = EXPECTED["attempt_rows"]
    for rank in EXPECTED["cases"][case]["ranks_recorded"]:
        first, second = rows["first_session"], rows["second_session"]
        assert (f"- **Rank** `{rank}`, **attempt** `{_attempt(got, rank, 1)}`: steps `{first['first_step']}` to "
                f"`{first['last_step']}` · superseded from step `{first['superseded_from_step']}`, "
                f"`{first['superseded_rows']}` rows rolled back\n") in md
        assert (f"- **Rank** `{rank}`, **attempt** `{_attempt(got, rank, 2)}`: steps `{second['first_step']}` to "
                f"`{second['last_step']}` · {second['status']} · resume source `{second['resume_source']}`\n") in md
    blocks = md.split("\n- **Kind:** `")[1:]
    assert len(blocks) == len(found)
    for block in blocks:
        head = re.match(r"(\w+)` · \*\*Class:\*\* `(\w+)` .*\*\*Step:\*\* `(\d+)`", block)
        kind, step = head[1], int(head[3])
        assert head[2] == _item(case, kind, step)["class"]
        assert f"- `Timing: {_timing_words(step)}; lag {EXPECTED['incident_guidance']['lag_kind']}`" in block, block
        [check] = [line for line in block.splitlines() if line.startswith("- `Next check: ")]
        assert _next_check_words_hold(check, kind, case), check
    if case not in FAILING:
        return
    want_facts = _want_facts(case, got)
    start = md.index(f"- **Kind:** `non_finite` · **Class:** `invariant` · **Rank:** `0` · **Attempt:** "
                     f"`{want_facts['attempt']}` · **Step:** `{BAD}`")
    incident = md[start:].split("\n- **Kind:**", 1)[0]
    loss = want_facts["training_loss"]
    for line in (f"  - `identified training loss: {loss['name']} [training_loss.name]`",
                 f"  - `training loss value: {loss['value']} [training_loss.value]`",
                 f"  - `loss contributions in the update: {loss['contributions']} [training_loss.contributions]`",
                 f"- `Location: scope rank; rank 0; attempt {want_facts['attempt']}; step {BAD}`",
                 "  - `References: " + json.dumps(want_facts["references"]) + "`",
                 f"- `Timing: first affected step {BAD}; detected at step {BAD}; lag immediate`",
                 f"- `Coverage limits: proven tier {_planted(case)['proven']}; kind check checked; "):
        assert line in incident, line
    assert f'  - `scalars.loss (present): {{"value": {want_facts["logged_loss"]}, ' in incident
    [next_check] = [line for line in incident.splitlines() if line.startswith("- `Next check: ")]
    assert _next_check_holds(next_check, case), next_check


def _seconds(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def _check_restart_rows(status: dict, case: str) -> None:
    """The run status's `restart` rows, one per recorded rank, against `status_restart_rows`: each row's keys exactly
    those the block names for the case's route; `rank`, `superseded_rows` and every value the plant fixes (no beat is
    sent, so no work count, step time or pause) compared exactly; each clock (a time on the machine that ran it) by its
    type alone, a number not negative or a list of such. `superseded_rows` counts the rows of an attempt that did not
    own the rank when the server took them: 0 where the sessions streamed, 13 (the first session's training rows) where
    they reached the server from a folder after or with the second session's. Each recorded rank's entry in `ranks`
    gives the same count where it is above 0 and no such key where it is 0."""
    want = EXPECTED["status_restart_rows"]
    route = EXPECTED["routes"][case]
    recorded = EXPECTED["cases"][case]["ranks_recorded"]
    fixed = {"superseded_rows": want["superseded_rows"][route], **want["fixed_by_the_plant"],
             **({} if route == "sender" else want["on_a_folder_route"])}
    rows = status["restart"]
    assert [row["rank"] for row in rows] == recorded, rows
    for row in rows:
        assert sorted(row) == sorted(["rank", *fixed, *want["clocks"]]), row
        assert {key: row[key] for key in fixed} == fixed, row
        for key, kind in want["clocks"].items():
            assert (_seconds(row[key]) if kind == "seconds" else
                    isinstance(row[key], list) and all(_seconds(v) for v in row[key])), (key, row)
    count = want["rank_entries_superseded_rows"][route]
    entries = {entry["rank"]: entry for entry in status["ranks"]}
    assert sorted(entries) == recorded, sorted(entries)
    for rank in recorded:
        assert entries[rank].get("superseded_rows", None) == count and (
            count is not None or "superseded_rows" not in entries[rank]), entries[rank]


@pytest.mark.parametrize("case", CASES)
@served
def test_the_server_over_http(cases, case):
    got = cases[case]
    assert got["not_arrived"] == [], "; ".join(got["not_arrived"])
    found = sorted((i["kind"], int(rank), i["attempt"], i["step"]) for rank, body in got["http"].items()
                   for i in body["incidents"])
    not_read = got["server_status"].get("records", {})
    assert found == _want(case, got), json.dumps(not_read)[:2000]
    classes = {i["kind"]: i["class"] for i in EXPECTED["cases"][case]["incidents"]}
    assert sorted((i["kind"], i.get("class")) for body in got["http"].values() for i in body["incidents"]) == sorted(
        (w[0], classes[w[0]]) for w in _want(case, got))
    want = _kind_map(case, "rank")
    for rank, body in got["http"].items():
        assert {k: v["value"] for k, v in body["kind_checks"].items()} == want, rank
        assert {k: v.get("needs") for k, v in body["kind_checks"].items()} == _needs(want), rank
        assert {k: v["records_needed"] for k, v in body["kind_checks"].items()
                if v["value"] == "checked" and v["enough_history"] is False} == _short_of_history(), rank
        assert {k: entry["reason"] for entry in body["not_checked"] for k in entry["kinds"]} == EXPECTED["kind_states"][
            "a_rank_report_names_as_not_checked"], rank
    assert EXPECTED["kind_states"]["http_status_does_not_state"] not in got["http_status"]
    for rank, body in got["http"].items():
        assert (body["steps"], body["last_step"], body["attempt"]) == (
            EXPECTED["kind_states"]["records"], LAST, _attempt(got, int(rank), 2)), rank
        assert body["checkpoint_tensors"] == _comparison(got, int(rank)), rank
        for incident in body["incidents"]:
            _check_class_timing_next(incident["guidance"], incident["kind"], incident["step"], case)
            assert incident["guidance"]["location"]["rank"] == int(rank), incident["guidance"]["location"]
    assert sorted((i["kind"], i.get("class")) for i in got["http_status"]["incidents"]) == sorted(
        (i["kind"], EXPECTED["kinds"][i["kind"]]["class"]) for i in _run_wide(case))
    _check_restart_rows(got["http_status"], case)
    if case not in FAILING:
        return
    [incident] = [i for i in got["http"][0]["incidents"] if i["kind"] == "non_finite"]
    assert _facts(incident, incident["attempt"]) == _want_facts(case, got)
    assert incident["batch"]["attempt"] == incident["attempt"] and incident["proven"] == _planted(case)["proven"]


@pytest.mark.parametrize("case", CASES)
@served
def test_the_served_page(cases, case):
    got = cases[case]
    assert got["not_arrived"] == [], "; ".join(got["not_arrived"])
    assert got["page"]["shown"], got["page"]["run_main"]
    words = EXPECTED["page_class_words"]
    for href, label, text in got["page"]["rows"]:
        if href == f"#/runs/{RUN}/ranks":
            [event] = _run_wide(case)
            kind, step = event["kind"], None
        else:
            raw = got["page"]["incidents"][href]["raw"]
            kind, step = raw["kind"], raw["step"]
        assert label == words[_item(case, kind, step)["class"]], (href, label, text)
    for shown in got["page"]["incidents"].values():
        kind, step = shown["raw"]["kind"], shown["raw"]["step"]
        item = _item(case, kind, step)
        assert item["class"] in shown["main"], (kind, shown["main"])
        assert _timing_words(step, thousands=True) in shown["main"], (kind, shown["main"])
        assert _next_check_words_hold(" ".join(shown["main"].split()), kind, case), (kind, shown["main"])
    assert len(got["page"]["incidents"]) == len({(w[0], w[1]) for w in _want(case, got)})
    page_words, run_words = EXPECTED["page_words_for_a_rank_that_never_connected"], EXPECTED["page_run_words"]
    main = got["page"]["run_main"]
    for rank in EXPECTED["cases"][case]["ranks_missing"]:
        assert page_words["row"].format(step=f"{LAST:,}", rank=rank) in main
    items = EXPECTED["cases"][case]["incidents"]
    observed = [i["kind"] for i in items if i["class"] == "observation"] + [i["kind"] for i in _run_wide(case)]
    if observed:
        assert page_words["observations"].format(count=len(observed), s="" if len(observed) == 1 else "s",
                                                 kinds=", ".join(dict.fromkeys(observed))) in main
    rank_view = _page_checks(case)
    if items:
        counts = Counter(i["class"] for i in items)
        assert run_words["unhealthy"].format(invariant=counts["invariant"], observation=counts["observation"],
                                             first=f"{min(i['step'] for i in items):,}") in main
    else:
        off = [k for k, v in rank_view.items() if v != "checked"]
        assert run_words["nothing_fired"].format(
            checked=sum(v == "checked" for v in rank_view.values()),
            first=f"{EXPECTED['attempt_rows']['first_session']['first_step']:,}", last=f"{LAST:,}",
            off=len(off) + len(EXPECTED["kind_states"]["a_rank_report_names_as_not_checked"])) in main
    assert run_words["later_attempt"].format(step=f"{EXPECTED['attempt_rows']['second_session']['first_step']:,}") in main
    assert run_words["judged"] in main
    found, liveness = [], []
    for href in got["page"]["hrefs"]:
        address = unquote(href)
        if address == f"#/runs/{RUN}/ranks":
            liveness.append(address)
            continue
        raw = got["page"]["incidents"][href]["raw"]
        found.append((raw["kind"], raw["rank"], raw["attempt"], raw["step"]))
    assert sorted(found) == _want(case, got)
    assert len(liveness) == len(EXPECTED["cases"][case].get("watchdog", EXPECTED["watchdog_when_every_rank_wrote"])
                                ["incidents"])
    _check_the_page_s_kinds(got["page"]["checked"], case)
    if case not in FAILING:
        return
    want = _want_facts(case, got)
    [shown] = [v for v in got["page"]["incidents"].values() if v["raw"]["kind"] == "non_finite"]
    assert f"{BAD:,}" in shown["headline"], shown["headline"]
    main = shown["main"]
    assert f"Scope rank; rank 0; attempt {want['attempt']}; step {BAD:,}" in main
    count = len(want["references"])
    assert f"{count} batch reference{'s' if count != 1 else ''} withheld." in main
    assert "Sample identifiers withheld." in main and '"indices"' not in main
    assert f"loss\t{want['logged_loss']}" in main and "caught on CPU only" in main
    assert f"first affected step {BAD:,}; detected at step {BAD:,}" in main
    assert "invariant" in main, main
    assert _next_check_holds(" ".join(main.split("Next check", 1)[1].split()), case), main
    raw = shown["raw"]
    assert (raw["attempt"], raw["training_loss"], raw["batch"]["train_batches"]) == (
        want["attempt"], want["training_loss"], want["train_batches"])
    assert "references" not in raw["batch"] and '"indices"' not in json.dumps(raw)


def _page_checks(case: str) -> dict:
    """The browser requires enough history and a report for each rank before it marks a detector clear."""
    checks = _kind_map(case, "rank")
    short = _short_of_history()
    for kind, value in checks.items():
        if value == "checked":
            if kind in short:
                checks[kind] = "warming"
            elif EXPECTED["cases"][case]["ranks_missing"]:
                checks[kind] = "missing"
    return checks


def _check_the_page_s_kinds(checked: dict, case: str) -> None:
    """Check the fired and clear kinds and the reason for every missing or incomplete check."""
    states = EXPECTED["kind_states"]
    rank_view = _page_checks(case)
    off = {}
    for why, kinds in checked["not_checked"]:
        for entry in kinds.split(", "):
            off[entry.split(" (")[0].strip()] = why
    on = [line.split()[0] for line in checked["fired"] + checked["clear"]]
    named = {k: f"{n[0].upper()}{n[1:]}." for k, n in states["a_rank_report_names_as_not_checked"].items()}
    missing = EXPECTED["cases"][case]["ranks_missing"]
    for kind, value in rank_view.items():
        if value in ("warming", "missing"):
            reasons = []
            if value == "warming":
                ranks = "Rank 0" if missing else "Ranks 0, 1"
                reasons.append(f"{ranks} · {_records_of(kind)} of {_short_of_history()[kind]} records")
            if missing:
                reasons.append(f"Missing reports for rank {missing[0]}")
            named[kind] = "; ".join(reasons) + "."
    fired = {i["kind"] for i in EXPECTED["cases"][case].get("watchdog", EXPECTED["watchdog_when_every_rank_wrote"])[
        "incidents"]} & set(states["the_page_states_when_fired"])
    assert sorted(on) == sorted({k for k, v in rank_view.items() if v == "checked"} | fired), checked
    assert off == {**{k: f"Needs {n}." for k, n in _needs(k for k, v in rank_view.items() if v == "not_configured").items()},
                   **named}, checked
    assert checked["count"] == f"{len(on) + len(off)} kinds"
    assert not (set(states["the_page_does_not_state"]) - fired) & (set(on) | set(off))


@pytest.mark.parametrize("case", CASES)
@served
def test_the_mcp_server(cases, case):
    """Each incident read with `get_incident` on each rank it names: the guidance, where the follow-up calls read and
    the calls themselves; the list's freshness and the run summary's incidents."""
    got = cases[case]
    assert got["not_arrived"] == [], "; ".join(got["not_arrived"])
    mcp = got["mcp"]
    rows, form = EXPECTED["attempt_rows"], EXPECTED["store_attempt_rows"]
    assert sorted(mcp["summary"]["attempts"], key=lambda a: (a["rank"], a["first_step"])) == [
        {key: value for key, value in {"rank": rank, "attempt": _attempt(got, rank, ordinal), **rows[session]}.items()
         if key in form["keys"]}
        for rank in EXPECTED["cases"][case]["ranks_recorded"]
        for ordinal, session in ((1, "first_session"), (2, "second_session"))]
    said = json.dumps(mcp["summary"])
    assert f'"field": "attempts.superseded_rows", "reason": "{form["superseded_rows"]}"' in said
    assert mcp["status"]["last_step"] == {"min": LAST, "max": LAST}
    _trend_holds(mcp["status"]["gradient_trend_by_rank"], case)
    _trend_holds(mcp["list"]["gradient_trend_by_rank"], case)
    assert mcp["status"]["checkpoint_tensors_by_rank"] == mcp["list"]["checkpoint_tensors_by_rank"] == _comparisons(got, case)
    context = EXPECTED["mcp_step_context"]
    assert mcp["ctx"][1]["location"]["superseded_from_step"] == context["first_attempt_superseded_from_step"]
    for ordinal in (1, 2):
        assert mcp["ctx"][ordinal]["checkpoint_context"] == {"nearest_prior_save": {
            **context["nearest_prior_save"], "attempt": _attempt(got, 0, 1),
            **({"via_load": True} if ordinal == 2 and context["second_attempt_saw_it_through_its_load"] else {})}}
    found = []
    for (_, rank), answer in mcp["incident"].items():
        location = answer["guidance"]["location"]
        _check_class_timing_next(answer["guidance"], answer["kind"], location["step"], case)
        found.append((answer["kind"], location["rank"], location["attempt"], location["step"]))
        assert location["rank"] == rank
        target = answer["look_next_target"]
        assert (target["rank"], target["attempt"], target["step"], target["verified"]) == (
            rank, location["attempt"], location["step"], True)
        assert answer["look_next"] and all(
            (call["arguments"]["rank"], call["arguments"]["attempt"]) == (rank, location["attempt"])
            for call in answer["look_next"])
    assert sorted(found) == _want(case, got)
    assert mcp["list"]["freshness"]["current"] is (not EXPECTED["cases"][case]["ranks_missing"])
    run_wide = sorted(i["kind"] for i in EXPECTED["cases"][case].get(
        "watchdog", EXPECTED["watchdog_when_every_rank_wrote"])["incidents"])
    assert sorted(i["kind"] for i in mcp["list"]["incidents"] if not str(i["on_ranks"])[:1].isdigit()) == run_wide
    summary = sorted((i["kind"], i["rank"], i["attempt"], i["step"]) for i in mcp["summary"]["incidents"])
    assert [w for w in summary if w[1:3] != (None, None)] == [w for w in _want(case, got, grouped=True) if w[2] is not None]
    assert [w[0] for w in summary if w[1:3] == (None, None)] == run_wide, summary
    classes = {i["kind"]: i["class"] for i in EXPECTED["cases"][case]["incidents"]}
    classes.update({kind: EXPECTED["kinds"][kind]["class"] for kind in run_wide})
    assert sorted((i["kind"], i["class"]) for i in mcp["summary"]["incidents"]) == sorted(
        [(w[0], classes[w[0]]) for w in _want(case, got, grouped=True) if w[2] is not None]
        + [(kind, classes[kind]) for kind in run_wide])
    store, undecided, short = _kind_map(case, "store"), _undecided(case), _short_of_history()
    for answer in (mcp["list"], mcp["status"]):
        kinds = answer["kinds"]
        named = set(kinds["checked"]) | set(kinds["not_enough_history"]) | set(kinds["not_configured"])
        assert named | set(kinds["unavailable"]) == set(EXPECTED["kinds"])
        assert (set(kinds["checked"]) | set(kinds["not_enough_history"])) - undecided == {
            k for k, v in store.items() if v == "checked"} - undecided
        assert {k: v["records_needed"] for k, v in kinds["not_enough_history"].items()} == short
        assert set(kinds["not_configured"]) - undecided == {k for k, v in store.items() if v == "not_configured"} - undecided
        assert kinds["unavailable"] == {}, kinds["unavailable"]
    coverage = mcp["summary"]["coverage"]
    assert {c["check"]: c["detail"] for c in coverage["optional_not_configured"] if c["check"] not in undecided} == _needs(
        k for k, v in store.items() if v == "not_configured" and k not in undecided)
    if case not in FAILING:
        return
    [answer] = [a for (_, rank), a in mcp["incident"].items() if a["kind"] == "non_finite"]
    _check_guidance(answer["guidance"], case, got)
    [listed] = [i for i in mcp["list"]["incidents"] if i["kind"] == "non_finite"]
    assert (listed["batch"]["attempt"], listed["training_loss"], listed["batch"].get("references", []),
            listed["proven"]) == (_want_facts(case, got)["attempt"], _want_facts(case, got)["training_loss"],
                                  _want_facts(case, got)["references"], _planted(case)["proven"])
    second = mcp["ctx"][2]
    assert second["location"]["attempt"] == _attempt(got, 0, 2)
    assert second["step_metrics"]["training_loss"] == _want_facts(case, got)["training_loss"]
    assert second["step_metrics"]["scalars"]["loss"] == _want_facts(case, got)["logged_loss"]
    assert second["batch_context"].get("references", []) == _want_facts(case, got)["references"]


@served
def test_the_mcp_server_reads_the_first_attempt_at_12480_on_its_own(cases):
    got = cases["rollback"]
    old = EXPECTED["cases"]["rollback"]["attempt_1_at_12480_rank_0"]
    first = got["mcp"]["ctx"][old["attempt"]]
    assert first["location"]["attempt"] == _attempt(got, 0, old["attempt"])
    assert [r["ref"]["indices"] for r in first["batch_context"]["references"]] == old["indices"]
    assert isinstance(first["step_metrics"]["training_loss"]["value"], float) is old["training_loss_finite"]
    assert first["step_metrics"].get("scalars") == old["logged_loss"]


# Coverage: the withheld rank degrades it, the withheld optional layer does not.

@pytest.mark.parametrize("case", CASES)
@served
def test_only_the_withheld_rank_degrades_required_coverage(cases, case):
    got, want = cases[case], EXPECTED["cases"][case]
    report = got["report"]
    assert report["coverage"]["degraded_required_checks"] == []
    for state in (report["progress"]["run_state"], got["cli"]["run_state"], got["mcp"]["status"]["run_state"]):
        unknown = [r["ranks"] for r in state["reasons"] if r["code"] == "ranks_unknown"]
        assert unknown == ([want["ranks_missing"]] if want["degraded_required"] else [])
        if not want["degraded_required"] and not want["incidents"]:
            assert state == {"reasons": [], "state": "healthy"}


@pytest.mark.parametrize("case", [case for case in CASES if not _run_wide(case)])
@served
def test_the_run_state_lists_the_observations_in_its_own_words(cases, case):
    """The run state of the evidence command, the report and MCP's status: the planted observations in the
    product's sentence, one for each kind and step (the ranks that show a kind at a step are one group there), and
    no such sentence where nothing was observed."""
    got = cases[case]
    groups = list(dict.fromkeys((i["kind"], i["step"]) for i in EXPECTED["cases"][case]["incidents"]
                                if i["class"] == "observation"))
    want = [EXPECTED["run_state_words"]["observations"].format(
        count=len(groups), s="" if len(groups) == 1 else "s", kinds=", ".join(dict.fromkeys(k for k, _ in groups)))]
    for state in (got["report"]["progress"]["run_state"], got["cli"]["run_state"], got["mcp"]["status"]["run_state"]):
        assert [r["detail"] for r in state["reasons"] if r["code"] == "observations"] == (want if groups else []), state


WORLD = f"world size {EXPECTED['world_size']}"


@served
def test_the_withheld_rank_and_its_reason_on_each_surface(cases):
    got = cases["no_rank1"]
    [missing] = EXPECTED["cases"]["no_rank1"]["ranks_missing"]
    [state] = [s for s in got["report"]["scope"]["rank_states"] if s["rank"] == missing]
    assert state["state"] == "nothing_stored" and WORLD in (state["reason"] or "")
    [entry] = [x for x in got["cli"]["ranks"] if x["rank"] == missing]
    assert entry["detection"]["state"] == "nothing_stored" and WORLD in entry["detection"]["reason"]
    [line] = [x for x in got["cli_text"].splitlines() if x.strip().startswith(f"- rank {missing} (")]
    assert line.strip().startswith(f"- rank {missing} (nothing_stored): ") and WORLD in line
    [line] = [x for x in got["md"].splitlines() if x.startswith(f"- **Rank** `{missing}`: ")]
    assert line.startswith(f"- **Rank** `{missing}`: `nothing_stored` · `") and WORLD in line, line
    status = got["mcp"]["status"]
    assert status["ranks"]["unknown"]["ranks"] == str(missing)
    [entry] = [r for r in status["per_rank"] if r["rank"] == missing]
    assert {key: entry[key] for key in ("report", "judged", "last_step")} == {
        "report": "nothing_stored", "judged": False, "last_step": None}


@pytest.mark.parametrize("case", CASES)
@served
def test_the_server_status_names_a_rank_that_never_wrote_only_after_the_watchdog_s_time(cases, case):
    """Before the watchdog's time the status does not yet name the rank that never wrote, and never lists it as a rank
    at all, healthy or not; after it, the rank is missing and the watchdog's observation says it never connected."""
    got = cases[case]
    want = EXPECTED["cases"][case].get("watchdog", EXPECTED["watchdog_when_every_rank_wrote"])
    missing = EXPECTED["cases"][case]["ranks_missing"]
    for status in got["statuses"]:
        assert not [r for r in status.get("ranks", []) if r["rank"] in missing], status
    final = got["http_status"]
    assert final["missing_ranks"] == want["missing_ranks"]
    assert [{key: i.get(key) for key in w} for i, w in zip(final["incidents"], want["incidents"])] == want["incidents"]
    assert len(final["incidents"]) == len(want["incidents"])
    assert [r["rank"] for r in final["ranks"]] == EXPECTED["cases"][case]["ranks_recorded"]


# The optional layer.

@pytest.mark.parametrize("case", ["clean", "no_layer"])
@served
def test_the_optional_layer_is_declared_read_where_watched_and_never_made_up(cases, case):
    got, want = cases[case], EXPECTED["cases"][case]
    assert (LAYER in got["page"]["layers"]) is want["layer_watched"]
    declared = got["report"]["provenance"]["capture"]["layers"]["value"]
    assert len(declared) == want["layers_declared"] and (LAYER in declared) is want["layer_watched"]
    for session in (1, 2):
        changes = got["mcp"]["ctx"][session]["layer_changes"]
        assert changes["layers_total"] == want["layers_declared"]
        if not want["layer_watched"]:
            assert LAYER not in {row["module"] for row in changes["top"]}
    if not want["layer_watched"]:
        def keyed(value):
            if isinstance(value, dict):
                return {str(key): keyed(inner) for key, inner in value.items()}
            return [keyed(inner) for inner in value] if isinstance(value, list) else value

        text = "".join(json.dumps(keyed(got[key])) for key in ("report", "cli", "http", "mcp"))
        assert f'"{LAYER}"' not in text and f"`{LAYER}`" not in got["md"]


# Another attempt order on the server's side, and the Lightning twin.

@served
def test_the_store_takes_the_attempt_that_loaded_the_save_as_the_later_one_when_its_rows_arrive_first(cases):
    """The order case reaches the server in two passes of its folder reader over one store, the second session's rows
    first (`served.arrival`); the session that loaded the other's save is the later one (`served.later`), and every
    rank's stored order of attempts (attempts.json, oldest first) ends with it."""
    got, want = cases["order"], EXPECTED["cases"]["order"]
    later = want["served"]["later"]
    for rank in want["ranks_recorded"]:
        assert got["stored_order"][rank] == [_attempt(got, rank, n) for n in sorted(want["served"]["arrival"],
                                                                                 key=lambda n: n == later)]
        entries = got["attempts_json"][rank]["attempts"]
        assert [e["attempt"] for e in entries] == got["stored_order"][rank] and {e["by"] for e in entries} == {"rows"}


@served
def test_the_first_judgment_is_behind_while_the_older_session_awaits_its_turn(cases, tmp_path):
    """Hold the judge after the second folder pass until both earlier sessions have been stored."""
    from tensorquill.evidence_status import read_server_report
    from test_judge_cross_and_bad_parts import Server, _looks, _wait

    got = cases["order"]
    ranks = EXPECTED["cases"]["order"]["ranks_recorded"]
    server = Server(tmp_path)
    folders = {r: server.store / "runs" / RUN / f"rank={r}" for r in ranks}

    def current():
        return all(read_server_report(folder)["state"] == "current" for folder in folders.values())

    for number in (1, 2):
        server.records = got["passes"] / f"pass{number}"
        try:
            server.start()
            _wait(lambda: all(_held(server.store, r) == number and
                              _read_to_end(server.store, server.records / f"{RUN}.rank{r}.jsonl")
                              for r in ranks), "both ranks stored")
            if number == 2:
                for rank, folder in folders.items():
                    old = read_server_report(folder)
                    assert old["state"] == "behind" and old["stored"] == (_attempt(got, rank, 2), LAST)
            _looks(server.judge(), current, "both ranks judged")
            for rank, folder in folders.items():
                report = read_server_report(folder)["report"]
                assert (report["attempt"], report["last_step"]) == (_attempt(got, rank, 2), LAST)
                hits = [i["step"] for i in report["incidents"] if i["kind"] == "resume_data_mismatch"]
                assert hits == ([] if number == 1 else [EXPECTED["resumed_at"]])
        finally:
            server.stop()


@pytest.mark.parametrize("case", TWIN)
def test_the_lightning_twin_gives_the_plain_loop_s_evidence(request, case):
    """The same plant trained by Lightning: every fact the plain loop's tests read from the evidence command and the
    report JSON, compared with the expected file in the same way; the records differ from the plain loop's only by the
    fields the integration's documents name and those every session writes anew (`lightning_differences`), field by
    field and record by record."""
    if find_spec("lightning") is None:
        pytest.skip("Lightning is not installed")
    got = request.getfixturevalue("twin")[case]
    _check_the_evidence_command(got, case)
    _check_the_report_json(got, case)
    differences = EXPECTED["lightning_differences"]
    for rank in EXPECTED["cases"][case]["ranks_recorded"]:
        twin_rows, plain_rows = got["records"][rank], got["plain_records"][rank]
        assert len(twin_rows) == len(plain_rows)
        added = {key for row in twin_rows for key in row} - {key for row in plain_rows for key in row}
        assert sorted(added) == differences["record_keys_added"]
        for twin_row, plain_row in zip(twin_rows, plain_rows):
            differ = sorted(key for key in set(twin_row) | set(plain_row) if twin_row.get(key) != plain_row.get(key))
            assert set(differ) <= set(differences["record_keys_added"]) | set(differences["per_session"]), (
                twin_row.get("step"), differ)
    assert got["manifest"]["capture"]["data_wait"] is differences["manifest_capture_data_wait"]
