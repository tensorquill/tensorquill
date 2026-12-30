"""The page `tensorquill-server --ui` serves, in a real browser (Playwright, Chromium): an incident's address opens the
finding it named (from the run's list, its ribbon or the address itself), after a reload, the browser's back and
forward, a rollback that writes the same step again, and an earlier finding of the same kinds that arrives late at the
front of the list, or the page's own sentence for why that finding is gone, and never another finding in its place.
The guidance stored with a finding is shown as text under the page's policy, also where its run text holds markup.

Each test starts its own server on free ports and stops it. It waits for
what the store or the page shows, never for a time."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import unquote

import pytest

from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, judged

sync_api = pytest.importorskip("playwright.sync_api", reason="playwright is not installed (the dev extra holds it)")
expect = sync_api.expect

pytestmark = [
    pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built"),
    pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed"),
]

RUN = "rolled-run"
ROLLED = 12480
FIRST, SECOND = 1766620000000, 1766620600000
# The one upper bound of every wait in this file: the browser's launch, the server's start and its judge's intake, each
# report the judge writes, and every action, navigation and expectation of the page. Each wait is for a state the
# server or the page shows; the bound only says when to give up, and is long enough for a first start on a loaded machine.
WAIT_S = 240
# An Xid error at step 12,480: a `hardware_errors` incident, a kind whose record names no attempt of its own.
XID = {"system": {"nvml": {"xid": [79]}}}


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args):
    return {**browser_type_launch_args, "timeout": WAIT_S * 1000}


def _ready(served: Served, page) -> str:
    """The page's address, once `served`'s server is up, its judge's intake is on and it has said where the page is;
    the page's actions, navigations and expectations are bounded by WAIT_S from here."""
    page.set_default_timeout(WAIT_S * 1000)
    expect.set_options(timeout=WAIT_S * 1000)
    served.wait_for(lambda: served.address is not None, "the server's start", timeout=WAIT_S)
    served.wait_for(served.intake_on, "the judge intake to come on", timeout=WAIT_S)
    served.wait_for(lambda: f"the page: http://{served.address}/" in served.said(), "the page's address", timeout=WAIT_S)
    return f"http://{served.address}/"


def _lines(attempt: int, steps: range, ts: float) -> str:
    """One attempt's records of rank 0, with an Xid error at step 12,480."""
    out = []
    for at, step in enumerate(steps):
        record = {"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": attempt, "step": step, "ts": ts + at,
                  "grad_norm": 1.0, "loss": 1.0, **(XID if step == ROLLED else {})}
        out.append(json.dumps(record) + "\n")
    return "".join(out)


def _report(store: Path) -> dict:
    return json.loads((store / "runs" / RUN / "rank=0" / "incidents.json").read_text(encoding="utf-8"))


def _judged_attempt(store: Path, attempt: int, last: int) -> bool:
    return judged(store, RUN, {0: last}) and _report(store).get("attempt") == attempt


def test_an_address_of_the_first_attempt_opens_its_finding_or_says_it_was_replaced(tmp_path, page):
    records = tmp_path / "records"
    records.mkdir()
    file = records / f"{RUN}.rank0.jsonl"
    file.write_text(_lines(FIRST, range(ROLLED - 10, ROLLED + 3), 1000.0), encoding="utf-8")
    served = Served(tmp_path, records, tmp_path / "store", "--ui", wait=False)
    try:
        base = _ready(served, page)
        served.wait_for(lambda: _judged_attempt(tmp_path / "store", FIRST, ROLLED + 2), "the first attempt's report",
                        timeout=WAIT_S)

        # The run's list links the finding by its identity, which holds its attempt.
        page.goto(base + f"#/runs/{RUN}")
        link = page.locator("a.incident-row").first
        expect(link).to_contain_text(re.compile("12,?480"))
        href = link.get_attribute("href")
        assert unquote(href).endswith(f"~attempt={FIRST}"), href
        # The ribbon's mark is followed and lands on the finding it names; the list's link lands on the same one.
        page.locator(".ribbon-holder a").first.click()
        expect(page).to_have_url(base + href)
        expect(page.locator("h1.headline")).to_contain_text(re.compile("12,?480"))
        expect(page.locator("details.raw pre")).to_contain_text(f'"attempt": {FIRST}')
        page.go_back()
        page.locator("a.incident-row").first.click()
        expect(page).to_have_url(base + href)
        expect(page.locator("details.raw pre")).to_contain_text(f'"attempt": {FIRST}')
        direct = page.url

        # A rollback: the second attempt resumes at 12,478 and writes 12,480 again, with an Xid error again.
        with file.open("a", encoding="utf-8") as out:
            out.write(_lines(SECOND, range(ROLLED - 2, ROLLED + 5), 5000.0))
        served.wait_for(lambda: _judged_attempt(tmp_path / "store", SECOND, ROLLED + 4), "the second attempt's report",
                        timeout=WAIT_S)
        stored = [i for i in _report(tmp_path / "store")["incidents"] if i["kind"] == "hardware_errors"]
        assert [(i["step"], i["attempt"]) for i in stored] == [(ROLLED, SECOND)], stored

        # The attempts are start times, said as their UTC date and time.
        replaced = ("It named a finding of the attempt started 2025-12-24 23:46:40 UTC, which was replaced: step 12,480 of "
                    "rank 0 now belongs to the attempt started 2025-12-24 23:56:40 UTC. This page shows no other incident in "
                    "its place.")
        page.reload()
        expect(page.locator("h1.headline")).to_have_text("No incident of this run has this identity now.")
        expect(page.locator("main")).to_contain_text(replaced)
        expect(page.locator("details.raw")).to_have_count(0)

        # Back to the run's list, whose link now names the second attempt; forward again to the old address.
        page.go_back()
        expect(page).to_have_url(re.compile(re.escape(f"#/runs/{RUN}") + "$"))
        link = page.locator("a.incident-row").first
        expect(link).to_have_attribute("href", re.compile(re.escape(f"~attempt%3D{SECOND}") + "$"))
        expect(page.locator(".ribbon-holder a").first).to_have_attribute("href", link.get_attribute("href"))
        page.go_forward()
        assert page.url == direct
        expect(page.locator("main")).to_contain_text(replaced)
        expect(page.locator("details.raw")).to_have_count(0)

        # The new finding opens under its own address, never under the old one.
        page.go_back()
        page.locator("a.incident-row").first.click()
        expect(page.locator("details.raw pre")).to_contain_text(f'"attempt": {SECOND}')
        page.goto(direct)
        expect(page.locator("main")).to_contain_text(replaced)
    finally:
        served.stop()



def test_a_late_older_answer_leaves_a_newer_failure_on_the_served_incident_page(tmp_path, page):
    """The incident page's series read is held; the run's next read fails; the held, older answer then arrives. The page
    stays last known, with the failure, its reason and the age of its last good read, and draws fresh again only once a
    read succeeds. The page's clock is Playwright's: time moves only when the test moves it."""
    records = tmp_path / "records"
    records.mkdir()
    # Rank 0's gradient norm near 1 for 60 steps, 100 at step 50: a gradient spike, whose page reads the norm's series.
    (records / f"{RUN}.rank0.jsonl").write_text("".join(json.dumps(
        {"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": FIRST, "step": step, "ts": 1000.0 + step,
         "grad_norm": 100.0 if step == 50 else 1.0 + 0.01 * (step % 5), "loss": 1.0}) + "\n" for step in range(60)), encoding="utf-8")
    served = Served(tmp_path, records, tmp_path / "store", "--ui", wait=False)
    held = []
    summary = re.compile(r".*/v1/runs/" + re.escape(RUN) + r"$")
    series = re.compile(r".*/series\?.*")
    try:
        base = _ready(served, page)
        served.wait_for(lambda: _judged_attempt(tmp_path / "store", FIRST, 59), "the attempt's report", timeout=WAIT_S)
        assert [i["kind"] for i in _report(tmp_path / "store")["incidents"]] == ["grad_spike"]
        page.clock.install()
        page.route(series, held.append)
        given_up = []
        page.on("requestfailed", given_up.append)
        page.goto(base + f"#/runs/{RUN}")
        with page.expect_request(series):
            page.locator("a.incident-row").first.click()
        expect(page.locator("h1.headline")).to_contain_text("50")
        now = page.locator(".coverage-now li")
        expect(now.first).to_have_text(re.compile(r"^As the server's status written at \d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC gives it:$"))
        expect(page.locator(".coverage-now")).to_contain_text("Rank 0's report is current: judged through step 59")
        assert held, "the incident page read no series"

        # The run's next read fails, with the series read still out.
        page.route(summary, lambda route: route.fulfill(status=503, body="busy"))
        page.clock.pause_at(page.evaluate("new Date(Date.now() + 1000).toISOString()"))
        page.clock.run_for(5000)
        trouble = page.locator(".read-trouble")
        expect(trouble).to_be_visible()
        expect(trouble).to_contain_text("answered 503")
        expect(now.first).to_have_text(re.compile(r"^Last known, read \d+ s ago: As the server's status written at "))
        for at in range(now.count()):
            assert now.nth(at).text_content().startswith("Last known, read "), now.nth(at).text_content()
        assert page.locator("main [data-last-known]").count() > 0

        # The held, older answer arrives now (each read the page still waits for): it is not drawn as fresh, and the
        # failure stays. A read of the runs list after it is answered lets the page take the late answer in first.
        live = [route for route in held if route.request not in given_up]
        assert live, "the page gave up every series read it made"
        for route in live:
            with page.expect_event("requestfinished", lambda request, route=route: request == route.request):
                route.continue_()
        held.clear()
        page.evaluate("() => fetch('./v1/runs?page_size=1').then((answer) => answer.text())")
        # The series was never drawn before the failure, and the late answer draws nothing (its note stays empty, also of the
        # last-known words): the next good read draws it.
        assert [note.text_content() for note in page.locator(".chart-note").all()] in ([], [""])
        expect(trouble).to_be_visible()
        expect(trouble).to_contain_text("answered 503")
        age = int(re.match(r"Last known, read (\d+) s ago", now.first.text_content()).group(1))
        page.clock.run_for(10000)
        expect(now.first).to_have_text(re.compile(rf"^Last known, read {age + 10} s ago: "))

        # A good read draws the page fresh again. The clock runs on from here, so that the page's next try and the time
        # each read may take (20 s) pass alike.
        page.unroute(summary)
        page.unroute(series)
        page.clock.resume()
        expect(trouble).to_be_hidden()
        expect(now.first).to_have_text(re.compile(r"^As the server's status written at "))
        expect(page.locator(".chart-note")).to_have_text(re.compile(r"^The shaded band"))
        assert page.locator("main [data-last-known]").count() == 0
    finally:
        for route in held:
            route.abort()
        served.stop()


GROUPED = 40
SPIKE = {"grad_norm": 1e6, "training_loss": {"name": "objective", "value": "nan", "contributions": 1}}


def _batch_lines(rank: int, grouped: int, last: int) -> str:
    """One attempt of `rank` with a batch on each step, and a gradient spike and a NaN loss on one update: two findings
    of two kinds that share that update's batch, which the run's list shows as one group."""
    out = []
    for step in range(last + 1):
        sample = step + 1000 * rank
        record = {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": FIRST + rank, "step": step,
                  "ts": 1000.0 + step, "grad_norm": 1.0, "loss": 1.0, "microbatches": 1, "step_skipped": False,
                  "data": {"batches": 1, "train_batches": 1, "batch_hash": f"v2:{sample:016x}",
                           "microbatches": [{"mb": 0, "ref": {"indices": [sample]}}]},
                  **(SPIKE if step == grouped else {})}
        out.append(json.dumps(record) + "\n")
    return "".join(out)


def _expand_every_group(page, count: int) -> None:
    """Open each group of the run's list that is drawn closed, once the list shows `count` groups."""
    groups = page.locator("details.related")
    expect(groups).to_have_count(count)
    for at in range(count):
        group = groups.nth(at)
        if group.get_attribute("open") is None:
            group.locator(":scope > summary").click()
        expect(group).to_have_attribute("open", "")


def test_each_member_of_a_group_keeps_its_own_address_when_an_earlier_finding_arrives_late(tmp_path, page):
    records = tmp_path / "records"
    records.mkdir()
    (records / f"{RUN}.rank0.jsonl").write_text(_batch_lines(0, GROUPED, GROUPED + 5), encoding="utf-8")
    store = tmp_path / "store"
    served = Served(tmp_path, records, store, "--ui", wait=False)
    try:
        base = _ready(served, page)
        served.wait_for(lambda: judged(store, RUN, {0: GROUPED + 5}), "rank 0's report", timeout=WAIT_S)

        # The group is expanded, and its lead and its member are each opened by their own link and show their own record.
        page.goto(base + f"#/runs/{RUN}")
        held = {}
        for member in (False, True):
            _expand_every_group(page, 1)
            link = page.locator("details.related a.incident-row" if member else "a.incident-row").first
            href = link.get_attribute("href")
            link.click()
            expect(page).to_have_url(base + href)
            raw = page.locator("details.raw pre")
            expect(raw).to_contain_text(f'"step": {GROUPED}')
            kind = json.loads(raw.text_content())["kind"]
            held[href] = kind
            page.go_back()
        assert sorted(held.values()) == ["grad_spike", "non_finite"], held

        # Rank 1 arrives late with the same two kinds ten steps earlier: two findings of each kind, the new ones first.
        (records / f"{RUN}.rank1.jsonl").write_text(_batch_lines(1, GROUPED - 10, GROUPED + 5), encoding="utf-8")
        served.wait_for(lambda: judged(store, RUN, {0: GROUPED + 5, 1: GROUPED + 5}), "rank 1's report", timeout=WAIT_S)
        page.reload()
        expect(page.locator("details.related")).to_have_count(2)
        expect(page.locator("a.incident-row").first.locator(".steps")).to_have_text(f"Step {GROUPED - 10}")

        # Each address held from before, refreshed, still shows its own finding of rank 0 at step 40, never a neighbour.
        for href, kind in held.items():
            page.goto(base + href)
            page.reload()
            raw = page.locator("details.raw pre")
            expect(raw).to_contain_text(f'"kind": "{kind}"')
            shown = json.loads(raw.text_content())
            assert (shown["kind"], shown["rank"], shown["step"]) == (kind, 0, GROUPED), shown

        # After the refresh the groups are collapsed; expanded again, each held address is still its finding's link.
        page.goto(base + f"#/runs/{RUN}")
        expect(page.locator("details.related")).to_have_count(2)
        expect(page.locator("details.related[open]")).to_have_count(0)
        for href, kind in held.items():
            _expand_every_group(page, 2)
            link = page.locator(f'a.incident-row[href="{href}"]')
            expect(link).to_have_count(1)
            link.click()
            expect(page.locator("details.raw pre")).to_contain_text(f'"kind": "{kind}"')
            assert json.loads(page.locator("details.raw pre").text_content())["rank"] == 0
            page.go_back()
    finally:
        served.stop()


# Run text a page must show as text: markup with an event handler, a mark that turns the reading direction and a
# control character, as the name of the identified training loss. The judge's catalog stores the last two as escapes.
HOSTILE = "<img src=x onerror=window.__ran=1>\u202eevil\u0007"
SHOWN = "<img src=x onerror=window.__ran=1>\\u202eevil\\x07"
WATCH = ("window.__violations = []; document.addEventListener('securitypolicyviolation',"
         " (event) => window.__violations.push(event.violatedDirective));")
OWN_TAGS = {"H2", "H3", "P", "UL", "LI", "DETAILS", "SUMMARY"}
OWN_ATTRIBUTES = {"class", "id", "aria-labelledby"}


def test_hostile_run_text_in_stored_guidance_is_shown_as_text_under_the_page_s_policy(tmp_path, page):
    records = tmp_path / "records"
    records.mkdir()
    lines = [json.loads(line) for line in _batch_lines(0, GROUPED, GROUPED + 5).splitlines()]
    lines[GROUPED]["training_loss"] = {**SPIKE["training_loss"], "name": HOSTILE}
    (records / f"{RUN}.rank0.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    store = tmp_path / "store"
    served = Served(tmp_path, records, store, "--ui", wait=False)
    try:
        base = _ready(served, page)
        served.wait_for(lambda: judged(store, RUN, {0: GROUPED + 5}), "rank 0's report", timeout=WAIT_S)
        (stored,) = [i for i in _report(store)["incidents"] if i["kind"] == "non_finite"]
        assert SHOWN in stored["guidance"]["observed"]["summary"], stored["guidance"]["observed"]

        # The loss is one member of the update's group: opened from the expanded group by its own link.
        page.add_init_script(WATCH)
        page.goto(base + f"#/runs/{RUN}")
        for selector in ("a.incident-row", "details.related a.incident-row"):
            _expand_every_group(page, 1)
            page.locator(selector).first.click()
            expect(page.locator("details.raw pre")).to_contain_text(f'"step": {GROUPED}')
            if json.loads(page.locator("details.raw pre").text_content())["kind"] == "non_finite":
                break
            page.go_back()
        section = page.locator("section.guidance")
        expect(section.locator("h3")).to_have_count(9)
        expect(section).to_contain_text(SHOWN)
        nodes = section.evaluate("(part) => [...part.querySelectorAll('*')].map((n) => "
                                 "[n.tagName, n.className, n.getAttributeNames(), n.getAttribute('data-fold')])")
        for tag, css, names, fold in nodes:
            assert tag in OWN_TAGS, tag
            if fold is not None:
                assert (tag, css) == ("DETAILS", "guidance-line")
                assert re.fullmatch(r"qualification-[0-8]-(0|[1-9][0-9]*)", fold), fold
                names.remove("data-fold")
            assert set(names) <= OWN_ATTRIBUTES, names
        assert page.locator("main img").count() == 0
        raw = page.locator("details.raw pre").text_content()
        assert "guidance" not in raw and json.loads(raw)["training_loss"]["name"] == SHOWN
        assert not re.search(r'"(?:references|indices|ref|ids)"\s*:', raw)
        assert page.evaluate("window.__violations") == [] and page.evaluate("window.__ran") is None
        # The check can fail: a handler put on the page by hand is refused, reported, and does not run.
        page.evaluate("() => { const image = document.createElement('img'); image.setAttribute('onerror', 'window.__ran = 1');"
                      " image.src = 'data:,x'; document.body.append(image); }")
        page.wait_for_function("window.__violations.length > 0")
        assert page.evaluate("window.__violations") == ["script-src-attr"] and page.evaluate("window.__ran") is None
    finally:
        served.stop()


def _stopped_store(base: Path) -> Path:
    """A run `r` of two ranks of ten steps a real server stored, the judge's reports put through its intake, the server
    stopped: the folder of the run."""
    import _store_server as server_of
    from tensorquill import evidence as ev
    from tensorquill import judge as jd

    store = base / "store"
    with server_of.Server(store, base / "state", judge=True) as server:
        for rank in (0, 1):
            server_of.put(server.endpoint, "r", rank, list(range(10)))
        assert server_of.until(lambda: all(server_of.stored(store, "r", rank) == list(range(10)) for rank in (0, 1)))
        for rank in (0, 1):
            report = {**server_of.report("r", rank, 1, 9), "checked": list(ev.SERVER_KINDS),
                      "thresholds": jd.report_thresholds({}),
                      "kind_checks": ev.kind_checks(dict.fromkeys(ev.INPUT_NEEDS, 10), [])}
            assert server_of.judge_put(server, "r", rank, report) == 204
        folder = store / "runs" / "r"
        assert server_of.until(lambda: all((folder / f"rank={rank}" / "incidents.json").exists() for rank in (0, 1)))
    return folder


def test_a_status_damaged_on_disk_is_said_not_read_and_nothing_reads_healthy_by_it(tmp_path, page):
    """The run's `watchdog.json`, written by a real server, then given a `summary` that is a number, a rank entry that is
    null and an incident whose kind is a list holding a path-like text: served by a viewer, the run's view says what
    was not read and lists no such incident, the runs list does not call the run judged with nothing fired, the ranks
    view does not say every rank finished, no path-like text is on any of them, and the console holds no error. The
    same status undamaged reads healthy in all three."""
    from _store_server import Server

    folder = _stopped_store(tmp_path)
    written = json.loads((folder / "watchdog.json").read_text(encoding="utf-8"))
    whole = {**written, "replica": {"covers": {"0": [1, 9], "1": [1, 9]}}}
    hidden = "/home/someone/private/run-browser"
    damaged = json.loads(json.dumps(whole))
    damaged.update(summary=3, incidents=[{"kind": [hidden], "class": "observation", "step": 3, "sentence": "a damaged entry"}])
    damaged["ranks"][1] = None
    said = ("Part of this run's status could not be read (incidents, ranks[], summary: not of the type the server writes),"
            " so it is not shown.")
    errors: list[str] = []
    page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(WAIT_S * 1000)
    expect.set_options(timeout=WAIT_S * 1000)
    for status, healthy in ((whole, True), (damaged, False)):
        (folder / "watchdog.json").write_text(json.dumps(status), encoding="utf-8")
        with Server(folder.parent.parent, tmp_path / f"viewer-{healthy}", "--ui", viewer=True) as viewer:
            base = f"http://{viewer.http}/"
            page.goto(base + "#/runs/r")
            expect(page.locator("#incidents-head .count")).to_have_text("0")
            if healthy:
                expect(page.locator(".verdict")).to_contain_text("Nothing fired")
                expect(page.locator(".under-verdict")).to_have_count(0)
            else:
                expect(page.locator(".verdict, .under-verdict p").filter(has_text=said)).to_have_count(1)
                expect(page.locator(".verdict")).not_to_contain_text("Nothing fired")
            shown = page.locator("main").inner_text()
            page.goto(base + "#/runs")
            mark = page.locator(".mark-cell svg").first
            if healthy:
                expect(mark).to_have_attribute("aria-label", "Judged, nothing fired")
            else:
                expect(mark).to_have_attribute("aria-label", re.compile("^Not judged whole"))
            shown += page.locator("main").inner_text()
            page.goto(base + "#/runs/r/ranks")
            expect(page.locator(".rank-list .rank-row").nth(2)).to_be_visible()
            headline = page.locator("h1.headline").inner_text()
            assert (headline == "2 of 2 ranks finished.") is healthy, headline
            shown += page.locator("main").inner_text()
            page.goto("about:blank")
        assert hidden not in shown and "someone" not in shown
    assert errors == [], errors


def test_a_late_training_part_at_the_same_tip_withholds_the_clear_comparison_until_repair(tmp_path, page):
    from _store_server import TOKEN, Server, catalog_ready, get, until
    from tensorquill import evidence, judge
    from test_judge_cross_and_bad_parts import RUN as run, _failing, _looks, _plain
    from test_judge_worker import _write

    records, store = tmp_path / "records", tmp_path / "store"
    records.mkdir()
    folder = store / "runs" / run
    rows = _plain(80, drift=0)
    for rank in rows.values():
        for row in rank[41:]:
            row["attempt"] = 2
    # Only step 40 shares a batch hash. Rank 0 delivers it after the next attempt reached step 79.
    late = rows[0].pop(40)
    files = [_write(records, run, n, rank) for n, rank in rows.items()]
    page.set_default_timeout(WAIT_S * 1000)
    expect.set_options(timeout=WAIT_S * 1000)
    with Server(store, tmp_path / "state", "--ui", records=records, judge=True) as server:
        def synced():
            size = sum(f.stat().st_size for f in files)
            assert until(lambda: get(server, "/v1/status")[1]["records"]["bytes_stored"] == size)
            assert catalog_ready(server)

        def comparison():
            return get(server, f"/v1/runs/{run}/status")[1].get("replica") or {}

        def check(state, matched, duplicate=False):
            assert catalog_ready(server)
            report = evidence.read_server_report(folder / "rank=0")
            assert report["state"] == state and report["report"]["last_step"] == 79
            typed = evidence.all_ranks_evidence(folder)
            assert (typed["kind_checks"]["duplicate_batches"]["value"] == "checked") is matched
            expected = [40] if duplicate else []
            assert [i["step"] for i in typed["run_incidents"] if i["kind"] == "duplicate_batches"] == expected
            if not matched:
                assert typed["run_state"]["state"] != "healthy"

            base = f"http://{server.http}/#/runs"
            page.goto(base)
            mark = "Needs a look" if duplicate else "Not judged whole"
            if not matched:
                mark += ": 1 rank has no current report" if state == "behind" else ": the reads of this run do not yet agree"
            expect(page.locator(".mark-cell svg").first).to_have_attribute("aria-label", re.compile("^" + mark))
            page.goto(f"{base}/{run}")
            expect(page.locator("#incidents-head .count")).to_have_text(str(len(expected)))
            if not matched:
                expect(page.locator(".verdict")).not_to_contain_text("Nothing fired")
            page.locator("#report-toggle").press("Enter")
            page.locator("#report-json").click()
            doc = json.loads(page.locator("#report-text").text_content())
            page.locator("#report-toggle").click()
            assert doc["scope"]["comparison"] == ("matched" if matched else "withheld")
            assert [r["observed_step"] for r in doc["ranks"]] == [79, 79]
            assert doc["ranks"][0]["judged_step"] == (79 if state == "current" else None)
            if not matched:
                assert doc["scope"]["reported_clear"] == 0
            assert [(i["kind"], i["step"], i["source"]) for i in doc["findings"]] == [
                ("duplicate_batches", step, "current") for step in expected
            ]
            page.goto(f"{base}/{run}/ranks")
            peers = page.locator(".rank-comparisons .rank-evidence" if matched else ".rank-summary .rank-evidence")
            expect(peers).to_contain_text("Judged peer comparisons" if matched else "Rank comparisons unavailable")
            if duplicate:
                expect(peers).to_contain_text("Duplicate batches")
            page.goto(f"{base}/{run}/incidents")
            page.locator("#detector-search").fill("duplicate_batches")
            expect(page.locator(".detector-row")).to_have_attribute("data-state", "checked" if matched else "pending")
            links = page.locator(".detector-event")
            expect(links).to_have_count(len(expected))
            if duplicate:
                links.press("Enter")
                raw = page.locator("details.raw pre")
                expect(raw).to_contain_text("duplicate_batches")
                assert json.loads(raw.text_content())["step"] == 40

        synced()
        _looks(judge.Judge(store, server.http, TOKEN), comparison, "initial comparison")
        initial = comparison()
        check("current", True)
        _write(records, run, 0, [{"schema_version": 2, "record": "scalars", "run_id": run, "rank": 0,
                                  "attempt": 2, "step": 999, "seq": 0, "ts": 80.0, "scalars": {"score": 3.0}}], "a")
        synced()
        assert any(r.get("seq") == 0 and r["step"] == 999 for r in evidence.load_records(folder, rank=0, scalars=True))
        check("current", True)
        _write(records, run, 0, [late], "a")
        synced()
        check("behind", False)
        interrupted = judge.Judge(store, server.http, TOKEN)
        _failing(interrupted, lambda path: path.endswith("/cross-rank"))
        interrupted.look()
        assert comparison() == initial
        check("current", False)
        _looks(judge.Judge(store, server.http, TOKEN), lambda: comparison()["training_parts"] != initial["training_parts"],
               "repaired comparison")
        assert comparison()["covers"] == initial["covers"]
        check("current", True, duplicate=True)


def test_only_the_theme_survives_a_local_summary_and_its_oversized_replacement(tmp_path, page):
    from tensorquill import offline
    from test_offline import _export, _report as rank_report

    records = tmp_path / "records"
    records.mkdir()
    summary = offline.scope_summary(_export(rank_report(records)), ranks=(0,))
    choice = tmp_path / "private-training-file.json"
    choice.write_bytes(summary.ljust(8 * 1024 * 1024))
    served = Served(tmp_path, records, tmp_path / "store", "--ui", wait=False)
    try:
        base = _ready(served, page)
        served.wait_for(lambda: judged(tmp_path / "store", "trial", {0: 7}), "the trial report", timeout=WAIT_S)
        page.goto(base + "#/runs/trial")
        page.locator(".local-toggle").press("Enter")
        picker = page.locator(".local-subject")
        preview = page.locator("details:has(> .local-copy) pre")
        picker.set_input_files(choice)
        expect(preview).to_have_count(1)
        aggregate = json.loads(preview.text_content())
        assert aggregate["findings"] == 1
        page.locator("#theme").press("Enter")
        assert json.loads(preview.text_content()) == aggregate

        with choice.open("ab") as file:
            file.write(b" ")
        picker.set_input_files(choice)
        expect(page.locator(".local-status.local-caution")).to_be_visible()
        expect(preview).to_have_count(0)
        assert choice.name not in page.locator("#local-panel").text_content()
        assert page.url == base + "#/runs/trial"
        assert page.evaluate("[Object.entries(localStorage), Object.entries(sessionStorage)]") == [
            [["tensorquill-theme", "light"]], []
        ]
        page.reload()
        expect(page.locator("html")).to_have_attribute("data-theme", "light")
        page.locator(".local-toggle").click()
        expect(preview).to_have_count(0)
    finally:
        served.stop()
