import assert from "node:assert/strict";
import { atFixedClock } from "./fake-dom.mjs";
import { BUSY, onOpenPage, runAnswers } from "./open-page.mjs";
import { decodedCache, read } from "../../ui/js/api.js";
import { metricReader } from "../../ui/js/catalog-data.js";
import { incidentHref, openRoute } from "../../ui/js/dom.js";
import { chartQueue } from "../../ui/js/grid-data.js";
import { gridLabel, gridTraining, gridTrainingRow, panelReading } from "../../ui/js/logic/grid.js";
import { storedTip } from "../../ui/js/logic/selection.js";
import { incidentKey } from "../../ui/js/logic/incidents.js";
import { judgeHint, readingWhy, reportsReadNote } from "../../ui/js/logic/reports.js";
import { listedEntry, listingModel } from "../../ui/js/logic/runs.js";
import { ribbonCaptionText } from "../../ui/js/logic/ribbon.js";
import { incidentsNote, verdictLines } from "../../ui/js/logic/verdict.js";
import { seriesQuery } from "../../ui/js/logic/series.js";
import { loadRun, readerFor } from "../../ui/js/run-data.js";
import { inspection } from "../../ui/js/selection.js";
import { chartGrid } from "../../ui/js/views/grid.js";

export const tests = {
  "a disputed view can clear its pin locally without resuming reads or restoring it on recovery": onOpenPage(async (page) => {
    const run = "clear-retired";
    const calls = page.serve(runAnswers(run, { state: "finished" }));
    const timers = page.hold();
    const { shell, main } = await page.open({ view: "run", run });
    const { ctx } = shell.shown();
    const pin = { run, rank: 0, sample: { step: "4", attempt: "1" }, at: 123 };
    ctx.inspect.choose("pin", pin);
    ctx.reportChanged();
    assert.equal(ctx.inspect.current().pin.stale, true);
    calls.length = 0;
    main.querySelector(".inspection-state button").listeners.click[0]();
    assert.equal(ctx.inspect.current().pin, null);
    assert.equal(main.querySelector(".inspection-state").hidden, true);
    assert.equal(main.querySelector(".investigation").hidden, true);
    assert.equal(document.activeElement.getAttribute("id"), "setup");
    let reads = 0;
    await ctx.inspect.choose("pin", pin, async () => { reads++; return pin; });
    assert.equal(reads, 0);
    assert.equal(calls.length, 0);
    assert.equal(ctx.inspect.ready, false);
    assert.equal(timers.waits(), "5000");
    await timers.fire();
    assert.equal(ctx.inspect.ready, true);
    assert.equal(ctx.inspect.current().pin, null);
  }),

  async "a retired selection owner cannot clear or replace a later mount's pending pin or comparison"() {
    const owner = {};
    let leave;
    const old = inspection(owner, { current: () => true, onTeardown: (release) => { leave = release; } });
    leave();
    const next = inspection(owner, { current: () => true });
    const pin = { run: "remount", rank: 0, sample: { step: "4", attempt: "1" } };
    const peer = { rank: 0, attempt: "1", generation: "a", id: "metric" };
    next.peer = peer;
    const held = Promise.withResolvers();
    const pending = next.choose("pin", pin, () => held.promise);
    const requested = next.current().pin;
    old.choose("dismiss");
    old.choose("escape");
    old.cancel();
    old.observe({ ranks: [{ rank: 0, attempt: 9, last_step: 4 }] });
    old.peer = null;
    const signal = old.begin();
    assert.equal(next.current().pin, requested);
    assert.equal(next.current().pin?.pending, true);
    assert.equal(next.peer, peer);
    assert.equal(signal.aborted, true);
    held.resolve({ ...pin, at: 120 });
    await pending;
    assert.equal(next.current().pin.at, 120);
  },

  "a settled disputed snapshot immediately retires all reads and retries with one visible owner": onOpenPage(async (page) => {
    const run = "settled-dispute";
    let visible = true;
    const calls = page.serve(runAnswers(run, { state: "finished" }));
    const timers = page.hold();
    const { shell, main } = await page.open({ view: "run", run }, { shows: () => visible });
    const token = shell.shown();
    const { ctx } = token;
    const old = ctx.signal;
    const at = token.lastGood;
    const point = { run, rank: 0, sample: { step: "9", attempt: "1" }, at: 42 };
    ctx.inspect.choose("pin", point);
    calls.length = 0;
    ctx.reportChanged();
    assert.equal(old.aborted, true);
    assert.equal(ctx.revalidating, true);
    assert.equal(ctx.inspect.current().pin.stale, true);
    assert.equal(ctx.inspect.current().pin.at, 42);
    assert.equal(ctx.inspect.ready, false);
    assert.equal(token.trouble.hidden, false);
    shell.tick();
    assert.doesNotMatch(main.querySelector(".context-facts").textContent, /current rank report/);
    assert.doesNotMatch(main.querySelector(".freshness").textContent, /refresh failed/i);
    assert.equal(timers.waits(), "5000");
    ctx.read(false);
    assert.equal(token.lastGood, at);
    await timers.fire();
    assert.equal(calls.filter((path) => path.endsWith("/status")).length, 1);
    assert.equal(ctx.revalidating, false);
    assert.equal(ctx.inspect.current().pin.stale, true);
    ctx.reportChanged();
    visible = false;
    await shell.seen();
    calls.length = 0;
    await timers.fire();
    assert.equal(calls.length, 0);
    visible = true;
    await shell.seen();
    assert.equal(calls.filter((path) => path.endsWith("/status")).length, 1);
  }),

  "a stored judgment without a watcher has no proof that the attempt was superseded"() {
    const ranks = [{ rank: 0, attempt: null, last_step: null, entry: null, report: { attempt: 7, last_step: 320 } }];
    const verdict = verdictLines({ incidents: [], ranks, status: null, first: 1, last: 320, parts: {} });
    assert.doesNotMatch(verdict.lead, /earlier attempt|no judge has reported/i);
    assert.match(verdict.lead, /status/i);
    assert.equal(judgeHint(ranks, 320), null);
    const ribbon = ribbonCaptionText({ ranks, last: 320, judged: 0, incidents: [] });
    const note = incidentsNote({ ranks, count: 0 });
    assert.doesNotMatch(ribbon, /latest attempts/);
    assert.doesNotMatch(note, /latest attempts/);
  },

  "a stored rank without a watcher uses the row tip for Step without acquiring live coverage": onOpenPage(async (page) => {
    const run = "stored-tips";
    const answer = runAnswers(run, { state: null, last: 320, attempt: 7, judged: null });
    let latest = 7;
    const calls = page.serve((path) => {
      if (!path.includes("/rows?")) return answer(path);
      const from = new URL(path, "http://localhost").searchParams.get("from_step");
      return { rows: [{ run_id: run, rank: 0, step: Number(from ?? 1), attempt: from ? 7 : 2 }],
        stored_through: { step: 320, attempt: latest } };
    });
    const { shell } = await page.open({ view: "run", run }, { polls: false });
    const ctx = shell.shown().ctx;
    const data = await loadRun(run, { reports: false });
    assert.equal(data.ranks[0].attempt, null);
    assert.equal(data.ranks[0].last_step, null);
    assert.equal(data.hasJudge, false);
    assert.equal(data.starts[0].attempt, 2);
    assert.deepEqual(storedTip(data, 0), { first: 1, step: 320, attempt: 7 });
    const owner = gridTraining(run, data, {}, 0);
    const point = owner.coordinate("250");
    const changed = { rows: [{ run_id: run, rank: 0, step: 250, attempt: 7 }], stored_through: { attempt: 7, step: 321 } };
    assert.equal(gridTrainingRow(changed, point, 123), null);
    const conflict = { ...data, ranks: [{ ...data.ranks[0], attempt: 7, last_step: 320 }] };
    assert.equal(gridTraining(run, conflict, {}, 0), null);
    ctx.inspect.observe(conflict);
    assert.equal(ctx.inspect.ready, false);
    const grid = chartGrid(run, ctx);
    ctx.inspect.observe(data);
    grid.update(data);
    grid.accept({ generation: "g", items: [], scan_complete: true }, {});
    const input = grid.element.querySelector(".inspect-step");
    assert.equal(input.disabled, false);
    assert.equal(grid.element.querySelector(".grid-live").disabled, true);
    const enter = async (step) => {
      input.value = String(step);
      input.listeners.keydown[0]({ key: "Enter" });
      await new Promise(setImmediate);
    };
    await enter(286);
    assert.ok(calls.some((path) => path.includes("from_step=286&to_step=287")));
    assert.deepEqual(ctx.inspect.current().pin.sample, { step: "286", attempt: "7" });
    assert.equal(ctx.inspect.current().pin.basis.attempt, 7);
    latest = 8;
    await enter(190);
    assert.equal(ctx.inspect.current().pin.stale, true);
    assert.equal(ctx.inspect.current().pin.sample.step, "286");
  }),

  "an unprobed stored rank gets its own head before exact entry and rechecks it after a refresh": onOpenPage(async (page) => {
    const run = "other-rank";
    const answer = runAnswers(run, { state: null, ranks: [0, 1], judged: null });
    const calls = page.serve((path) => {
      if (!path.includes("/rows?")) return answer(path);
      const rank = path.includes("/ranks/1/") ? 1 : 0;
      const from = new URL(path, "http://localhost").searchParams.get("from_step");
      return { rows: [{ run_id: run, rank, step: Number(from ?? 1), attempt: rank + 1 }],
        stored_through: { step: rank ? 320 : 10, attempt: rank + 1 } };
    });
    const { shell } = await page.open({ view: "run", run }, { polls: false });
    const ctx = shell.shown().ctx;
    const data = await loadRun(run, { reports: false });
    const grid = chartGrid(run, ctx);
    ctx.inspect.observe(data);
    grid.update(data);
    grid.accept({ generation: "g", items: [], scan_complete: true }, {});
    calls.length = 0;
    const select = grid.element.querySelector("select");
    select.value = "1";
    select.listeners.change[0]();
    await new Promise(setImmediate);
    const input = grid.element.querySelector(".inspect-step");
    assert.equal(input.disabled, false);
    assert.equal(calls.filter((path) => path.endsWith("/ranks/1/rows?page_size=1")).length, 1);
    input.value = "250";
    input.listeners.keydown[0]({ key: "Enter" });
    await new Promise(setImmediate);
    const point = ctx.inspect.current().pin;
    assert.equal(point.rank, 1);
    assert.deepEqual(point.sample, { attempt: "2", step: "250" });
    calls.length = 0;
    await shell.refresh();
    assert.ok(calls.some((path) => path.endsWith("/ranks/1/rows?page_size=1")));
    assert.ok(!ctx.inspect.current().pin.stale);
  }),

  "an invalid status or mismatched stored rank cannot substitute for a missing watcher": onOpenPage(async (page) => {
    const run = "no-proof";
    const answer = runAnswers(run, { state: null, judged: null });
    let malformed = true;
    page.serve((path) => {
      if (malformed && path.endsWith("/status")) return { ranks: "bad" };
      if (path.includes("/rows?")) return { rows: [{ run_id: run, rank: malformed ? 0 : 1, step: 0, attempt: 1 }],
        stored_through: { step: 9, attempt: 1 } };
      return answer(path);
    });
    for (malformed of [true, false]) {
      const data = await loadRun(run, { reports: false });
      assert.equal(gridTraining(run, data, {}, 0), null);
    }
  }),

  "a stored measurement remains inspectable without a running watcher but follow stays off": onOpenPage(async (page) => {
    for (const state of [null, "server_stopped"]) {
      const run = "recorded-" + state;
      const answer = runAnswers(run, { state, status: { server_running: false } });
      let busy = false;
      page.serve((path) => busy && path.endsWith("/status") ? BUSY : answer(path));
      const { shell } = await page.open({ view: "run", run }, { polls: false });
      const control = shell.shown().ctx.inspect;
      const sample = { step: "4", attempt: "1" };
      const point = { run, rank: 0, sample, id: "stored", generation: "original", history: "resolved" };
      const exact = async (target) => ({ ...target, at: 120, status: "available", item: { ...sample, value: 0 } });
      await control.choose("pin", point, exact);
      assert.equal(control.current().pin?.item?.value, 0);
      await control.choose("live", point, exact);
      assert.ok(!control.current().following);
      assert.equal(control.current().pin.at, 120);
      busy = true;
      await shell.refresh();
      assert.equal(control.current().pin.stale, true);
      await control.choose("pin", point, exact);
      assert.equal(control.current().pin.stale, true);
      busy = false;
      await shell.refresh();
      await control.choose("pin", point, exact);
      assert.ok(!control.current().pin.stale);
      assert.equal(control.current().pin.item.value, 0);
      await shell.refresh();
      assert.ok(!control.current().pin.stale);
      assert.ok(!control.current().following);
    }
  }),

  async "losing the watcher while starting Live cancels the verification even if status returns"() {
    const control = inspection({}, { current: () => true });
    const ranks = [{ rank: 0, attempt: 1, last_step: 4 }];
    const active = { ranks, status: { server_running: true } };
    const point = { run: "follow-loss", rank: 0, sample: { attempt: "1", step: "4" }, at: 100 };
    control.observe(active);
    const answer = Promise.withResolvers();
    const live = control.choose("live", point, () => answer.promise);
    control.observe({ ranks, status: null });
    control.observe(active);
    answer.resolve(point);
    await live;
    assert.ok(!control.current().following);
    await control.choose("live", point, async () => point);
    assert.ok(control.current().following);
    control.observe({ ranks, status: { server_running: false } });
    assert.ok(!control.current().following);
    control.choose("pin", point);
    assert.equal(control.current().pin.at, 100);
  },

  "a grouped spike lead verifies its report and a changed judgment retires the last verified pin": onOpenPage(async (page) => {
    const run = "lead-change";
    const incident = { kind: "grad_spike", rank: 0, attempt: 1, step: 0, grad_norm: 3, spike_steps: [0, 4] };
    const key = incidentKey(incident);
    let missing = false;
    let changed = false;
    const answer = runAnswers(run, { state: "finished", incidents: [incident],
      report: () => ({ run_id: run, incidents: changed ? [] : [incident] }) });
    const requests = page.serve((path) => {
      if (path.includes("/series?")) return { points: [[0, 3], [4, 6]], of: 2 };
      if (!path.includes("/rows?columns")) return answer(path);
      const step = Number(new URL(path, "http://localhost").searchParams.get("from_step"));
      return { stored_through: { attempt: 1, step: 9 },
        rows: missing ? [] : [{ run_id: run, rank: 0, step, attempt: 1, grad_norm: step === 0 ? 3 : 6 }] };
    });
    const { main, shell } = await page.open({ view: "incident", run, key }, { polls: false });
    const control = shell.shown().ctx.inspect;
    const buttons = main.querySelectorAll(".point-action");
    requests.length = 0;
    await buttons[0].listeners.click[0]();
    assert.ok(requests.some((path) => path.endsWith("/report")));
    assert.equal(control.current().pin.reading, 3);
    await buttons[1].listeners.click[0]();
    missing = true;
    main.querySelector(".inspect-step").value = "0";
    await main.querySelector(".pin-step").listeners.click[0]();
    assert.equal(control.current().pin.stale, true);
    assert.ok(main.querySelector(".pin-step").parentNode.querySelector("span[role]").textContent.includes("0"));
    missing = false;
    await buttons[1].listeners.click[0]();
    const prior = control.current().pin;
    assert.equal(prior.reading, 6);
    changed = true;
    main.querySelector(".inspect-step").value = "0";
    await main.querySelector(".pin-step").listeners.click[0]();
    assert.equal(control.current().pin.stale, true);
    assert.equal(control.current().pin.sample.step, "4");
    assert.equal(control.current().pin.reading, 6);
    assert.equal(control.current().pin.at, prior.at);
    assert.equal(control.current().following, false);
    assert.ok(!main.querySelector(".point-action[aria-current]"));
  }),

  async "a settled report retires from its mounted reader when a chart needs its space"() {
    const pages = decodedCache();
    const text = "x".repeat(512 * 1024);
    const ranks = [{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }];
    const reader = readerFor("retired-report", async () => ({ attempt: 1, last_step: 9, not_checked: [{ reason: text }] }));
    const draws = [];
    const stop = reader.listen(() => draws.push(reader.reportsNow(ranks).reading));
    try {
      await reader.want(ranks, { wait: 500, reports: true, disputed: [] });
      assert.equal(draws.at(-1).read, 1);
      for (let i = 0; i < 32; i++) pages.set(i, { text });
      await new Promise(setImmediate);
      const retired = draws.at(-1);
      assert.deepEqual(retired.limited, [0]);
      for (const reason of [readingWhy(retired), reportsReadNote(retired)]) {
        assert.match(reason, /memory limit/i);
        assert.doesNotMatch(reason, /could not be read/);
      }
    } finally {
      pages.clear();
      stop();
    }
  },
  async "an ordinary chart waiting on admission cannot block the reserved inspection slot"() {
    const original = globalThis.fetch;
    const calls = [];
    const held = Promise.withResolvers();
    globalThis.fetch = async (url) => {
      calls.push(url);
      if (!url.includes("measurements")) await held.promise;
      return new Response("{}");
    };
    const queue = chartQueue();
    const base = "./v1/runs/four/measurements/read?mode=";
    const work = ["one", "two", "three"].map((path) => read(path));
    work.push(queue(base + "overview"), queue(base + "point", { inspection: true }));
    try {
      await new Promise(setImmediate);
      assert.equal(calls[3], base + "point");
    } finally {
      held.resolve();
      await Promise.all(work);
      globalThis.fetch = original;
    }
  },

  async "wide rank reports and projections share one decoded budget without rereading evictions forever"() {
    const pages = decodedCache();
    const text = "x".repeat(512 * 1024);
    pages.set("old", { text });
    const ranks = Array.from({ length: 35 }, (_, rank) => ({ rank, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }));
    let calls = 0;
    const reader = readerFor("wide-ranks", async () => {
      assert.ok(++calls <= ranks.length);
      return { attempt: 1, last_step: 9, not_checked: [{ reason: text }] };
    });
    const stop = reader.listen(() => {});
    try {
      await reader.want(ranks, { wait: 500, reports: true, disputed: [] });
      const { reports, reading } = reader.reportsNow(ranks);
      assert.equal(calls, ranks.length);
      assert.equal(Boolean(pages.get("old")), false);
      assert.ok(reports.length > 0 && reports.length < 32);
      assert.equal(reading.failed.length + reading.read, ranks.length);
      assert.ok(reading.failed.includes(0));
      assert.equal(reader.page(Date.now() + 90000).length, 0);
    } finally {
      pages.clear();
      stop();
    }
  },

  "a published listing can date the same finding after its source detail is evicted"() {
    const run = { run_id: "late", last_step: 9, incidents: { anomaly: 1 } };
    const incident = { kind: "grad_spike", rank: 0, step: 2, spike_steps: [2, 7], parameters: ["x".repeat(4096)] };
    const detail = { summary: { last_step: 9, ranks: [] }, last: 9, incidents: [incident], counts: run.incidents, at: 1000 };
    const entry = listedEntry(run, detail);
    const model = listingModel({ entries: [entry] }, null, 1100);
    incident.step = 8;
    detail.at = 3000;
    assert.equal(model.rows[0].view.incidents[0].step, 2);
    assert.equal(model.rows[0].view.incidents[0].last_step, 7);
    assert.equal(model.rows[0].view.incidents[0].parameters, undefined);
    const stale = listingModel(model.snapshot, { lastGood: 2000 }, 5000).rows[0];
    assert.equal(stale.lastGood, 1000);
    assert.equal(stale.view.incidents[0].step, 2);
    assert.equal(stale.live, false);
  },

  "eviction during a wide relist cannot erase an earlier detail failure or its retry": onOpenPage(async (page) => {
    const runs = Array.from({ length: 38 }, (_, i) => ({
      run_id: "heavy-" + i, state: "finished", last_step: 9, ranks: 1, status_written_ms: 1, incidents: {},
    }));
    const text = "x".repeat(500 * 1024);
    let failures = 0;
    page.serve((path) => {
      if (path.startsWith("./v1/runs?")) return { runs };
      if (path === "./v1/runs/heavy-0") {
        failures++;
        return BUSY;
      }
      const run = path.split("/")[3];
      return runAnswers(run, { state: "finished", summary: { manifest: { config: text } }, status: { restart: [text] } })(path);
    });
    const { shell } = await page.open({ view: "runs" }, { polls: false });
    assert.equal(shell.shown().live, true);
    await shell.refresh();
    assert.equal(failures, 1);
    assert.equal(shell.shown().live, true);
  }),

  async "an earlier report keeps its successful read time through failed replacements"() {
    const now = Date.UTC(2026, 11, 29, 10, 5);
    const reader = readerFor("dated-report", async () => {
      if (Date.now() !== now) throw new Error("busy");
      return { rank: 0, attempt: 1, last_step: 9 };
    });
    const stop = reader.listen(() => {});
    const load = async (at, last_step) => {
      const ranks = [{ rank: 0, attempt: 1, last_step, report: { attempt: 1, last_step } }];
      await atFixedClock(at, () => reader.want(ranks, { wait: 500, reports: true, disputed: [] }));
      return reader.reportsNow(ranks);
    };
    try {
      assert.equal((await load(now, 9)).reading.read, 1);
      for (const at of [now + 5000, now + 20000]) {
        const { reading } = await load(at, 12);
        assert.equal(reading.read, 0);
        assert.equal(reading.earlier[0].at, now);
        assert.ok(reportsReadNote(reading).includes("10:05:00 UTC"));
      }
    } finally {
      stop();
    }
  },

  "an invalidated rank cannot establish a current training coordinate"() {
    const row = { rank: 0, attempt: 2, last_step: 9, report: { last_step: 9, history_changed: true } };
    const data = { ranks: [row], first: 0, last: 9 };
    assert.equal(gridTraining("r", data, {}, 0), null);
    assert.equal(gridTraining("r", { ...data, ranks: [] }, {}, 0), null);
  },

  "a secondary spike binds its verified attempt across a restart and the primary keeps its own": onOpenPage(async (page) => {
    const run = "multi-spike";
    const incident = { kind: "grad_spike", step: 190, rank: 0, attempt: 1, spike_steps: [190, 250], grad_norm: 14 };
    const answer = runAnswers(run, { state: "finished", attempt: 2, last: 320, incidents: [incident], report: { run_id: run } });
    const generation = "c".repeat(32);
    const descriptor = { id: "b".repeat(64), rank: 0, attempt: "1", kind: "scalar", attachment: "training",
      family: "parameter", source: "record", status: "available" };
    const requests = page.serve((url) => {
      if (url.includes("/measurements/read")) return { id: descriptor.id, rank: 0, descriptor, generation, history: "resolved",
        mode: "rows", complete: false, resolution: "exact", status: "available",
        items: [{ status: "available", attempt: "1", step: "190", ordinal: null, seq: null, value: 2 }] };
      if (url.includes("/series?")) return { points: [[190, 14], [250, 4.5]], of: 2 };
      if (!url.includes("/rows?columns")) return answer(url);
      const step = Number(new URL(url, "http://localhost").searchParams.get("from_step"));
      return { stored_through: { attempt: 2, step: 320 },
        rows: [{ run_id: run, rank: 0, step, attempt: step === 250 ? 2 : 1, grad_norm: step === 250 ? 4.5 : 14 }] };
    });
    const key = incidentKey(incident);
    const { main, shell } = await page.open({ view: "run", run }, { polls: false });
    shell.shown().ctx.inspect.peer = { ...descriptor, generation };
    await shell.show({ view: "incident", run, key });
    await page.until(() => main.querySelector(".comparison .step-value"), () => "no comparison");
    const control = shell.shown().ctx.inspect;
    const buttons = main.querySelectorAll(".point-action");
    await buttons[1].listeners.click[0]();
    assert.equal(control.current().pin.sample.attempt, "2");
    assert.equal(control.current().pin.occurrence, key);
    assert.equal(control.current().pin.reading, 4.5);
    assert.ok(!requests.some((url) => url.includes("mode=point&step=250")));
    await buttons[0].listeners.click[0]();
    assert.equal(control.current().pin.sample.attempt, "1");
    assert.equal(control.current().pin.reading, 14);
    control.choose("pin", { run, rank: 0, occurrence: key, sample: { step: "250", attempt: "2" }, at: 123 });
    await new Promise(setImmediate);
    assert.equal(main.querySelector(".point-action[aria-current]")?.getAttribute("data-step"), "250");
    shell.shown().ctx.reportChanged();
    assert.equal(Boolean(main.querySelector(".comparison")), false);
    assert.equal(control.current().pin.stale, true);
  }),

  "a settled view revalidates exactly once on return even when the new status is unchanged": onOpenPage(async (page) => {
    const run = "return-settled";
    let visible = true;
    const calls = page.serve(runAnswers(run, { state: "finished" }));
    const timers = page.hold();
    const { shell } = await page.open({ view: "run", run }, { shows: () => visible });
    calls.length = 0;
    visible = false;
    await shell.seen();
    visible = true;
    await shell.seen();
    assert.equal(calls.filter((path) => path.endsWith("/status")).length, 1);
    assert.equal(timers.waits(), "");
  }),

  async "a resumed report pass skips canceled work still queued for the earlier snapshot"() {
    const previous = new AbortController();
    const next = new AbortController();
    const held = Promise.withResolvers();
    const asked = [];
    const reader = readerFor("resume-reports", async (path, { signal }) => {
      if (signal === previous.signal) await held.promise;
      else asked.push(path);
      return { attempt: 2, last_step: 9 };
    });
    const stop = reader.listen(() => {});
    const ask = (attempt, signal) => {
      const ranks = [0, 1, 2, 3].map((rank) => ({ rank, attempt, last_step: 9, report: { attempt, last_step: 9 } }));
      return reader.want(ranks, { wait: 500, reports: true, disputed: [], signal });
    };
    try {
      const first = ask(1, previous.signal);
      previous.abort();
      const second = ask(2, next.signal);
      held.resolve();
      await Promise.all([first, second]);
      assert.equal(new Set(asked).size, 4);
      assert.equal(asked.length, 4);
    } finally {
      held.resolve();
      stop();
    }
  },

  async "an interrupted live verification cannot restore a preview after a settled return"() {
    const prior = new AbortController();
    const ctx = { signal: prior.signal, current: () => !ctx.signal.aborted };
    const control = inspection({}, ctx);
    const snapshot = { ranks: [{ rank: 0, attempt: 1, last_step: 286 }] };
    const old = { run: "cancel", rank: 0, sample: { attempt: "1", step: "250" } };
    const next = { ...old, sample: { attempt: "1", step: "286" } };
    control.observe(snapshot);
    const held = Promise.withResolvers();
    const checking = control.choose("live", old, () => held.promise);
    prior.abort();
    ctx.signal = new AbortController().signal;
    control.choose("pin", next);
    assert.ok(!control.current().pin);
    control.observe(snapshot);
    held.resolve(old);
    await checking;
    assert.ok(!control.current().following);
    control.choose("pin", next);
    assert.equal(control.current().pin.sample.step, "286");
  },

  "a stale snapshot blocks a cached pin until revalidation and missing ranks invalidate earlier points"() {
    const control = inspection({}, { current: () => true });
    const pin = { run: "restart", rank: 0, sample: { attempt: "1", step: "9" }, at: 111 };
    const row = { rank: 0, attempt: 1, last_step: 9, report: { last_step: 9, training_parts: 1 } };
    const known = { summary: {}, ranks: [row] };
    for (const unsafe of [{ old: true, ranks: [row] }, { ranks: [] }, { ranks: [{ ...row, attempt: 2 }] },
      { ranks: [{ ...row, report: { ...row.report, history_changed: true } }] }]) {
      control.observe(known);
      control.choose("pin", pin);
      control.observe(unsafe);
      assert.equal(control.current().pin.stale, true);
      assert.equal(control.current().pin.at, 111);
    }
    control.observe(known, true);
    control.choose("pin", { ...pin, at: 999 });
    assert.equal(control.current().pin.at, 111);
    assert.equal(control.current().pin.stale, true);
    control.observe(known);
    control.choose("pin", { ...pin, at: 222 });
    assert.equal(control.current().pin.at, 222);
    assert.ok(!control.current().pin.stale);
  },

  async "all discovery readers share a single slot and inspection precedes waiting projections"() {
    const original = globalThis.fetch;
    const calls = [];
    const held = Promise.withResolvers();
    globalThis.fetch = async (url) => {
      calls.push(url);
      if (calls.length === 1) await held.promise;
      return new Response("{}");
    };
    const base = "./v1/runs/a/measurements";
    const waiting = base + "/read?mode=overview";
    const inspect = "./v1/runs/b/measurements?limit=100";
    const work = [read(base), read(waiting), read(inspect, { inspection: true }), read("./v1/status")];
    try {
      await new Promise(setImmediate);
      assert.deepEqual(calls, [base, "./v1/status"]);
    } finally {
      held.resolve();
      await Promise.all(work);
      globalThis.fetch = original;
    }
    assert.deepEqual(calls, [base, "./v1/status", inspect, waiting]);
  },

  "a failed sibling cannot start a duplicate refresh while its peer is still draining": onOpenPage(async (page) => {
    page.hold();
    for (const [view, slow, failed] of [["run", "/status", "/incidents"], ["ranks", "/ranks?", "/status"]]) {
      const run = "one-refresh-" + view;
      const initial = runAnswers(run);
      const held = Promise.withResolvers();
      let calls = 0;
      globalThis.fetch = async (path) => {
        if (path.includes(slow) && ++calls === 1) await held.promise;
        if (path.endsWith(failed)) return new Response("{}", { status: 503 });
        return new Response(JSON.stringify(initial(path)));
      };
      const { shell } = await page.open({ view, run });
      const second = shell.refresh();
      try {
        await new Promise(setImmediate);
        assert.equal(calls, 1, slow);
      } finally {
        held.resolve();
        await second;
        await new Promise(setImmediate);
      }
    }
  }),

  "returning to a live grid asks for status and catalog exactly once": onOpenPage(async (page) => {
    const run = "show-grid-once";
    const events = [];
    const listener = document.addEventListener;
    document.addEventListener = (name, handler) => { if (name === "visibilitychange") events.push(handler); };
    const answer = runAnswers(run);
    const calls = page.serve((url) => url.includes("/measurements?") ? {
      generation: "b".repeat(32), items: [], scan_complete: true, scan_in_progress: false, missing_ranges: [],
    } : answer(url));
    page.hold();
    try {
      const { shell } = await page.open({ view: "curves", run }, { shows: () => !document.hidden });
      await new Promise(setImmediate);
      calls.length = 0;
      for (const hidden of [true, false]) {
        document.hidden = hidden;
        document.visibilityState = hidden ? "hidden" : "visible";
        const loaded = shell.seen();
        events.forEach((handler) => handler());
        await loaded;
        await new Promise(setImmediate);
      }
      assert.equal(calls.filter((url) => url.endsWith("/status")).length, 1);
      assert.equal(calls.filter((url) => url.includes("/measurements?")).length, 1);
    } finally {
      document.addEventListener = listener;
      document.visibilityState = "visible";
      delete document.hidden;
    }
  }),

  "a busy report waits for server advice even when the summary is polled": onOpenPage(async (page) => {
    const run = "advised-report";
    const timers = page.hold();
    page.serve(runAnswers(run, { state: "finished" }));
    const fetch = globalThis.fetch;
    let reports = 0;
    globalThis.fetch = async (path) => {
      if (path.endsWith("/report") && ++reports === 1) {
        return new Response('{"error":{"code":"busy"}}', { status: 503, headers: { "Retry-After": "25" } });
      }
      return fetch(path);
    };
    const { shell } = await atFixedClock(1000000, () => page.open({ view: "run", run }));
    assert.equal(timers.waits(), "25000");
    await atFixedClock(1010000, () => shell.refresh());
    assert.equal(reports, 1);
    assert.equal(timers.waits(), "15000");
    await atFixedClock(1025000, () => timers.fire());
    assert.equal(reports, 2);
    assert.equal(timers.waits(), "");
  }),

  "two missed polls while a request hangs suspend follow, mark the old read and keep one refresh": onOpenPage(async (page) => {
    const run = "hanging-status";
    const calls = page.serve(runAnswers(run));
    page.hold();
    const { shell } = await page.open({ view: "run", run });
    const control = shell.shown().ctx.inspect;
    const point = { run, rank: 0, sample: { attempt: "1", step: "9" }, at: 500 };
    await control.choose("live", point, async (target) => target);
    const last = shell.shown().lastGood;
    const held = Promise.withResolvers();
    const fetch = globalThis.fetch;
    globalThis.fetch = async (url, opts) => {
      const answer = await fetch(url, opts);
      if (url.endsWith("/status")) await held.promise;
      return answer;
    };
    const slow = shell.refresh();
    try {
      await atFixedClock(last + 9999, () => shell.tick());
      assert.equal(control.current().following, true);
      await atFixedClock(last + 10000, () => shell.tick());
      assert.equal(control.current().following, false);
      assert.equal(shell.shown().lastGood, last);
      assert.equal(calls.filter((url) => url.endsWith("/status")).length, 2);
    } finally {
      held.resolve();
      await slow;
    }
    assert.equal(control.current().following, false);
  }),

  async "dropping a discovery generation aborts pending work and a late reply cannot repopulate the cache"() {
    let held;
    const delayed = Promise.withResolvers();
    const generation = "b".repeat(32);
    const queue = chartQueue(async (_, { signal }) => {
      if (held) return { generation, complete: true, value: 2 };
      held = signal;
      return delayed.promise;
    });
    const readPoint = () => metricReader("run", queue, () => true).load({ generation, mode: "point", step: "1" });
    const first = readPoint();
    queue.clear();
    delayed.resolve({ generation, complete: true, value: 1 });
    assert.equal(held.aborted, true);
    assert.equal(await first, undefined);
    assert.equal((await readPoint()).value, 2);
  },

  async "visible plots load before one adjacent open group without mounting that group"() {
    const previous = globalThis.IntersectionObserver;
    const listener = document.addEventListener;
    let visibility;
    document.addEventListener = (event, action) => { if (event === "visibilitychange") visibility = action; };
    const fetch = globalThis.fetch;
    const release = [];
    const ctx = { place: {}, current: () => true, onTeardown: (fn) => release.push(fn) };
    ctx.inspect = inspection({}, ctx);
    const items = [["training", "grad_norm"], ["training", "grad_scale"], ["layer", "mean"]].map(([family, name], rank) =>
      ({ family, name, rank, id: String(rank).repeat(64), reader: "record", status: "available", kind: "scalar", attempt: "1", source: "record", count: 2 }));
    let visible;
    const calls = [];
    globalThis.IntersectionObserver = class {
      constructor(fn) { visible = (target) => fn([{ target, isIntersecting: true }]); }
      observe() {}
      unobserve() {}
      disconnect() {}
    };
    globalThis.fetch = async (path) => {
      const query = new URL(path, "http://localhost/").searchParams;
      const descriptor = items[+query.get("rank")];
      calls.push(descriptor.name);
      return { ok: true, json: async () => ({ descriptor, id: descriptor.id, rank: descriptor.rank, generation: query.get("generation"),
        mode: "rows", complete: true, history: "resolved", resolution: "exact", status: "available", items: [] }) };
    };
    try {
      const grid = chartGrid("run", ctx);
      grid.update({ first: 1, last: 2, ranks: [], incidents: [] });
      const catalog = { generation: "a".repeat(32), items, scan_complete: true };
      grid.accept(catalog, {});
      grid.element.querySelector(".grid-expand").listeners.click[0]();
      const [first, second] = grid.element.querySelectorAll(".grid-panel");
      visible(first);
      await new Promise(setImmediate);
      assert.deepEqual(calls, ["grad_norm", "grad_scale"]);
      assert.equal(second.querySelector("details"), null);
      visible(second);
      await new Promise(setImmediate);
      assert.deepEqual(calls, ["grad_norm", "grad_scale", "mean"]);
      document.hidden = true;
      visibility();
      document.hidden = false;
      visibility();
      assert.equal(first.querySelector("details"), null);
      grid.accept(catalog, {}, true);
      await new Promise(setImmediate);
      assert.ok(first.querySelector("details"));
    } finally {
      document.addEventListener = listener;
      delete document.hidden;
      for (const close of release) close();
      globalThis.fetch = fetch;
      globalThis.IntersectionObserver = previous;
    }
  },

  "an interrupted chart retains only its own dated point and never relabels a replacement"() {
    const page = { id: "a", generation: "g", rank: 0, descriptor: { attempt: "5" }, mode: "rows", items: [] };
    const sample = { step: "286", attempt: "5" };
    const pin = { run: "run", generation: "g", id: "a", rank: 0, sample, at: 700, stale: true,
      status: "available", item: { ...sample, value: 0 } };
    const slot = { key: "gradient" };
    const result = panelReading(page, pin);
    assert.equal(result.previous?.value, 0);
    assert.equal(result.item, undefined);
    assert.ok(gridLabel(slot, pin, result).includes("1970-01-01"));
    assert.equal(panelReading({ ...page, generation: "new" }, pin).previous, undefined);
    assert.equal(panelReading({ ...page, id: "b" }, pin).previous, undefined);
  },

  "expired local references cannot identify a different occurrence"() {
    const run = "local-long-list";
    const recent = incidentHref(run, "unsafe/kept");
    const expired = incidentHref(run, "unsafe/earlier");
    for (let index = 0; index < 5000; index++) {
      incidentHref(run, "unsafe/" + index);
      assert.equal(incidentHref(run, "unsafe/kept"), recent);
    }
    assert.equal(openRoute(expired).view, "unavailable");
    assert.equal(openRoute(recent).key, "unsafe/kept");
    assert.notEqual(incidentHref(run, "unsafe/earlier"), expired);
  },

  "late exact verification cannot resume following after an intervening restart": onOpenPage(async (page) => {
    const run = "restart-while-live";
    let attempt = 1;
    page.serve((path) => runAnswers(run, { attempt })(path));
    const { shell } = await page.open({ view: "run", run }, { polls: false });
    const inspect = shell.shown().ctx.inspect;
    const prior = { run, rank: 0, sample: { attempt: "1", step: "9" } };
    const late = Promise.withResolvers();
    const loading = inspect.choose("live", prior, () => late.promise);
    attempt++;
    await shell.refresh();
    late.resolve(prior);
    await loading;
    assert.ok(!inspect.current().following);
  }),

  "a retry respects server advice and jitter, then a successful poll resets backoff": onOpenPage(async (page) => {
    const timers = page.hold();
    const serve = runAnswers("backoff-test");
    let failures = 6;
    let resume = false;
    globalThis.fetch = async (path) => {
      if (!resume && path.endsWith("/status")) {
        return new Response('{"error":{"code":"busy"}}', { status: 503, headers: { "Retry-After": failures-- === 6 ? "9" : "1" } });
      }
      return new Response(JSON.stringify(serve(path)));
    };
    const { shell } = await page.open({ view: "run", run: "backoff-test" }, { random: () => 0.4 });
    for (const wait of [9000, 11000, 22000, 44000, 60000, 60000]) {
      assert.equal(timers.waits(), String(wait));
      await timers.fire();
    }
    resume = true;
    await timers.fire();
    assert.equal(timers.waits(), "5000");
    assert.equal(shell.shown().failures, 0);
  }),

  "a wide incident plot uses at most 1024 buckets"() {
    assert.equal(new URLSearchParams(seriesQuery({ kind: "loss" }, { points: 3000 })).get("points"), "1024");
  },

  "a changed attempt or overdue status pauses follow even if the load succeeds": onOpenPage(async (page) => {
    for (const kind of ["restart", "overdue", "missing"]) {
      const run = "stop-" + kind;
      let state = {};
      page.serve((path) => runAnswers(run, state)(path));
      const { shell } = await page.open({ view: "run", run }, { polls: false });
      const control = shell.shown().ctx.inspect;
      await control.choose("live", { run, rank: 0, sample: { attempt: "1", step: "9" }, at: 111 }, async (point) => point);
      assert.equal(control.current().following, true);
      state = kind === "restart" ? { attempt: 2 } : kind === "overdue" ? { state: "unknown", status: { written_at_ms: 1 } } : { state: null };
      await shell.refresh();
      assert.equal(control.current().following, false, kind);
      state = {};
      await shell.refresh();
      assert.equal(control.current().following, false);
    }
  }),

  "rank reads page at a hundred even after a refresh": onOpenPage(async (page) => {
    const run = "bounded-ranks";
    const asked = page.serve(runAnswers(run));
    const { shell } = await page.open({ view: "ranks", run }, { polls: false });
    await shell.refresh();
    const ranks = asked.filter((path) => path.includes("/ranks?"));
    assert.deepEqual(ranks.map((url) => new URL(url, "http://localhost").searchParams.get("limit")), ["100", "100"]);
  }),

  "retained pages evict the least recently used decoded payload at thirty-two MiB"() {
    const cache = decodedCache();
    const text = "x".repeat(1024 * 1024 - 256);
    for (let i = 0; i < 16; i++) cache.set(String(i), { text });
    assert.ok(cache.get("0"));
    cache.set("16", { text });
    assert.equal(cache.get("1"), undefined);
    assert.ok(cache.get("0"));
    assert.ok(cache.get("16"));
    cache.clear();
    assert.equal(cache.get("16"), undefined);
  },

  "hiding interrupts a live refresh and the resumed run ignores the earlier answer": onOpenPage(async (page) => {
    const run = "visibility-live";
    let visible = true;
    let attempt = 1;
    const calls = page.serve((path) => runAnswers(run, { attempt })(path));
    const timers = page.hold();
    const { shell } = await page.open({ view: "run", run }, { shows: () => visible });
    const fetch = globalThis.fetch;
    const held = Promise.withResolvers();
    let signal;
    globalThis.fetch = async (path, opts) => {
      const response = await fetch(path, opts);
      if (!signal && path.endsWith("/status")) {
        signal = opts.signal;
        await held.promise;
      }
      return response;
    };
    const reading = shell.refresh();
    await new Promise(setImmediate);
    visible = false;
    await shell.seen();
    calls.length = 0;
    try {
      assert.equal(signal.aborted, true);
      await timers.fire();
      assert.equal(calls.length, 0);
      attempt++;
      visible = true;
      await shell.seen();
    } finally {
      held.resolve();
      await reading;
    }
    await page.until(() => timers.waits() === "5000", () => "no renewed timer");
    assert.equal(calls.filter((url) => url.endsWith("/status")).length, 1);
    assert.equal(shell.shown().failures, 0);
  }),

  "report retries stop while hidden even after capture has ended": onOpenPage(async (page) => {
    const run = "visibility-reports";
    let visible = true;
    const answer = runAnswers(run, { state: "finished" });
    const calls = page.serve((path) => path.endsWith("/report") && visible ? BUSY : answer(path));
    const timers = page.hold();
    const { shell } = await page.open({ view: "run", run }, { shows: () => visible });
    visible = false;
    await shell.seen();
    assert.equal(timers.waits(), "");
    calls.length = 0;
    await timers.fire();
    assert.equal(calls.length, 0);
    visible = true;
    await shell.seen();
    assert.ok(calls.some((url) => url.endsWith("/status")));
  }),

  async "only matching complete chart pages are reused within a generation and a new grid must read again"() {
    const visits = [];
    const serve = async (url, { inspection }) => {
      const { generation, step } = Object.fromEntries(new URL(url, "http://localhost").searchParams);
      visits.push([generation, step, inspection]);
      return { generation, complete: step !== "2", step };
    };
    const first = "a".repeat(32), next = "b".repeat(32);
    const readPoint = (request, generation, step) => metricReader("run", request, (q, p) => p.step === q.step)
      .load({ mode: "point", step, generation, id: "x" });
    const request = chartQueue(serve);
    await Promise.all([readPoint(request, first, "1"), readPoint(request, first, "1")]);
    await readPoint(request, first, "2");
    await readPoint(request, first, "2");
    await readPoint(request, next, "1");
    await readPoint(chartQueue(serve), next, "1");
    assert.deepEqual(visits, [[first, "1", true], [first, "2", true], [first, "2", true], [next, "1", true], [next, "1", true]]);
  },

  async "a chunked chart over two MiB is refused before the last chunk but a boundary value survives"() {
    const original = globalThis.fetch;
    const size = 2 * 1024 * 1024;
    const path = "./v1/runs/r/measurements/read?mode=point";
    try {
      globalThis.fetch = async () => new Response("0".padEnd(size));
      assert.equal(await read(path), 0);
      globalThis.fetch = async () => new Response(new ReadableStream({
        start(controller) {
          controller.enqueue(new TextEncoder().encode("0".padEnd(size)));
          controller.enqueue(Uint8Array.of(32));
          controller.close();
        },
      }));
      for (const chart of [path, "./v1/runs/r/ranks/0/series?name=loss", "./v1/runs/r/ranks/0/router?name=gate"]) {
        await assert.rejects(read(chart), (error) => error.status === 413);
      }
    } finally {
      globalThis.fetch = original;
    }
  },

  async "three ordinary response bodies leave the fourth slot for inspection and canceled waits never dispatch"() {
    const original = globalThis.fetch;
    const calls = [];
    const body = Promise.withResolvers();
    const cancel = new AbortController();
    const work = [];
    try {
      globalThis.fetch = async (path) => {
        calls.push(path);
        return { ok: true, json: () => body.promise };
      };
      for (const path of ["one", "two", "three", "four"]) work.push(read(path));
      work.push(read("gone", { signal: cancel.signal }).catch(() => null));
      await new Promise(setImmediate);
      cancel.abort();
      work.push(read("exact", { inspection: true }));
      await new Promise(setImmediate);
      assert.deepEqual(calls, ["one", "two", "three", "exact"]);
    } finally {
      body.resolve({});
      await Promise.all(work);
      globalThis.fetch = original;
    }
    assert.deepEqual(calls, ["one", "two", "three", "exact", "four"]);
  },
};
