import { incidentKey } from "../../ui/js/logic.js";
import { onOpenPage, runAnswers } from "./open-page.mjs";
import assert from "node:assert/strict";
import * as C from "../../ui/js/logic/catalog.js";
import { metricReader } from "../../ui/js/catalog-data.js";
import { adjacentTraining, inspection } from "../../ui/js/selection.js";
import * as L from "../../ui/js/logic/selection.js";

const point = (step, extra = {}) => ({ run: "train", rank: 0, sample: { attempt: "9", step: String(step) }, ...extra });

export const tests = {
  "an incident reading keeps exact off-table precision without applying it to a different series"() {
    const exact = 0.003836371242050984;
    const selected = point(96, { series: "main", reading: exact, at: 123 });
    const main = L.seriesReadout(selected, [], false, "main");
    assert.deepEqual(main.text.match(/[\d.]+/g), ["96", "0.003836"]);
    assert.equal(main.exact, String(exact));
    const stale = L.seriesReadout({ ...selected, stale: true }, [], false, "main");
    assert.match(stale.text, /0\.003836\b.*1970-01-01 00:00:00 UTC/);
    assert.equal(stale.exact, String(exact));
    const gap = L.seriesReadout(selected, [{ step: "95", value: 1 }], true, "peer");
    assert.deepEqual(gap.text.match(/[\d.]+/g), ["96", "95"]);
    assert.equal(gap.exact, undefined);
    assert.deepEqual(L.seriesReadout(selected, [{ step: "96", value: 0 }], true, "peer").text.match(/[\d.]+/g), ["96", "0"]);
    assert.equal(L.seriesReadout(selected, [{ step: "96", value: 1 / 3 }], true, "peer").exact, String(1 / 3));
    assert.match(L.seriesReadout({ ...selected, reading: "9007199254740993" }, [], false, "main").text, /\b9007199254740993\b/);
  },

  "preview pauses live, keyboard can inspect beside a pin and Escape never resumes follow"() {
    const a = point(190);
    const b = point(286);
    const preview = L.selectUpdate({ following: true }, "preview", a);
    assert.equal(preview.following, false);
    assert.equal(preview.preview, a);
    const pinned = L.selectUpdate(preview, "pin", a);
    assert.equal(pinned.pin, a);
    assert.equal(pinned.preview, null);
    assert.equal(L.selectUpdate(pinned, "preview", b), pinned);
    const moved = L.selectUpdate(pinned, "move", b);
    assert.equal(moved.preview, b);
    assert.equal(moved.pin, a);
    const back = L.selectUpdate(moved, "escape");
    assert.equal(back.pin, a);
    assert.equal(back.preview, null);
    const free = L.selectUpdate(back, "escape");
    assert.equal(free.pin, null);
    assert.equal(free.following, false);
  },

  "the source step cell projects by its center across different zooms and excludes outside edges"() {
    const full = { first: 1, last: 320 };
    const zoom = { first: 185, last: 195 };
    assert.equal(L.cursorStep(190.99, full), "190");
    assert.equal(L.cursorStep(191, full), "191");
    assert.equal(L.cursorStep(321, full), null);
    assert.equal(L.cursorStep(184.9, zoom), null);
    assert.equal(L.cursorStep(0, { first: 0, last: 0 }), "0");
    assert.equal(L.cursorCenter("190", full), 190.5);
    assert.equal(L.cursorCenter("190", zoom), 190.5);
    assert.equal(L.cursorCenter("286", zoom), null);
    assert.equal(L.cursorCenter(null, { first: 0, last: 5 }), null);
    assert.equal(L.cursorCenter("9007199254740993", { first: 0, last: 1e17 }), null);
  },

  "sparse values retain their actual times, zero, repeated sequences and partial coverage"() {
    const weights = [{ step: "300", value: 2 }, { step: "150", value: 1 }, { step: "250", value: 0.4 }, { step: "200", value: 0 }];
    assert.deepEqual(L.stepReading(weights, { step: "190" }, true), { status: "no_sample", before: "150", after: "200" });
    assert.deepEqual(L.stepReading(weights, { step: "286" }, false), { status: "unknown", before: "250", after: "300" });
    assert.equal(L.stepReading(weights, { step: "200" }, true).item.value, 0);
    const samples = [{ step: "190", seq: "18", value: 4 }, { step: "190", seq: "19", value: 0, observed_at: 4.25 }];
    assert.equal(L.stepReading(samples, { step: "190" }, true).status, "ambiguous");
    assert.equal(L.stepReading(samples, { step: "190", seq: "19" }, true).item, samples[1]);
    assert.equal(L.stepReading(samples, { step: "190", seq: "20" }, true).status, "no_sample");
    const wide = [{ step: "9007199254740992", ordinal: "1", value: 7 }];
    assert.equal(L.stepReading(wide, { step: "9007199254740993" }, true).before, wide[0].step);
    assert.equal(L.stepReading(wide, { step: wide[0].step, ordinal: "0" }, true).status, "no_sample");
  },

  "a replaced pin keeps its first identity and read clock while peer and scalar changes do not retarget it"() {
    const a = point(190, { at: 17, generation: "prior", launch: "A", id: "loss", entity: "encoder", occurrence: "first" });
    a.sample.seq = "18";
    const state = L.selectUpdate({}, "pin", a);
    for (const delta of [{ run: "other" }, { rank: 1 }, { launch: "B" }, { id: "other" }, { entity: "decoder" },
      { generation: "new" }, { revision: 2 }, { group: "second" }, { occurrence: "second" }, { sample: { ...a.sample, attempt: "11" } },
      { sample: { ...a.sample, seq: "19" } }, { sample: { ...a.sample, ordinal: "1" } }]) {
      assert.equal(L.sameObservation(a, { ...a, ...delta }), false);
    }
    assert.equal(L.sameObservation(a, { ...a, sample: { ...a.sample }, at: 25 }), true);
    const stale = L.selectUpdate(state, "invalidate");
    assert.equal(stale.pin.stale, true);
    assert.equal(stale.pin.at, 17);
    assert.deepEqual(stale.pin.sample, a.sample);
    assert.equal(stale.following, false);
    assert.equal(state.pin.stale, undefined);
    assert.equal(L.selectUpdate(stale, "follow", point(286)), stale);
    const live = L.selectUpdate(stale, "live", point(320));
    assert.equal(live.pin, null);
    assert.equal(live.following, true);
    assert.equal(live.preview.sample.step, "320");
    assert.equal(L.selectUpdate(live, "follow", point(321)).preview.sample.step, "321");
  },

  async "commits start immediately and a slow first pin or error cannot refill the same step"() {
    const owner = {};
    const controller = inspection(owner, { current: () => true });
    const jobs = [];
    const load = (target, signal) => new Promise((resolve, reject) => jobs.push({ signal, resolve, reject }));
    const a = point(190);
    const b = point(286);
    const first = controller.choose("pin", a, load);
    assert.equal(controller.current().pin.sample.step, "190");
    const second = controller.choose("pin", b, load);
    const final = controller.choose("pin", a, load);
    assert.equal(jobs[0].signal.aborted, true);
    assert.equal(jobs[1].signal.aborted, true);
    jobs[2].resolve({ ...a, value: 0 });
    await final;
    jobs[1].reject(new Error("offline"));
    jobs[0].resolve({ ...a, value: 9 });
    await Promise.all([first, second]);
    assert.equal(controller.current().pin.value, 0);
    assert.ok(!controller.current().pin.stale);
    const late = controller.choose("pin", b, load);
    controller.choose("invalidate");
    jobs[3].resolve({ ...b, value: 6 });
    await late;
    assert.equal(controller.current().pin.stale, true);
    assert.equal(controller.current().pin.value, undefined);
    assert.equal(inspection(owner, { current: () => true }).current().pin.sample.step, "286");
  },

  async "Live keeps the last pin until fresh evidence arrives and rejects a changed response"() {
    const c = inspection({}, { current: () => true });
    await c.choose("pin", point(190, { at: 14 }));
    const pending = c.choose("live", point(320), async () => point(321));
    assert.equal(c.current().pin?.sample.step, "190");
    await pending;
    assert.equal(c.current().pin.at, 14);
    assert.equal(c.current().following, false);
    await c.choose("live", point(321), async (target) => target);
    assert.equal(c.current().following, true);
    assert.equal(c.current().preview.sample.step, "321");
    await c.choose("pin", point(190), async () => point(190, { rank: 1 }));
    assert.equal(c.current().pin.rank, 0);
    assert.equal(c.current().pin.stale, true);
  },

  async "one frame and 100 ms dwell load only the last step, teardown cancels every producer"() {
    const frames = new Map();
    const delays = new Map();
    let id = 0;
    const clock = {
      requestAnimationFrame(fn) { frames.set(++id, fn); return id; },
      cancelAnimationFrame(key) { frames.delete(key); },
      setTimeout(fn, ms) { assert.equal(ms, 100); delays.set(++id, fn); return id; },
      clearTimeout(key) { delays.delete(key); },
    };
    let close;
    const c = inspection({}, { current: () => true, onTeardown: (fn) => { close = fn; } }, clock);
    const painted = [];
    const stop = c.watch(({ preview }) => { if (preview) painted.push(preview.sample.step); });
    const loads = [];
    const load = async (target) => { loads.push(target.sample.step); return { ...target, value: 0 }; };
    c.hover(point(190), load);
    c.hover(point(286), load);
    assert.deepEqual(painted, []);
    assert.equal(frames.size, 1);
    const flush = (queue) => {
      const [key, fn] = queue.entries().next().value;
      queue.delete(key);
      return fn();
    };
    flush(frames);
    assert.deepEqual(painted, ["286"]);
    assert.deepEqual(loads, []);
    c.hover(point(190), load);
    flush(frames);
    assert.equal(delays.size, 1);
    await flush(delays);
    assert.deepEqual(loads, ["190"]);
    assert.equal(c.current().preview.value, 0);
    stop();
    const seen = painted.slice();
    c.hover(point(191), load);
    flush(frames);
    assert.deepEqual(painted, seen);
    c.choose("pin", point(286), load);
    assert.equal(delays.size, 0);
    assert.deepEqual(loads, ["190", "286"]);
    c.choose("escape");
    c.hover(point(190), load);
    close();
    c.hover(point(286), load);
    assert.equal(frames.size, 0);
    assert.equal(delays.size, 0);
  },

  "arrows visit actual training updates including skips without borrowing a different rank, launch or scalar"() {
    const origin = point(286, { launch: "a" });
    const updates = [
      point(287, { launch: "a", skipped: true }),
      point(283, { launch: "a" }),
      point(285, { launch: "b" }),
      point(285, { launch: "a", rank: 1 }),
      point(284, { launch: "a", sample: { attempt: "9", step: "284", seq: "0" } }),
    ];
    assert.equal(L.adjacentUpdate(updates, origin, -1), updates[1]);
    assert.equal(L.adjacentUpdate(updates, origin, 1), updates[0]);
    assert.equal(L.adjacentUpdate(updates, updates[0], 1), null);
    assert.equal(L.adjacentUpdate([point(285, { launch: "a", sample: { attempt: "7", step: "285" } })], origin, -1), null);
  },

  async "hover on the live step still pauses and a new coordinate cancels work before its frame"() {
    let frame;
    let timer;
    let signal;
    const c = inspection({}, { current: () => true }, {
      requestAnimationFrame(fn) { frame = fn; return 1; },
      cancelAnimationFrame() { frame = null; },
      setTimeout(fn) { timer = fn; return 2; },
      clearTimeout() { timer = null; },
    });
    const a = point(190);
    await c.choose("live", a, async () => a);
    c.hover(a, async (target, pending) => { signal = pending; return target; });
    frame();
    assert.equal(c.current().following, false);
    const prior = timer();
    c.hover(point(286));
    assert.equal(signal.aborted, true);
    await prior;
    frame();
    assert.equal(c.current().preview.sample.step, "286");
  },

  async "leaving a chart drops transient preview, aborts the lookup and keeps the run pin"() {
    const owner = {};
    let leave;
    const c = inspection(owner, { current: () => true, onTeardown: (fn) => { leave = fn; } });
    const pin = point(190, { at: 7 });
    await c.choose("pin", pin);
    let signal;
    const pending = c.choose("move", point(286), async (p, s) => { signal = s; return p; });
    leave();
    await pending;
    assert.equal(signal.aborted, true);
    const back = inspection(owner, { current: () => true });
    assert.equal(back.current().pin, pin);
    assert.equal(back.current().preview, null);
  },

  "a selected catalog sample carries its sequence across views and never migrates to a replacement": onOpenPage(async (page) => {
    const run = "link";
    let generation = "a".repeat(32);
    const item = { id: "0".repeat(64), name: "score", family: "scalar", kind: "scalar", rank: 0, reader: "record",
      attempt: "1", status: "available", attachment: "scalar", count: 1 };
    const sample = { step: "190", attempt: "1", seq: "19", ordinal: null, status: "available", value: 0 };
    const answer = runAnswers(run, { state: "finished", last: 320 });
    page.serve((url) => {
      if (!url.includes("/measurements")) return answer(url);
      const mode = new URL(url, "http://localhost").searchParams.get("mode");
      return mode ? { generation, id: item.id, descriptor: item, mode, rank: 0, history: "resolved", resolution: "exact",
        status: "available", items: [sample], complete: true } : { generation, items: [item], scan_complete: true, scan_in_progress: false, missing_ranges: [] };
    });
    const { main, shell } = await page.open({ view: "curves", run }, { polls: false });
    await page.until(() => main.querySelector(".metric-key"), () => "no row");
    await main.querySelector(".metric-key").listeners.click[0]();
    const action = main.querySelector(".sample-pin");
    action.listeners.focus[0]();
    assert.equal(shell.shown().ctx.inspect.current().preview.sample.seq, "19");
    await action.listeners.click[0]();
    await shell.show({ view: "data", run });
    const pin = () => shell.shown().ctx.inspect.current().pin;
    assert.deepEqual(pin().sample, { step: "190", attempt: "1", seq: "19", ordinal: null });
    assert.equal(pin().rank, 0);
    assert.equal(pin().run, run);
    const at = pin().at;
    generation = "b".repeat(32);
    await shell.show({ view: "curves", run });
    await page.until(() => main.querySelector(".metric-history"), () => "no history");
    assert.equal(pin().stale, true);
    assert.equal(pin().at, at);
    main.querySelector(".metric-picked button").listeners.click[0]();
    assert.equal(pin(), null);
  }),

  "unrelated reads cannot replace a same-tip pin across training revisions": onOpenPage(async (page) => {
    const run = "train";
    let parts = 3;
    page.serve((url) => {
      const response = runAnswers(run, { state: "finished", last: 320, attempt: 9 })(url);
      if (response?.run_id && response.ranks) response.ranks[0].report.training_parts = parts;
      return response;
    });
    const { main, shell } = await page.open({ view: "run", run }, { polls: false });
    const controller = shell.shown().ctx.inspect;
    controller.choose("pin", { ...point(190), at: 4000 });
    assert.equal(main.querySelector(".inspection-state").getAttribute("data-step"), "190");
    await shell.refresh();
    assert.ok(!controller.current().pin.stale);
    parts++;
    await shell.refresh();
    assert.equal(controller.current().pin.stale, true);
    assert.equal(controller.current().pin.at, 4000);
    assert.equal(controller.current().pin.sample.step, "190");
    assert.equal(main.querySelector(".inspection-state").getAttribute("data-stale"), "true");
  }),

  "an exact step accepts zero, rejects empty and rounded input and never joins another attempt"() {
    const range = { first: 0, last: 320 };
    assert.equal(L.stepInput("0", range), "0");
    assert.equal(L.stepInput(" 190 ", range), "190");
    for (const bad of ["", "0.1", "2e2", "-1", "321", "9007199254740993"]) assert.equal(L.stepInput(bad, range), null);
    const target = point(190);
    const row = { rank: 0, attempt: 9, step: 190, run_id: "train", grad_norm: 0 };
    assert.equal(L.trainingRow({ rows: [row] }, target), row);
    for (const change of [{ rank: 2 }, { attempt: 10 }, { run_id: "later" }, { step: 189 }]) {
      assert.equal(L.trainingRow({ rows: [{ ...row, ...change }] }, target), null);
    }
    assert.equal(L.trainingRow({ rows: [row, row] }, target), null);
    assert.equal(L.trainingRow({ rows: [], next_page_token: "more" }, target), null);
  },

  "an incident table and keyboard share the selected step and only accept exact matching rows": onOpenPage(async (page) => {
    const run = "trace";
    const incident = { kind: "grad_spike", step: 190, rank: 0, attempt: 1, grad_norm: 14 };
    const answer = runAnswers(run, { state: "finished", last: 320, incidents: [incident] });
    const asked = page.serve((url) => {
      if (url.includes("/series?")) return { points: [[190, 14], [285, 1.012345678], [286, 9.5], [287, 0], [288, null], [289, "nan"], [290, "9007199254740993"]], of: 7 };
      if (!url.includes("/rows?columns")) return answer(url);
      const step = Number(new URL(url, "http://localhost").searchParams.get("from_step"));
      return { rows: [{ run_id: run, rank: 0, attempt: step === 187 ? 2 : 1, step, grad_norm: step === 287 ? 0 : 12.12345678 }] };
    });
    const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(incident) }, { polls: false });
    const values = Array.from(main.querySelectorAll(".points-table tbody td"), cell => cell.textContent);
    assert.deepEqual(values.filter((_, i) => i % 2), ["14", "1.012345678", "9.5", "0", "No sample", "nan", "9007199254740993"]);
    const selected = () => shell.shown().ctx.inspect.current();
    const field = main.querySelector(".inspect-step");
    field.value = "286";
    await main.querySelector(".pin-step").listeners.click[0]();
    assert.equal(selected().pin.sample.step, "286");
    assert.equal(selected().pin.reading, 12.12345678);
    assert.equal(main.querySelectorAll(".points-table tbody td")[5].textContent, "12.12345678");
    assert.equal(main.querySelector(".point-action[aria-current]").getAttribute("data-step"), "286");
    const key = (key) => main.querySelector(".inspect-series").listeners.keydown[0]({ key, preventDefault() {} });
    await key("ArrowLeft");
    assert.equal(selected().preview.sample.step, "285");
    await key("Enter");
    assert.equal(selected().pin.sample.step, "285");
    await key("Escape");
    assert.equal(selected().pin, null);
    await main.querySelectorAll(".point-action")[3].listeners.click[0]();
    assert.equal(selected().pin.reading, 0);
    assert(asked.some((url) => url.includes("from_step=287&to_step=288")));
    field.value = "187";
    await main.querySelector(".pin-step").listeners.click[0]();
    assert.equal(selected().pin.stale, true);
    assert.equal(selected().pin.sample.attempt, "1");
    assert.equal(selected().pin.reading, undefined);
  }),

  "only same-attempt resolved measurements can supply the linked comparison"() {
    const descriptor = { id: "metric", kind: "scalar", rank: 0, attempt: "9", attachment: "training", status: "available" };
    const rows = [{ step: "200", value: 0, status: "available" }, { step: "250", value: 0.423, status: "available" }];
    const page = { items: rows, descriptor, generation: "A", history: "resolved", complete: true };
    const peer = L.comparisonSeries(page);
    assert.equal(peer.id, "metric");
    assert.equal(L.compatiblePeer(peer, point(190)), true);
    assert.equal(L.compatiblePeer(peer, point(190, { rank: 1 })), false);
    assert.equal(L.compatiblePeer(peer, point(190, { sample: { attempt: "10", step: "190" } })), false);
    assert.equal(L.comparisonSeries({ ...page, history: "historical" }), null);
    assert.equal(L.comparisonSeries({ ...page, descriptor: { ...descriptor, attachment: "scalar" } }), null);
    assert.deepEqual(L.comparisonPoints(page, { first: 180, last: 255 }), [[200, 0], [250, 0.423]]);
    assert.equal(L.comparisonSeries({ ...page, items: [...rows, rows[0]] }), null);
  },

  "a late training part invalidates the observation before rejudgment, forward progress preserves it"() {
    const c = inspection({}, { current: () => true });
    const update = (last, count, behind, judged) => c.observe({ summary: {}, ranks: [{ rank: 0, attempt: 9,
      last_step: last, report: { last_step: judged, training_parts: count, behind } }] });
    update(300, 1, false, 300);
    c.choose("pin", point(190));
    update(320, 1, true, 300);
    assert(!c.current().pin.stale);
    update(320, 2, false, 320);
    assert(!c.current().pin.stale);
    update(320, 2, true, 320);
    assert.equal(c.current().pin.stale, true);
    update(320, 3, false, 320);
    assert.equal(c.current().pin.stale, true);
  },

  "arrows use adjacent training rows inside a thinned bucket and stop at another attempt": onOpenPage(async (page) => {
    const run = "thin";
    const incident = { kind: "grad_spike", step: 190, rank: 0, attempt: 1 };
    const answer = runAnswers(run, { state: "finished", last: 320, incidents: [incident] });
    page.serve((url) => {
      if (url.includes("/series?")) return { points: [[180, 0], [190, 14], [286, 9.5]], downsampled: true, of: 320 };
      if (!url.includes("/rows?") || !url.includes("from_step")) return answer(url);
      const step = Number(new URL(url, "http://localhost").searchParams.get("from_step"));
      return { rows: [{ run_id: run, rank: 0, attempt: step >= 192 ? 2 : 1, step, grad_norm: 1 }] };
    });
    const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(incident) }, { polls: false });
    const next = () => main.querySelector(".inspect-series").listeners.keydown[0]({ key: "ArrowRight", preventDefault() {} });
    await next();
    assert.equal(shell.shown().ctx.inspect.current().preview?.sample.step, "191");
    await next();
    assert.equal(shell.shown().ctx.inspect.current().preview?.sample.step, "191");
  }),

  "keyboard finds the first verified training update across a real storage hole in either direction": onOpenPage(async (page) => {
    const run = "hole";
    const incident = { kind: "grad_spike", step: 190, rank: 0, attempt: 1 };
    const answer = runAnswers(run, { state: "finished", last: 320, incidents: [incident], report: { run_id: run } });
    page.serve((url) => {
      if (url.includes("/series?")) return { points: [[190, 14], [286, 9.5]], downsampled: true, of: 3 };
      if (!url.includes("/rows?") || !url.includes("from_step")) return answer(url);
      const p = new URL(url, "http://localhost").searchParams;
      const rows = [190, 256, 286].filter((step) => step >= Number(p.get("from_step")) && step < Number(p.get("to_step")))
        .map((step) => ({ run_id: run, rank: 0, attempt: 1, step, grad_norm: 0 }));
      return { rows, stored_through: { attempt: 1, step: 320 } };
    });
    const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(incident) }, { polls: false });
    const key = (key) => main.querySelector(".inspect-series").listeners.keydown[0]({ key, preventDefault() {} });
    await key("ArrowRight");
    assert.equal(shell.shown().ctx.inspect.current().preview?.sample.step, "256");
    await key("ArrowLeft");
    assert.equal(shell.shown().ctx.inspect.current().preview?.sample.step, "190");
  }),

  "Live confirms the latest rank step, advances on a fresh read and pauses on explicit selection": onOpenPage(async (page) => {
    const run = "live";
    const incident = { kind: "grad_spike", step: 190, rank: 0, attempt: 1 };
    let last = 285;
    page.serve((url) => {
      if (url.includes("/rows?columns")) {
        const step = Number(new URL(url, "http://localhost").searchParams.get("from_step"));
        return { rows: [{ run_id: run, rank: 0, step, attempt: 1, grad_norm: 1 }], stored_through: { attempt: 1, step: last } };
      }
      return runAnswers(run, { last, incidents: [incident] })(url);
    });
    const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(incident) }, { polls: false });
    const state = () => shell.shown().ctx.inspect.current();
    await main.querySelector(".step-controls button[aria-pressed]").listeners.click[0]();
    assert.equal(state().preview.sample.step, "285");
    last = 286;
    await shell.refresh();
    assert.equal(state().preview.sample.step, "286");
    main.querySelector(".inspect-step").value = "190";
    await main.querySelector(".pin-step").listeners.click[0]();
    last = 287;
    await shell.refresh();
    assert.equal(state().following, false);
    assert.equal(state().pin.sample.step, "190");
  }),

  "clearing the shared pin cancels an outstanding catalog inspection and removes its row mark": onOpenPage(async (page) => {
    const run = "dismiss";
    const generation = "c".repeat(32);
    const item = { id: "c".repeat(64), name: "score", family: "scalar", kind: "scalar", rank: 0, reader: "record",
      attempt: "1", status: "available", attachment: "scalar", count: 1 };
    let count = 0;
    const answer = runAnswers(run, { state: "finished" });
    page.serve((url) => {
      if (!url.includes("/measurements")) return answer(url);
      const mode = new URL(url, "http://localhost").searchParams.get("mode");
      if (mode === "point") count++;
      return mode ? { generation, id: item.id, descriptor: item, mode, rank: 0, history: "resolved", resolution: "exact",
        status: "available", items: [{ step: "2", attempt: "1", seq: "0", ordinal: null, status: "available", value: 0 }] } :
        { generation, items: [item], scan_complete: true, scan_in_progress: false, missing_ranges: [] };
    });
    const { main, shell } = await page.open({ view: "curves", run }, { polls: false });
    await page.until(() => main.querySelector(".metric-key"), () => "no row");
    await main.querySelector(".metric-key").listeners.click[0]();
    const pin = main.querySelector(".sample-pin");
    await pin.listeners.click[0]();
    assert.equal(count, 1);
    const next = pin.listeners.click[0]();
    main.querySelector(".inspection-state button").listeners.click[0]();
    await next;
    assert.equal(shell.shown().ctx.inspect.current().pin, null);
    assert.equal(main.querySelector(".sample-pin[aria-current]"), null);
    assert.equal(main.querySelector(".metric-selection"), null);
  }),

  "a delayed shared-device zero keeps its observation clock, unknown window and attachment"() {
    const row = { step: "190", observed_at: 4.25, value: 0, window: null, status: "available" };
    const source = { id: "gpu", source: "nvml", population: "shared", clock: "unix_seconds", units: "%" };
    const detail = L.observationTime(row, source, 7250);
    assert.deepEqual(detail, { observed: 4.25, age: 3, attachment: "190", window: null, shared: true });
    assert.equal(L.observationTime(row, source, 1000).age, null);
    assert.equal(L.observationTime(row, { ...source, clock: null }, 7250).age, null);
    assert.equal(L.observationTime({}, source, 7250), null);
    assert.equal(L.stepReading([row], { step: "190" }, true).item.value, 0);
    assert.equal(L.stepReading([row], { step: "191" }, true).status, "no_sample");
  },

  async "hidden views and superseded lookups cannot promote unchecked selections"() {
    let close;
    const c = inspection({}, { current: () => true, onTeardown: (fn) => { close = fn; } });
    const pending = c.choose("pin", point(190), async (p) => ({ ...p, reading: 4 }));
    assert.equal(c.current().pin.pending, true);
    close();
    await pending;
    assert.equal(c.current().pin.stale, true);
    assert.ok(!c.current().pin.pending);
    assert.equal(c.current().pin.reading, undefined);
  },

  "a router column shares its update, not the column index or the first bucket step"() {
    const range = { first: 185, last: 194 };
    assert.equal(L.stepAtPixel(120, 10, 210, range), "190");
    assert.equal(L.stepAtPixel(9, 10, 210, range), null);
    assert.equal(L.stepAtPixel(210, 10, 210, range), null);
  },

  "incident metadata never switches its gradient source to a replacement attempt at the same step": onOpenPage(async (page) => {
    const run = "replace";
    const incident = { kind: "grad_spike", step: 4, rank: 0, attempt: 1, grad_norm: 9 };
    const answer = runAnswers(run, { state: "finished", incidents: [incident] });
    const requests = page.serve((url) => url.includes("/rows?columns") ?
      { rows: [{ run_id: run, rank: 0, step: 4, attempt: 2, clip_grad_norm: 9, scalars: { loss: 666 } }] } : answer(url));
    const { main } = await page.open({ view: "incident", run, key: incidentKey(incident) }, { polls: false });
    assert(!requests.some((url) => url.includes("kind=clip_grad_norm")));
    assert.equal(main.querySelector(".at-step table"), null);
  }),

  "keyboard can leave a long point table after one stop and return to its chosen row": onOpenPage(async (page) => {
    const run = "table";
    const incident = { kind: "grad_spike", step: 0, rank: 0, attempt: 1 };
    page.serve(runAnswers(run, { state: "finished", incidents: [incident] }));
    const { main } = await page.open({ view: "incident", run, key: incidentKey(incident) }, { polls: false });
    const buttons = main.querySelectorAll(".point-action");
    assert.equal(buttons[0].getAttribute("tabindex"), "0");
    assert.equal(buttons[1].getAttribute("tabindex"), "-1");
    buttons[0].listeners.keydown[0]({ key: "ArrowDown", preventDefault() {} });
    assert.equal(document.activeElement, buttons[1]);
    assert.equal(buttons[0].getAttribute("tabindex"), "-1");
    assert.equal(buttons[1].getAttribute("tabindex"), "0");
  }),

  "a partial comparison looks up the missing point in its own generation without replacing the main pin": onOpenPage(async (page) => {
    const run = "partial";
    const incident = { kind: "grad_spike", step: 4, rank: 0, attempt: 1 };
    let generation = "c".repeat(32);
    const descriptor = { id: "b".repeat(64), rank: 0, attempt: "1", kind: "scalar", attachment: "training",
      family: "parameter", source: "record", status: "available" };
    let last = 9;
    const norm = 3.123456;
    const answer = url => runAnswers(run, { state: "finished", last, incidents: [incident], report: { run_id: run } })(url);
    const requests = page.serve((url) => {
      if (url.includes("/rows?columns")) return { stored_through: { attempt: 1, step: last }, rows: [{ run_id: run, rank: 0, step: 4, attempt: 1, grad_norm: norm }] };
      if (!url.includes("/measurements/read")) return answer(url);
      const mode = new URL(url, "http://localhost").searchParams.get("mode");
      return { id: descriptor.id, rank: 0, descriptor, generation, history: "resolved", resolution: "exact",
        mode, complete: mode === "point", status: "available", items: [{ status: "available", attempt: "1",
          step: mode === "point" ? "4" : "2", ordinal: null, seq: null, value: mode === "point" ? 1 / 3 : 0 }] };
    });
    const { main, shell } = await page.open({ view: "run", run }, { polls: false });
    shell.shown().ctx.inspect.peer = { ...descriptor, generation };
    await shell.show({ view: "incident", run, key: incidentKey(incident) });
    await page.until(() => main.querySelector(".comparison .step-value"), () => "no comparison");
    await main.querySelector(".pin-step").listeners.click[0]();
    // The inspection and comparison share the discovery reader.
    await page.until(() => requests.some((s) => s.includes("mode=point&step=4") && s.includes(generation)),
      () => "the comparison did not request its own generation's exact point");
    const precision = main.querySelector(".comparison .series-precision");
    await page.until(() => !precision.hidden, () => "exact peer result missing");
    assert.equal(precision.querySelector("span").textContent, String(1 / 3));
    assert.ok(!main.querySelector(".comparison .step-value").textContent.includes(String(1 / 3)));
    precision.open = true;
    precision.querySelector("summary").focus();
    await main.querySelector(".step-zoom").listeners.click[0]();
    const compared = () => main.querySelector(".comparison .series-precision");
    await page.until(() => compared() && !compared().hidden, () => "zoomed peer result missing");
    assert.ok(compared().open);
    assert.ok(document.activeElement === compared().querySelector("summary"));
    generation = "f".repeat(32);
    shell.shown().ctx.inspect.peer = { ...descriptor, generation };
    await main.querySelector(".step-zoom").listeners.click[0]();
    await page.until(() => compared() && !compared().hidden, () => "replacement generation missing");
    assert.ok(!compared().open);
    assert.ok(document.activeElement !== compared().querySelector("summary"));
    assert.ok(!main.querySelector(".series-precision").open);
    assert.equal(shell.shown().ctx.inspect.current().pin.reading, norm);
    const primary = () => main.querySelector(".series-precision");
    assert.ok(!primary().hidden);
    primary().open = true;
    primary().querySelector("summary").focus();
    last++;
    await shell.refresh();
    await page.until(() => primary() && !primary().hidden, () => "refreshed primary result missing");
    assert.ok(primary().open);
    assert.ok(document.activeElement === primary().querySelector("summary"));
    assert.equal(primary().querySelector("span").textContent, String(norm));
  }),

  "a missing or unverified peer remains empty, while independent role and sequence fields stay distinct"() {
    const selected = point(190, { launch: "A", group: "X", generation: "first" });
    const peer = point(190, { launch: "B", group: "X", generation: "first" });
    assert.equal(L.inspectedHere({ pin: selected }, peer), null);
    assert.equal(L.inspectedHere({ pin: selected }, { ...selected, generation: "next" }), null);
    assert.equal(L.inspectedHere({ pin: selected }, { ...selected, rank: 2 }), null);
    assert.equal(L.inspectedHere({ pin: selected }, { ...selected, group: "Y" }), null);
    assert.equal(L.inspectedHere({ pin: selected }, selected), selected);
  },

  async "selecting a display peer cannot turn a hidden preview or lost event into the active pin"() {
    const a = point(190, { series: "old", occurrence: "one" });
    const next = { ...a, series: "new" };
    const c = inspection({}, { current: () => true });
    await c.choose("pin", a, async () => next);
    assert.equal(c.current().pin.stale, true);
    assert.equal(L.inspectedHere({ pin: { ...a, displaced: true } }, a), null);
    assert.equal(L.inspectedHere({ pin: point(190) }, point(190, { sample: { attempt: null, step: "190" } })), null);
    const source = point(190, { launch: "A" });
    assert.equal(L.compatiblePeer({ rank: 0, attempt: "9", launch: "B" }, source), false);
  },

  "zoom controls use the active update and preserve both domain ends"() {
    const all = { first: 0, last: 319 };
    const start = L.inspectionZoom(all, all, 0, true);
    const end = L.inspectionZoom(all, all, 319, true);
    assert.deepEqual(start, { from: 0, to: 159 });
    assert.deepEqual(end, { from: 160, to: 319 });
    assert.equal(L.inspectionZoom(all, { first: 160, last: 319 }, 319, false), null);
  },

  "a failed refresh keeps its dated original value without borrowing the new same-step series"() {
    const stale = point(190, { series: "total", stale: true, reading: 0, at: 10000 });
    assert.equal(L.selectedReading(stale, "total"), 0);
    assert.equal(L.selectedReading(stale, "other"), undefined);
    assert.equal(L.selectedReading({ ...stale, at: null }, "total"), undefined);
  },

  "two successive verified appends preserve a pin before a later same-tip correction"() {
    const c = inspection({}, { current: () => true });
    const update = (last, parts) => c.observe({ summary: {}, ranks: [{ rank: 0, attempt: 9,
      last_step: last, report: { last_step: last, training_parts: parts } }] });
    update(190, 1);
    c.choose("pin", point(190));
    update(191, 2);
    update(192, 3);
    assert(!c.current().pin.stale);
    update(192, 4);
    assert.equal(c.current().pin.stale, true);
  },

  async "one coordinate may gain a sequence and ordinal, an occurrence may never switch either"() {
    const descriptor = { id: "a".repeat(64), rank: 0, attempt: "9", kind: "sample", source: "record", reader: "record" };
    const generation = "a".repeat(32);
    const sample = { step: "190", attempt: "9", seq: null, ordinal: null };
    const item = { ...sample, seq: "19", ordinal: "2", value: 0, status: "available" };
    const query = C.sampleQuery(descriptor, generation, null, sample);
    const page = { ...query, history: "resolved", resolution: "exact", descriptor, complete: true, items: [item], status: "available" };
    const matches = (target) => C.measurementMatches(C.sampleQuery(descriptor, generation, null, target), page);
    assert(matches(sample));
    assert(matches({ ...sample, seq: "19" }));
    assert(!matches({ ...item, seq: "18" }));
    assert(!matches({ ...item, ordinal: "3" }));
    assert(!matches({ ...item, ordinal: null }));
    assert(!matches({ ...sample, occurrence: true }));
    let sent;
    await metricReader("train", async (url) => { sent = url; return page; }).load(C.sampleQuery(descriptor, generation, null, item));
    assert.equal(new URL(sent, "http://localhost").searchParams.has("occurrence"), false);
    const selection = C.sampleSelection(page, sample, 7);
    assert.equal(selection.item, item);
    assert.equal(selection.history, "resolved");
    assert.equal(selection.status, "available");
    const control = inspection({}, { current: () => true });
    const request = { run: "train", rank: 0, id: descriptor.id, generation, sample, history: "resolved" };
    await control.choose("pin", request, async () => ({ ...request, ...selection }));
    assert.equal(control.current().pin.item?.value, 0);
    assert.deepEqual(control.current().pin.sample, { ...sample, seq: "19", ordinal: "2" });
    await control.choose("pin", { ...request, sample: { ...sample, seq: "18" } }, async () => ({ ...request, ...selection }));
    assert.equal(control.current().pin.stale, true);
    for (const status of ["ambiguous", "no_sample", "unreadable"]) {
      const result = C.sampleSelection({ ...page, status, items: [] }, sample, 7);
      assert.equal(result.status, status);
      assert(!result.item);
    }
    assert.equal(C.sampleSelection({ ...page, complete: false }, sample, 7).status, "unknown");
    assert.equal(L.stepReading([item], sample, false).status, "unknown");
    assert.equal(L.stepReading([item], { ...item, occurrence: true }, false).item, item);
  },

  "a displaced occurrence belongs only to the historical source which supplied it"() {
    const selected = point(190, { id: "loss", displaced: true, history: "historical", generation: "G" });
    assert.equal(L.inspectedHere({ pin: selected }, selected), selected);
    for (const change of [{ id: "score" }, { history: "resolved" }, { history: undefined }, { generation: "H" }]) {
      assert.equal(L.inspectedHere({ pin: selected }, { ...selected, ...change }), null);
    }
    const state = { query: {}, selected: { id: selected.id, generation: "G", history: null }, pin: { ...selected, available: true } };
    assert.equal(C.catalogAccess(state, "G", {}).marker, null);
    state.selected.history = "9";
    assert.equal(C.catalogAccess(state, "G", {}).marker, C.sampleKey(selected.sample));
  },

  "only an explicit same-launch mapping can project an update without transferring its value"() {
    const from = point(190, { launch: "L", group: "G" });
    const to = { ...from, rank: 1, sample: { attempt: "3", step: "190" } };
    const pin = { ...from, id: "loss", value: 14, item: { value: 14 } };
    const peer = L.inspectedHere({ pin }, to, { from, to });
    assert.equal(peer?.origin, pin);
    assert.equal(peer.rank, 1);
    assert.deepEqual(peer.sample, to.sample);
    assert.equal(peer.item, undefined);
    assert.equal(peer.value, undefined);
    assert.equal(pin.rank, 0);
    for (const proof of [null, { from, to: { ...to, launch: "other" } }, { from, to: { ...to, group: "other" } },
      { from: { ...from, rank: 2 }, to }, { from, to: { ...to, sample: { attempt: "9", step: "190" } } },
      { from, to: { ...to, sample: { attempt: "3", step: "191" } } }]) {
      assert.equal(L.inspectedHere({ pin }, to, proof), null);
    }
    const unknown = point(190);
    const other = { ...unknown, rank: 1 };
    assert.equal(L.inspectedHere({ pin: unknown }, other, { from: unknown, to: other }), null);
  },

  "historical arrows page by attempt and include the first eligible training update": onOpenPage(async (page) => {
    const row = (attempt, step) => ({ run_id: "train", rank: 0, attempt, step });
    const extent = { first: 0, last: 20 };
    page.serve((url) => {
      const p = new URL(url, "http://localhost").searchParams;
      const rows = [row(4, 0), row(4, 12), row(9, 0), row(9, 7), row(9, 20), row(2, 12)]
        .filter((r) => r.step >= Number(p.get("from_step")) && r.step < Number(p.get("to_step")));
      if (p.get("attempts") !== "all") return { rows: rows.filter((r) => r.attempt === 4) };
      const start = Number(p.get("page_token") || 0);
      return { rows: rows.slice(start, start + 2), next_page_token: rows.length > start + 2 ? String(start + 2) : null };
    });
    const next = (step, direction) => adjacentTraining(point(step, { history: "historical" }), direction, extent, new AbortController().signal);
    assert.equal(await next(-1, 1), "0");
    assert.equal(await next(20, -1), "7");
    assert.equal(await next(7, -1), "0");
    assert.equal(await next(7, 1), "20");
    assert.equal(await next(20, 1), null);
  }),


  "Escape with no earlier pin cancels a focused table read even on an immediate repeat": onOpenPage(async (page) => {
    const run = "race";
    const generation = "e".repeat(32);
    const descriptor = { id: "f".repeat(64), rank: 0, attempt: "1", kind: "scalar", reader: "record", status: "available" };
    const items = ["18", "19"].map((seq) => ({ seq, attempt: "1", step: "190", ordinal: null, value: 1, status: "available" }));
    const answer = runAnswers(run, { state: "finished" });
    let pointValue = 1;
    page.serve((url) => {
      if (!url.includes("/measurements")) return answer(url);
      const p = new URL(url, "http://localhost").searchParams;
      const mode = p.get("mode");
      if (!mode) return { generation, items: [descriptor], scan_complete: true, scan_in_progress: false, missing_ranges: [] };
      return { mode, rank: 0, generation, descriptor, id: descriptor.id, history: "resolved", resolution: "exact", status: "available",
        complete: true, items: mode === "rows" ? items : [{ ...items.find((row) => row.seq === p.get("seq")), value: pointValue }] };
    });
    const { main, shell } = await page.open({ view: "curves", run }, { polls: false });
    await page.until(() => main.querySelector(".metric-key"), () => "missing metric");
    await main.querySelector(".metric-key").listeners.click[0]();
    const [a, b] = main.querySelectorAll(".sample-pin");
    const control = shell.shown().ctx.inspect;
    a.listeners.focus[0]();
    const fetch = globalThis.fetch;
    let signal;
    globalThis.fetch = (path, options) => {
      signal = options.signal;
      return fetch(path, options);
    };
    const cancelled = a.listeners.click[0]();
    globalThis.fetch = fetch;
    a.listeners.keydown[0]({ key: "Escape" });
    await cancelled;
    assert.equal(signal.aborted, true);
    assert.equal(control.current().pin, null);
    assert.equal(main.querySelector(".sample-pin[aria-current]"), null);
    const first = a.listeners.click[0]();
    const middle = b.listeners.click[0]();
    pointValue = 0;
    const last = a.listeners.click[0]();
    await Promise.all([first, middle, last]);
    assert.equal(control.current().pin.item?.value, 0);
    assert.equal(control.current().pin.item.seq, "18");
    assert.equal(control.current().pin.status, "available");
  }),

  "a restart between the incident series and winner read cannot bind either attempt to the other": onOpenPage(async (page) => {
    const run = "restart";
    const incident = { kind: "resume_lr_change", step: 190, rank: 0, attempt: 1 };
    const answer = runAnswers(run, { state: "finished", last: 320, incidents: [incident] });
    let winner = 1;
    let restart = false;
    let attempts = [[1, 190, 0]];
    page.serve((url) => {
      if (url.includes("/series?")) {
        const p = new URL(url, "http://localhost").searchParams;
        if (p.get("from_step") === "190" && p.get("to_step") === "191" && restart) winner = 2;
        return { points: p.get("attempts") === "all" ? attempts : [[190, 7]], downsampled: false };
      }
      if (url.includes("/rows?")) return { rows: [{ run_id: run, rank: 0, step: 190, attempt: winner }] };
      return answer(url);
    });
    const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(incident) }, { polls: false });
    const control = shell.shown().ctx.inspect;
    const click = main.querySelector(".point-action").listeners.click[0];
    restart = true;
    const started = click();
    assert.equal(main.querySelector(".point-action[aria-current]"), null);
    await started;
    assert.equal(control.current().pin.stale, true);
    assert.equal(control.current().pin.reading, undefined);
    assert.equal(main.querySelector(".point-action[aria-current]"), null);
    restart = false;
    winner = 1;
    attempts = [[2, 190, 7]];
    await click();
    assert.equal(control.current().pin.stale, true);
    attempts = [[1, 190, 0], [2, 190, 7]];
    await click();
    assert.equal(control.current().pin.reading, 0);
    assert.equal(main.querySelector(".point-action[aria-current]").getAttribute("data-step"), "190");
    attempts = [[1, 190, 0], [1, 190, 3]];
    await click();
    assert.equal(control.current().pin.stale, true);
  }),


  "a catalog pin must verify the incident winner before marking a cached same-step row": onOpenPage(async (page) => {
    const run = "cache";
    const incident = { kind: "grad_spike", step: 190, rank: 0, attempt: 1 };
    const answer = runAnswers(run, { state: "finished", last: 320, incidents: [incident], report: { run_id: run } });
    let owner = 1;
    let reads = 0;
    page.serve((url) => {
      if (url.includes("/series?")) return { points: [[190, 18]], downsampled: false };
      if (url.includes("/rows?columns")) {
        reads++;
        return { stored_through: { attempt: 1, step: 320 }, rows: [{ run_id: run, rank: 0, step: 190, attempt: owner, grad_norm: 0 }] };
      }
      return answer(url);
    });
    const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(incident) }, { polls: false });
    const control = shell.shown().ctx.inspect;
    const pin = { run, rank: 0, sample: { attempt: "1", step: "190" }, id: "weight", at: 5 };
    const initial = reads;
    owner = 2;
    control.choose("pin", pin);
    assert.equal(main.querySelector(".point-action[aria-current]"), null);
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(reads, initial + 1);
    assert.equal(main.querySelector(".point-action[aria-current]"), null);
    assert.equal(control.current().pin.id, "weight");
    owner = 1;
    control.choose("pin", pin);
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(main.querySelector(".point-action[aria-current]")?.getAttribute("data-step"), "190");
  }),


  "table reflow under a stationary pointer cannot cancel a committed click"() {
    let frame;
    const c = inspection({}, { current: () => true }, { requestAnimationFrame(f) { frame = f; return 1; }, cancelAnimationFrame() {} });
    let pending = true;
    const signal = c.begin(() => pending);
    c.hover(point(254));
    assert.equal(signal.aborted, false);
    assert.equal(frame, undefined);
    pending = false;
    c.hover(point(254));
    assert.equal(signal.aborted, true);
    frame();
    assert.equal(c.current().preview.sample.step, "254");
  },


  "an unresolved coordinate cannot gain an unverified selector, but a refused occurrence keeps its typed reason"() {
    const sample = { attempt: "9", step: "190", seq: null, ordinal: null };
    const item = { ...sample, seq: "19", status: "unreadable", reason: "refused", displaced: true };
    const base = point(190, { history: "historical", sample });
    const result = { ...base, sample: { ...sample, seq: "19" } };
    assert.equal(L.answersObservation(base, result), false);
    const page = { descriptor: { id: "a".repeat(64), source: "record", rank: 0, attempt: "9" }, history: "historical",
      mode: "point", status: "unreadable", items: [item], complete: false };
    const refused = C.sampleSelection(page, { ...sample, seq: "19", occurrence: true }, 9);
    assert.equal(refused.source, "record");
    assert.equal(refused.item?.reason, "refused");
    assert.equal(refused.available, false);
    assert.equal(refused.displaced, true);
    const foreign = C.sampleSelection({ ...page, status: "available", complete: true,
      items: [{ ...item, attempt: "8", status: "available", value: 4 }] }, sample, 9);
    assert.equal(foreign.status, "unknown");
    assert(!foreign.item);
  },


  "raw probe records keep observed step and order independent of attachment and ordinal"() {
    const descriptor = { family: "measurement", source: "probe", kind: "distribution", rank: 0, attempt: "1" };
    const sample = { step: "2", ordinal: "0", status: "available", attempt: "1", metadata: { observed_step: 0, order: 3 } };
    const delayed = { ...sample, step: "3", metadata: { observed_step: 4, order: 0 } };
    const omitted = { ...sample, step: "10", ordinal: "1", metadata: { observed_step: 10, order: 0 }, value: [{ cause: 0, outcome: 0 }] };
    const rows = C.sampleRows([omitted, delayed, sample], descriptor);
    assert.equal(rows[0].canPin, false);
    assert.deepEqual(rows[0].probe, { observed: "0", order: "3" });
    assert.equal(rows[0].sample.step, "2");
    assert.equal(rows[0].sample.ordinal, "0");
    assert.deepEqual(rows[1].probe, { observed: "4", order: "0" });
    assert.equal(rows[2].canPin, false);
    assert.equal(rows[2].sample, omitted);
    const calls = { ...descriptor, kind: "calls" };
    const [refusal] = C.sampleRows([omitted], calls);
    assert.deepEqual(refusal.probe.codes, { outcome: "0", cause: "0" });
    assert.equal(C.sampleRows([{ ...omitted, status: "unavailable" }], calls)[0].probe.codes, undefined);
    assert.equal(C.sampleRows([{ ...omitted, value: [{ cause: "<unsafe>", outcome: 0 }] }], calls)[0].probe.codes, undefined);
    for (const metadata of [undefined, {}, { observed_step: -1, order: true }, { observed_step: "<label>", order: 1.25 },
      { observed_step: 2 ** 54, order: "9223372036854775808" }]) {
      const [row] = C.sampleRows([{ ...sample, metadata }], descriptor);
      assert.equal(row.canPin, false);
      assert.deepEqual(row.probe, { observed: null, order: null });
    }
    const wide = { observed_step: "9223372036854775807", order: 0 };
    assert.equal(C.sampleRows([{ ...sample, metadata: wide }], descriptor)[0].probe.observed, wide.observed_step);
  },

  "generic pin and comparison reject probe attachments while preserving other measurement and legacy sources"() {
    const descriptor = { family: "measurement", source: "probe", kind: "scalar", rank: 0, attempt: "1",
      id: "d".repeat(64), reader: "record", attachment: "training", status: "available" };
    const item = { step: "2", seq: null, ordinal: null, status: "available", attempt: "1", value: 0 };
    const page = { items: [item], descriptor, history: "resolved", complete: true, status: "available" };
    assert.equal(C.metricEntry(descriptor).readable, true);
    assert.equal(C.sampleSelection(page, item, 1), null);
    assert.equal(L.comparisonSeries(page), null);
    for (const source of [{ source: "record", family: "probe" }, { source: "record" }, { family: "scalar" }]) {
      const ordinary = { ...page, descriptor: { ...descriptor, ...source } };
      assert.equal(C.sampleRows([item], ordinary.descriptor)[0].canPin, true);
      assert.equal(C.sampleSelection(ordinary, item, 1).item.value, 0);
      assert.equal(L.comparisonSeries(ordinary).id, descriptor.id);
    }
  },

  "a raw probe table cannot retarget shared inspection through a stale button, focus or pointer": onOpenPage(async (page) => {
    const run = "raw-probe";
    const answer = runAnswers(run, { state: "finished" });
    const generation = "e".repeat(32);
    const item = { id: "a".repeat(64), rank: 0, attempt: "1", kind: "scalar", reader: "record", status: "available", family: "scalar" };
    const probe = { ...item, id: "b".repeat(64), family: "measurement", source: "probe", kind: "calls" };
    const sample = { step: "2", seq: null, ordinal: "0", status: "available", attempt: "1", metadata: { observed_step: 0, order: 1 } };
    const requests = page.serve((url) => {
      if (!url.includes("/measurements")) return answer(url);
      const p = new URL(url, "http://localhost").searchParams;
      const mode = p.get("mode");
      if (!mode) return { generation, items: [item, probe], scan_complete: true, scan_in_progress: false, missing_ranges: [] };
      const descriptor = p.get("id") === item.id ? item : probe;
      return { mode, rank: 0, generation, descriptor, id: descriptor.id, history: "resolved", resolution: "exact",
        status: "available", complete: true, items: [sample] };
    });
    const { main, shell } = await page.open({ view: "curves", run }, { polls: false });
    await page.until(() => main.querySelector(".metric-key"), () => "missing metric");
    const choice = (id) => Array.from(main.querySelectorAll(".metric-key")).find((e) => e.getAttribute("data-id") === id);
    await choice(item.id).listeners.click[0]();
    const old = main.querySelector(".sample-pin");
    await choice(probe.id).listeners.click[0]();
    const control = shell.shown().ctx.inspect;
    const before = control.current();
    let preview;
    control.hover = (point) => { preview = point; };
    const row = main.querySelector(".sample-scroll tbody tr");
    row.listeners.pointerenter?.[0]();
    assert.equal(preview, undefined);
    const action = row.querySelector("button");
    action?.listeners.focus?.[0]();
    await action?.listeners.click?.[0]();
    old.listeners.focus[0]();
    await old.listeners.click[0]();
    assert.equal(control.current(), before);
    assert(!requests.some((url) => url.includes("mode=point")));
  }),

};
