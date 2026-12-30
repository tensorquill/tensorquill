import assert from "node:assert/strict";
import { traceMarks } from "../../ui/js/logic/grid.js";

export const tests = {
  "positional learning rates show both values without joining across a group replacement"() {
    const items = [{ step: "1", value: 0.01 }, { step: "2", value: 0.02 }];
    const marks = traceMarks("lr", { mode: "rows", items });
    assert.deepEqual(marks.map(({ y, join }) => [y, join]), [[0.01, false], [0.02, false]]);
  },
};

tests["objective and logged traces inspect the same step without replacing gaps or the pin"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPlots } = await import("../../ui/js/views/training-plots.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const inspect = inspection({}, { current: () => true });
  const trace = (metric, label, steps) => ({
    metric, key: metric, label, rank: 0, attempt: "8",
    items: steps.map(([step, value]) => ({
      step, value, text: String(value), join: false,
      target: { run: "a", generation: "b", history: "resolved", rank: 0, sample: { attempt: "8", step } },
    })),
  });
  const loss = trace("loss", "Backward", [["0", 2], ["1", 4]]);
  const logged = trace("logged", "train/loss", [["0", 3], ["2", 0]]);
  const reading = logged.items[0].target;
  reading.id = "logged";
  Object.assign(reading.sample, { seq: "2", occurrence: true });
  const earlier = { ...reading, sample: { ...reading.sample, seq: "1" } };
  logged.occurrences = [...logged.items, { ...logged.items[0], target: earlier, value: 7, text: "7" }];
  const plots = trainingPlots([loss, logged], inspect, [loss.items[0].target, loss.items[1].target, logged.items[1].target]);
  const readings = () => Array.from(plots.element.querySelectorAll(".grid-value"), (el) => el.textContent);
  const plot = plots.element.querySelector(".grid-plot");
  const key = (key) => plot.listeners.keydown[0]({ key, preventDefault() {}, stopPropagation() {} });
  key("ArrowRight");
  key("Enter");
  assert.equal(inspect.current().pin.sample.seq, undefined);
  inspect.choose("pin", earlier);
  assert.deepEqual(readings(), ["Step 0 · 2", "Step 0 · 7"]);
  const scalarPlot = plots.element.querySelectorAll(".grid-plot")[1];
  scalarPlot.getBoundingClientRect = () => ({ left: 0, width: scalarPlot.clientWidth });
  scalarPlot.listeners.click[0]({ clientX: 200 });
  assert.equal(inspect.current().pin.sample.seq, "1");
  assert.deepEqual(readings(), ["Step 0 · 2", "Step 0 · 7"]);
  inspect.choose("pin", { ...reading, sample: { ...reading.sample, seq: "9" } });
  assert.deepEqual(readings(), ["Step 0 · 2", "Step 0 · Other occurrence"]);
  inspect.choose("pin", loss.items[0].target);
  assert.deepEqual(readings(), ["Step 0 · 2", "Step 0 · 3"]);
  key("ArrowRight");
  assert.deepEqual(readings(), ["Step 1 · 4", "Step 1 · No sample"]);
  assert.equal(inspect.current().pin.sample.step, "0");
  key("Enter");
  assert.equal(inspect.current().pin.sample.step, "1");
  key("ArrowRight");
  assert.deepEqual(readings(), ["Step 2 · No sample", "Step 2 · 0"]);
  key("Escape");
  assert.deepEqual(readings(), ["Step 1 · 4", "Step 1 · No sample"]);
  plots.close();
};

tests["an open evidence panel rejects a changed snapshot and retains the dated results"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPanel } = await import("../../ui/js/views/training.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const id = "a".repeat(64), generation = "b".repeat(32);
  const descriptor = { id, reader: "record", rank: 0, attempt: "7", family: "backward", source: "record",
    name: "loss", status: "available", attachment: "training", kind: "scalar", count: 1, complete: true };
  const catalog = { generation, scan_complete: true, scan_in_progress: false, items: [descriptor],
    missing_ranges: [], missing_omitted: 0, next_page_token: null };
  const page = { id, generation, rank: 0, descriptor, history: "resolved", status: "available",
    resolution: "exact", mode: "rows", complete: true, next_page_token: null, missing_ranges: [],
    items: [{ step: "0", attempt: "7", value: 1.25, status: "available", seq: null, ordinal: null }] };
  const reads = [];
  const request = async (url) => {
    const params = new URL(url, "http://localhost").searchParams;
    reads.push(params);
    return params.has("mode") ? page : catalog;
  };
  const ctx = { current: () => true, onTeardown() {}, place: {} };
  const inspect = inspection({}, ctx);
  const panel = trainingPanel("a", "curves", { ...ctx, inspect }, request);
  await panel.refresh({});
  assert.equal(reads.length, 0);
  panel.element.open = true;
  await panel.element.listeners.toggle[0]();
  assert.equal(reads[0].get("training"), "true");
  assert.equal(reads[1].get("mode"), "rows");
  assert.match(panel.element.textContent, /1\.25/);
  const fold = panel.element.querySelector("details");
  fold.open = true;
  fold.listeners.toggle[0]();
  const pick = fold.querySelector("tbody button");
  catalog.generation = "c".repeat(32);
  await panel.refresh({});
  assert.match(panel.element.textContent, /Earlier results from/);
  assert.match(panel.element.textContent, /1\.25/);
  assert.ok(panel.element.querySelector("[inert]"));
  pick.listeners.click[0]();
  assert.ok(!inspect.current().pin);
};

tests["closing while the next measurement page is pending discards its reply"] = async () => {
  const { trainingReader } = await import("../../ui/js/training-data.js");
  const generation = "3".repeat(32), id = "2".repeat(64);
  const descriptor = { id, reader: "record", rank: 0, attempt: "7", family: "training", source: "record",
    name: "boundary", status: "available", attachment: "training", kind: "summary", complete: true };
  const catalog = { generation, scan_complete: true, scan_in_progress: false, items: [descriptor],
    missing_ranges: [], missing_omitted: 0, next_page_token: null };
  const page = { id, generation, rank: 0, descriptor, history: "resolved", status: "available",
    resolution: "exact", mode: "rows", complete: true, missing_ranges: [], items: [] };
  const pending = Promise.withResolvers();
  const started = Promise.withResolvers();
  const reader = trainingReader("a", async (url, { signal }) => {
    const params = new URL(url, "http://localhost").searchParams;
    if (!params.has("mode")) return catalog;
    if (!params.has("page_token")) return { ...page, next_page_token: "next" };
    assert.equal(params.get("page_token"), "next");
    started.resolve(signal);
    return pending.promise;
  });
  const load = reader.load(null, null);
  const signal = await started.promise;
  reader.cancel();
  pending.resolve({ ...page, next_page_token: null });
  assert.ok(signal.aborted);
  assert.equal(await load, undefined);
};

tests["selecting a microbatch marks only that group and batch plus the shared update"] = async () => {
  const { trainingMarker } = await import("../../ui/js/logic/training-plots.js");
  const update = { run: "a", rank: 0, generation: "b", history: "resolved", sample: { step: "0", attempt: "7" } };
  const pin = { ...update, entity: "group/2/mb/0" };
  assert.equal(trainingMarker({ pin }, pin), "pin");
  assert.equal(trainingMarker({ pin }, update), "pin");
  assert.equal(trainingMarker({ pin }, { ...pin, entity: "group/2/mb/1" }), null);
  assert.equal(trainingMarker({ pin }, { ...pin, entity: "group/3/mb/0" }), null);
  assert.equal(trainingMarker({ pin }, { ...pin, generation: "c" }), null);
  assert.equal(trainingMarker({ pin: { ...pin, stale: true } }, update), null);
};

tests["late current rank reports refresh the open panel without promoting an earlier report"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPanel } = await import("../../ui/js/views/training.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const ctx = { current: () => true, onTeardown() {}, place: {} };
  const catalog = { generation: "a".repeat(32), scan_complete: true, scan_in_progress: false, items: [],
    missing_ranges: [], missing_omitted: 0, next_page_token: null };
  const panel = trainingPanel("a", "curves", { ...ctx, inspect: inspection({}, ctx) }, async () => catalog);
  const reports = [{ rank: 0, loss_weighting: { compared: 2, missing: 0, last: null } }];
  panel.element.open = true;
  await panel.refresh({ reports, reading: { earlier: [{ rank: 0 }] } });
  assert.doesNotMatch(panel.element.textContent, /Comparison coverage/);
  await panel.reports({ reports, reading: { earlier: [] } });
  assert.match(panel.element.textContent, /Comparison coverage/);
};

tests["a large run can isolate one attachment without counting that slice as the run"] = async () => {
  const { trainingReader } = await import("../../ui/js/training-data.js");
  const generation = "4".repeat(32), id = "1".repeat(64);
  const descriptor = { id, reader: "record", rank: 0, attempt: "7", family: "training", source: "record",
    name: "boundary", status: "available", attachment: "training", kind: "summary", complete: true };
  const reader = trainingReader("a", async (url) => {
    const params = new URL(url, "http://localhost").searchParams;
    if (!params.has("mode")) return { generation, scan_complete: true, scan_in_progress: false,
      items: [descriptor], missing_ranges: [], missing_omitted: 0, next_page_token: null };
    assert.equal(params.get("from_step"), "99999");
    assert.equal(params.get("to_step"), "100000");
    return { id, generation, rank: 0, descriptor, history: "resolved", status: "available",
      resolution: "exact", mode: "rows", complete: true, missing_ranges: [], items: [], next_page_token: null };
  });
  const result = await reader.load(null, null, "99999");
  assert.equal(result.complete, false);
  assert.equal(result.attachment, "99999");
};

tests["the raw loss grid does not connect sums with unverified contribution counts"] = () => {
  const items = [{ step: "1", value: 2, contributions: 2 }, { step: "2", value: 0.75, contributions: 1 }];
  const marks = traceMarks("loss", { mode: "rows", items });
  assert.deepEqual(marks.map(({ y, join }) => [y, join]), [[2, false], [0.75, false]]);
};

tests["all 300 boundaries and both delayed draws survive catalog and row continuations"] = async () => {
  const { trainingReader } = await import("../../ui/js/training-data.js");
  const { trainingEvidence } = await import("../../ui/js/logic/training.js");
  const generation = "b".repeat(32);
  const common = { reader: "record", rank: 0, attempt: "7", version: 1, attachment: "training",
    status: "available", complete: true };
  const boundary = { ...common, id: "a".repeat(64), name: "boundary", kind: "summary", family: "training", source: "record", count: 300 };
  const draw = { ...common, id: "b".repeat(64), name: "microbatch", kind: "calls", family: "measurement", source: "training", count: 600 };
  const catalog = { generation, scan_complete: true, scan_in_progress: false, missing_ranges: [], missing_omitted: 0 };
  const rows = (d) => Array.from({ length: d.count }, (_, i) => {
    const step = d === boundary ? i : Math.floor(i / 2);
    return { step: String(d === boundary ? step : Math.min(299, step + 1)), status: "available", attempt: "7",
      seq: null, ordinal: d === boundary ? null : String(i % 2), value: d === boundary ? { microbatches: 2 } :
        [{ observed_step: step, group: step, consumed: true, mb: i % 2, rows: 1 }] };
  });
  const reader = trainingReader("a", async (url) => {
    const params = new URL(url, "http://localhost").searchParams;
    const token = params.get("page_token");
    if (!params.has("mode")) return { ...catalog, items: [token ? draw : boundary], next_page_token: token ? null : "draws" };
    const d = params.get("id") === boundary.id ? boundary : draw;
    const start = Number(token ?? 0);
    const items = rows(d).slice(start, start + 256);
    const next = start + items.length;
    return { ...catalog, mode: "rows", history: "resolved", rank: 0, resolution: "exact", descriptor: d, id: d.id,
      status: "available", items, complete: next === d.count, next_page_token: next === d.count ? null : String(next) };
  });
  const result = await reader.load(null, null);
  const model = trainingEvidence({ ...result, history: "resolved", run: "a" });
  assert.equal(model.tables.find((t) => t.title === "Consumed microbatches")?.rows.length, 600);
  assert.equal(model.points.length, 300);
  assert.ok(model.complete, model.summary.join(" "));
};

tests["arrows visit recorded updates with no measurements and skip late scalar-only steps"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPlots } = await import("../../ui/js/views/training-plots.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const inspect = inspection({}, { current: () => true });
  const point = (step) => ({ run: "a", generation: "g", history: "resolved", rank: 0, sample: { attempt: "7", step } });
  const trace = { metric: "logged", key: "scalar", label: "Logged", rank: 0, attempt: "7",
    items: ["0", "1", "3"].map((step) => ({ step, target: point(step), value: 3, text: "3", join: false })) };
  const plots = trainingPlots([trace], inspect, ["0", "2", "3", "4"].map(point));
  const plot = plots.element.querySelector(".grid-plot");
  const key = (key) => plot.listeners.keydown[0]({ key, preventDefault() {}, stopPropagation() {} });
  key("ArrowRight");
  key("ArrowRight");
  assert.equal(inspect.current().preview.sample.step, "2");
  assert.equal(plots.element.querySelector(".grid-value").textContent, "Step 2 · No sample");
  key("ArrowRight");
  key("ArrowRight");
  key("Enter");
  assert.equal(inspect.current().pin.sample.step, "4");
  key("ArrowLeft");
  key("ArrowLeft");
  assert.equal(inspect.current().preview.sample.step, "2");
  trace.pending = true;
  inspect.choose("move", point("4"));
  assert.equal(plots.element.querySelector(".grid-value").textContent, "Step 4 · Unresolved");
  plots.close();
};

tests["the same trace and zoom survive a reordered plot refresh"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPlots } = await import("../../ui/js/views/training-plots.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const inspect = inspection({}, { current: () => true });
  const points = ["0", "1", "2", "3"].map((step) => ({ run: "a", generation: "g", history: "resolved",
    rank: 0, sample: { attempt: "1", step } }));
  const traces = Array.from({ length: 10 }, (_, i) => ({ metric: "logged", key: "s" + i, label: "Label " + i, rank: 0,
    attempt: "1", items: points.map((target) => ({ target, step: target.sample.step, value: i, text: String(i) })) }));
  const view = {};
  const old = trainingPlots(traces, inspect, points, view);
  const pick = old.element.querySelector("select");
  pick.selectedIndex = 5;
  pick.listeners.change[0]();
  old.element.querySelector("button").listeners.click[0]();
  old.close();
  const renewed = trainingPlots(traces.toReversed(), inspect, points, view);
  assert.equal(renewed.element.querySelector("h4").textContent, "Label 5");
  const plot = renewed.element.querySelector(".grid-plot");
  plot.listeners.keydown[0]({ key: "ArrowLeft", preventDefault() {}, stopPropagation() {} });
  assert.equal(inspect.current().preview.sample.step, "1");
  renewed.close();
};

tests["a changed rank mark cancels the pending page before a report can rebind it"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPanel } = await import("../../ui/js/views/training.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const ctx = { current: () => true, onTeardown() {}, place: {} };
  const rank = (parts) => ({ ranks: [{ rank: 0, attempt: 1, last_step: 4, report: { last_step: 4, training_parts: parts } }] });
  const read = Promise.withResolvers();
  const catalog = { generation: "a".repeat(32), scan_complete: true, scan_in_progress: false, items: [],
    missing_ranges: [], missing_omitted: 0, next_page_token: null };
  const signals = [];
  const panel = trainingPanel("a", "curves", { ...ctx, inspect: inspection({}, ctx) }, async (_url, { signal }) => {
    signals.push(signal);
    return signals.length === 1 ? read.promise : catalog;
  });
  panel.element.open = true;
  const obsolete = panel.refresh(rank(1));
  await panel.reports(rank(2));
  read.resolve({ ...catalog, generation: "b".repeat(32) });
  await obsolete;
  assert.equal(signals[0].aborted, true);
  assert.equal(signals.length, 2);
  assert.ok(!panel.element.querySelector("[inert]"));
  panel.begin();
  assert.ok(panel.element.querySelector("[inert]"));
  await panel.reports(rank(1));
  assert.equal(signals.length, 2);
  await panel.refresh(rank(3));
  assert.equal(signals.length, 3);
};

tests["the chosen rank and keyboard focus survive a new measurement generation"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPanel } = await import("../../ui/js/views/training.js");
  const { inspection } = await import("../../ui/js/selection.js");
  const doc = installFakeDom();
  const ctx = { current: () => true, onTeardown() {}, place: {} };
  let generation = "8".repeat(32);
  const items = [0, 1].map((rank) => ({ id: String(rank).repeat(64), reader: "record", rank, attempt: "7", family: "training",
    name: "grad_scale", source: "record", status: "available", attachment: "training", kind: "scalar", count: 1, complete: true }));
  const panel = trainingPanel("a", "curves", { ...ctx, inspect: inspection({}, ctx) }, async (url) => {
    const params = new URL(url, "http://localhost").searchParams;
    if (!params.has("mode")) return { generation, items, scan_complete: true, scan_in_progress: false, missing_ranges: [], next_page_token: null };
    const descriptor = items.find((item) => item.id === params.get("id"));
    return { generation, descriptor, rank: descriptor.rank, id: descriptor.id, resolution: "exact", history: "resolved",
      mode: "rows", status: "available", complete: true, missing_ranges: [], next_page_token: null,
      items: [{ step: "0", attempt: "7", value: 128, status: "available", seq: null, ordinal: null }] };
  });
  panel.element.open = true;
  await panel.refresh({});
  const choice = panel.element.querySelector("select");
  choice.value = "Rank 1 · Attempt 7";
  choice.listeners.change[0]();
  panel.element.querySelector(".grid-plot").focus();
  generation = "9".repeat(32);
  await panel.refresh({});
  assert.match(panel.element.querySelector(".grid-status").textContent, /Rank 1/);
  assert.equal(doc.activeElement, panel.element.querySelector(".grid-plot"));
};

tests["a drained continuation is complete across five descriptors and retains row 257"] = async () => {
  const { trainingReader } = await import("../../ui/js/training-data.js");
  const { trainingEvidence } = await import("../../ui/js/logic/training.js");
  const generation = "4".repeat(32);
  const descriptors = Array.from({ length: 5 }, (_, n) => ({
    id: String(n).repeat(64), reader: "record", rank: 0, attempt: "7", family: "training", status: "available",
    name: n ? "lr" : "boundary", kind: n ? "scalar" : "summary", entity: n ? String(n - 1) : null, source: "record",
    attachment: "training", complete: true, count: n ? 256 : 257,
  }));
  const reader = trainingReader("a", async (url) => {
    const p = new URL(url, "http://localhost").searchParams;
    const meta = { generation, missing_ranges: [], missing_omitted: 0, omitted: 0, projection_omitted: 0 };
    if (!p.has("mode")) return { ...meta, items: descriptors, next_page_token: null, scan_complete: true, scan_in_progress: false };
    const descriptor = descriptors.find((d) => d.id === p.get("id"));
    const start = Number(p.get("page_token") ?? 0);
    const items = Array.from({ length: Math.min(256, descriptor.count - start) }, (_, i) => ({
      attempt: "7", step: String(start + i), value: descriptor.name === "lr" ? .01 : { microbatches: 1 },
      seq: null, ordinal: null, status: "available",
    }));
    const more = start + items.length < descriptor.count;
    return { ...meta, items, descriptor, id: descriptor.id, rank: 0, status: "available", resolution: "exact",
      mode: "rows", history: "resolved", complete: !more, next_page_token: more ? "256" : null };
  });
  const read = await reader.load(null, null);
  const model = trainingEvidence({ ...read, run: "a", history: "resolved" });
  assert.equal(read.next, null);
  assert.equal(model.points.at(-1).sample.step, "256");
  assert.equal(model.tables.find((t) => t.title === "Rates and scale").rows.length, 1024);
  assert.equal(model.complete, true);
};

tests["a late scalar revalidates the pinned occurrence and does not substitute the new winner"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPanel } = await import("../../ui/js/views/training.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const ctx = { current: () => true, onTeardown() {}, place: {} };
  const inspect = inspection({}, ctx);
  const id = "1".repeat(64);
  let generation = "b".repeat(32);
  const descriptor = { id, reader: "record", family: "scalar", name: "loss", rank: 0, attempt: "9", count: 1,
    attachment: "scalar", kind: "scalar", source: "record", status: "available", complete: true };
  const first = { step: "2", attempt: "9", seq: "1", ordinal: null, value: 4, status: "available" };
  const items = [first];
  const panel = trainingPanel("a", "curves", { ...ctx, inspect }, async (url) => {
    const params = new URL(url, "http://localhost").searchParams;
    const meta = { generation, missing_ranges: [], next_page_token: null };
    if (!params.has("mode")) return { ...meta, scan_complete: true, scan_in_progress: false, items: [{ ...descriptor, count: items.length }] };
    return { ...meta, id, descriptor: { ...descriptor, count: items.length }, rank: 0, resolution: "exact", history: "resolved",
      mode: "rows", status: "available", complete: true, items: items.slice() };
  });
  panel.element.open = true;
  await panel.refresh({});
  const fold = panel.element.querySelector("details");
  fold.open = true;
  fold.listeners.toggle[0]();
  fold.querySelector("tbody button").listeners.click[0]();
  generation = "c".repeat(32);
  items.push({ ...first, seq: "2", value: 6 });
  await panel.refresh({});
  const { pin } = inspect.current();
  assert.equal(pin.generation, generation);
  assert.equal(pin.sample.seq, "1");
  assert.equal(panel.element.querySelector(".grid-value").textContent, "Step 2 · 4");
  generation = "d".repeat(32);
  items.shift();
  await panel.refresh({});
  assert.equal(inspect.current().pin.stale, true);
};

tests["more evidence preserves the boundary and descriptors from the preceding catalog window"] = async () => {
  const { trainingReader } = await import("../../ui/js/training-data.js");
  const generation = "d".repeat(32);
  const common = { reader: "record", rank: 0, attempt: "1", attachment: "training", family: "training", source: "record",
    status: "available", complete: true, count: 1 };
  const boundary = { ...common, name: "boundary", id: "1".repeat(64), kind: "summary" };
  const rate = { ...common, name: "lr", id: "2".repeat(64), kind: "scalar" };
  const reader = trainingReader("a", async (url) => {
    const params = new URL(url, "http://localhost").searchParams;
    const meta = { generation, missing_ranges: [], missing_omitted: 0 };
    if (!params.has("mode")) {
      const number = Number(params.get("page_token"));
      const item = number === 0 ? boundary : number === 32 ? rate : { ...rate, id: (number + 10).toString(16).padStart(64, "0"), family: "probe" };
      return { ...meta, items: [item], scan_complete: true, scan_in_progress: false,
        next_page_token: number === 32 ? null : String(number + 1) };
    }
    const descriptor = params.get("id") === boundary.id ? boundary : rate;
    const value = descriptor === boundary ? { microbatches: 2 } : 0.01;
    return { ...meta, descriptor, id: descriptor.id, rank: 0, resolution: "exact", history: "resolved", status: "available",
      mode: "rows", complete: true, next_page_token: null, items: [{ step: "2", status: "available", attempt: "1", value }] };
  });
  const first = await reader.load(null, null);
  assert.equal(first.complete, false);
  assert.equal(first.catalogComplete, false);
  assert.equal(first.catalogExhausted, false);
  const all = await reader.load(first.next, null);
  assert.equal(all.catalogComplete, true);
  assert.equal(all.catalogExhausted, true);
  assert.deepEqual(all.descriptors.map((d) => d.id), [boundary.id, rate.id]);
  assert.deepEqual(all.pages.map((p) => p.id), [boundary.id, rate.id]);
  assert.equal(all.complete, true);
};

tests["a lagging catalog cannot invalidate a training occurrence verified on the new generation"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { metricCatalog } = await import("../../ui/js/views/catalog.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const ctx = { current: () => true, onTeardown() {}, place: {}, redraw: (apply) => apply() };
  const inspect = inspection({}, ctx);
  const catalog = metricCatalog("a", { ...ctx, inspect }, () => {}, async () => ({
    generation: "c".repeat(32), items: [], scan_complete: true, scan_in_progress: false, missing_ranges: [], next_page_token: null,
  }));
  await catalog.refresh();
  const point = { run: "a", id: "a".repeat(64), rank: 0, generation: "d".repeat(32), history: "resolved",
    sample: { step: "9", seq: "2", attempt: "1", occurrence: true } };
  inspect.choose("pin", point);
  assert.equal(inspect.current().pin, point);
  assert.equal(catalog.element.querySelector(".pin-value"), null);
  inspect.choose("pin", { ...point, position: "Step 9", text: "loss", value: "2" });
  assert.equal(inspect.current().pin.stale, true);
  assert.ok(catalog.element.querySelector(".metric-history"));
};

tests["polling preserves a requested attachment and a newer selection supersedes it"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPanel } = await import("../../ui/js/views/training.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const ctx = { current: () => true, onTeardown() {}, place: {} };
  const id = "1".repeat(64), generation = "a".repeat(32);
  const descriptor = { id, rank: 0, attempt: "1", attachment: "training", family: "training", kind: "summary",
    reader: "record", name: "boundary", status: "available", count: 9, complete: true };
  const first = Promise.withResolvers(), started = Promise.withResolvers();
  const second = Promise.withResolvers(), again = Promise.withResolvers();
  const reads = [];
  const panel = trainingPanel("a", "data", { ...ctx, inspect: inspection({}, ctx) }, async (url, { signal }) => {
    const params = new URL(url, "http://localhost").searchParams;
    const base = { generation, missing_ranges: [], next_page_token: null };
    if (!params.has("mode")) return { ...base, items: [descriptor], scan_in_progress: false, scan_complete: true };
    const step = params.get("from_step") ?? "0";
    reads.push(step);
    if (step === "7") { started.resolve(signal); await first.promise; }
    if (step === "8") { again.resolve(signal); await second.promise; }
    return { ...base, id, descriptor, rank: 0, mode: "rows", resolution: "exact", history: "resolved", status: "available",
      complete: true, items: [{ step, attempt: "1", status: "available", value: { microbatches: 1 } }] };
  });
  panel.element.open = true;
  await panel.refresh({});
  function request(step) {
    panel.element.querySelector("input").value = step;
    return Array.from(panel.element.querySelectorAll("button")).find((button) => button.textContent === "Read step").listeners.click[0]();
  }
  const action = request("7");
  const signal = await started.promise;
  panel.begin();
  const refresh = panel.refresh({});
  first.resolve();
  await Promise.all([action, refresh]);
  assert.ok(!signal.aborted);
  assert.deepEqual(reads, ["0", "7"]);
  assert.match(panel.element.textContent, /Attachment 7 ·/);
  const old = request("8");
  const prior = await again.promise;
  panel.begin();
  await request("9");
  await panel.refresh({ old: true });
  second.resolve();
  await old;
  assert.ok(prior.aborted);
  assert.match(panel.element.textContent, /Attachment 9 ·/);
};

tests["a delayed microbatch finds its observed update even across history eviction"] = async () => {
  const { trainingReader } = await import("../../ui/js/training-data.js");
  const { trainingEvidence } = await import("../../ui/js/logic/training.js");
  const generation = "d".repeat(32);
  const common = { reader: "record", rank: 0, attempt: "1", attachment: "training", complete: true, version: 1, status: "available" };
  const boundary = { ...common, family: "training", name: "boundary", kind: "summary", id: "1".repeat(64), count: 20000 };
  const draw = { ...common, family: "measurement", source: "training", name: "microbatch", kind: "calls", id: "2".repeat(64), count: 1 };
  const queries = [];
  let crossed = false;
  const reader = trainingReader("a", async (url) => {
    const params = new URL(url, "http://localhost").searchParams;
    const meta = { generation, missing_ranges: [], missing_omitted: 0, omitted: 0, projection_omitted: 0 };
    if (!params.has("mode")) return { ...meta, items: [boundary, draw], scan_complete: true, scan_in_progress: false, next_page_token: null };
    const descriptor = params.get("id") === draw.id ? draw : boundary;
    const info = { ...meta, descriptor, id: descriptor.id, rank: 0, resolution: "exact", history: "resolved", status: "available",
      mode: "rows", complete: true, next_page_token: null };
    const item = { status: "available", attempt: "1", seq: null, ordinal: null };
    if (descriptor === draw) return { ...info, items: [{ ...item, step: "19501", ordinal: "0",
      value: [{ observed_step: 19500, group: 4, consumed: true, mb: 0, rows: 1 }] }] };
    if (params.has("from_step")) {
      queries.push([params.get("from_step"), params.get("to_step")]);
      if (crossed === "attempt") {
        info.descriptor = { ...descriptor, attempt: "2" };
        item.attempt = "2";
      }
      return { ...info, items: [{ ...item, step: crossed === true ? "19501" : "19500", value: { microbatches: 1 } }] };
    }
    const start = Number(params.get("page_token") ?? 0), end = Math.min(start + 256, boundary.count);
    return { ...info, complete: end === boundary.count, next_page_token: end === boundary.count ? null : String(end),
      items: Array.from({ length: end - start }, (_, index) => ({ ...item, step: String(start + index), value: { microbatches: 1 } })) };
  });
  const first = await reader.load(null, null);
  assert.deepEqual(queries, [["19500", "19501"]]);
  const model = (read) => trainingEvidence({ ...read, pending: read.next?.pending, run: "a", history: "resolved" });
  const batch = (read) => model(read).tables.find(({ title }) => title === "Consumed microbatches")?.rows[0];
  assert.equal(batch(first)?.target.sample.step, "19500");
  let last = first;
  while (last.next) last = await reader.load(last.next, null);
  assert.equal(last.partial, true);
  assert.equal(batch(last)?.target.sample.step, "19500");
  assert.equal(queries.length, 1);
  crossed = true;
  await assert.rejects(reader.load(null, null), { status: 409 });
  crossed = "attempt";
  await assert.rejects(reader.load(null, null), { status: 409 });
};

tests["each masked batch has a separate pin even when no batch records are available"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPanel } = await import("../../ui/js/views/training.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const ctx = { current: () => true, onTeardown() {}, place: {} };
  const inspect = inspection({}, ctx);
  const id = "1".repeat(64);
  const descriptor = { id, rank: 0, attempt: "1", attachment: "training", family: "training", kind: "summary",
    reader: "record", name: "boundary", status: "available", count: 1, complete: true };
  const data = { batches: 3, train_batches: 3, reply_endings: { shift: "caller", masked: 2, eligible: 4, supervised: 2,
    counted: 3, policy: "require", masked_mbs: [0, 2], first_masked_mb: 0, replies: 4, excluded: 0, empty_batch: 0,
    truncated: 0, missing: 0, pad_only: 0, unknown: 0, rows_without_reply: 0, unread: 0 } };
  const panel = trainingPanel("a", "data", { ...ctx, inspect }, async (url) => {
    const base = { generation: "a".repeat(32), missing_ranges: [], next_page_token: null };
    if (!url.includes("mode=rows")) return { ...base, items: [descriptor], scan_in_progress: false, scan_complete: true };
    return { ...base, id, descriptor, rank: 0, mode: "rows", resolution: "exact", history: "resolved", status: "available",
      complete: true, items: [{ step: "4", attempt: "1", status: "available", value: { data } }] };
  });
  assert.equal(panel.element.open, true);
  await panel.refresh({});
  const masks = Array.from(panel.element.querySelectorAll("details")).find((fold) =>
    fold.querySelector("table")?.getAttribute("aria-label") === "Masked reply batches");
  masks.open = true;
  masks.listeners.toggle[0]();
  const picks = Array.from(masks.querySelectorAll("button"));
  assert.equal(picks.length, 2);
  for (const [index, batch] of [0, 2].entries()) {
    picks[index].listeners.click[0]();
    assert.equal(inspect.current().pin.entity, "data/" + batch);
    assert.equal(picks[index].getAttribute("aria-pressed"), "true");
    assert.equal(picks[1 - index].getAttribute("aria-pressed"), "false");
    assert.match(picks[index].getAttribute("aria-label"), new RegExp("Data batch " + batch));
    const detail = Array.from(panel.element.querySelectorAll(".training-detail table"));
    assert.equal(detail.filter((item) => item.getAttribute("aria-label") === "Reply endings").length, 1);
  }
};

tests["a poll during More evidence preserves the requested continuation"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPanel } = await import("../../ui/js/views/training.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const ctx = { current: () => true, onTeardown() {}, place: {} };
  const id = "1".repeat(64), generation = "a".repeat(32);
  const descriptor = { id, rank: 0, attempt: "1", attachment: "training", family: "training", kind: "summary",
    reader: "record", name: "boundary", status: "available", count: 33, complete: true };
  const hold = Promise.withResolvers();
  let waiting = false;
  const panel = trainingPanel("a", "data", { ...ctx, inspect: inspection({}, ctx) }, async (url) => {
    const params = new URL(url, "http://localhost").searchParams;
    const base = { generation, missing_ranges: [], next_page_token: null };
    if (!params.has("mode")) return { ...base, items: [descriptor], scan_in_progress: false, scan_complete: true };
    const step = params.get("page_token") ?? "0";
    if (waiting) await hold.promise;
    return { ...base, id, descriptor, rank: 0, mode: "rows", resolution: "exact", history: "resolved", status: "available",
      complete: step === "32", next_page_token: step === "32" ? null : String(Number(step) + 1),
      items: [{ step, attempt: "1", status: "available", value: { microbatches: 1 } }] };
  });
  panel.element.open = true;
  await panel.refresh({});
  const more = Array.from(panel.element.querySelectorAll("button")).find((button) => button.textContent === "More evidence");
  assert.ok(!more.hidden);
  waiting = true;
  const action = more.listeners.click[0]();
  panel.begin();
  const poll = panel.refresh({});
  hold.resolve();
  await Promise.all([action, poll]);
  assert.ok(more.hidden);
  assert.match(panel.element.textContent, /33 recorded rank updates/);
};

tests["More evidence drains delayed boundaries once, including empty reads at an isolated attachment"] = async () => {
  const { trainingReader } = await import("../../ui/js/training-data.js");
  const { trainingEvidence } = await import("../../ui/js/logic/training.js");
  const meta = { generation: "e".repeat(32), next_page_token: null, missing_ranges: [], missing_omitted: 0 };
  const common = { reader: "record", rank: 0, attempt: "1", attachment: "training", status: "available", complete: true };
  for (const [count, empty] of [[50, 0], [50, 12], [50, 50], [140, 0], [140, 6]]) {
    const boundary = { ...common, count, family: "training", name: "boundary", kind: "summary", id: "1".repeat(64) };
    const update = { ...common, count, family: "measurement", name: "update", kind: "calls", source: "training",
      version: 1, id: "2".repeat(64) };
    const steps = [], attachment = String(count - 1);
    let catalogs = 0, updates = 0;
    const reader = trainingReader("a", async (url) => {
      const params = new URL(url, "http://localhost").searchParams;
      if (!params.has("mode")) {
        catalogs++;
        return { ...meta, scan_complete: true, scan_in_progress: false, items: [boundary, update] };
      }
      const step = params.get("from_step");
      assert.equal(params.get("to_step"), String(Number(step) + 1));
      const descriptor = params.get("id") === boundary.id ? boundary : update;
      const info = { ...meta, descriptor, id: descriptor.id, rank: 0, resolution: "exact", history: "resolved",
        mode: "rows", status: "available", complete: true };
      const item = { step, attempt: "1", status: "available", seq: null, ordinal: null };
      if (descriptor === boundary) {
        steps.push(step);
        return { ...info, items: Number(step) < empty ? [] : [{ ...item, value: { microbatches: 1 } }] };
      }
      updates++;
      assert.equal(step, attachment);
      return { ...info, items: Array.from({ length: count }, (_, observed_step) => ({
        ...item, ordinal: String(observed_step), value: [{ observed_step, group: observed_step, expected_optimizers: 1 },
          { optimizer: 3, skipped: false }],
      })) };
    });
    let read = await reader.load(null, null, attachment);
    assert.equal(steps.length, 13);
    while (read.next) {
      assert.equal(read.rangeComplete, false);
      const before = steps.length;
      assert.ok(before < count);
      read = await reader.load(read.next, null);
      assert.ok(steps.length > before && steps.length <= before + 12);
      assert.equal(read.attachment, attachment);
      assert.ok(read.pages.length + read.related.length <= 128);
    }
    assert.equal(catalogs, 1);
    assert.equal(updates, 1);
    assert.equal(new Set(steps).size, steps.length);
    assert.equal(read.partial, true);
    assert.equal(read.rangeComplete, count <= 128);
    assert.equal(read.catalogComplete, true);
    if (count > 128) {
      assert.equal(read.limited, true);
      assert.ok(steps.length < count);
    } else {
      const model = trainingEvidence({ ...read, run: "a", history: "resolved" });
      assert.equal(steps.length, count);
      assert.equal(read.limited, false);
      const groups = model.tables.find((t) => t.title === "Reported groups")?.rows ?? [];
      assert.equal(groups.length, count - empty);
      assert.ok(groups.every(({ target }) => target.entity === "group/" + target.sample.step));
      assert.deepEqual(model.points.map((point) => Number(point.sample.step)),
        Array.from({ length: count - empty }, (_, index) => index + empty));
    }
  }
};

tests["an unfinished scalar trace shows only an explicitly pinned occurrence before the boundary arrives"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPlots } = await import("../../ui/js/views/training-plots.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const inspect = inspection({}, { current: () => true });
  const generic = { run: "a", generation: "b", history: "resolved", rank: 0, sample: { step: "9", attempt: "2" } };
  const exact = { ...generic, id: "logged", sample: { ...generic.sample, occurrence: true, seq: "0" } };
  const trace = { metric: "logged", key: "logged", label: "Loss", rank: 0, attempt: "2", items: [], pending: true,
    occurrences: [{ step: "9", target: exact, value: 3, text: "3", join: false }] };
  const plots = trainingPlots([trace], inspect, []);
  const marks = () => plots.element.querySelectorAll(".grid-dot").length;
  inspect.choose("pin", generic);
  assert.equal(plots.element.querySelector(".grid-value")?.textContent, "Step 9 · Unresolved");
  assert.equal(marks(), 0);
  inspect.choose("pin", exact);
  assert.equal(plots.element.querySelector(".grid-value").textContent, "Step 9 · 3");
  assert.equal(marks(), 1);
  inspect.choose("escape");
  assert.equal(marks(), 0);
  plots.close();
};

tests["a delayed boundary waits for More evidence when ordinary pages fill the shared row budget"] = async () => {
  const { trainingReader } = await import("../../ui/js/training-data.js");
  const common = { reader: "record", rank: 0, attempt: "1", attachment: "training", status: "available", count: 2048, complete: true };
  const boundary = { ...common, family: "training", name: "boundary", kind: "summary", id: "1".repeat(64) };
  const update = { ...common, family: "measurement", name: "update", kind: "calls", source: "training", version: 1, id: "2".repeat(64) };
  const calls = [];
  const reader = trainingReader("a", async (url) => {
    const p = new URL(url, "http://localhost").searchParams;
    const meta = { generation: "a".repeat(32), missing_ranges: [], next_page_token: null };
    if (!p.has("mode")) return { ...meta, items: [boundary, update], scan_in_progress: false, scan_complete: true };
    const descriptor = p.get("id") === boundary.id ? boundary : update;
    const lookup = p.get("from_step");
    calls.push(lookup);
    const start = Number(lookup ?? p.get("page_token") ?? 0);
    const next = !lookup && start + 256 < descriptor.count;
    return { ...meta, descriptor, id: descriptor.id, rank: 0, resolution: "exact", history: "resolved", mode: "rows",
      status: "available", complete: !next, next_page_token: next ? String(start + 256) : null,
      items: lookup ? [] : Array.from({ length: 256 }, (_, i) => ({
        step: String(start + i + 1), attempt: "1", status: "available", value: descriptor === boundary ? { microbatches: 1 } :
          [{ observed_step: start + i, group: start + i }],
      })) };
  });
  const first = await reader.load(null, null);
  assert.equal(first.pages.reduce((n, page) => n + page.items.length, 0), 4096);
  assert.deepEqual(calls, Array(16).fill(null));
  assert.ok(first.next);
  const last = await reader.load(first.next, null);
  assert.equal(last.next, null);
  assert.equal(last.complete, true);
  assert.equal(last.related.length, 0);
  assert.deepEqual(calls.slice(16), ["0"]);
};

async function scalarByUpdate(attachment, omitted, pendingName) {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPanel } = await import("../../ui/js/views/training.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const ctx = { current: () => true, onTeardown() {}, place: { trainingView: { attachment } } };
  const common = { reader: "record", rank: 0, attempt: "1", attachment: "training", source: "record",
    status: "available", complete: true, count: 2 };
  const boundary = { ...common, family: "training", name: "boundary", kind: "summary", id: "1".repeat(64) };
  const update = { ...common, family: "measurement", name: "update", kind: "calls", source: "training",
    version: 1, count: 1, id: "2".repeat(64) };
  const scalar = { ...common, family: "scalar", name: "loss", attachment: "scalar", kind: "scalar", id: "3".repeat(64) };
  const descriptors = [boundary, update, scalar];
  if (pendingName) {
    // Put the competitor just beyond the first chunk of ordinary reads.
    for (let i = 0; i < 18; i++) descriptors.push({ ...scalar, id: i.toString(16).padStart(64, "0"),
      name: i === 17 ? pendingName : "other" + i, count: i === 17 ? 1 : 0, attempt: "2" });
  }
  const reads = [];
  const panel = trainingPanel("a", "curves", { ...ctx, inspect: inspection({}, ctx) }, async (url) => {
    const p = new URL(url, "http://localhost").searchParams;
    const meta = { generation: "d".repeat(32), missing_ranges: [], next_page_token: null };
    if (!p.has("mode")) return { ...meta, items: descriptors, scan_complete: true, scan_in_progress: false };
    const descriptor = descriptors.find((d) => d.id === p.get("id"));
    const info = { ...meta, descriptor, id: descriptor.id, rank: 0, resolution: "exact", history: "resolved",
      mode: "rows", status: "available", complete: true, omitted: 0 };
    const item = { attempt: "1", status: "available", seq: null, ordinal: null };
    if (descriptor.attempt === "2") return { ...info, status: "no_sample", items: [] };
    if (descriptor === update) return { ...info, complete: !omitted, omitted, items: [
      { ...item, step: "49", ordinal: "0", omitted, value: [{ observed_step: 48, group: 1 }, { optimizer: 3, skipped: false }] },
    ] };
    const step = p.get("from_step");
    if (descriptor === scalar) reads.push(step);
    return { ...info, items: (step ? [step] : ["48", "49"]).map((step) => descriptor === boundary
      ? { ...item, step, value: { microbatches: 1 } } : { ...item, step, seq: "0", value: step === "48" ? 4 : 3 }) };
  });
  panel.element.open = true;
  await panel.refresh({});
  assert.deepEqual(reads, [attachment ?? null]);
  const plot = panel.element.querySelector(".grid-plot");
  const key = (key) => plot.listeners.keydown[0]({ key, preventDefault() {}, stopPropagation() {} });
  const reading = () => panel.element.querySelector(".grid-value").textContent;
  return { key, reading, marks: plot.querySelectorAll(".grid-dot").length };
}

tests["moving from a drained attachment to an unchecked scalar step keeps its value unresolved"] = async () => {
  const { key, reading, marks } = await scalarByUpdate("49", 0);
  assert.equal(marks, 1);
  key("ArrowLeft");
  assert.equal(reading(), "Step 49 · 3");
  key("ArrowLeft");
  assert.equal(reading(), "Step 48 · Unresolved");
  key("ArrowRight");
  assert.equal(reading(), "Step 49 · 3");
};

tests["an omission on the update attachment leaves independently fetched scalar marks and readings available"] = async () => {
  const { key, reading, marks } = await scalarByUpdate(undefined, 1);
  assert.equal(marks, 2);
  key("ArrowRight");
  assert.equal(reading(), "Step 48 · 4");
  key("ArrowRight");
  assert.equal(reading(), "Step 49 · 3");
};

tests["a drained catalog with evicted descriptors cannot certify the competitors of a scalar"] = async () => {
  const { trainingReader } = await import("../../ui/js/training-data.js");
  const reader = trainingReader("a", async (url) => {
    const p = new URL(url, "http://localhost").searchParams;
    assert.ok(!p.has("mode"));
    const page = Number(p.get("page_token") ?? 0);
    return { generation: "e".repeat(32), missing_ranges: [], scan_complete: true, scan_in_progress: false,
      next_page_token: page === 65 ? null : String(page + 1),
      items: Array.from({ length: 100 }, (_, i) => ({
        id: (page * 100 + i).toString(16).padStart(64, "0"), rank: 0, attempt: "1", reader: "record",
        family: "measurement", name: "update", kind: "calls", source: "training", status: "unavailable",
      })) };
  });
  let read = await reader.load(null, null);
  while (read.next) read = await reader.load(read.next, null);
  assert.equal(read.limited, true);
  assert.equal(read.catalogComplete, false);
  assert.equal(read.catalogExhausted, false);
};

tests["a pending scalar blocks only the matching resolved series in an otherwise complete catalog"] = async () => {
  const independent = await scalarByUpdate(undefined, 0, "accuracy");
  assert.equal(independent.marks, 2);
  const competing = await scalarByUpdate(undefined, 0, "loss");
  assert.equal(competing.marks, 0);
  competing.key("ArrowRight");
  assert.equal(competing.reading(), "Step 48 · Unresolved");
};

async function twoStepCurves(series) {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPanel } = await import("../../ui/js/views/training.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const ctx = { current: () => true, onTeardown() {}, place: {} };
  const descriptors = series.map(({ rank, descriptor }, index) => ({
    id: index.toString(16).padStart(64, "0"), reader: "record", rank, attempt: "1", attachment: "training",
    family: "training", kind: "scalar", source: "record", count: 2, complete: true, status: "available", ...descriptor,
  }));
  const reads = [];
  const panel = trainingPanel("a", "curves", { ...ctx, inspect: inspection({}, ctx) }, async (url) => {
    const p = new URL(url, "http://localhost").searchParams;
    const meta = { generation: "a".repeat(32), missing_ranges: [], missing_omitted: 0, projection_omitted: 0, next_page_token: null };
    if (!p.has("mode")) return { ...meta, items: descriptors, scan_complete: true, scan_in_progress: false };
    const index = descriptors.findIndex((d) => d.id === p.get("id"));
    const descriptor = descriptors[index];
    reads.push(descriptor);
    const items = [0, 1].map((step) => ({ step: String(step), attempt: "1", seq: null, ordinal: null, status: "available",
      omitted: 0, ...series[index].row(step) }));
    const omitted = items.reduce((sum, row) => sum + row.omitted, 0);
    return { ...meta, descriptor, id: descriptor.id, rank: descriptor.rank, resolution: "exact", history: "resolved",
      mode: "rows", status: "available", complete: !omitted, omitted, items };
  });
  panel.element.open = true;
  await panel.refresh({});
  const key = (key) => panel.element.querySelector(".grid-plot").listeners.keydown[0]({ key, preventDefault() {}, stopPropagation() {} });
  const readings = () => Array.from(panel.element.querySelectorAll(".grid-value"), (node) => node.textContent);
  return { element: panel.element, key, readings, reads };
}

tests["a rate group follows a pending index after a swap and resolves at the pinned update"] = async () => {
  const ranks = Array.from({ length: 8 }, (_, rank) => rank);
  const { element, key, readings, reads } = await twoStepCurves([
    ...ranks.map((rank) => ({ rank, descriptor: { name: "boundary", kind: "summary" }, row: () => ({ value: { microbatches: 1 } }) })),
    ...ranks.map((rank) => ({ rank, descriptor: { name: "update", family: "measurement", source: "training", kind: "calls", version: 1 },
      row: (step) => ({ ordinal: "0", value: [{ observed_step: step, group: step, expected_optimizers: 1 },
        { optimizer: 3, group_id: 7, rate_index: step }, { optimizer: 3, group_id: 8, rate_index: 1 - step }] }) })),
    ...[0, 1].flatMap((i) => ranks.map((rank) => ({ rank, descriptor: { name: "lr", entity: String(i) },
      row: (step) => ({ value: (1 + 2 * i + step) / 100 }) }))),
  ]);
  assert.deepEqual(Array.from(element.querySelectorAll(".training-label h4"), (label) => label.textContent),
    ["Rate · optimizer 3 · group 7", "Rate · optimizer 3 · group 8"]);
  assert.equal(reads.length, 20);
  assert.ok(reads.slice(16).every((d) => d.name === "lr" && d.entity === "0"));
  key("ArrowRight");
  assert.deepEqual(readings(), ["Step 0 · 0.01", "Step 0 · Unresolved"]);
  key("ArrowRight");
  key("Enter");
  assert.deepEqual(readings(), ["Step 1 · Unresolved", "Step 1 · 0.02"]);
  const more = Array.from(element.querySelectorAll("button")).find((button) => button.textContent === "More evidence");
  await more.listeners.click[0]();
  assert.equal(reads.length, 32);
  assert.deepEqual(readings(), ["Step 1 · 0.04", "Step 1 · 0.02"]);
  key("ArrowLeft");
  assert.deepEqual(readings(), ["Step 0 · 0.01", "Step 0 · 0.03"]);
};

tests["structured score points remain inspectable when a sibling measurement was refused on the same attachment"] = async () => {
  const { element, key, readings } = await twoStepCurves([
    { rank: 0, descriptor: { name: "boundary", kind: "summary" }, row: () => ({ value: { microbatches: 1 } }) },
    { rank: 0, descriptor: { name: "score", family: "measurement", source: "plain", version: 1, omitted: 1 },
      row: (step) => ({ ordinal: "0", value: 7 + step, omitted: step }) },
    { rank: 0, descriptor: { name: "ram", family: "measurement", source: "plain", kind: "omission",
      status: "unavailable", reason: "denied", count: 1, complete: false } },
  ]);
  assert.equal(element.querySelectorAll(".grid-dot").length, 2);
  key("ArrowRight");
  assert.deepEqual(readings(), ["Step 0 · 7"]);
  key("ArrowRight");
  key("Enter");
  assert.deepEqual(readings(), ["Step 1 · 8"]);
  assert.ok(element.querySelector(".training-detail .grid-bar"));
  assert.match(element.textContent, /Partial evidence/);
};

tests["a drained catalog with one unreadable sequence preserves an isolated score only outside that conflict"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPanel } = await import("../../ui/js/views/training.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const common = { reader: "record", rank: 0, attempt: "8", attachment: "scalar", kind: "scalar", source: "record",
    status: "available", complete: false, count: 2 };
  const position = (step, seq) => ({ step, seq, ordinal: null });
  const boundary = { ...common, id: "1".repeat(64), name: "boundary", family: "training", kind: "summary", attachment: "training" };
  const score = { ...common, id: "2".repeat(64), name: "z", family: "scalar", first: position("9", "4"), last: position("10", "5") };
  const column = { ...common, id: "3".repeat(64), name: "extra_json", family: "column", status: "unreadable", reason: "unreadable",
    count: 1, first: position("10", "6"), last: position("10", "6") };
  const descriptors = [column, score, boundary];
  const single = { rank: 0, attempt: "8", domain: "seq", first: "6", last: "6", reason: "unreadable" };
  const mixed = { ...single, first: "4" };
  for (const [gap, step, omitted, expected] of [
    [{ ...mixed, indexed_columns: true }, "9", 0, "0"],
    [{ ...mixed, indexed_columns: true }, "10", 0, "Unresolved"],
    [{ ...single, indexed_columns: true }, "9", 0, "0"],
    [{ ...single, indexed_columns: true }, "9", 1, "Unresolved"],
    [single, "9", 0, "Unresolved"],
    [mixed, "9", 0, "Unresolved"],
  ]) {
    const ctx = { current: () => true, onTeardown() {}, place: { trainingView: { attachment: step } } };
    const panel = trainingPanel("a", "curves", { ...ctx, inspect: inspection({}, ctx) }, async (url) => {
      const p = new URL(url, "http://localhost").searchParams;
      const meta = { generation: "a".repeat(32), missing_ranges: [gap], missing_omitted: omitted, next_page_token: null };
      if (!p.has("mode")) return { ...meta, items: descriptors, scan_complete: false, scan_in_progress: false };
      const descriptor = descriptors.find((d) => d.id === p.get("id"));
      const requested = { from_step: p.get("from_step"), to_step: p.get("to_step") };
      const info = { ...meta, descriptor, id: descriptor.id, requested, rank: 0, mode: "rows", resolution: "exact", history: "resolved",
        complete: false, omitted: 0, projection_omitted: 0, status: "available" };
      const item = { attempt: "8", displaced: false, status: "available" };
      if (descriptor === column) return step === "9" ? { ...info, items: [], status: "unavailable" } :
        { ...info, status: "unreadable", projection_omitted: 1,
          items: [{ ...item, ...column.first, status: "unreadable", reason: "unreadable" }] };
      return { ...info, items: [descriptor === boundary ? { ...item, ...position(step, null), value: {} } :
        { ...item, ...position(step, step === "9" ? "4" : "5"), value: 0 }] };
    });
    panel.element.open = true;
    await panel.refresh({});
    const plot = panel.element.querySelector(".grid-plot");
    plot.listeners.keydown[0]({ key: "ArrowRight", preventDefault() {}, stopPropagation() {} });
    assert.equal(panel.element.querySelector(".grid-value").textContent, "Step " + step + " · " + expected);
    assert.equal(plot.querySelectorAll(".grid-dot").length, expected === "0" ? 1 : 0);
    assert.match(panel.element.textContent, /Partial evidence/);
  }
};

tests["batch revalidation preserves unrelated historical pins and only releases its own preview"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { trainingPanel } = await import("../../ui/js/views/training.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const ctx = { current: () => true, onTeardown() {}, place: {} };
  const inspect = inspection({}, ctx);
  let generation = "a".repeat(32), fail = false;
  const id = "1".repeat(64);
  const descriptor = { id, reader:"record", rank:0, attempt:"9", attachment:"training",
    family:"training", kind:"summary", name:"boundary", count:1, status:"available", complete:true };
  const panel = trainingPanel("r","data",{...ctx,inspect},async path => {
    if (fail) throw new Error();
    const meta = { generation, missing_ranges:[], next_page_token:null };
    if (!path.includes("mode=rows")) return {...meta, scan_complete:true, scan_in_progress:false, items:[descriptor]};
    return {...meta, descriptor, rank:0, id, mode:"rows", resolution:"exact", history:"resolved", status:"available",
      complete:true, items:[{step:"4",attempt:"9",status:"available",value:{microbatches:1}}]};
  });
  await panel.refresh({});
  const pin = { run:"r",rank:0,generation,history:"historical",id:"events",occurrence:"checkpoint/0/9/3",
    sample:{step:"4",attempt:"9",occurrence:true} };
  const release = inspect.history("r", generation, [pin]);
  inspect.choose("pin",pin);
  assert.equal(inspect.current().pin,pin);
  fail = true;
  await panel.refresh({});
  assert.equal(inspect.current().pin,pin);
  fail = false;
  generation = "b".repeat(32);
  await panel.refresh({});
  assert.equal(inspect.current().pin,pin);
  inspect.choose("dismiss");
  const table = panel.element.querySelector("details");
  table.open = true;
  table.listeners.toggle[0]();
  table.querySelector("tbody button").listeners.click[0]();
  const update = inspect.current().pin;
  inspect.choose("pin",pin);
  inspect.choose("move",update);
  fail = true;
  await panel.refresh({});
  assert.equal(inspect.current().pin,pin);
  assert.equal(inspect.current().preview,null);
  inspect.choose("pin", update);
  await panel.refresh({});
  assert.equal(inspect.current().pin.stale,true);
  release();
};
