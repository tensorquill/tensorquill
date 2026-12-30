import assert from "node:assert/strict";

const descriptor = { id: "1".repeat(64), rank: 0, reader: "record", attempt: "3", status: "available",
  family: "system", source: "record", name: "device_snapshot", kind: "summary", version: 1, attachment: "training", complete: true };
const generation = "a".repeat(32);
const catalog = { generation, scan_complete: true, scan_in_progress: false, missing_ranges: [], items: [descriptor] };
const page = { generation, descriptor, id: descriptor.id, rank: 0, status: "available", complete: true, history: "resolved",
  mode: "rows", resolution: "exact", items: [], missing_ranges: [], omitted: 0, projection_omitted: 0, missing_omitted: 0 };

export const tests = {
  async "device rows reject mixed generations and cancel on reader switch"() {
    const { deviceReader } = await import("../../ui/js/device-data.js");
    const gate = Promise.withResolvers();
    const reader = deviceReader("r", async (url) => {
      if (url.includes("mode=rows")) return gate.promise;
      assert.match(url, /q=device_snapshot/);
      return catalog;
    });
    const late = reader.load(null, [0]);
    await new Promise((finish) => setImmediate(finish));
    reader.cancel();
    gate.resolve(page);
    assert.equal(await late, undefined);
    const crossed = deviceReader("r", async (url) => url.includes("mode=rows") ? { ...page, generation: "b".repeat(32) } : catalog);
    await assert.rejects(crossed.load(null, [0]), { status: 409 });
    assert.equal((await reader.load(null, [0,1])).complete, false);
    assert.equal((await reader.load(null, [0])).complete, true);
  },
};

tests["device charts and rows retain observer scope, observation time, fault events and blind intervals"] = async () => {
  const { deviceGroups, deviceHistory } = await import("../../ui/js/logic/device-view.js");
  const { trainingReading } = await import("../../ui/js/logic/training-plots.js");
  const sample = { rank: 0, attempt: "3", device: null, source: "nvml", scope: "shared", group: "health",
    step: "0", observed: 100.1, age: 0.5, stale: true, flags: ["sw_thermal"], xid: ["31"], values: { temperature_c: 62 }, reasons: {} };
  const groups = deviceGroups([sample, { ...sample, step: "2", observed: null, age: null, stale: false,
    status: "read_error", values: {}, xid: null, flags: null }, { ...sample, rank: 1 }, { ...sample, attempt: "2" }]);
  assert.equal(groups.size, 3);
  const first = groups.values().next().value;
  const { traces, table } = deviceHistory("r", generation, first, [{ key: "temperature_c", label: "Temperature", unit: "°C", group: "health" }]);
  const row = table.rows[0];
  assert.deepEqual(row.cells, ["100.1", "0.5", "Stale", "31", "sw thermal", "62"]);
  const point = row.target;
  assert.equal(trainingReading(point, traces[0]).amount, 62);
  assert.equal(trainingReading({ ...point, rank: 1 }, traces[0]).amount, null);
  assert.equal(trainingReading({ ...point, sample: { step: "1", attempt: "3" } }, traces[0]).amount, null);
  assert.deepEqual(traces[0].items.map((i) => [i.value, i.join]), [[62,false],[null,false]]);
  assert.match(table.rows[1].cells.join(" "), /read error/);
};

tests["a device plot pins the observed step and releases interaction on cancellation"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { devicePanel } = await import("../../ui/js/views/devices.js");
  const items = ["0", "2"].map((step) => ({ step, attempt: "3", seq: null, ordinal: null,
    status: "available", precision: "json", displaced: false, value: { cuda: { device: 0, allocated: 2 ** 30 } } }));
  let selected = {};
  const stops = [];
  const ctx = { current: () => true, place: {}, onTeardown: (stop) => stops.push(stop),
    inspect: { current: () => selected, watch: () => () => {}, cancel() {},
      choose(action, point) { selected = action === "move" ? { preview: point } : { pin: point }; } } };
  const panel = devicePanel("r", ctx, async (url) => url.includes("mode=rows") ? { ...page, items } : catalog);
  panel.element.open = true;
  await panel.refresh([0]);
  const plot = panel.element.querySelector(".grid-plot");
  const press = (key) => plot.listeners.keydown[0]({ key, preventDefault() {}, stopPropagation() {} });
  press("ArrowRight");
  press("Enter");
  assert.equal(selected.pin.sample.step, "0");
  panel.stale();
  press("ArrowRight");
  assert.equal(selected.pin?.sample.step, "0");
  stops.forEach((stop) => stop());
};

tests["a device interval crosses a clean page boundary only when every page accounts for its rows"] = async () => {
  const { deviceReader } = await import("../../ui/js/device-data.js");
  const { deviceReadings } = await import("../../ui/js/logic/devices.js");
  function sample(n) {
    return { step: String(n), status: "available", attempt: "3", seq: null, ordinal: null, precision: "json",
      value: { activity: { device: "a".repeat(24), order: String(n), observed_at: 100 + n,
        counters: { poll_id: n, lifetime: 1, observed_at: 100 + n, energy_mj: 1500 * n } } } };
  }
  for (const [omitted, expected] of [[0, 1.5], [null, null], [1, null]]) {
    const reader = deviceReader("r", async (path) => {
      const params = new URL(path, "http://localhost/").searchParams;
      if (!params.has("mode")) return catalog;
      assert.equal(params.get("limit"), "256");
      if (!params.has("page_token")) return { ...page, complete: false, omitted, next_page_token: "two", items: [sample(1)] };
      assert.equal(params.get("page_token"), "two");
      return { ...page, omitted: 0, next_page_token: null, items: [sample(2)] };
    });
    const result = await reader.load(null, [0]);
    assert.equal(result.complete, expected !== null);
    const counter = deviceReadings(result.pages, result.complete).find((row) => row.group === "counters" && row.step === "2");
    assert.equal(counter.values.energy_j, expected);
  }
};

tests["polling keeps a device pin only at a verified matching update across generations"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { devicePanel } = await import("../../ui/js/views/devices.js");
  let stamp = generation;
  let selected = {};
  const inspect = { current: () => selected, watch: () => () => {}, cancel() {},
    choose(action, point) { selected = action === "invalidate" ? { pin: { ...selected.pin, stale: true } } : { pin: point }; } };
  const ctx = { current: () => true, onTeardown() {}, place: {}, inspect };
  const items = [{ step: "0", attempt: "3", seq: null, ordinal: null, status: "available",
    precision: "json", displaced: false, value: { cuda: { device: 0, allocated: 2 ** 30 } } }];
  const panel = devicePanel("r", ctx, async (url) => url.includes("mode=rows")
    ? { ...page, generation: stamp, items } : { ...catalog, generation: stamp });
  panel.element.open = true;
  await panel.refresh([0]);
  panel.element.querySelector(".grid-plot").listeners.keydown[0]({ key: "ArrowRight", preventDefault() {}, stopPropagation() {} });
  assert.equal(selected.pin.sample.step, "0");
  stamp = "b".repeat(32);
  await panel.refresh([0]);
  assert.equal(selected.pin.generation, stamp);
  assert.ok(!selected.pin.stale);
  stamp = "c".repeat(32);
  items[0].step = "1";
  await panel.refresh([0]);
  assert.equal(selected.pin.sample.step, "0");
  assert.equal(selected.pin.stale, true);
};

tests["a 1500 step history retains interval support at the next plot window without oversized traces"] = async () => {
  const { deviceReader } = await import("../../ui/js/device-data.js");
  const { deviceReadings, deviceMetrics } = await import("../../ui/js/logic/devices.js");
  const { deviceGroups, deviceHistory } = await import("../../ui/js/logic/device-view.js");
  const reader = deviceReader("r", async (path) => {
    const params = new URL(path, "http://localhost/").searchParams;
    if (!params.has("mode")) return catalog;
    const start = Number(params.get("page_token"));
    const count = Math.min(256, 1500 - start);
    const items = Array.from({ length: count }, (_, i) => {
      const n = start + i + 1;
      return { step: String(n), attempt: "3", status: "available", seq: null, ordinal: null, precision: "json",
        value: { activity: { device: "a".repeat(24), order: String(n), observed_at: 100 + n,
          counters: { poll_id: n, lifetime: 1, observed_at: 100 + n, energy_mj: 1500 * n } } } };
    });
    const complete = start + count === 1500;
    return { ...page, items, complete, next_page_token: complete ? null : String(start + count) };
  });
  const result = await reader.load(null, [0]);
  assert.equal(result.complete, true);
  const groups = deviceGroups(deviceReadings(result.pages, result.complete));
  const counters = [...groups.values()].filter((rows) => rows[0].group === "counters");
  assert.deepEqual(counters.map((rows) => rows.length), [1024,476]);
  const history = deviceHistory("r", generation, counters[1], deviceMetrics);
  assert.equal(history.points[0].sample.step, "1025");
  assert.equal(history.traces.find((trace) => trace.key === "energy_j").items[0].value, 1.5);
};

tests["resuming a device window revalidates generation before a cached suffix can be reused"] = async () => {
  const { deviceReader } = await import("../../ui/js/device-data.js");
  let stamp = generation;
  let calls = 0;
  const reader = deviceReader("r", async (path) => {
    if (!path.includes("mode=rows")) return { ...catalog, generation: stamp };
    calls++;
    return calls <= 24 ? { ...page, next_page_token: String(calls), complete: false } : page;
  });
  const first = await reader.load(null, [0]);
  assert.equal(first.complete, false);
  stamp = "b".repeat(32);
  await assert.rejects(reader.load(first.next, [0]), { status: 409 });
  assert.equal(calls, 24);
};

tests["partial device status preserves worker, coordination and event refusals next to surviving values"] = async () => {
  const { deviceHistory } = await import("../../ui/js/logic/device-view.js");
  const { deviceMetrics } = await import("../../ui/js/logic/devices.js");
  const row = { rank: 0, attempt: "3", device: null, group: "health", step: "1", observed: 11, age: 2,
    stale: true, status: "partial", flags: null, xid: ["79"], reasons: { worker: "timeout", throttle: "denied", power_w: "unsupported" },
    values: { temperature_c: 71 } };
  const cells = deviceHistory("r", generation, [row], deviceMetrics).table.rows[0].cells;
  assert.match(cells[2], /Stale.*partial.*timeout/);
  assert.deepEqual(cells.slice(3, 7), ["79", "denied", "71", "unsupported"]);
  const activity = { ...row, group: "activity", stale: false, reasons: { coordination: "unavailable" }, values: { gpu_busy_pct: 0 } };
  const table = deviceHistory("r", generation, [activity], deviceMetrics).table;
  assert.match(table.rows[0].cells[2], /coordination.*unavailable/);
};

tests["loaded device slices distinguish hidden, unexamined and absent observations"] = async () => {
  const { deviceHistory } = await import("../../ui/js/logic/device-view.js");
  const { deviceMetrics } = await import("../../ui/js/logic/devices.js");
  const { trainingReading } = await import("../../ui/js/logic/training-plots.js");
  const first = { rank: 0, attempt: "3", device: "0", group: "allocator", step: "1", observed: null, age: null,
    reasons: {}, values: { allocated: 1 } };
  const last = { ...first, step: "1025" };
  const all = [first, last, { ...last, rank: 1, step: "3" }];
  const pin = deviceHistory("r", generation, [last], deviceMetrics).points[0];
  const trace = (complete) => deviceHistory("r", generation, [first], deviceMetrics, all, complete).traces[0];
  assert.match(trainingReading(pin, trace(true)).label, /another window/);
  const missing = { ...pin, sample: { ...pin.sample, step: "3" } };
  assert.match(trainingReading(missing, trace(false)).label, /Unresolved/);
  assert.match(trainingReading(missing, trace(true)).label, /No sample/);
};

async function workspace(request) {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { devicePanel } = await import("../../ui/js/views/devices.js");
  let state = {};
  const actions = [];
  const stops = [];
  const watchers = new Set();
  const ctx = { current: () => true, place: {}, random: () => .4, onTeardown: (stop) => stops.push(stop),
    inspect: { current: () => state, cancel() {}, watch(listener) {
      watchers.add(listener);
      listener(state);
      return () => watchers.delete(listener);
    }, choose(action, point) {
      actions.push(action);
      state = action === "invalidate" ? { pin: { ...state.pin, stale: true } } : { pin: point };
      for (const watch of watchers) watch(state);
    } } };
  const panel = devicePanel("r", ctx, request);
  panel.element.open = true;
  return { ...panel, actions, inspect: ctx.inspect, close: () => stops.forEach((stop) => stop()) };
}

const flush = (step) => ({ step: String(step), attempt: "3", seq: null, ordinal: null, status: "available",
  precision: "json", value: { cuda: { device: 0, allocated: 2 ** 30 } } });

tests["a hidden rank survives a device generation refresh without claiming pins from another panel"] = async () => {
  const other = { ...descriptor, rank: 1, id: "2".repeat(64) };
  let stamp = generation;
  const panel = await workspace(async (url) => {
    if (!url.includes("mode=rows")) return { ...catalog, generation: stamp, items: [descriptor,other] };
    const d = url.includes(other.id) ? other : descriptor;
    return { ...page, id: d.id, descriptor: d, rank: d.rank, items: [flush(4)], generation: stamp };
  });
  await panel.refresh([0,1]);
  const target = { run: "r", generation, rank: 1, source: "device_snapshot", history: "resolved", sample: { step: "4", attempt: "3" } };
  panel.inspect.choose("pin", target);
  stamp = "b".repeat(32);
  await panel.refresh([0,1]);
  assert.deepEqual(panel.inspect.current().pin, { ...target, generation: stamp });
  const unrelated = { ...target, source: "loss" };
  panel.inspect.choose("pin", unrelated);
  stamp = "c".repeat(32);
  await panel.refresh([0,1]);
  assert.equal(panel.inspect.current().pin, unrelated);
  panel.close();
};

tests["direct device step entry moves across the 1024 boundary and refuses an absent update"] = async () => {
  const panel = await workspace(async (url) => {
    if (!url.includes("mode=rows")) return catalog;
    const offset = Number(new URL(url, "http://localhost").searchParams.get("page_token"));
    const items = Array.from({ length: Math.min(256, 1500 - offset) }, (_, i) => flush(i + 1 + offset));
    return { ...page, items, next_page_token: offset < 1280 ? String(offset + 256) : null };
  });
  await panel.refresh([0]);
  const field = panel.element.querySelector("input");
  field.value = "1025";
  field.listeners.keydown[0]({ key: "Enter" });
  assert.equal(panel.inspect.current().pin?.sample.step, "1025");
  assert.match(panel.element.querySelector(".grid-value").textContent, /Step 1025/);
  field.value = "1501";
  field.listeners.keydown[0]({ key: "Enter" });
  assert.equal(panel.inspect.current().pin?.sample.step, "1025");
  panel.close();
};

tests["rank polls share a slow device request and retain dated partial history through independent retry"] = async () => {
  const { ReadFailure } = await import("../../ui/js/api.js");
  const gate = Promise.withResolvers();
  const advice = Object.assign(new ReadFailure("measurements", 503, "busy"), { retryAfter: 12000 });
  let calls = 0;
  const panel = await workspace(async (path) => {
    if (path.includes("mode=rows")) return { ...page, items: [flush(1)] };
    calls++;
    if (calls === 1) return gate.promise;
    if (calls === 2 || calls === 3) throw advice;
    return catalog;
  });
  const read = () => panel.refresh([0,1]);
  const slow = read();
  await new Promise((resolve) => setImmediate(resolve));
  const again = read();
  assert.equal(calls, 1);
  gate.resolve(catalog);
  await Promise.all([slow, again]);
  const clock = globalThis.setTimeout;
  const timers = [];
  try {
    globalThis.setTimeout = (task, ms) => { timers.push({ task, ms }); return 1; };
    await read();
    assert.equal(timers[0].ms, 12000);
    await read();
    assert.equal(calls, 2);
    assert.match(panel.element.textContent, /Last known.*Partial window/);
    assert.equal(panel.element.querySelector("[inert]"), null);
    assert.ok(panel.element.querySelector(".local-scroll"));
    await timers[0].task();
    assert.equal(timers[1].ms, 12000);
    await timers[1].task();
    assert.equal(calls, 4);
    assert.doesNotMatch(panel.element.textContent, /Last known/);
  } finally {
    globalThis.setTimeout = clock;
    panel.close();
  }
};

tests["device navigation owns its continuation across polls and switches retire only the superseded request"] = async () => {
  const more = Promise.withResolvers();
  let requests = 0;
  const panel = await workspace(async (path) => {
    const params = new URL(path, "http://localhost/").searchParams;
    if (!params.has("mode")) return catalog;
    const offset = Number(params.get("page_token"));
    if (offset === 24) {
      requests++;
      return more.promise;
    }
    return { ...page, items: [flush(offset)], next_page_token: String(offset + 1), complete: false };
  });
  await panel.refresh([0]);
  const buttons = [...panel.element.querySelectorAll("button")];
  const next = buttons.find((item) => item.textContent === "More observations");
  const pending = next.listeners.click[0]();
  await new Promise((resolve) => setImmediate(resolve));
  const poll = panel.refresh([0]);
  const duplicate = next.listeners.click[0]();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(requests, 1);
  await buttons[0].listeners.click[0]();
  more.resolve({ ...page, items: [flush(24)] });
  await Promise.all([pending, poll, duplicate]);
  const field = panel.element.querySelector("input");
  field.value = "0";
  field.listeners.keydown[0]({ key: "Enter" });
  assert.equal(panel.inspect.current().pin.sample.step, "0");
  await next.listeners.click[0]();
  field.value = "24";
  field.listeners.keydown[0]({ key: "Enter" });
  assert.equal(panel.inspect.current().pin.sample.step, "24");
  panel.close();
};

tests["device refresh honors server advice and jitter without converting an unexamined pin into a missing one"] = async () => {
  const { ReadFailure } = await import("../../ui/js/api.js");
  let attempts = 0;
  const panel = await workspace(async (path) => {
    if (path.includes("mode=rows")) return { ...page, items: [flush(3)] };
    if (++attempts > 1) throw new ReadFailure("measurements", 503, "busy");
    return catalog;
  });
  const old = { run: "r", source: "device_snapshot", rank: 1, generation: "c".repeat(32), sample: { step: "4", attempt: "3" } };
  panel.inspect.choose("pin", old);
  await panel.refresh([0,1]);
  assert.equal(panel.inspect.current().pin, old);
  assert.match(panel.element.textContent, /unverified/);
  const clock = globalThis.setTimeout;
  const timers = [];
  try {
    globalThis.setTimeout = (task, ms) => { timers.push({ task, ms }); return 1; };
    await panel.refresh([0,1]);
    assert.equal(timers[0].ms, 5500);
    await timers[0].task();
    assert.equal(timers[1].ms, 11000);
  } finally {
    globalThis.setTimeout = clock;
    panel.close();
  }
};

tests["a final rank poll retires an earlier attempt even when the rank numbers are unchanged"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { render } = await import("../../ui/js/views/ranks.js");
  installFakeDom();
  const before = globalThis.fetch;
  const target = document.createElement("div");
  const stops = [];
  let live, attempt = 3, step = 4, finished = false, catalogs = 0;
  const ctx = { current: () => true, place: {}, signal: new AbortController().signal, onTeardown: (stop) => stops.push(stop),
    crumbs() {}, redraw: (draw) => draw(), read: (again) => { live = again; }, failedRead: (error) => { throw error; },
    inspect: { current: () => ({}), watch: () => () => {}, cancel() {} } };
  const gate = Promise.withResolvers();
  const calls = [];
  globalThis.fetch = async (path) => {
    const state = finished ? "finished" : "active";
    const row = { rank: 0, state, attempt, last_step: step, end_state: finished ? state : null };
    if (path.includes("/ranks?")) return Response.json(path.includes("page_token=")
      ? { run_id: "device-poll", ranks: [{ ...row, rank: 1 }] }
      : { run_id: "device-poll", ranks: [row], next_page_token: "second" });
    if (path.endsWith("/status")) return Response.json({ ranks: [row], summary: state });
    if (path.includes("/rows?") || path.includes("q=boundary")) return Response.json({}, { status: 404 });
    const d = { ...descriptor, attempt: String(attempt) };
    const stamp = attempt === 3 ? generation : "b".repeat(32);
    if (!path.includes("mode=rows")) {
      catalogs++;
      return Response.json({ ...catalog, items: [d], generation: stamp });
    }
    calls.push(attempt);
    const reply = Response.json({ ...page, generation: stamp, descriptor: d, items: [{ ...flush(step), attempt: d.attempt }] });
    if (attempt === 3) await gate.promise;
    return reply;
  };
  const poll = async (again) => {
    await render(target, { run: "device-poll", view: "ranks" }, ctx, again);
    await new Promise((resolve) => setImmediate(resolve));
  };
  try {
    await poll(false);
    const panel = target.querySelector(".devices");
    panel.open = true;
    const held = panel.listeners.toggle[0]();
    await new Promise((resolve) => setImmediate(resolve));
    step++;
    await poll(true);
    assert.deepEqual(calls, [3]);
    attempt = 2;
    finished = true;
    await poll(true);
    gate.resolve();
    await held;
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(live, false);
    assert.deepEqual(calls, [3,2]);
    assert.match(panel.querySelector("select").value, /Attempt 2 /);
    assert.equal(catalogs, 2);
    await target.querySelector(".more").listeners.click[0]();
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(catalogs, 3);
    assert.equal(target.querySelector(".devices"), panel);
  } finally {
    gate.resolve();
    stops.forEach((stop) => stop());
    globalThis.fetch = before;
  }
};

tests["partial and complete scopes retire delayed replies at each observer boundary while progress coalesces"] = async () => {
  const { deviceScope } = await import("../../ui/js/logic/device-view.js");
  const rank = { rank: 0, attempt: 3, last_step: 5, report: { attempt: 3, rebuilds: 0 } };
  const { rankReading } = await import("../../ui/js/logic/freshness.js");
  const scope = (row = rank, watched = rank, token = "more", polling = true) => {
    const model = { ranks: [row], status: { ranks: [watched] }, token };
    return deviceScope(model, polling, rankReading(model));
  };
  const expanded = { ranks: [rank, { rank: 1, attempt: 6 }], token: "more" };
  for (const next of [
    scope({ ...rank, attempt: 2 }), scope(rank, { ...rank, attempt: 2 }),
    scope({ ...rank, report: { attempt: 3, rebuilds: 1 } }),
    scope(rank, rank, null), scope(rank, rank, "more", false),
    deviceScope(expanded, true, rankReading(expanded)),
  ]) {
    const gate = Promise.withResolvers();
    let calls = 0;
    const panel = await workspace(async (url) => {
      if (!url.includes("mode=rows")) return catalog;
      if (++calls === 1) return gate.promise;
      return { ...page, items: [flush(7)] };
    });
    const old = panel.refresh(...scope());
    await new Promise((resolve) => setImmediate(resolve));
    const duplicate = panel.refresh(...scope({ ...rank, last_step: 6 }, { ...rank, last_step: 6 }, "new-token"));
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(calls, 1);
    const fresh = panel.refresh(...next);
    await new Promise((resolve) => setImmediate(resolve));
    gate.resolve({ ...page, items: [flush(5)] });
    await Promise.all([old,duplicate,fresh]);
    assert.equal(calls, 2);
    const field = panel.element.querySelector("input");
    field.value = "7";
    field.listeners.keydown[0]({ key: "Enter" });
    assert.equal(panel.inspect.current().pin?.sample.step, "7");
    panel.close();
  }
};

tests["an attempt switch retires a deferred continuation but waits out the server advice"] = async () => {
  const { ReadFailure } = await import("../../ui/js/api.js");
  let changed = false;
  const paths = [];
  const panel = await workspace(async (path) => {
    const params = new URL(path, "http://localhost/").searchParams;
    if (changed) paths.push(params);
    if (!params.has("mode")) return catalog;
    if (changed) return { ...page, items: [flush(5)] };
    const offset = Number(params.get("page_token"));
    if (offset === 24) throw Object.assign(new ReadFailure("measurements", 503, "busy"), { retryAfter: 18000 });
    return { ...page, items: [flush(offset)], complete: false, next_page_token: String(offset + 1) };
  });
  await panel.refresh([0], "first");
  const clock = globalThis.setTimeout;
  const timers = [];
  try {
    globalThis.setTimeout = (task, ms) => { timers.push({ task, ms }); return 1; };
    await [...panel.element.querySelectorAll("button")].find((item) => item.textContent === "More observations").listeners.click[0]();
    assert.equal(timers[0].ms, 18000);
    changed = true;
    await panel.refresh([0], "second");
    assert.equal(paths.length, 0);
    assert.match(panel.element.textContent, /Last known.*Partial window/);
    await timers[0].task();
    assert.equal(paths[0].get("limit"), "100");
    assert.equal(paths[1].has("page_token"), false);
    assert.doesNotMatch(panel.element.textContent, /Last known/);
  } finally {
    globalThis.setTimeout = clock;
    panel.close();
  }
};

tests["replacing an attempt dates the visible device history until its resolved prefix is verified"] = async () => {
  const gate = Promise.withResolvers();
  const earlier = { ...page, items: [flush(5)] };
  const latest = { ...descriptor, id: "2".repeat(64), attempt: "2" };
  let changed = false;
  const panel = await workspace(async (path) => {
    if (!changed) return path.includes("mode=rows") ? earlier : catalog;
    if (!path.includes("mode=rows")) return gate.promise;
    if (path.includes(latest.id)) return { ...page, id: latest.id, descriptor: latest, generation: "b".repeat(32),
      items: [{ ...flush(6), attempt: "2" }] };
    return { ...earlier, generation: "b".repeat(32) };
  });
  await panel.refresh([0], "first");
  const field = panel.element.querySelector("input");
  field.value = "5";
  field.listeners.keydown[0]({ key: "Enter" });
  assert.equal(panel.inspect.current().pin.sample.attempt, "3");
  changed = true;
  const replacement = panel.refresh([0], "second");
  assert.match(panel.element.textContent, /Last known/);
  const jump = [...panel.element.querySelectorAll("button")].find((button) => button.textContent === "Pin step");
  assert.equal(jump.getAttribute("aria-disabled"), "true");
  gate.resolve({ ...catalog, generation: "b".repeat(32), items: [descriptor, latest] });
  await replacement;
  assert.equal(panel.inspect.current().pin.generation, "b".repeat(32));
  assert.equal(panel.inspect.current().pin.sample.attempt, "3");
  assert.equal(jump.hasAttribute("aria-disabled"), false);
  assert.doesNotMatch(panel.element.textContent, /Last known/);
  panel.close();
};

tests["device intervals wait for a growing world's missing observer on initial and expanded rank lists"] = async () => {
  const { onOpenPage } = await import("./open-page.mjs");
  await onOpenPage(async (browser) => {
    for (const expand of [false, true]) {
      let phase = "growing";
      const first = { rank: 0, attempt: 3, state: "finished", last_step: 2 };
      const active = { rank: 1, attempt: 4, state: "active", last_step: 3 };
      const items = [1, 2].map((n) => ({ ...flush(n), value: { activity: {
        device: "a".repeat(24), order: String(n), observed_at: n + 100,
        counters: { poll_id: n, lifetime: 1, observed_at: n + 100, energy_mj: 1500 * n } } } }));
      browser.serve((path) => {
        const second = phase === "contracted" ? { rank: 1, attempt: null, state: null, last_step: null } : active;
        const aligned = phase === "aligned";
        const summary = aligned ? "active" : "finished";
        if (path.includes("/measurements/read?")) return { ...page, items };
        if (path.includes("/measurements?")) return catalog;
        if (path.includes("page_token=")) return { ranks: [second] };
        if (path.includes("/ranks?")) return expand ? { ranks: [first], next_page_token: "more" } : { ranks: [first, second] };
        if (path.endsWith("/status")) return { summary, ranks: aligned ? [first, active] : [first], world_size: aligned ? 2 : 1,
          server_running: true, refresh_seconds: 30, written_at_ms: Date.now() };
        return { state: summary };
      });
      const { main, shell } = await browser.open({ view: "ranks", run: "device-growth-" + expand }, { polls: false });
      const panel = main.querySelector(".devices");
      panel.open = true;
      await panel.listeners.toggle[0]();
      if (expand) await main.querySelector(".more").listeners.click[0]();
      const settle = () => browser.until(() => !panel.hasAttribute("aria-busy"), () => panel.textContent);
      await settle();
      const select = panel.querySelector("select");
      select.value = select.children[1].getAttribute("value");
      select.listeners.change[0]();
      assert.equal(shell.shown().live, true);
      assert.match(panel.textContent, /Partial window/);
      assert.equal(panel.querySelector(".grid-plot"), null);
      phase = "aligned";
      await shell.refresh();
      await settle();
      assert.equal(shell.shown().live, true);
      assert.match(panel.textContent, /Partial window/);
      phase = "contracted";
      await shell.refresh();
      await settle();
      assert.equal(shell.shown().live, false);
      const step = panel.querySelector("input");
      step.value = "2";
      step.listeners.keydown[0]({ key: "Enter" });
      assert.match(panel.querySelector(".grid-value").textContent, /1\.5 J/);
    }
  })();
};

tests["reconciled device membership retires late rows even when raw attempts and polling agree"] = async () => {
  const { deviceScope } = await import("../../ui/js/logic/device-view.js");
  const { rankReading } = await import("../../ui/js/logic/freshness.js");
  const rank = { rank: 0, attempt: 3, state: "active" };
  const scope = (state) => {
    const model = { ranks: [rank, { rank: 1, attempt: 4, state }], status: { world_size: 1, ranks: [rank] } };
    return deviceScope(model, true, rankReading(model));
  };
  const gate = Promise.withResolvers();
  let reads = 0;
  const panel = await workspace(async (url) => {
    if (!url.includes("mode=rows")) return catalog;
    if (++reads === 1) return gate.promise;
    return { ...page, items: [flush(6)] };
  });
  const old = panel.refresh(...scope(null));
  await new Promise((resolve) => setImmediate(resolve));
  const fresh = panel.refresh(...scope("active"));
  await new Promise((resolve) => setImmediate(resolve));
  gate.resolve({ ...page, items: [flush(4)] });
  await Promise.all([old, fresh]);
  assert.equal(reads, 2);
  assert.match(panel.element.textContent, /Partial window/);
  const step = panel.element.querySelector("input");
  step.value = "6";
  step.listeners.keydown[0]({ key: "Enter" });
  assert.equal(panel.inspect.current().pin?.sample.step, "6");
  panel.close();
};

tests["host and device disclosures release only their own pending pointer preview in either order"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { inspection } = await import("../../ui/js/selection.js");
  const { hostPanel } = await import("../../ui/js/views/host.js");
  const { devicePanel } = await import("../../ui/js/views/devices.js");
  for (const hostFirst of [true, false]) for (const phase of ["queued", "queued-close", "drawn", "removed", "close", "retired"]) {
    installFakeDom();
    let frame;
    const stops = [];
    const ctx = { place: {}, current: () => true, onTeardown: fn => stops.push(fn) };
    ctx.inspect = inspection({}, ctx, {
      requestAnimationFrame(fn) { assert.equal(frame, undefined); frame = fn; return 1; },
      cancelAnimationFrame() { frame = undefined; },
    });
    function draw() {
      assert.ok(frame);
      const paint = frame;
      frame = undefined;
      paint();
    }
    let stamp = generation;
    const device = devicePanel("r", ctx, async path => path.includes("mode=rows") ?
      { ...page, generation: stamp, items: [flush(phase === "removed" && stamp !== generation ? 5 : 4)] } :
      { ...catalog, generation: stamp });
    const duration = { ...descriptor, family: "training", name: "step_time", units: "s", kind: "scalar", version: null,
      id: "2".repeat(64) };
    const host = hostPanel("r", ctx, async path => path.includes("mode=rows") ?
      { ...page, generation: stamp, descriptor: duration, id: duration.id, items: [{ ...flush(9), value: .125 }] } :
      { ...catalog, generation: stamp, items: [duration] });
    host.element.open = device.element.open = true;
    await host.refresh();
    await device.refresh([0]);
    const [first, last] = hostFirst ? [host, device] : [device, host];
    function hover(panel) {
      const fold = panel.element.querySelector("details");
      fold.open = true;
      fold.listeners.toggle[0]();
      fold.querySelector("tbody").querySelector("tr").listeners.pointerenter[0]();
    }
    hover(first);
    if (!phase.startsWith("queued")) {
      draw();
      assert.equal(ctx.inspect.current().preview.sample.step, hostFirst ? "9" : "4");
    }
    hover(last);
    if (phase.endsWith("close")) {
      first.element.open = false;
      first.element.listeners.toggle[0]();
    } else {
      stamp = "b".repeat(32);
      if (hostFirst) await host.refresh();
      else {
        await device.refresh([0], phase === "retired" ? "replacement" : undefined);
        if (phase === "drawn" || phase === "retired") assert.equal(ctx.inspect.current().preview.generation, stamp);
        if (phase === "removed") assert.equal(ctx.inspect.current().preview, null);
      }
    }
    draw();
    assert.equal(ctx.inspect.current().preview.sample.step, hostFirst ? "4" : "9");
    ctx.inspect.choose("escape");
    hover(last);
    assert.ok(frame);
    if (phase === "retired") {
      if (hostFirst) await device.refresh([0], "replacement");
      else await host.refresh({ key: "replacement", bases: new Map(), ready: new Set([0]) });
    } else last.stale();
    assert.equal(frame, undefined);
    stops.forEach(stop => stop());
  }
};

tests["a dated device attachment remains focusable but refuses activation until revalidation"] = async () => {
  const panel = await workspace(async path => path.includes("mode=rows") ? { ...page, items: [flush(4)] } : catalog);
  await panel.refresh([0]);
  const fold = panel.element.querySelector("details");
  fold.open = true;
  fold.listeners.toggle[0]();
  const pick = fold.querySelector("tbody").querySelector("button");
  pick.focus();
  panel.stale();
  assert.ok(!pick.disabled);
  assert.equal(pick.getAttribute("aria-disabled"), "true");
  assert.equal(document.activeElement, pick);
  pick.listeners.click[0]();
  assert.equal(panel.inspect.current().pin, undefined);
  await panel.refresh([0]);
  assert.equal(pick.getAttribute("aria-disabled"), "false");
  pick.listeners.click[0]();
  assert.equal(panel.inspect.current().pin.sample.step, "4");
  panel.close();
};

tests["the initial device view prefers measured activity including zero and keeps allocation available"] = async () => {
  const { deviceGroups, initialDeviceGroup } = await import("../../ui/js/logic/device-view.js");
  const allocation = { rank: 0, attempt: "1", device: "0", group: "allocator", step: "1",
    scope: "process", values: { allocated: 1 } };
  const busy = { ...allocation, device: "a".repeat(24), group: "activity", scope: "shared", values: { gpu_busy_pct: 0 } };
  const groups = deviceGroups([allocation, busy]);
  assert.equal(groups.get(initialDeviceGroup(groups))[0], busy);
  busy.values = {};
  assert.equal(groups.get(initialDeviceGroup(groups))[0], allocation);
};

tests["compact device options retain distinct identities with the exact observation clock"] = async () => {
  const { deviceGroups, deviceOptions, deviceHistory } = await import("../../ui/js/logic/device-view.js");
  const r = { rank: 0, attempt: "1", device: "a".repeat(24), group: "activity", step: "2", observed: 104.375,
    scope: "shared", values: { gpu_busy_pct: 20 }, reasons: {} };
  const groups = deviceGroups([r, { ...r, device: "a".repeat(12) + "b" + "a".repeat(11) }]);
  const options = deviceOptions(groups);
  assert.notEqual(options[0].label, options[1].label);
  assert.equal(groups.get(options[1].value)[0].device[12], "b");
  const history = deviceHistory("r", generation, [r], []);
  assert.equal(history.device, r.device);
  assert.equal(history.table.rows[0].cells[0], "104.375");
};
