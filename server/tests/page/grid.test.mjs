import assert from "node:assert/strict";
import * as grid from "../../ui/js/logic/grid.js";

const descriptor = (family, name, extra) => ({
  family, name, id: family + "/" + name, reader: "record", status: "available", kind: "scalar",
  rank: 0, attempt: "9", source: "record", ...extra,
});

export const tests = {
  "the grid keeps logged names distinct from the objective and admits only compatible scopes"() {
    const logged = descriptor("scalar", "train/loss");
    const objective = descriptor("backward", "train/loss");
    const slots = grid.chartGroups([logged, descriptor("scalar", "grad_norm"), objective,
      descriptor("training", "grad_norm"), descriptor("training", "lr", { entity: "2" }),
      descriptor("system", "gpu_busy_pct", { status: "unavailable", reason: "denied" }),
      descriptor("request", "system", { reader: "manifest" })]).flatMap((group) => group.slots);
    const choices = (key) => slots.find((s) => s.key === key).choices.map((choice) => choice.item.id);
    assert.deepEqual(choices("gradient"), ["training/grad_norm"]);
    assert.deepEqual(choices("loss"), [objective.id]);
    assert.equal(slots.find((s) => s.key === "lr").choices[0].item.entity, "2");
    assert.deepEqual(choices("busy"), []);
    assert.match(slots.find((s) => s.key === "busy").reason, /denied/);
    assert.deepEqual(choices("logged"), [logged.id, "scalar/grad_norm"]);
  },

  "only consecutive comparable measurements join and buckets preserve spikes and nonfinite support"() {
    const sample = (step, value) => ({ step, value, status: "available", attempt: "9", ordinal: null, seq: null });
    const rows = [sample("2", "nan"), sample("0", 0), sample("1", 2), sample("5", 5), sample("7", 4)];
    const marks = grid.traceMarks("duration", { items: rows, mode: "rows" });
    assert.deepEqual(marks.map((m) => [m.step, m.y, m.join]), [["0",0,false],["1",2000,true],["2",null,false],["5",5000,false],["7",4000,false]]);
    assert.equal(marks[2].flag, "nan");
    const bucket = { range: { from_step: "5", to_step: "15" }, actual: { from_step: "5", to_step: "8" },
      min: sample("7", 4), max: sample("5", 5), count: 3, nan: 0, posinf: 1, neginf: 0, masked: 0 };
    const [mark] = grid.traceMarks("gradient", { mode: "overview", items: [bucket] });
    assert.deepEqual([mark.range, mark.low, mark.high, mark.y, mark.join], [bucket.range, 4, 5, null, false]);
    assert.match(mark.flag, /inf/);
  },

  "histogram bins retain tails, zero counts and the inclusive last edge without changing update"() {
    const reading = { value: { edges: [0, 1, 4], counts: [0, 3], finite: 6, underflow: 2, overflow: 1, nan: 1, posinf: 0, neginf: 2 } };
    const histogram = grid.histogram(reading);
    assert.deepEqual(grid.histogramHeights(histogram.bins), [0, 1]);
    assert.deepEqual(histogram.bins, [["[0, 1)", 0], ["[1, 4]", 3]]);
    assert.deepEqual(histogram.tails, [["Below", 2], ["Above", 1], ["NaN", 1], ["+∞", 0], ["−∞", 2]]);
    assert.equal(grid.histogram({ value: { ...reading.value, finite: 5 } }), null);
    assert.equal(grid.histogram({ value: { ...reading.value, edges: [0, 1, 1] } }), null);
    assert.deepEqual(grid.histogram({ value: { lo: 0, hi: 0, counts: [0, 0], nonfinite: 3 } }),
      { bins: [], tails: [["Nonfinite", 3]] });
  },

  "expert columns keep missing steps separate from recorded idle and reject a partial peak"() {
    const a = { status: "available", step: "0", value: [0,2,4] };
    const b = { ...a, step: "2", value: [0,0,0] };
    const page = { items: [b,a], descriptor: { shape: [3] } };
    assert.deepEqual(grid.traceMarks("imbalance", page).map((m) => m.y), [2,null]);
    assert.equal(grid.traceMarks("imbalance", { ...page, items: [{ ...a, value: [0,2] }], expert_to: 2, total_experts: 3 })[0].y, null);
    const heat = grid.expertColumns(page);
    assert.deepEqual(heat.map((c) => [c.step, c.idle, c.values]), [["0", false, [0,2,4]], ["2", true, [0,0,0]]]);
    const matrix = grid.matrixCells({ shape: [2,2] }, { value: [null,0,2,"inf"], mask: [false,true,true,true] });
    assert.deepEqual(matrix, [["masked",0],[2,"inf"]]);
  },

  "overview accepts full bounded ranges with omissions and keeps projected records distinct from exact rows"() {
    const descriptor = { id: "a", rank: 0, attempt: "9", count: 4000 };
    const query = grid.chartQuery({ key: "gradient" }, descriptor, "g", null);
    assert.equal(query.mode, "overview");
    const range = { from_step: "1", to_step: "4" };
    const bucket = { range, actual: range, count: 3, min: { step: "1" }, max: { step: "2" } };
    const page = { ...query, descriptor, items: [bucket], history: "resolved", resolution: "exact", requested_buckets: 1024, effective_buckets: 1024 };
    assert.ok(grid.chartMatches(query, page));
    for (const invalid of [{ generation: "other" }, { descriptor: { ...descriptor, rank: 1 } },
      { history: "historical" }, { items: Array(1025).fill(bucket) },
      { items: [{ ...bucket, max: { step: "4" } }] }]) assert.ok(!grid.chartMatches(query, { ...page, ...invalid }));
    const item = { ...descriptor, count: 240, shape: [129] };
    assert.equal(grid.chartQuery({ key: "experts" }, item, "g", null).mode, "tile");
    assert.equal(grid.chartQuery({ key: "clip" }, descriptor, "g", null).field, "norm");
    assert.equal(grid.chartQuery({ key: "gradient" }, descriptor, "g", "9", true).mode, "rows");
  },

  async "grid discovery serializes two panels and prioritizes committed inspection past hidden work"() {
    const { chartQueue } = await import("../../ui/js/grid-data.js");
    const held = Promise.withResolvers();
    const calls = [];
    const queue = chartQueue(async (url) => {
      calls.push(url);
      if (url === "first") return held.promise;
      return url;
    });
    const cancel = new AbortController();
    const tasks = [queue("first"), queue("hidden", { signal: cancel.signal }), queue("visible"), queue("exact?mode=point")];
    cancel.abort();
    assert.deepEqual(calls, ["first"]);
    held.resolve(1);
    assert.deepEqual(await Promise.all(tasks), [1, undefined, "visible", "exact?mode=point"]);
    assert.deepEqual(calls, ["first", "exact?mode=point", "visible"]);
  },

  "the shared guide distinguishes peers, repeats, exact zero and a sparse unsupported step"() {
    const sample = (step, seq, value) => ({ attempt: "9", step, seq, value, status: "available" });
    const page = { id: "a", rank: 0, descriptor: { attempt: "9" }, generation: "g", mode: "rows", complete: true,
      items: [sample("190","18",6.25), sample("190","19",0), sample("250","20",7)] };
    const point = { run: "r", id: "a", rank: 0, generation: "g", sample: { attempt: "9", step: "190", seq: "19" } };
    assert.equal(grid.panelReading(page, point).item.value, 0);
    assert.equal(grid.panelReading(page, { ...point, id: "b" }).status, "ambiguous");
    assert.equal(grid.panelReading(page, { ...point, rank: 1 }).status, "unavailable");
    assert.equal(grid.panelReading(page, { ...point, generation: "new" }).status, "unavailable");
    const next = { ...point, sample: { attempt: "9", step: "286" } };
    assert.deepEqual(grid.panelReading(page, next), { status: "no_sample", before: "250", after: null });
    assert.equal(grid.panelReading({ ...page, complete: false }, next).status, "unknown");
    const range = { from_step: "285", to_step: "289" };
    const over = { ...page, mode: "overview", thinned: true, items: [{ range, count: 2, min: page.items[0] }] };
    assert.deepEqual(grid.panelReading(over, next), { status: "bucket", range });
  },

  "a sparse series keeps the full update axis through zoom and an explicit zero baseline"() {
    const marks = [{ step: "50", y: 3 }, { step: "150", y: 7 }];
    const extent = { first: 0, last: 320 };
    const axis = grid.plotAxes("mean", marks, extent, 550);
    assert.equal(axis.x(0), 0.5 / 321);
    assert.equal(axis.x(190), 190.5 / 321);
    assert.ok(axis.y(0) > axis.y(3) && axis.y(0) <= 1);
    const one = grid.plotAxes("mean", marks, { first: 0, last: 0 }, 600);
    assert.deepEqual(one.ticks, [0]);
    assert.equal(one.x(0), 0.5);
    for (const [low, high] of [[-0.4762, 0.02369], [-0.02369, 0.4762], [-1, 1]]) {
      const signed = grid.plotAxes("mean", [{ y: low }, { y: 0 }, { y: high }], extent, 550);
      assert.deepEqual([signed.low, signed.high], [low, high]);
      assert.ok(Math.abs(signed.y(0) - high / (high - low)) < 1e-12);
      for (const [i, level] of signed.levels.entries()) {
        if (i) assert.ok(144 * (signed.y(signed.levels[i - 1]) - signed.y(level)) >= 18);
      }
      if (low === -high) assert.ok(signed.levels.includes(0));
    }
    const window = grid.zoomRange(extent, "286", 1);
    assert.ok(window.first > 0 && window.first <= 286 && window.last >= 286 && window.last <= 320);
    assert.deepEqual(grid.zoomRange(window, "286", -1, extent), extent);
  },

  async "a panel draws a gap, an interval, and a selected guide in update coordinates"() {
    const { element, installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { drawTrace } = await import("../../ui/js/grid.js");
    const place = element("div");
    const guide = drawTrace(place, { key: "gradient", marks: [{ step: "0", y: 0 }, { step: "1", y: 2, join: true }, { step: "3", y: 1 }],
      range: { first: 0, last: 3 }, spans: [{ first: 1, last: 2 }] }, 500);
    guide("3", true);
    assert.equal(place.querySelectorAll(".grid-line").length, 1);
    assert.equal(place.querySelectorAll(".grid-dot").length, 3);
    const interval = place.querySelector(".grid-span");
    const cursor = place.querySelector(".grid-guide");
    assert.equal(Number(cursor.getAttribute("x1")), Number(interval.getAttribute("x")) + Number(interval.getAttribute("width")) * 1.25);
    guide("2", false);
    assert.equal(place.querySelector(".grid-pin"), null);
  },

  async "scrolling beyond eight plots releases hidden work before starting the next visible panel"() {
    const { visiblePanels } = await import("../../ui/js/grid-data.js");
    let live = 0;
    let high = 0;
    const changes = [];
    const visible = visiblePanels();
    const items = Array.from({ length: 9 }, (_, i) => ({
      mount() { changes.push(i); high = Math.max(high, ++live); return () => { live--; }; },
    }));
    for (const item of items) visible.set(item, true);
    assert.equal(live, 8);
    visible.set(items[0], false);
    assert.equal(high, 8);
    assert.equal(changes.at(-1), 8);
    visible.close();
    visible.set(items[1], true);
    assert.equal(live, 0);
  },

  "grid previews shorten finite measurements while retaining exact values and distinguishing unsupported gradient timing"() {
    const at = { sample: { step: "412" } };
    for (const [key, value, expected] of [
      ["loss", 0.3495253026485443, 0.3495], ["lr", 0.0013452038295, 0.001345],
      ["lr", 0.00000001234567, 1.23e-8], ["gradient", 0, 0],
    ]) {
      const item = { status: "available", value };
      assert.equal(Number(grid.panelValue({ key }, { item }, false)), expected);
      assert.equal(Number(grid.panelValue({ key }, { item })), value);
      assert.ok(grid.gridLabel({ key }, at, { item }, true).includes(String(value)));
    }
    const registered = { attachment: "training", version: 1, entity: null, complete: true, count: 10 };
    const observed = descriptor("training", "grad_norm", registered);
    const clip = descriptor("training", "clip_grad_norm", registered);
    assert.equal(grid.gradientTiming(clip, [observed]), "pre");
    assert.equal(grid.gradientTiming(observed, [clip]), "default");
    assert.equal(grid.gradientTiming({ ...observed, family: "scalar" }, [clip]), null);
    for (const change of [{ rank: 1 }, { attempt: "8" }, { status: "unavailable" }, { family: "scalar" },
      { source: "other" }, { attachment: "scalar" }, { version: 2 }, { entity: "other" }, { complete: false }, { count: 0 }]) {
      assert.equal(grid.gradientTiming(observed, [{ ...clip, ...change }]), "observed");
    }
    const page = { items: [observed, clip], scan_complete: true };
    const ids = overview => grid.gridPage(page, {}, overview).groups[0].slots.find(s => s.key === "gradient").choices.map(c => c.item.id);
    assert.deepEqual(ids(true), [observed.id]);
    assert.deepEqual(ids(false), [observed.id, clip.id]);
  },

  "filtered and incomplete catalogs keep every group but omit setup guesses for unreturned descriptors"() {
    const logged = descriptor("scalar", "eval/accuracy");
    const refused = descriptor("training", "grad_norm", { status: "unavailable" });
    const page = { items: [logged, refused], scan_complete: true };
    const groups = (query, change) => grid.gridPage({ ...page, ...change }, query).groups;
    const full = groups({});
    assert.ok(full[0].slots.some(slot => slot.key === "loss"));
    for (const [query, change] of [[{ q: "accuracy" }], [{ rank: 0 }], [{ attempt: "0" }], [{ page_token: "p" }],
      [{}, { scan_complete: false }], [{}, { next_page_token: "p" }], [{}, { missing_omitted: 1 }]]) {
      const results = groups(query, change);
      assert.deepEqual(results.map(group => group.title), full.map(group => group.title));
      assert.deepEqual(results[0].slots.map(slot => slot.key), ["gradient", "logged"]);
      assert.deepEqual(results[0].slots[0].refused, [refused]);
      assert.equal(results[0].slots[1].choices[0].item, logged);
      assert.ok(results[0].outside.some(slot => slot.key === "loss"));
    }
  },

  async "overview scopes its mounted charts to the available objective and gradient and releases their generation"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    const { chartGrid } = await import("../../ui/js/views/grid.js");
    installFakeDom();
    const handlers = [];
    const ctx = { place: {}, inspect: { current: () => ({}) }, current: () => true, onTeardown: (fn) => handlers.push(fn) };
    const grid = chartGrid("run", ctx, true);
    grid.update({ first: 0, last: 320, ranks: [], incidents: [] });
    const items = [descriptor("scalar", "train/loss"), descriptor("training", "lr"), descriptor("training", "grad_norm"),
      descriptor("layer", "mean"), descriptor("backward", "train/loss")];
    const series = () => Array.from(grid.element.querySelectorAll("[data-series]"), node => node.getAttribute("data-series"));
    grid.accept({ generation: "first", items }, {});
    assert.deepEqual(series(), ["loss", "gradient"]);
    assert.equal(grid.element.querySelector(".grid-toggle"), null);
    assert.equal(grid.element.querySelector(".grid-list").hidden, false);
    const previous = grid.request.generation;
    grid.release();
    assert.ok(previous.signal.aborted);
    assert.deepEqual(series(), []);
    grid.accept({ generation: "second", items: items.slice(0, 4) }, {});
    assert.deepEqual(series(), ["gradient"]);
    handlers.forEach((fn) => fn());
  },

  async "overview publishes the unzoomed series once and clears it before a late remount reply"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    const { chartGrid } = await import("../../ui/js/views/grid.js");
    const { inspection } = await import("../../ui/js/selection.js");
    installFakeDom();
    const before = globalThis.IntersectionObserver;
    const saved = globalThis.fetch;
    const handlers = [];
    const ctx = { place: {}, current: () => true, onTeardown: (fn) => handlers.push(fn) };
    ctx.inspect = inspection({}, ctx);
    const item = descriptor("training", "grad_norm", { id: "a".repeat(64), count: 2 });
    const generation = "b".repeat(32);
    const messages = [];
    const values = [{ step: "0", value: 0 }, { step: "99", value: 0.3495253026485443 }].map(row => ({ ...row, attempt: "9", status: "available", seq: null, ordinal: null }));
    const late = Promise.withResolvers();
    let visible;
    globalThis.IntersectionObserver = class {
      constructor(fn) { visible = (target, isIntersecting) => fn([{ target, isIntersecting }]); }
      observe() {}
      disconnect() {}
    };
    let calls = 0;
    globalThis.fetch = async (url) => {
      const query = new URL(url, "http://localhost/").searchParams;
      if (++calls === 2) await late.promise;
      return { ok: true, json: async () => ({ id: item.id, rank: 0, generation: query.get("generation"), descriptor: item,
        complete: true, history: "resolved", resolution: "exact", mode: "rows", status: "available", omitted: 0, items: values }) };
    };
    try {
      const panel = chartGrid("run", ctx, true, (key, page) => messages.push([key, page?.items ?? null]));
      panel.update({ first: 0, last: 99, ranks: [], incidents: [] });
      panel.accept({ generation, scan_complete: true, items: [item] }, {});
      const chart = panel.element.querySelector(".grid-panel");
      visible(chart, true);
      await new Promise(setImmediate);
      const info = chart.querySelector(".grid-info");
      const metadata = chart.querySelector(".grid-metadata");
      assert.ok(metadata.hidden);
      info.listeners.click[0]();
      assert.equal(metadata.hidden, false);
      assert.equal(info.getAttribute("aria-expanded"), "true");
      ctx.inspect.choose("pin", { run: "run", rank: 0, history: "resolved", sample: { step: "99", attempt: "9" } });
      assert.ok(chart.querySelector(".grid-value").textContent.includes("0.3495"));
      assert.ok(chart.querySelector(".grid-exact").textContent.includes(String(values[1].value)));
      chart.querySelector(".grid-actions button").listeners.click[0]();
      assert.deepEqual(messages, [["gradient", values]]);
      assert.equal(calls, 1);
      panel.accept({ generation: "c".repeat(32), scan_complete: true, items: [item] }, {});
      visible(panel.element.querySelector(".grid-panel"), true);
      await new Promise(setImmediate);
      panel.release();
      late.resolve();
      await new Promise(setImmediate);
      assert.equal(calls, 2);
      assert.deepEqual(messages, [["gradient", values], ["gradient", null]]);
    } finally {
      handlers.forEach(fn => fn());
      globalThis.fetch = saved;
      if (before) globalThis.IntersectionObserver = before;
      else delete globalThis.IntersectionObserver;
    }
  },

  async "curves reopen in place with the enlarged slot, current descriptor and common observation"() {
    const { element, installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { chartGrid } = await import("../../ui/js/views/grid.js");
    const state = { pin: { rank: 0, sample: { step: "190", attempt: "9" } } };
    const handlers = [];
    const ctx = { place: {}, inspect: { current: () => state }, current: () => true, onTeardown: (fn) => handlers.push(fn) };
    const panel = chartGrid("run", ctx);
    const page = { generation: "g", scan_complete: true, items: [descriptor("training", "grad_norm")] };
    panel.update({ first: 0, last: 320, ranks: [], incidents: [] });
    assert.equal(panel.element.querySelector(".grid-expand").disabled, true);
    panel.accept(page, {});
    assert.equal(panel.element.querySelector(".grid-expand").disabled, false);
    const node = panel.element.querySelector(".grid-panel");
    node.querySelector(".grid-enlarge").listeners.click[0]();
    assert.ok(node.classList.contains("grid-wide"));
    const controls = panel.element.querySelectorAll(".grid-toggle");
    for (const button of controls) button.listeners.click[0]();
    for (const button of controls) button.listeners.click[0]();
    assert.ok(node.classList.contains("grid-wide"));
    assert.equal(state.pin.sample.step, "190");
    assert.ok(panel.element.querySelector("[data-series]"));
    handlers.forEach((fn) => fn());
  },

  async "the actual plot and exact table keep a sparse pin through resize and reject hidden replies"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    const { chartGrid } = await import("../../ui/js/views/grid.js");
    const { inspection } = await import("../../ui/js/selection.js");
    installFakeDom();
    const before = globalThis.IntersectionObserver;
    const saved = globalThis.fetch;
    const handlers = [];
    const ctx = { place: {}, current: () => true, onTeardown: (fn) => handlers.push(fn) };
    ctx.inspect = inspection({}, ctx);
    const item = descriptor("training", "grad_norm", { id: "a".repeat(64), count: 4, omitted: 0 });
    const generation = "b".repeat(32);
    const rows = [
      { step: "190", seq: null, ordinal: null, value: 14.7 },
      { step: "286", seq: "20", ordinal: "1", value: 0 },
      { step: "286", seq: "20", ordinal: "2", value: 1 },
      { step: "286", seq: "21", ordinal: "2", value: 2 },
    ].map((row) => ({ ...row, attempt: "9", status: "available" }));
    let visible;
    globalThis.IntersectionObserver = class {
      constructor(fn) { visible = (target, isIntersecting) => fn([{ target, isIntersecting }]); }
      observe() {}
      unobserve() {}
      disconnect() {}
    };
    globalThis.fetch = async (url) => {
      const q = new URL(url, "http://localhost/").searchParams;
      if (q.has("from_step")) return { ok: true, json: async () => ({ rows: [
        { run_id: "run", rank: 0, attempt: 8, step: 17 }, { run_id: "run", rank: 0, attempt: 9, step: 190 },
      ] }) };
      return { ok: true, json: async () => ({ id: item.id, rank: 0, generation, descriptor: item, complete: true,
        history: "resolved", resolution: "exact", mode: q.get("mode"), status: "available", omitted: 0,
        items: rows.filter((r) => ["step", "seq", "ordinal"].every((k) => !q.has(k) || r[k] === q.get(k))) }) };
    };
    try {
      const grid = chartGrid("run", ctx);
      grid.update({ first: 0, last: 320, ranks: [], incidents: [] });
      grid.accept({ generation, scan_complete: true, items: [item] }, {});
      const node = grid.element.querySelector(".grid-panel");
      visible(node, true);
      const report = { first: 0, last: 320, ranks: [{ rank: 0, attempt: 9, last_step: 320 }],
        incidents: [{ rank: 0, attempt: 9, step: 190 }] };
      grid.update(report);
      await new Promise(setImmediate);
      assert.ok(node.querySelector(".grid-span"));
      const chart = node.querySelector(".grid-plot");
      chart.clientWidth = 401;
      chart.getBoundingClientRect = () => ({ left: 10, width: 401 });
      chart.listeners.keydown[0]({ key: "ArrowRight", preventDefault() {} });
      await new Promise(setImmediate);
      assert.equal(ctx.inspect.current().preview.sample.step, "190");
      report.ranks[0].report = { behind: true, last_step: 320 };
      grid.update(report);
      assert.equal(node.querySelector(".grid-span"), null);
      chart.getBoundingClientRect = () => ({ left: 10.25, width: 401 });
      const clientX = 10.25 + 64 + 190.5;
      for (const up of chart.listeners.pointerup || []) up({ clientX });
      chart.listeners.click[0]({ clientX: Math.floor(clientX), detail: 1 });
      const pending = ctx.inspect.current().pin;
      assert.ok(pending.pending);
      chart.listeners.keydown[0]({ key: "Enter", preventDefault() {} });
      assert.equal(ctx.inspect.current().pin, pending);
      await new Promise(setImmediate);
      assert.equal(ctx.inspect.current().pin.sample.step, "190");
      assert.equal(node.querySelector(".grid-value").textContent.includes("14.7"), true);
      const table = node.querySelector("details");
      table.open = true;
      table.listeners.toggle[0]();
      const picks = node.querySelectorAll(".grid-pick");
      const confirm = () => chart.listeners.keydown[0]({ key: "Enter", preventDefault() {} });
      for (const index of [3, 2, 1]) {
        picks[index].listeners.click[0]();
        const exact = ctx.inspect.current().pin;
        assert.ok(exact.pending);
        assert.equal(exact.sample.seq, rows[index].seq);
        assert.equal(exact.sample.ordinal, rows[index].ordinal);
        confirm();
        assert.equal(ctx.inspect.current().pin, exact);
      }
      await new Promise(setImmediate);
      assert.equal(ctx.inspect.current().pin.item.value, 0);
      confirm();
      await new Promise(setImmediate);
      assert.equal(ctx.inspect.current().pin.item.value, 0);
      assert.equal(ctx.inspect.current().pin.sample.step, "286");
      assert.ok(node.querySelector(".grid-pin"));
      const rowId = node.querySelectorAll(".grid-pick")[1].getAttribute("id");
      node.querySelectorAll(".grid-pick")[1].focus();
      node.querySelector(".grid-actions button").listeners.click[0]();
      const focused = chart.querySelector(".grid-guide").getAttribute("x1");
      rows.unshift({ ...rows[0], step: "1", value: "-" + "9".repeat(4300) });
      grid.accept({ generation, scan_complete: true, items: [item] }, {});
      document.activeElement = null;
      const refreshed = grid.element.querySelector(".grid-panel");
      const updated = refreshed.querySelector(".grid-plot");
      updated.clientWidth = 401;
      visible(refreshed, true);
      await new Promise(setImmediate);
      assert.equal(updated.querySelector(".grid-guide").getAttribute("x1"), focused);
      assert.ok(document.activeElement === refreshed.querySelectorAll(".grid-pick")[2]);
      assert.equal(document.activeElement.getAttribute("id"), rowId);
      assert.equal(refreshed.querySelector(".sample-expansion bdi").textContent, rows[0].value);
      assert.match(refreshed.querySelector(".grid-scroll tbody tr").textContent, /4300 digits/);
      document.activeElement = null;
      visible(refreshed, false);
      visible(refreshed, true);
      visible(refreshed, false);
      await new Promise(setImmediate);
      assert.equal(refreshed.querySelector(".grid-axis"), null);
      assert.equal(ctx.inspect.current().pin.sample.step, "286");
    } finally {
      handlers.forEach((fn) => fn());
      globalThis.fetch = saved;
      if (before) globalThis.IntersectionObserver = before;
      else delete globalThis.IntersectionObserver;
    }
  },

  async "a deferred exact peer selects the later matrix in the drawing and paged table"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    const { chartGrid } = await import("../../ui/js/views/grid.js");
    const { inspection } = await import("../../ui/js/selection.js");
    installFakeDom();
    const before = globalThis.IntersectionObserver;
    const saved = globalThis.fetch;
    const handlers = [];
    const ctx = { place: {}, current: () => true, onTeardown: (fn) => handlers.push(fn) };
    ctx.inspect = inspection({}, ctx);
    const item = descriptor("measurement", "values", { kind: "matrix", shape: [1,1], id: "a".repeat(64), count: 257 });
    const generation = "b".repeat(32);
    const row = (step) => ({ step, seq: null, ordinal: null, value: [Number(step)], mask: [true], attempt: "9", status: "available" });
    let visible;
    globalThis.IntersectionObserver = class {
      constructor(fn) { visible = (target, isIntersecting) => fn([{ target, isIntersecting }]); }
      observe() {}
      unobserve() {}
      disconnect() {}
    };
    globalThis.fetch = async (url) => {
      const q = new URL(url, "http://localhost/").searchParams;
      const next = q.has("step") || q.has("page_token");
      return { ok: true, json: async () => ({ id: item.id, rank: 0, generation, descriptor: item, complete: next,
        history: "resolved", resolution: "exact", mode: q.get("mode"), status: "available", omitted: 0,
        next_page_token: next ? null : "later", items: [row(next ? "256" : "1")] }) };
    };
    try {
      const grid = chartGrid("run", ctx);
      grid.update({ first: 0, last: 256, ranks: [], incidents: [] });
      grid.accept({ generation, scan_complete: true, items: [item] }, {});
      grid.element.querySelector(".grid-expand").listeners.click[0]();
      const node = grid.element.querySelector(".grid-panel");
      visible(node, true);
      await new Promise(setImmediate);
      const table = node.querySelector("details");
      table.open = true;
      table.listeners.toggle[0]();
      ctx.inspect.choose("pin", { run: "run", rank: 0, sample: { step: "256", attempt: "9" } });
      await new Promise((resolve) => setTimeout(resolve, 0));
      assert.match(node.querySelector(".grid-local").textContent, /256$/);
      node.querySelector(".grid-pages button").listeners.click[0]();
      await new Promise(setImmediate);
      await new Promise((resolve) => setTimeout(resolve, 0));
      assert.match(node.querySelector(".grid-chosen").textContent, /^256/);
      assert.match(node.querySelector(".grid-local").textContent, /256$/);
    } finally {
      handlers.forEach((fn) => fn());
      globalThis.fetch = saved;
      if (before) globalThis.IntersectionObserver = before;
      else delete globalThis.IntersectionObserver;
    }
  },

  "all six groups plot their typed measurements on their own axis with mixed cadence"() {
    const item = (family, name) => descriptor(family, name);
    const items = [item("training","grad_norm"), item("backward","train/loss"), item("training","lr"),
      item("parameter","weight_norms"), item("parameter","update_rms"), item("clipping","calls"), item("training","grad_scale"),
      ...["mean","std","abs_max","zero_frac"].map((key) => item("layer", key)),
      ...["allocated","gpu_busy_pct","temperature_c","power_w"].map((key) => item("system", key)),
      item("training","step_time"), item("router","counts"), item("router","entropy")];
    const slots = grid.chartGroups(items).flatMap((g) => g.slots);
    const values = { gradient: 5, loss: 2, lr: 0.01, throughput: 500, weight: 10, update: 0.1, clip: { norm: 2, limit: 1 },
      scale: 1024, mean: -1, std: 0, max: 15, zeros: 0.25, memory: 2147483648, busy: 0, temperature: 62, power: 150,
      progress: 104, duration: 0.125, spread: 20, experts: [0,2,4], entropy: 0.693, imbalance: [0,2,4] };
    for (const [key, value] of Object.entries(values)) {
      const slot = slots.find((s) => s.key === key);
      if (!["throughput","progress","spread"].includes(key)) assert.ok(slot.choices.length, key);
      const step = ["weight","temperature"].includes(key) ? "250" : "286";
      const page = { items: [{ status: "available", step, value }], descriptor: { shape: [3] } };
      if (key === "experts") assert.deepEqual(grid.expertColumns(page)[0].values, [0,2,4]);
      else {
        const expected = { clip: 2, zeros: 25, memory: 2, duration: 125, imbalance: 2 }[key] ?? value;
        assert.equal(grid.traceMarks(key, page)[0].y, expected, key);
      }
    }
    const ranks = [{ rank: 0, attempt: 7, last_step: 104 }, { rank: 1, attempt: 9, last_step: 0 }];
    assert.deepEqual(grid.rankPositions(grid.rankDots(ranks)).map((d) => d.x), [1,0]);
    assert.deepEqual(grid.rankDots(ranks), [{ rank: 0, step: 104 }, { rank: 1, step: 0 }]);
  },

  async "keyboard bins inspect only their own observation and preserve masked matrix cells"() {
    const { element, installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { drawLocal } = await import("../../ui/js/grid.js");
    const holder = element("div");
    const bins = { status: "available", step: "3", value: { lo: 0, hi: 2, counts: [2, 0], nonfinite: 1 } };
    const local = drawLocal(holder, "distribution", {}, bins);
    assert.equal(local(1), "[1, 2] · 0");
    assert.equal(local(-1), "[0, 1) · 2");
    const matrix = drawLocal(holder, "matrix", { shape: [1,2] }, { value: [null,0], mask: [false,true] });
    assert.match(matrix(0), /masked/);
    assert.match(matrix(1), / · 0$/);
    drawLocal(holder, "distribution", {}, null);
    assert.equal(holder.querySelectorAll(".grid-bin").length, 0);
  },

  "only a single matching observation can provide a selected distribution or expert column"() {
    const held = { status: "available", step: "3", ordinal: "1", attempt: "9", value: [0,2,4] };
    const page = { rank: 0, descriptor: { shape: [3], attempt: "9" }, items: [held], complete: true, generation: "g" };
    const slot = { key: "experts", unit: "assignments" };
    assert.match(grid.panelValue(slot, { item: held }), /0, 2, 4/);
    assert.match(grid.panelValue({ key: "busy", unit: "%" }, { item: { ...held, observed_at: 1100, value: 0 } }), /0 %.*1100/);
    assert.match(grid.panelValue({ key: "distribution" }, { item: { ...held, value: { lo: 0, hi: 2, counts: [2, 0], nonfinite: 1 } } }), /2.*0.*1/);
    assert.deepEqual(grid.panelReading(page, { rank: 0, sample: { attempt: "9", step: "2" } }),
      { status: "no_sample", before: null, after: "3" });
  },

  "non-matching history and incomplete expert support never produce selected measurements"() {
    const item = descriptor("router","counts",{ kind: "vector", shape: [3] });
    const page = { descriptor: item, rank: 0, complete: true, items: [{ status: "available", step: "1", value: [0, 2, 4], omitted: 1 }] };
    assert.equal(grid.traceMarks("imbalance", page)[0].y, null);
    assert.equal(grid.panelReading(page, { stale: true, rank: 0, sample: { step: "1", attempt: "9" } }).status, "unavailable");
    const scope = { rank: 0, attempt: "9" };
    const data = { ranks: [{ rank: 0, attempt: 9 }], incidents: [{ rank: 0, attempt: 9, step: 1, spike_steps: [1,5] }] };
    assert.deepEqual(grid.gridSpans(data, scope, {}), [{ first: 1, last: 1 }, { first: 5, last: 5 }]);
    assert.deepEqual(grid.gridSpans(data, scope, { attempt: "9" }), []);
    assert.deepEqual(grid.gridSpans({ ...data, stepsChanged: true }, scope, {}), []);
  },

  async "a four-step ribbon and genuine step zero have one centered label per step"() {
    const { installFakeDom, element } = await import("./fake-dom.mjs");
    const { drawRibbon } = await import("../../ui/js/ribbon.js");
    installFakeDom();
    const holder = element("div");
    holder.clientWidth = 1072;
    function labels(first, last) {
      drawRibbon(holder, { first, last, judged: last, incidents: [] });
      return Array.from(holder.querySelectorAll(".tick-label"), (label) => Number(label.getAttribute("x")));
    }
    assert.deepEqual(labels(7, 10), [189, 439, 689, 939]);
    assert.deepEqual(labels(0, 0), [564]);
  },

  "changing a matching descriptor never relabels an old table and unsafe step coordinates stay tabular"() {
    const scope = { first: 0, last: 320 };
    const item = { first: { step: "-9223372036854775808" }, last: { step: "9223372036854775807" } };
    assert.equal(grid.plotExtent(scope, item), null);
    const frozen = { id: "a", generation: "old", descriptor: { attempt: "9" }, rank: 0, items: [], mode: "rows", complete: true };
    const point = { id: "a", rank: 0, generation: "old", sample: { attempt: "9", step: "7" } };
    assert.equal(grid.panelReading({ ...frozen, generation: "new" }, point).status, "unavailable");
    assert.equal(grid.panelReading(frozen, { ...point, sample: { attempt: "10", step: "7" } }).status, "unavailable");
    assert.equal(grid.panelReading({ ...frozen, history: "historical" }, { ...point, id: "other", history: "resolved" }).status, "unavailable");
  },

  "almost equal values stay distinguishable on the axis while exact observations keep precision"() {
    const marks = [{ step: "0", y: 0.9999998 }, { step: "1", y: 0.99999995 }];
    const axis = grid.plotAxes("gradient", marks, { first: 0, last: 1 }, 600);
    assert.deepEqual(axis.levels, [0,0.499999975,0.99999995]);
    assert.equal(grid.panelValue({ key: "gradient", unit: "L2" }, { item: { status: "available", value: 0.99999995 } }), "0.99999995 L2");
  },

  "a thinned bucket never replaces an exact selected item or applies its value to a peer"() {
    const range = { from_step: "180", to_step: "200" };
    const page = { id: "a", rank: 0, descriptor: { attempt: "9" }, generation: "g", mode: "overview",
      items: [{ range, count: 10, min: { step: "180", value: 0.1 }, max: { step: "199", value: 25 } }] };
    const sample = { step: "190", attempt: "9" };
    const exact = { ...sample, status: "available", value: 14.7 };
    const point = { id: "a", rank: 0, generation: "g", sample, item: exact, status: "available" };
    assert.deepEqual(grid.panelReading(page, point), { status: "available", item: exact });
    assert.equal(grid.panelReading({ ...page, id: "b" }, point).status, "bucket");
    assert.equal(grid.panelReading(page, { ...point, sample: { ...sample, step: "191" } }).status, "bucket");
    assert.equal(grid.panelReading(page, { ...point, stale: true }).status, "unavailable");
  },

  "unseen experts can carry traffic and incomplete tables identify their omission scope"() {
    const item = descriptor("router", "counts", { shape: [129] });
    const reading = { item: { status: "available", value: [0], step: "3", omitted: 0 } };
    const slot = { key: "experts", item };
    assert.equal(grid.panelValue(slot, reading, false), "1 expert · 0");
    const partial = grid.panelNote(slot, {
      items: [reading.item], mode: "tile", status: "available", omitted: 0, complete: true,
      expert_from: 128, expert_to: 129, total_experts: 129,
    });
    assert.match(partial, /129–129 of 129/);
  },

  "a coordinate never borrows an occurrence and authoritative answers replace projections"() {
    const item = descriptor("scalar", "scores");
    const row = { attempt: "9", step: "255", seq: "255", ordinal: null, value: 255.25, status: "available" };
    const page = { id: item.id, rank: 0, descriptor: item, mode: "rows", items: [row], complete: false, history: "resolved" };
    const point = grid.gridTarget("run", page, "255");
    assert.deepEqual(point.sample, { attempt: "9", step: "255" });
    assert.equal(grid.panelReading(page, point).status, "unknown");
    const explicit = grid.gridTarget("run", page, "255", row);
    assert.equal(grid.panelReading(page, explicit).item, row);
    assert.deepEqual(grid.gridTarget("run", page, "255", point).sample, point.sample);
    assert.deepEqual(grid.gridTarget("run", page, "255", explicit).sample, explicit.sample);
    assert.deepEqual(grid.gridTarget("run", page, "255", { ...explicit, id: "peer" }).sample, point.sample);
    const range = { from_step: "255", to_step: "257" };
    const summary = { ...page, mode: "overview", items: [{ count: 2, range }] };
    for (const status of ["ambiguous", "no_sample"]) {
      assert.equal(grid.panelReading(summary, { ...point, status }).status, status);
    }
    const selected = { ...row, seq: "256", value: 0, displaced: true };
    const pin = { ...explicit, sample: selected, status: "available", item: selected, history: "historical", displaced: true };
    const history = { ...page, history: "historical" };
    assert.equal(grid.panelReading(history, pin).item, selected);
    assert.match(grid.gridLabel({ key: "logged" }, pin, grid.panelReading(history, pin)), /Step 255 · Seq 256 · Displaced · 0/);
    assert.equal(grid.panelReading(page, pin).status, "unavailable");
    assert.equal(grid.panelReading({ ...history, id: "other" }, pin).status, "unavailable");
  },

  async "zoom never moves bucket extrema or unavailable flags onto a smaller interval"() {
    const { element, installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { drawTrace } = await import("../../ui/js/grid.js");
    const place = element("div");
    const marks = [{ range: { from_step: "0", to_step: "4" }, actual: { from_step: "0", to_step: "2" },
      step: "0", low: 4, high: 9, flag: "nan" }];
    const render = (first, last) => drawTrace(place, { marks, range: { first, last }, spans: [] }, 480);
    render(0, 3);
    assert.equal(Number(place.querySelector(".grid-envelope").getAttribute("width")), 200);
    for (const first of [1, 2]) {
      render(first, 3);
      assert.equal(place.querySelector(".grid-envelope"), null);
      assert.equal(place.querySelector(".grid-flag"), null);
    }
  },

  "the measured router cohort controls idle, masking and full versus band readings"() {
    const item = descriptor("router", "counts", { shape: [129] });
    const row = { step: "0", status: "available", value: Array(129).fill(0) };
    const panel = { key: "experts", item };
    assert.match(grid.panelValue(panel, { item: row }), /No traffic/);
    const page = { descriptor: item, mode: "tile", expert_from: 128, expert_to: 129, items: [{ ...row, value: [0] }] };
    assert.equal(grid.expertColumns(page)[0].idle, false);
    row.value[128] = row.value[1] = 2;
    const full = grid.expertColumn(item, row);
    assert.equal(full.peak, 64.5);
    assert.equal(grid.panelValue({ key: "imbalance", item, page }, { item: row }), "All 129 experts · 64.5");
    assert.equal(grid.expertColumn(item, page.items[0]).peak, null);
    const masked = { ...row, mask: row.value.map((n) => n === 0) };
    const column = grid.expertColumn(item, masked);
    assert.equal(column.values[1], null);
    assert.equal(column.peak, null);
    assert.ok(!grid.panelValue(panel, { item: masked }).includes(", 2"));
  },

  "wide decimal measurements remain finite and exact at matrix and histogram boundaries"() {
    const value = "9007199254740993";
    const finite = grid.matrixDisplay({ shape: [1,1] }, { mask: [true], value: [value] });
    assert.equal(finite.cells[0][0].value, value);
    assert.ok(Number.isFinite(finite.cells[0][0].y));
    assert.equal(grid.panelValue({ key: "logged" }, { item: { value } }), value);
    assert.ok(Number.isFinite(grid.traceMarks("logged", { items: [{ step: "1", value }] })[0].y));
    const item = { shape: [1,300] };
    const sample = { mask: Array(300).fill(true), value: Array(299).fill(0).concat(value) };
    assert.equal(grid.matrixCells(item, sample)[0][299], value);
    assert.match(grid.panelValue({ key: "matrix", item }, { item: sample }), /9007199254740993$/);
    const bins = { counts: [1, 0], finite: 1, nan: 0, posinf: 0, neginf: 0, overflow: 0, underflow: 0,
      edges: [9007199254740992, value, "9007199254740994"] };
    assert.equal(grid.histogram({ value: bins }).bins[0][0], "[9007199254740992, 9007199254740993)");
    assert.equal(grid.histogram({ value: { ...bins, edges: [value, 9007199254740992, "9007199254740994"] } }), null);
  },

  "norm buckets require call detail and job measurements identify their observer"() {
    const call = { value: { norm: "inf", limit: 1 } };
    assert.match(grid.panelValue({ key: "clip" }, { item: call }), /Norm inf · limit 1/);
    const descriptor = { rank: 1, family: "clipping", attempt: "2" };
    const range = { from_step: "1", to_step: "2" };
    const page = { rank: 1, descriptor, mode: "overview", items: [{ count: 1, range, min: { step: "1", value: 2 } }] };
    assert.equal(grid.panelReading(page, { rank: 1, sample: { attempt: "2", step: "1" } }).status, "bucket");
    for (const population of ["job", "rank"]) {
      const label = grid.gridSource({ item: { ...descriptor, population }, name: "loss" }, {});
      assert.match(label, new RegExp("Observer 1.*Population " + population));
    }
  },

  "a refused probe is local to the observer and clock and cannot mask measured zero"() {
    const item = descriptor("system", "gpu_busy_pct", { source: "nvml", entity: "gpu0", population: "shared", clock: "unix_seconds" });
    const denied = { ...item, id: "denied", reason: "denied", status: "unavailable" };
    const pending = descriptor("system", "activity", { status: "awaiting_sample", reason: "pending" });
    const sources = [denied, pending, ...[{ rank: 1 }, { attempt: "8" }, { entity: "gpu1" }, { source: "other" }, { name: "temperature_c" }]
      .map((change) => ({ ...denied, ...change }))];
    const slot = grid.chartGroups([item, ...sources]).flatMap((group) => group.slots).find((slot) => slot.key === "busy");
    assert.equal(slot.reason, "");
    assert.doesNotMatch(grid.gridSource({ item: { ...item, population: "../../hidden" } }, slot), /hidden/);
    assert.deepEqual(grid.refusalSources(slot, item), [denied, pending]);
    const row = { status: "unavailable", step: "26", observed_at: 1103.25, reason: "denied", attempt: "9" };
    const wait = { status: "awaiting_sample", step: "19", reason: "pending", attempt: "9" };
    const page = { rank: 0, descriptor: item, id: item.id, complete: true, items: [], refusals: [row, wait] };
    const point = grid.gridTarget("run", page, "26");
    const text = (point) => grid.panelValue({ ...slot, item, at: 1105250 }, grid.panelReading(page, point), false);
    assert.match(text({ ...point, status: "no_sample" }), /denied.*1103.25.*2.00 s.*window unknown/);
    assert.match(text(grid.gridTarget("run", page, "19")), /pending/);
    assert.doesNotMatch(text({ ...point, status: "no_sample" }), /Attached/);
    assert.equal(text(grid.gridTarget("run", page, "17")), "No sample");
    page.items.push({ ...row, reason: null, observed_at: 1104, status: "available", value: 0 });
    assert.match(text(point), /0 %.*1104.*1.25 s.*window unknown/);
  },

  async "a held chart pin replaces incidental hover without consuming an edited step"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    const { chartGrid } = await import("../../ui/js/views/grid.js");
    const { inspection } = await import("../../ui/js/selection.js");
    installFakeDom();
    const saved = globalThis.fetch;
    const handlers = [];
    const ctx = { place: {}, current: () => true, onTeardown: (fn) => handlers.push(fn) };
    const inspect = ctx.inspect = inspection({}, ctx);
    const reads = [];
    const point = (step) => ({ run: "run", rank: 0, id: "gradient", history: "resolved", sample: { attempt: "9", step } });
    const data = { summary: {}, first: 1, last: 329, ranks: [{ rank: 0, attempt: 9, last_step: 329 }], incidents: [] };
    const wait = Promise.withResolvers();
    globalThis.fetch = async (url) => {
      const step = new URL(url, "http://localhost/").searchParams.get("from_step");
      reads.push(step);
      await wait.promise;
      return { ok: true, json: async () => ({ rows: [{ run_id: "run", rank: 0, attempt: 9, step: Number(step) }],
        stored_through: { attempt: 9, step: 329 } }) };
    };
    try {
      const grid = chartGrid("run", ctx);
      inspect.observe(data);
      grid.update(data);
      grid.accept({ generation: "g", scan_complete: true, items: [] }, {});
      const field = grid.element.querySelector(".inspect-step");
      const pin = grid.element.querySelector(".pin-step");
      const key = (key) => field.listeners.keydown[0]({ key });
      inspect.choose("preview", { ...point("73"), launch: 4, group: "worker" });
      assert.equal(field.value, "");
      inspect.choose("preview", point("73"));
      assert.equal(field.value, "73");
      const held = Promise.withResolvers();
      const pending = inspect.choose("pin", point("260"), () => held.promise);
      grid.update(data);
      assert.equal(field.value, "260");
      assert.equal(pin.disabled, true);
      key("Enter");
      assert.deepEqual(reads, []);
      held.resolve({ ...point("260"), at: 100 });
      await pending;
      assert.equal(inspect.current().pin.id, "gradient");
      assert.equal(field.value, "260");
      key("Escape");
      assert.equal(field.value, "");
      const late = Promise.withResolvers();
      const released = inspect.choose("pin", point("260"), () => late.promise);
      key("Escape");
      late.resolve(point("260"));
      await released;
      assert.equal(field.value, "");
      assert.equal(inspect.current().pin, null);
      field.value = "120";
      field.listeners.input[0]();
      pin.focus();
      pin.listeners.click[0]();
      pin.listeners.keydown[0]({ key: "Escape" });
      assert.equal(document.activeElement, pin);
      assert.equal(pin.getAttribute("aria-disabled"), "false");
      assert.equal(field.value, "");
      field.focus();
      const canceled = Promise.withResolvers();
      const older = inspect.choose("pin", point("189"), () => canceled.promise);
      grid.accept({ generation: "h", scan_complete: true, items: [] }, { attempt: "9" });
      field.value = "189";
      field.listeners.input[0]();
      assert.equal(pin.disabled, false);
      grid.accept({ generation: "g", scan_complete: true, items: [] }, {});
      field.value = "123";
      field.listeners.input[0]();
      grid.update(data);
      assert.equal(field.value, "123");
      assert.equal(pin.disabled, false);
      pin.focus();
      pin.listeners.click[0]();
      assert.equal(pin.disabled, false);
      assert.equal(pin.getAttribute("aria-disabled"), "true");
      pin.listeners.click[0]();
      key("Enter");
      canceled.resolve(point("189"));
      await older;
      assert.deepEqual(reads, ["120", "123"]);
      field.focus();
      wait.resolve();
      await new Promise(setImmediate);
      assert.equal(document.activeElement, field);
      assert.equal(pin.getAttribute("aria-disabled"), "false");
      assert.deepEqual(inspect.current().pin.sample, { attempt: "9", step: "123" });
      inspect.choose("dismiss");
      inspect.choose("preview", point("73"));
      await inspect.choose("pin", point("260"), async () => null);
      assert.ok(inspect.current().pin.stale);
      assert.equal(field.value, "");
    } finally {
      wait.resolve();
      handlers.forEach((fn) => fn());
      globalThis.fetch = saved;
    }
  },

  async "curves accept exact training steps and follow only the verified live update"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    const { chartGrid } = await import("../../ui/js/views/grid.js");
    const { inspection } = await import("../../ui/js/selection.js");
    installFakeDom();
    const saved = globalThis.fetch;
    const handlers = [];
    const ctx = { place: {}, current: () => true, onTeardown: (fn) => handlers.push(fn) };
    ctx.inspect = inspection({}, ctx);
    let newest = 9;
    globalThis.fetch = async (url) => {
      const query = new URL(url, "http://localhost/").searchParams;
      const step = Number(query.get("from_step"));
      if (query.get("attempts") === "all") return { ok: true, json: async () => ({ stored_through: { step: newest, attempt: 2 }, rows: [
        { step, run_id: "run", rank: 3, attempt: step === 11 ? 99 : 2 },
      ] }) };
      return { ok: true, json: async () => ({ stored_through: { step: newest, attempt: 2 },
        rows: [{ step, run_id: "run", rank: 3, attempt: 2 }] }) };
    };
    try {
      const grid = chartGrid("run", ctx);
      const next = (step) => grid.update({ first: 0, last: step, ranks: [{ rank: 3, attempt: 2, last_step: step }], incidents: [] });
      next(8);
      grid.accept({ generation: "g", scan_complete: true, items: [] }, {});
      const input = grid.element.querySelector(".inspect-step");
      input.value = "0";
      input.listeners.keydown[0]({ key: "Enter" });
      await new Promise(setImmediate);
      assert.equal(ctx.inspect.current().pin.sample.step, "0");
      assert.ok(Number.isFinite(ctx.inspect.current().pin.at));
      const live = grid.element.querySelector(".grid-live");
      live.listeners.click[0]();
      await new Promise(setImmediate);
      assert.equal(ctx.inspect.current().following, false);
      next(9);
      live.listeners.click[0]();
      await new Promise(setImmediate);
      assert.equal(ctx.inspect.current().following, true);
      assert.equal(ctx.inspect.current().preview.sample.step, "9");
      next(++newest);
      await new Promise(setImmediate);
      assert.equal(ctx.inspect.current().preview.sample.step, "10");
      assert.equal(input.value, "10");
      grid.accept({ generation: "g", scan_complete: true, items: [] }, { rank: "3", attempt: "99" });
      assert.ok(live.disabled);
      input.value = "11";
      input.listeners.keydown[0]({ key: "Enter" });
      await new Promise(setImmediate);
      const selected = ctx.inspect.current().pin;
      assert.equal(selected.history, "historical");
      assert.equal(input.value, "11");
      assert.deepEqual(selected.sample, { step: "11", attempt: "99" });
      assert.ok(Number.isFinite(selected.at));
      input.value = "12";
      input.listeners.keydown[0]({ key: "Enter" });
      await new Promise(setImmediate);
      assert.deepEqual(ctx.inspect.current().pin, selected);
    } finally {
      handlers.forEach((fn) => fn());
      globalThis.fetch = saved;
    }
  },

  async "an expert band draws only a confirmed full ratio on the population scale"() {
    const { element, installFakeDom } = await import("./fake-dom.mjs");
    const { drawTrace } = await import("../../ui/js/grid.js");
    installFakeDom();
    const place = element("div");
    const item = descriptor("router", "counts", { shape: [129] });
    const values = [2, 2, ...Array(127).fill(0)];
    const sample = { step: "0", value: values, status: "available" };
    const page = { mode: "tile", descriptor: item, items: [{ ...sample, value: values.slice(0, 128) }] };
    const marks = grid.traceMarks("imbalance", page);
    const guide = drawTrace(place, { key: "imbalance", marks, population: 129, range: { first: 0, last: 1 }, spans: [] }, 500);
    assert.equal(place.querySelector(".grid-flag"), null);
    guide("0", true, grid.selectedAmount("imbalance", item, sample));
    assert.equal(Number(place.querySelector(".grid-selected").getAttribute("cy")), 88);
    guide("0", true, grid.selectedAmount("imbalance", item, page.items[0]));
    assert.equal(place.querySelector(".grid-selected"), null);
  },

  async "late refusal coverage resolves a selected step without paging or retaining superseded findings"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    const { chartGrid } = await import("../../ui/js/views/grid.js");
    const { inspection } = await import("../../ui/js/selection.js");
    installFakeDom();
    const before = globalThis.IntersectionObserver;
    const saved = globalThis.fetch;
    const handlers = [];
    const ctx = { place: {}, current: () => true, onTeardown: (fn) => handlers.push(fn) };
    ctx.inspect = inspection({}, ctx);
    const generation = "a".repeat(32);
    const device = descriptor("system", "gpu_busy_pct", { id: "b".repeat(64), entity: "gpu", count: 1 });
    const refused = { ...device, id: "c".repeat(64), count: 257, status: "unavailable", reason: "denied" };
    const missing = (step) => ({ step, attempt: "9", status: "unavailable", reason: "denied" });
    const sent = [];
    const loading = Promise.withResolvers();
    const first = Promise.withResolvers();
    let show;
    globalThis.IntersectionObserver = class {
      constructor(fn) { show = (target) => fn([{ target, isIntersecting: true }]); }
      observe() {}
      unobserve() {}
      disconnect() {}
    };
    globalThis.fetch = async (url) => {
      const q = new URL(url, "http://localhost/").searchParams;
      const item = q.get("id") === device.id ? device : refused;
      const mode = q.get("mode");
      const step = q.get("step");
      const page = { id: item.id, rank: 0, generation, descriptor: item, complete: item === device, omitted: 0,
        history: "resolved", resolution: "exact", mode, status: item.status, items: [] };
      if (item === device) page.items.push({ step: "0", attempt: "9", value: 0, status: "available" });
      else if (mode === "rows") {
        loading.resolve();
        await first.promise;
        page.items = Array.from({ length: 256 }, (_, i) => missing(String(i + 1)));
        page.next_page_token = "more";
      } else {
        sent.push(step);
        if (step === "257") page.items.push(missing(step));
      }
      return { ok: true, json: async () => page };
    };
    try {
      const panel = chartGrid("run", ctx);
      const run = { first: 0, last: 300, ranks: [{ rank: 0, attempt: 9, last_step: 300 }],
        incidents: [{ rank: 0, attempt: 9, step: 0 }] };
      panel.update(run);
      panel.accept({ generation, scan_complete: true, items: [device, refused] }, {});
      panel.element.querySelector(".grid-expand").listeners.click[0]();
      const node = panel.element.querySelector("[data-series]");
      show(node);
      await loading.promise;
      panel.update({ ...run, ranks: [{ ...run.ranks[0], report: { behind: true, last_step: 300 } }] });
      first.resolve();
      await new Promise(setImmediate);
      const select = async (step) => {
        ctx.inspect.choose("pin", { run: "run", rank: 0, sample: { attempt: "9", step } });
        await new Promise((resolve) => setTimeout(resolve, 0));
        return node.querySelector(".grid-value").textContent;
      };
      assert.match(await select("257"), /denied/);
      assert.equal(node.querySelector(".grid-span"), null);
      assert.match(await select("258"), /unknown/i);
      assert.match(await select("0"), /0 %/);
      assert.deepEqual(sent, ["257", "258"]);
    } finally {
      handlers.forEach((fn) => fn());
      globalThis.fetch = saved;
      if (before) globalThis.IntersectionObserver = before;
      else delete globalThis.IntersectionObserver;
    }
  },

  "signed ordinates outlive plotting precision and exact numeric tables keep every digit"() {
    const huge = "9".repeat(4300);
    const value = "123456789012345678901";
    const sample = (value) => ({ status: "available", step: "2", value });
    const slot = { key: "logged" };
    const measured = (value) => grid.panelValue(slot, { item: sample(value) });
    assert.equal(measured(value), value);
    assert.equal(measured("-" + value), "-" + value);
    for (const n of [huge, "-" + huge, "1" + "0".repeat(400)]) {
      assert.equal(measured(n), n);
      const preview = grid.panelValue(slot, { item: sample(n) }, false);
      assert.ok(preview.length < 80);
      assert.match(preview, /outside scale/i);
      const [mark] = grid.traceMarks("logged", { items: [sample(n)] });
      assert.equal(mark.y, null);
      assert.match(mark.flag, /outside scale/i);
      const bucket = { range: { from_step: "1", to_step: "3" }, count: 2, min: sample(n), max: sample(n) };
      assert.match(grid.traceMarks("logged", { mode: "overview", items: [bucket] })[0].flag, /outside scale/i);
    }
    const histogram = grid.histogram({ value: { edges: ["-" + huge, 0, huge], counts: [0, huge], finite: huge,
      underflow: 0, overflow: 0, nan: 0, posinf: 0, neginf: 0 } });
    assert.deepEqual(grid.histogramHeights(histogram.bins), [0, 1]);
    assert.equal(grid.expertColumn({ shape: [2] }, sample([huge,0])).peak, 2);
    assert.equal(grid.expertColumn({ shape: [2] }, sample(["1" + "0".repeat(308),0])).peak, 2);
    const display = grid.matrixDisplay({ shape: [1,1] }, { value: [huge], mask: [true] });
    assert.ok(display.cells[0][0].outside);
    assert.equal(display.cells[0][0].value, huge);
  },

  async "fresh resolved steps bind only the winning row before a restart or another action"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    const { chartGrid } = await import("../../ui/js/views/grid.js");
    const { inspection } = await import("../../ui/js/selection.js");
    installFakeDom();
    const saved = globalThis.fetch;
    const handlers = [];
    const ctx = { place: {}, current: () => true, onTeardown: (fn) => handlers.push(fn) };
    ctx.inspect = inspection({}, ctx);
    let delay;
    globalThis.fetch = async (url) => {
      const query = new URL(url, "http://localhost/").searchParams;
      const step = Number(query.get("from_step"));
      const historical = query.get("attempts") === "all";
      const attempt = historical || step === 9 ? 99 : 7;
      const rows = step === 8 ? [] : [{ run_id: "run", rank: 3, step, attempt }];
      if (delay) await delay.promise;
      return { ok: true, json: async () => ({ rows, stored_through: { attempt: 7, step: 10 } }) };
    };
    try {
      const grid = chartGrid("run", ctx);
      const refresh = (attempt) => {
        const data = { summary: {}, first: 8, last: 10, ranks: [{ rank: 3, attempt, last_step: 10 }], incidents: [] };
        ctx.inspect.observe(data);
        grid.update(data);
      };
      refresh(7);
      const catalog = { generation: "g", scan_complete: true, items: [] };
      grid.accept(catalog, {});
      const input = grid.element.querySelector(".inspect-step");
      const enter = (step) => {
        input.value = String(step);
        input.listeners.keydown[0]({ key: "Enter" });
        return new Promise(setImmediate);
      };
      const pin = () => ctx.inspect.current().pin;
      await enter(9);
      assert.deepEqual(pin().sample, { step: "9", attempt: "99" });
      assert.equal(pin().basis.attempt, 7);
      assert.equal(input.value, "9");
      assert.ok(!pin().stale && Number.isFinite(pin().at));
      await enter(10);
      assert.deepEqual(pin().sample, { step: "10", attempt: "7" });
      await enter(8);
      assert.equal(pin().sample.step, "10");
      for (const action of ["supersede", "escape", "restart"]) {
        ctx.inspect.choose("dismiss");
        const hold = delay = Promise.withResolvers();
        await enter(9);
        assert.equal(pin(), null);
        delay = null;
        if (action === "supersede") await enter(10);
        if (action === "escape") input.listeners.keydown[0]({ key: "Escape" });
        if (action === "restart") refresh(4);
        hold.resolve();
        await new Promise(setImmediate);
        assert.equal(pin()?.sample.step, action === "supersede" ? "10" : undefined);
      }
      refresh(7);
      grid.element.querySelector(".grid-live").listeners.click[0]();
      await new Promise(setImmediate);
      assert.deepEqual(ctx.inspect.current().preview.sample, { step: "10", attempt: "7" });
      grid.accept(catalog, { rank: "3", attempt: "99" });
      await enter(11);
      assert.deepEqual(pin().sample, { step: "11", attempt: "99" });
      assert.equal(pin().history, "historical");
      assert.equal(pin().displaced, true);
      await enter(9);
      assert.equal(pin().sample.attempt, "99");
      assert.equal(pin().displaced, false);
    } finally {
      handlers.forEach((fn) => fn());
      globalThis.fetch = saved;
    }
  },

  "only fresh resolved coordinates acquire an attempt from an exact training row"() {
    const source = { rank: 3, attempt: 7, last_step: 10 };
    const scope = grid.gridTraining("run", { first: 8, last: 10, ranks: [source] }, {}, 3);
    const point = scope.coordinate("9");
    const row = { step: 9, attempt: 99, run_id: "run", rank: 3 };
    const proof = { rows: [row], stored_through: { attempt: 7, step: 10 } };
    const read = (page, target = point) => grid.gridTrainingRow(page, target, 500);
    assert.equal(read(proof).sample.attempt, "99");
    assert.equal(read({ rows: [row] }), null);
    assert.equal(read({ ...proof, rows: [] }).status, "no_sample");
    assert.equal(read({ ...proof, rows: [], stored_through: { attempt: 4, step: 10 } }), null);
    const previous = grid.gridTraining("run", { first: 8, last: 10, ranks: [source] }, { attempt: "99" }, 3).coordinate("9");
    const others = { ...proof, rows: [{ ...row, attempt: 7 }] };
    assert.deepEqual(read({ ...others, next_page_token: "next" }, previous), { status: "more", token: "next" });
    assert.equal(read(others, previous).status, "no_sample");
    assert.equal(read(proof, previous).sample.attempt, "99");
    assert.equal(read({ ...proof, stored_through: { attempt: 4, step: 10 } }), null);
    assert.equal(read({ ...proof, stored_through: { attempt: 7, step: 8 } }), null);
    assert.equal(read(proof, scope.target("9")), null);
    assert.equal(read({ ...proof, stored_through: row }, { ...scope.target("9"), latest: true }), null);
    for (const change of [{ step: 10 }, { run_id: "other" }, { rank: 1 }, { attempt: null }]) {
      assert.equal(read({ ...proof, rows: [{ ...row, ...change }] }), null);
    }
    assert.equal(read({ ...proof, next_page_token: "later" }), null);
    assert.equal(read({ ...proof, rows: [row, row] }), null);
  },

  "generic charts take attachment-based measures and legacy histograms while replayed probes keep their own clock"() {
    const sources = ["distribution", "matrix", "scalar"].flatMap((kind) =>
      ["plain", "probe"].map((source) => descriptor("measurement", source + "/" + kind, { kind, source })));
    const histogram = descriptor("probe", "histogram", { kind: "distribution" });
    const slots = grid.chartGroups([...sources, histogram]).flatMap((group) => group.slots);
    const choose = (key) => slots.find((slot) => slot.key === key).choices.map(({ item }) => item);
    assert.deepEqual(choose("distribution"), [histogram, sources[0]]);
    assert.deepEqual(choose("matrix"), [sources[2]]);
    assert.deepEqual(choose("logged"), [sources[4]]);
  },

  async "explicit inspection suspends live progress and invalidates only failed or conflicting evidence"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    const { chartGrid } = await import("../../ui/js/views/grid.js");
    const { inspection } = await import("../../ui/js/selection.js");
    installFakeDom();
    const saved = globalThis.fetch;
    const handlers = [];
    const ctx = { place: {}, current: () => true, onTeardown: (fn) => handlers.push(fn) };
    ctx.inspect = inspection({}, ctx);
    let last = 12, held;
    globalThis.fetch = async (url) => {
      const step = Number(new URL(url, "http://localhost/").searchParams.get("from_step"));
      const proof = { rows: [{ step, run_id: "run", rank: 0, attempt: 7 }], stored_through: { step: last, attempt: 7 } };
      const changes = held && await held.promise;
      if (changes instanceof Error) throw changes;
      return { ok: true, json: async () => ({ ...proof, ...changes }) };
    };
    try {
      const panel = chartGrid("run", ctx);
      function refresh() {
        const data = { summary: {}, first: 1, last, ranks: [{ rank: 0, attempt: 7, last_step: last }], incidents: [] };
        ctx.inspect.observe(data);
        panel.update(data);
      }
      refresh();
      panel.accept({ generation: "g", scan_complete: true, items: [] }, {});
      const current = ctx.inspect.current;
      const field = panel.element.querySelector(".inspect-step");
      const enter = (value) => {
        field.value = String(value);
        field.listeners.keydown[0]({ key: "Enter" });
      };
      const live = async () => {
        panel.element.querySelector(".grid-live").listeners.click[0]();
        await new Promise(setImmediate);
        assert.equal(current().preview.sample.step, String(last));
        assert.equal(current().following, true);
      };
      const reply = async (value) => {
        held.resolve(value);
        held = null;
        await new Promise(setImmediate);
      };
      await live();
      held = Promise.withResolvers();
      enter(5);
      assert.equal(current().following, false);
      last++;
      refresh();
      await reply(new Error("offline"));
      last++;
      refresh();
      await new Promise(setImmediate);
      assert.equal(current().following, false);
      await live();
      for (const failure of [new Error("offline"), { stored_through: { step: last, attempt: 8 } },
        { stored_through: null }, { rows: [], next_page_token: "more" }, { rows: [{ step: 3 }] }]) {
        enter(6);
        await new Promise(setImmediate);
        const verified = current().pin;
        assert.ok(!verified.stale && verified.at);
        held = Promise.withResolvers();
        enter(7);
        await reply({ rows: [] });
        assert.deepEqual(current().pin, verified);
        held = Promise.withResolvers();
        enter(8);
        await reply(failure);
        assert.ok(current().pin.stale);
        assert.equal(current().pin.at, verified.at);
        assert.deepEqual(current().pin.sample, verified.sample);
      }
      await live();
      const following = held = Promise.withResolvers();
      last++;
      refresh();
      held = null;
      enter(6);
      await new Promise(setImmediate);
      following.resolve({});
      await new Promise(setImmediate);
      assert.equal(current().pin.sample.step, "6");
      assert.equal(current().following, false);
      const superseded = held = Promise.withResolvers();
      enter(9);
      held = null;
      enter(10);
      await new Promise(setImmediate);
      superseded.resolve(new Error("earlier failure"));
      await new Promise(setImmediate);
      assert.equal(current().pin.sample.step, "10");
      assert.ok(!current().pin.stale);
    } finally {
      handlers.forEach((fn) => fn());
      globalThis.fetch = saved;
    }
  },
};
