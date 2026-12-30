import assert from "node:assert/strict";
import { probeReader } from "../../ui/js/probe-data.js";

const generation = "a".repeat(32);
const item = { id: "b".repeat(64), rank: 0, attempt: "5", reader: "record", family: "layer", name: "std", status: "available", kind: "scalar", source: "record", entity: "probe.layer" };
const catalog = { generation, items: [item], scan_complete: true, scan_in_progress: false, missing_ranges: [] };
const rows = { generation, descriptor: item, id: item.id, rank: 0, mode: "rows", resolution: "exact", history: "resolved" };

export const tests = {
  async "comparison disclosures follow their peer across changes and refresh independently of observation tables"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    const { probeDetails } = await import("../../ui/js/views/probes.js");
    if (!globalThis.document) installFakeDom();
    const options = ["a", "b"].map(key => ({ key, label: key, eligible: true, table: {}, values: [["x", 2, 3]] }));
    const state = { key: "first", folds: [] };
    const render = (saved) => probeDetails({ key: saved.key, facts: [], tables: [] }, options, saved);
    let view = render(state);
    const fold = () => view.querySelector(".probe-compare details");
    function select(index) {
      const picker = view.querySelector("select");
      picker.selectedIndex = index;
      picker.listeners.change[0]();
    }
    function toggle(open) {
      fold().open = open;
      fold().listeners.toggle?.[0]();
    }
    select(1);
    toggle(true);
    select(0);
    assert.equal(fold().hasAttribute("open"), false);
    select(1);
    assert.equal(fold().hasAttribute("open"), true);
    options.reverse();
    view = render(state);
    assert.equal(fold().hasAttribute("open"), true);
    view = render({ key: "second", folds: [] });
    assert.equal(fold().hasAttribute("open"), false);
    view = render(state);
    assert.equal(fold().hasAttribute("open"), true);
    toggle(false);
    view = render(state);
    assert.equal(fold().hasAttribute("open"), false);
  },
  async "a fresh partial window cannot rebind a prior structured pin without its retained history"() {
    const { resetProbeBinding } = await import("../../ui/js/logic/layer-plots.js");
    const pin = { generation, occurrence: "probe/0/5/0/2" };
    assert.equal(resetProbeBinding(pin, generation, true), true);
    assert.equal(resetProbeBinding(pin, generation, false), false);
    assert.equal(resetProbeBinding(pin, "f".repeat(32), false), true);
    assert.equal(resetProbeBinding({ ...pin, occurrence: "record/0/5/layer" }, generation, true), false);
  },
  async "probe search drains unrelated custom pages within budget and resumes larger catalogs without losing confirmed rows"() {
    const { probeDescriptor } = await import("../../ui/js/logic/probes.js");
    const head = { ...item, family: "measurement", source: "probe", name: "head", count: 1 };
    const custom = Array.from({ length: 100 }, (_, i) => ({ ...head, source: "custom", id: String(i).padStart(64, "0") }));
    for (const end of [1, 12]) {
      let reads = 0;
      const reader = probeReader("r", probeDescriptor, async (path) => {
        const query = new URL(path, "http://localhost").searchParams;
        if (query.has("mode")) {
          reads++;
          return { ...rows, descriptor: head, items: [{ step: "0", attempt: "5" }], complete: true };
        }
        if (query.get("q") === "measurement") {
          const n = Number(query.get("page_token"));
          return { ...catalog, items: custom, next_page_token: n < end ? String(n + 1) : null };
        }
        return { ...catalog, items: query.get("q") === "probe" ? [head] : [] };
      });
      let result = await reader.load();
      assert.equal(result.catalog.probePending, end > 1);
      while (result.next) result = await reader.load(result.next);
      assert.equal(result.catalog.probePending, false);
      assert.equal(result.incompleteIds.includes(head.id), false);
      assert.deepEqual(result.pages.map((p) => p.id), [head.id]);
      assert.equal(reads, 1);
    }
  },
  async "a structured row chain retains its prefix when a conflicting retry lands in the next window"() {
    const head = { ...item, family: "measurement", source: "probe", name: "head", count: 1025 };
    const reader = probeReader("r", () => true, async (path) => {
      const q = new URL(path, "http://localhost").searchParams;
      if (!q.has("mode")) return { ...catalog, items: [head] };
      const start = Number(q.get("page_token"));
      const more = start < 1024;
      return { ...rows, descriptor: head, complete: !more,
        items: Array.from({ length: more ? 256 : 1 }, (_, i) => ({ step: String(more ? start + i : 0), attempt: "5", value: start + i })),
        next_page_token: more ? String(start + 256) : null };
    });
    const first = await reader.load();
    assert.ok(first.incompleteIds.includes(head.id));
    const last = await reader.load(first.next);
    assert.deepEqual(last.pages.flatMap((page) => page.items.filter((v) => v.step === "0").map((v) => v.value)), [0, 1024]);
    assert.equal(last.incompleteIds.includes(head.id), false);
    assert.equal(last.next, null);
  },
  async "a layer continuation cannot replay a probe whose label also matched that search"() {
    const same = { ...item, family: "measurement", source: "probe", name: "head", entity: "layer" };
    const reader = probeReader("r", () => true, async (path) => {
      const query = new URL(path, "http://localhost").searchParams;
      if (query.has("mode")) return { ...rows, descriptor: same, items: [{ step: "0", attempt: "5" }] };
      if (query.get("q") === "layer" && !query.has("page_token")) return { ...catalog, items: [], next_page_token: "layers" };
      return { ...catalog, items: query.get("q") === "extra_json" ? [] : [same] };
    });
    const first = await reader.load();
    assert.equal(first.catalog.probePending, false);
    assert.deepEqual(first.pages.map((p) => p.id), [same.id]);
    const last = await reader.load(first.next);
    assert.deepEqual(last.pages.map((p) => p.id), [same.id]);
  },
  async "a late report replaces earlier drift evidence only for current ranks"() {
    const { currentProbeReports } = await import("../../ui/js/logic/layer-plots.js");
    const reports = [{ rank: 1, attempt: 9 }, { rank: 2, attempt: 11 }];
    assert.deepEqual(currentProbeReports({ reports, reading: { earlier: [{ rank: 2, step: 5 }] } }), [reports[0]]);
    assert.deepEqual(currentProbeReports({ reports, reading: { earlier: [] } }), reports);
  },
  async "an inspected layer survives sparse arrow movement and a typed missing step without changing attachment"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    const { inspection } = await import("../../ui/js/selection.js");
    const { modelProbes } = await import("../../ui/js/views/probes.js");
    if (!globalThis.document) installFakeDom();
    const close = [];
    const ctx = { current: () => true, signal: new AbortController().signal, place: {}, onTeardown: (f) => close.push(f) };
    ctx.inspect = inspection({}, ctx);
    ctx.inspect.observe({ ranks: [{ rank: 0, attempt: 5, last_step: 100000 }] });
    const { investigation } = await import("../../ui/js/views/investigation.js");
    const evidence = investigation(ctx, {});
    evidence.update();
    let scrolled = false;
    evidence.element.querySelector("summary").scrollIntoView = () => { scrolled = true; };
    const restore = globalThis.fetch;
    let inserted = false, currentGeneration = generation;
    globalThis.fetch = async (path) => {
      const descriptor = { ...item, count: inserted ? 3 : 2, complete: true, version: 1 };
      const body = path.includes("mode=rows") ? { ...rows, descriptor, items: (inserted ? ["0", "5", "100000"] : ["0", "100000"]).map((step) =>
        ({ status: "available", attempt: "5", step, value: 2.12345678 })) } : { ...catalog, items: [descriptor] };
      body.generation = currentGeneration;
      return { ok: true, text: async () => JSON.stringify(body), json: async () => body };
    };
    try {
      const panel = modelProbes("r", ctx);
      await panel.refresh({ reports: [] });
      panel.element.querySelector("tbody button").listeners.click[0]();
      assert.ok(panel.element.querySelector(".probe-precision").textContent.includes("2.12345678"));
      assert.ok(!panel.element.querySelector(".probe-detail dl").textContent.includes("2.12345678"));
      const precision = panel.element.querySelector(".probe-precision");
      precision.open = true;
      precision.listeners.toggle[0]();
      const plot = panel.element.querySelector(".grid-plot");
      function press(element, key) { element.listeners.keydown[0]({ key, preventDefault() {} }); }
      press(plot, "ArrowRight");
      assert.equal(ctx.inspect.current().preview.sample.step, "100000");
      press(plot, "Enter");
      assert.equal(ctx.inspect.current().pin.sample.step, "100000");
      plot.getBoundingClientRect = () => ({ left: 0, width: 1000 });
      for (const up of plot.listeners.pointerup ?? []) up({clientX: 524.75});
      plot.listeners.click[0]({clientX:524,detail:1});
      assert.equal(ctx.inspect.current().pin.sample.step, "50082");
      const field = panel.element.querySelector(".probe-zoom input");
      field.value = "500";
      press(field, "Enter");
      assert.equal(ctx.inspect.current().pin.sample.step, "500");
      assert.equal(ctx.inspect.current().pin.occurrence, "probe-gap");
      assert.equal(evidence.element.open, false);
      assert.equal(scrolled, false);
      const last = panel.element.querySelectorAll("tbody button")[1];
      const id = last.getAttribute("id");
      last.focus();
      const exact = panel.element.querySelector(".grid-panel details");
      exact.open = true;
      inserted = true;
      await panel.element.querySelector(".grid-bar button").listeners.click[0]();
      assert.equal(panel.element.querySelector(".grid-panel details").open, true);
      const retained = panel.element.querySelectorAll("tbody button")[2];
      assert.equal(retained.getAttribute("id"), id);
      assert.ok(retained === document.activeElement);
      panel.element.querySelector("tbody button").listeners.click[0]();
      assert.equal(panel.element.querySelector(".probe-precision").open, true);
      currentGeneration = "c".repeat(32);
      await panel.element.querySelector(".grid-bar button").listeners.click[0]();
      panel.element.querySelector("tbody button").listeners.click[0]();
      assert.ok(!panel.element.querySelector(".probe-precision").open);
      assert.equal(ctx.place.probeDetails.entries.size, 0);
      panel.begin();
      press(plot, "ArrowLeft");
      assert.equal(ctx.inspect.current().preview, null);
    } finally {
      globalThis.fetch = restore;
      close.forEach((f) => f());
    }
  },
  async "arrows visit sparse layer observations and zoom preserves an explicit gap"() {
    const { layerPlots, layerTarget, layerMove, layerRange, layerStep } = await import("../../ui/js/logic/layer-plots.js");
    const items = ["0", "100000"].map((step) => ({ step, value: 2, target: { run: "r", generation, rank: 0,
      occurrence: "record/" + step, sample: { attempt: "5", step } } }));
    const [plot] = layerPlots([{ key: "mean", items }]);
    assert.equal(layerMove(plot, "0", 1), "100000");
    assert.equal(layerMove(plot, "100000", -1), "0");
    assert.equal(layerMove(plot, "100000", 1), null);
    const range = layerRange(plot.range, plot.range, "49000", 1);
    assert.ok(range.first > 0 && range.last < 100000);
    assert.equal(layerStep(plot, "49000").sample.step, "49000");
    assert.notEqual(layerTarget(plot, "49000").occurrence, items[0].target.occurrence);
    assert.equal(layerStep(plot, "100001"), null);
    assert.deepEqual(layerRange(plot.range, range, "49000", 0), plot.range);
  },
  async "completed probe chains survive unrelated layer paging and generic omissions are discovered"() {
    const head = { ...item, id: "e".repeat(64), family: "measurement", source: "probe", name: "head" };
    const layers = Array.from({ length: 26 }, (_, i) => ({ ...item, id: i.toString().padStart(64, "0") }));
    const maps = layers.map((layer) => ({ ...layer, id: "9" + layer.id.slice(1), family: "probe", name: "map" }));
    const missing = { ...item, family: "column", name: "extra_json", status: "unreadable" };
    const reader = probeReader("r", () => true, async (path) => {
      const params = new URL(path, "http://localhost").searchParams;
      const q = params.get("q");
      if (q) return { ...catalog, items: q === "probe" ? [...maps, head] : q === "measurement" ? [head] : q === "extra_json" ? [missing] : layers };
      const descriptor = [...maps, ...layers, head].find((v) => v.id === params.get("id"));
      const more = descriptor === head && !params.has("page_token");
      return { ...rows, descriptor, id: descriptor.id, complete: !more, next_page_token: more ? "more" : null,
        items: Array.from({ length: more ? 256 : 1 }, (_, i) => ({ step: String(more ? i : 256), attempt: "5" })) };
    });
    const result = await reader.load();
    assert.deepEqual(result.pages.filter((p) => p.id === head.id).map((p) => p.items.at(-1).step), ["255", "256"]);
    assert.ok(result.catalog.items.some((v) => v.id === missing.id));
    assert.equal(result.catalog.scan_complete, true);
    assert.equal(result.catalog.probePending, false);
    assert.equal(result.incompleteIds.includes(head.id), false);
    const next = await reader.load(result.next);
    assert.equal(next.incompleteIds.includes(head.id), false);
  },
  async "layer and probe searches share one snapshot and follow the exact row continuation once"() {
    const reader = probeReader("r", () => true, async (path) => {
      const params = new URL(path, "http://localhost").searchParams;
      if (params.has("q")) return catalog;
      const last = params.has("page_token");
      return { ...rows, items: [{ step: last ? "5" : "2", attempt: "5" }], next_page_token: last ? null : "again" };
    });
    const result = await reader.load();
    assert.deepEqual(result.pages.flatMap((page) => page.items.map((row) => row.step)), ["2", "5"]);
  },
  async "a superseded probe scan cannot publish, and unrelated catalog generations cannot combine"() {
    let release;
    const reader = probeReader("r", () => true, () => new Promise((resolve) => { release = resolve; }));
    const pending = reader.load();
    reader.cancel();
    release(catalog);
    assert.equal(await pending, undefined);
    const split = probeReader("r", () => true, async (path) =>
      path.includes("q=probe") ? { ...catalog, items: [] } : { ...catalog, items: [], generation: "c".repeat(32) });
    await assert.rejects(split.load(), { status: 409 });
  },
  async "a bounded probe window resumes at the next page without claiming complete evidence"() {
    const reader = probeReader("r", () => true, async (path) => {
      const params = new URL(path, "http://localhost").searchParams;
      if (params.has("q")) return catalog;
      const start = Number(params.get("page_token"));
      return { ...rows, items: Array.from({ length: 256 }, (_, i) => ({ step: String(start + i), attempt: "5" })),
        next_page_token: start < 1024 ? String(start + 256) : null };
    });
    const first = await reader.load();
    assert.ok(first.incompleteIds.includes(item.id));
    const last = await reader.load(first.next);
    assert.equal(last.pages[0].items[0].step, "1024");
    assert.ok(last.incompleteIds.includes(item.id));
    assert.equal(last.next, null);
  },
  async "a layer cursor shares coordinates across statistics, never across a gap, rank or generation"() {
    const { layerPlots, layerCursor, layerTarget } = await import("../../ui/js/logic/layer-plots.js");
    const point = (step) => ({ run: "r", generation, rank: 0, occurrence: "event-" + step, sample: { step, attempt: "5" } });
    const line = (values) => ({ key: "mean", items: values.map(([step, value]) => ({ step, value, target: point(step) })) });
    const [plot, peer] = layerPlots([line([["0", -4], ["5", 0]]), line([["1", 1]])]);
    assert.deepEqual(peer.range, { first: 0, last: 5 });
    assert.equal(layerCursor(plot, { pin: point("5") }).amount, 0);
    assert.equal(layerCursor(peer, { pin: point("5") }).amount, null);
    assert.equal(layerCursor(plot, { preview: point("3") }).step, "3");
    const [partial] = layerPlots([line([["0", -4], ["5", 0]])], false);
    assert.ok(layerCursor(partial, { preview: point("3") }).unknown);
    assert.equal(layerCursor(partial, { preview: point("5") }).amount, 0);
    assert.equal(layerTarget(plot, "3").series, point("0").occurrence);
    assert.equal(layerTarget(plot, "5").occurrence, point("5").occurrence);
    for (const override of [{ rank: 2 }, { generation: "c".repeat(32) }, { stale: true }]) {
      assert.equal(layerCursor(plot, { pin: { ...point("5"), ...override } }).step, null);
    }
  },
  async "the panel pins the actual probe step from a delayed row and releases its listeners on exit"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    const { modelProbes } = await import("../../ui/js/views/probes.js");
    const { inspection } = await import("../../ui/js/selection.js");
    if (!globalThis.document) installFakeDom();
    const restore = globalThis.fetch;
    const close = [];
    const ctx = { current: () => true, place: {}, onTeardown: (f) => close.push(f) };
    ctx.inspect = inspection({}, ctx);
    const head = { ...item, family: "measurement", source: "probe", version: 1, kind: "calls",
      name: "head", count: 1, complete: true, attachment: "training" };
    const delayed = { step: "8", attempt: "5", ordinal: "0", status: "available",
      metadata: { observed_step: 0, order: 2 }, value: [{ outcome: 0, cause: 0 }] };
    let stamp = generation, fault = 0, hold;
    globalThis.fetch = async (path) => {
      const current = stamp;
      if (fault) return { ok: false, status: fault, json: async () => ({}) };
      if (hold) await hold;
      const body = path.includes("mode=rows") ? { ...rows, descriptor: head, items: [delayed] } : { ...catalog, items: [head] };
      return { ok: true, text: async () => JSON.stringify({ ...body, generation: current }), json: async () => ({ ...body, generation: current }) };
    };
    try {
      const panel = modelProbes("r", ctx);
      await panel.refresh({ reports: [] });
      const pick = panel.element.querySelector("tbody button");
      pick.listeners.click[0]();
      assert.equal(ctx.inspect.current().pin.sample.step, "0");
      assert.equal(ctx.inspect.current().pin.sample.attempt, "5");
      ctx.inspect.choose("dismiss");
      let release;
      hold = new Promise((r) => { release = r; });
      const earlier = panel.refresh({ reports: [] });
      const controls = panel.element.querySelector(".probe-results");
      assert.equal(controls.disabled, true);
      pick.listeners.click[0]();
      assert.equal(ctx.inspect.current().pin, null);
      stamp = "f".repeat(32);
      hold = null;
      const latest = panel.refresh({ reports: [] });
      release();
      await Promise.all([earlier, latest]);
      assert.equal(controls.disabled, false);
      pick.listeners.click[0]();
      assert.equal(ctx.inspect.current().pin, null);
      const next = panel.element.querySelector("tbody button");
      next.listeners.click[0]();
      assert.equal(ctx.inspect.current().pin.generation, stamp);
      fault = 503;
      await panel.refresh({ reports: [] });
      assert.equal(ctx.inspect.current().pin.stale, true);
      assert.equal(controls.disabled, true);
      fault = 0;
      await panel.refresh({ reports: [] });
      assert.equal(panel.element.querySelector("select").value, "");
      assert.equal(controls.disabled, false);
      for (fault of [409, 503]) {
        ctx.inspect.choose("dismiss");
        await panel.refresh({ reports: [] });
        next.listeners.click[0]();
        assert.equal(ctx.inspect.current().pin, null);
      }
      fault = 0;
      await panel.refresh({ reports: [] });
      const current = panel.element.querySelector("tbody button");
      current.listeners.click[0]();
      assert.equal(ctx.inspect.current().pin.generation, stamp);
      const report = { rank: 0, attempt: 5, not_checked: [{ check: "layer_overflow" }] };
      await panel.reports({ reports: [report] });
      ctx.inspect.choose("dismiss");
      current.listeners.click[0]();
      assert.equal(ctx.inspect.current().pin, null);
      panel.stale();
      ctx.inspect.choose("dismiss");
      current.listeners.click[0]();
      assert.equal(ctx.inspect.current().pin, null);
    } finally {
      globalThis.fetch = restore;
      close.forEach((f) => f());
    }
  },
  async "a linked plot can reveal an observation on another table page without moving keyboard focus"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    if (!globalThis.document) installFakeDom();
    const { h } = await import("../../ui/js/dom.js");
    const { table } = await import("../../ui/js/views/local.js");
    const controls = {};
    const pick = h("button"), active = document.activeElement;
    const list = table({ columns: ["Step"], rows: [...Array.from({ length: 100 }, () => [0]), [pick]] }, true, controls);
    controls.reveal(100);
    assert.ok(list.contains(pick));
    const restored = table({ columns: ["Step"], rows: [...Array.from({ length: 100 }, () => [0]), [pick]] }, true, controls);
    assert.ok(restored.contains(pick));
    assert.equal(document.activeElement, active);
  },
  async "the second catalog search cannot erase a missing part reported in the first"() {
    const reader = probeReader("r", () => true, async (path) => {
      if (path.includes("mode=rows")) return { ...rows, items: [] };
      return path.includes("q=probe") ? { ...catalog, scan_complete: false, missing_omitted: 1 } : catalog;
    });
    const answer = await reader.load();
    assert.equal(answer.catalog.scan_complete, false);
  },
};
