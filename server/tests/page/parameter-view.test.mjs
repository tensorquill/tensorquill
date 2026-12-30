import assert from "node:assert/strict";
import { parameterPlots, parameterGroups, parameterCursor, parameterTarget, parameterDetails, parameterReadout } from "../../ui/js/logic/parameter-plots.js";

const point = (step) => ({ run: "r", generation: "a".repeat(32), history: "resolved", rank: 1, sample: { attempt: "7", step } });
const line = (key, entries) => ({ key, label: key, unit: "L2",
  items: entries.map(([step, value]) => ({ step, target: point(step), value, status: "available" })) });

export const tests = {
  "parameter plots keep exact shared steps across gaps without crossing rank, restart or generation"() {
    const [gradient, weight] = parameterPlots([
      line("gradient", [["0", 5], ["1", 0], ["2", 3]]), line("weight", [["0", 10], ["2", 11]]),
    ], true);
    const pin = parameterTarget(gradient, "1");
    assert.equal(parameterCursor(gradient, { pin }).amount, 0);
    assert.equal(parameterCursor(weight, { pin }).amount, null);
    assert.equal(parameterCursor(weight, { pin }).step, "1");
    assert.equal(weight.marks[1].join, false);
    for (const changed of [{ rank: 0 }, { generation: "b".repeat(32) }, { sample: { attempt: "8", step: "1" } }, { stale: true }]) {
      assert.equal(parameterCursor(gradient, { pin: { ...pin, ...changed } }).step, null);
    }
  },
  async "parameter catalog rejects crossed generations and a canceled page cannot add rows"() {
    const { parameterReader } = await import("../../ui/js/parameter-data.js");
    const descriptor = { id: "1".repeat(64), rank: 0, reader: "record", attempt: "3", status: "available", source: "optimizer" };
    const generation = "a".repeat(32);
    const catalog = { generation, scan_complete: true, scan_in_progress: false, missing_ranges: [], items: [descriptor] };
    const request = async (url) => url.includes("mode=rows")
      ? { generation, descriptor, id: descriptor.id, rank: 0, history: "resolved", mode: "rows", resolution: "exact", items: [] }
      : catalog;
    const source = (item) => item.source;
    const reader = parameterReader("r", source, request);
    assert.equal((await reader.load()).pages.length, 1);
    const crossed = parameterReader("r", source, (url) => url.includes("q=training")
      ? { ...catalog, generation: "b".repeat(32) } : request(url));
    await assert.rejects(crossed.load(), { status: 409 });
    const gate = Promise.withResolvers();
    const late = parameterReader("r", source, () => gate.promise);
    const pending = late.load();
    late.cancel();
    gate.resolve(catalog);
    assert.equal(await pending, undefined);
  },
  async "focused parameter plot arrows move through observed coordinates and Enter pins the matched step"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { parameterCharts } = await import("../../ui/js/views/parameters-charts.js");
    const plots = parameterPlots([line("weight", [["0", 10.1234567], ["2", 11]])], true);
    let selection = { pin: point("0") };
    const inspect = {
      current: () => selection,
      choose(action, target) { selection = action === "move" ? { preview: target } : { pin: target }; },
    };
    const charts = parameterCharts(plots, inspect, {});
    assert.equal(charts.element.querySelector("h3")?.textContent, plots[0].label);
    charts.draw(selection);
    const raw = charts.element.querySelector(".model-exact");
    const output = charts.element.querySelector(".grid-value");
    assert.ok(raw.textContent.includes("10.1234567"));
    assert.ok(output.textContent.includes("10.12") && !output.textContent.includes("10.1234567"));
    charts.draw({ preview: point("1") });
    assert.equal(output.textContent, parameterCursor(plots[0], { preview: point("1") }).label);
    assert.equal(raw.textContent, output.textContent);
    const area = charts.element.querySelector(".grid-plot");
    area.focus();
    const key = (key) => area.listeners.keydown[0]({ key, preventDefault() {} });
    key("ArrowRight");
    assert.deepEqual(selection.preview, point("2"));
    key("Enter");
    assert.deepEqual(selection.pin, point("2"));
    assert.equal(document.activeElement, area);
    area.getBoundingClientRect = () => ({ left: 0, width: 1000 });
    for (const up of area.listeners.pointerup ?? []) up({clientX: 370.99});
    area.listeners.click[0]({clientX: 370, detail: 1});
    assert.equal(selection.pin.sample.step, "1");
    charts.close();
    key("ArrowLeft");
    assert.equal(selection.preview, undefined);
  },
  async "parameter changes retire old observation actions and stale reads cannot pin a fresh value"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { modelParameters } = await import("../../ui/js/views/parameters.js");
    let generation = "a".repeat(32);
    const items = ["encoder.bias", "decoder.weight"].map((entity, i) => ({
      id: String(i).repeat(64), entity, family: "parameter", name: "grad_norms", kind: "scalar", source: "record", version: 1,
      status: "available", reader: "record", rank: 0, attempt: "3", attachment: "training", complete: true, count: 1,
      first: { step: "0" }, last: { step: "0" }, omitted: 0,
    }));
    const request = async (path) => {
      const url = new URL(path, "http://localhost/");
      if (!url.searchParams.has("id")) return { generation, items, scan_complete: true, scan_in_progress: false, missing_ranges: [] };
      const descriptor = items.find((item) => item.id === url.searchParams.get("id"));
      return { descriptor, generation, rank: 0, id: descriptor.id, mode: "rows", history: "resolved", resolution: "exact",
        complete: true, status: "available", missing_ranges: [], omitted: 0,
        items: [{ step: "0", attempt: "3", status: "available", value: descriptor === items[0] ? 5 : 10, precision: "float64" }] };
    };
    let pins = 0, canceled = 0, close;
    const inspect = { current: () => ({}), watch(fn) { fn({}); return () => {}; }, cancel() { canceled++; },
      choose(action) { if (action === "pin") pins++; } };
    const panel = modelParameters("r", { inspect, current: () => true, place: {}, onTeardown(fn) { close = fn; } }, request);
    await panel.refresh({ reports: [] });
    const filter = panel.element.querySelector("input");
    filter.value = "encoder";
    filter.listeners.input[0]();
    assert.equal(canceled, 1);
    filter.value = "";
    filter.listeners.input[0]();
    const select = panel.element.querySelector(".parameter-picker");
    const choose = (entity) => { select.value = entity; select.listeners.change[0](); };
    const row = () => panel.element.querySelector(".parameter-point");
    choose("encoder.bias");
    const earlier = row();
    choose("decoder.weight");
    earlier.listeners.click[0]();
    assert.equal(pins, 0);
    row().listeners.click[0]();
    assert.equal(pins, 1);
    generation = "b".repeat(32);
    await panel.refresh({ reports: [] });
    choose("encoder.bias");
    await panel.refresh({ reports: [] });
    assert.equal(panel.element.querySelector(".parameter-picker").value, "decoder.weight");
    panel.stale();
    row().listeners.click[0]();
    assert.equal(pins, 1);
    close();
  },
  async "a shared cursor reveals an exact row past the first parameter table page"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { table } = await import("../../ui/js/views/local.js");
    const controls = {};
    const view = table({ title: "Observations", columns: ["Step"], rows: Array.from({ length: 125 }, (_, i) => [i]) }, true, controls);
    controls.reveal(121);
    assert.equal(view.querySelector("tbody").children.length, 25);
    assert.equal(view.querySelector("tbody").children[21].textContent, "121");
    controls.reveal(0);
    assert.equal(view.querySelector("tbody").children[0].textContent, "0");
  },
  "parameter trace groups keep the original ownership and comparison support together"() {
    const first = { ...line("weight", [["0", 5]]), context: "group A" };
    const second = { ...line("weight", [["1", 6]]), context: "group B" };
    const third = { ...line("gradient", [["0", 5]]), context: "group A" };
    const groups = parameterGroups(parameterPlots([first, second, third], true));
    assert.deepEqual(groups.map((group) => group.map((plot) => plot.scope.sample.step)), [["0", "0"], ["1"]]);
    assert.notEqual(groups[0][0].address, groups[1][0].address);
  },
  "a missing parameter value is ineligible on a shared guide, including a malformed available sample"() {
    const [plot] = parameterPlots([line("weight", [["0", 1e308], ["1", null], ["2", 0]])], false);
    assert.equal(parameterCursor(plot, { pin: point("0") }).amount, 1e308);
    assert.equal(parameterCursor(plot, { pin: point("1") }).amount, null);
    assert.equal(plot.marks[1].flag, "Unavailable");
    assert.equal(plot.marks[2].join, false);
    assert.equal(parameterCursor(plot, { pin: point("2") }).amount, 0);
    assert.deepEqual(parameterPlots([line("weight", [["9007199254740993", 1]])], true), []);
  },
  async "a superseded continuation cannot cancel the new parameter search after its old catalog has resolved"() {
    const { parameterReader } = await import("../../ui/js/parameter-data.js");
    const page = { generation: "a".repeat(32), scan_in_progress: false, scan_complete: true, missing_ranges: [], items: [] };
    const reader = parameterReader("r", () => null, async () => page);
    const first = reader.load();
    await Promise.resolve();
    const second = reader.load();
    assert.equal(await first, undefined);
    assert.equal((await second).generation, page.generation);
  },
  async "parameter discovery admits training first and preserves a pending skip frontier"() {
    const { parameterReader } = await import("../../ui/js/parameter-data.js");
    const item = { id: "a".repeat(64), reader: "record", rank: 0, attempt: "2", source: "record", status: "unavailable" };
    const order = [];
    const reader = parameterReader("r", () => "training", async (path) => {
      const q = new URL(path, "http://localhost/").searchParams.get("q");
      order.push(q);
      return { generation: "d".repeat(32), items: q === "training" ? [item] : [], scan_complete: true, scan_in_progress: false,
        missing_ranges: [], next_page_token: q === "training" ? "another" : null };
    });
    const window = await reader.load();
    assert.equal(order[0], "training");
    assert.equal(window.catalog.trainingPending, true);
    assert.equal(window.partial, true);
  },
  "parameter cursor rejects a displaced occurrence and support changes split otherwise identical traces"() {
    const a = { ...line("ratio", [["0", .2], ["1", null]]), support: "first" };
    a.items[0].target.occurrence = "parameter/first";
    a.items[1].status = "Zero reference";
    const b = { ...line("ratio", [["0", .8]]), support: "second" };
    b.items[0].target.occurrence = "parameter/second";
    const [one, two] = parameterPlots([a, b], true);
    assert.equal(parameterGroups([one, two]).length, 2);
    const pin = parameterTarget(one, "0");
    assert.equal(parameterCursor(one, { pin }).amount, .2);
    assert.equal(parameterCursor(two, { pin }).amount, null);
    assert.equal(parameterCursor(one, { pin: { ...pin, displaced: true } }).amount, null);
    assert.equal(parameterCursor(one, { pin: { ...pin, history: "historical" } }).step, null);
    assert.equal(one.marks[1].flag, "Zero reference");
    assert.equal(one.marks[1].y, null);
  },
  async "optimizer attachment records direct to model observations instead of offering a catalog pin"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { metricCatalog } = await import("../../ui/js/views/catalog.js");
    const generation = "d".repeat(32);
    const descriptor = { id: "1".repeat(64), reader: "record", rank: 0, attempt: "3", attachment: "training",
      family: "measurement", kind: "calls", source: "optimizer", entity: "projection_weight", name: "parameter", status: "available" };
    const request = async (path) => path.includes("mode=rows") ? {
      descriptor, id: descriptor.id, generation, rank: 0, mode: "rows", resolution: "exact", history: "resolved", status: "available",
      items: [0, 1].map((observed_step) => ({ attempt: "3", step: "1", ordinal: String(observed_step), status: "available",
        value: [{ observed_step }, { alias_id: 2 }] })),
    } : { generation, scan_complete: true, scan_in_progress: false, missing_ranges: [], items: [descriptor] };
    const catalog = metricCatalog("r", { place: {}, current: () => true, onTeardown() {}, redraw(fn) { fn(); },
      inspect: { current: () => ({}), watch(fn) { fn({}); } } }, undefined, request);
    await catalog.refresh();
    await catalog.element.querySelector(".metric-key").listeners.click[0]();
    const samples = catalog.element.querySelector(".sample-table");
    assert.equal(samples.querySelectorAll("tbody tr").length, 2);
    assert.equal(samples.querySelector(".sample-pin"), null);
    assert.equal(samples.querySelector("a").getAttribute("href"), "#/runs/r/model");
  },
  async "report summaries require a stable generation around the run read even after manual reload and rollback"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { modelParameters } = await import("../../ui/js/views/parameters.js");
    let generation = "a".repeat(32);
    const request = async () => ({ generation, items: [], scan_complete: true, scan_in_progress: false, missing_ranges: [] });
    const inspect = { current: () => ({}), watch(fn) { fn({}); return () => {}; }, cancel() {}, choose() {} };
    const panel = modelParameters("r", { inspect, current: () => true, place: {}, onTeardown() {} }, request);
    const report = { run_id: "r", rank: 0, attempt: 10, last_step: 8, steps: 9, training_parts: 1, rebuilds: 0,
      gradient_trend: { points: 9, first_step: 0, last_step: 8, first: 5, last: 12, series: "grad_norm" } };
    const data = { runId: "r", reports: [report], ranks: [{ ...report, report }] };
    const count = () => panel.element.querySelectorAll("tbody tr").length;
    await panel.begin();
    await panel.refresh(data);
    assert.equal(count(), 1);
    generation = "b".repeat(32);
    await panel.element.querySelector("button").listeners.click[0]();
    assert.equal(count(), 0);
    generation = "a".repeat(32);
    await panel.reports(data);
    assert.equal(count(), 0);
    await panel.begin();
    generation = "c".repeat(32);
    await panel.refresh(data);
    assert.equal(count(), 0);
    const changed = { ...data, ranks: [{ ...report, report: { ...report, training_parts: 2 } }] };
    await panel.begin();
    await panel.refresh(changed);
    await panel.reports(data);
    assert.equal(count(), 0);
    await panel.reports({ ...changed, reports: [{ ...report, training_parts: 2 }] });
    assert.equal(count(), 1);
  },
  async "unchanged polling keeps the parameter editor and report-only changes preserve the mounted plots"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { modelParameters } = await import("../../ui/js/views/parameters.js");
    let generation = "f".repeat(32);
    const descriptor = { id: "e".repeat(64), entity: "encoder", family: "parameter", name: "grad_norms", kind: "scalar",
      status: "available", reader: "record", rank: 0, attempt: "3", attachment: "training", complete: true, count: 2 };
    const request = async (path) => path.includes("mode=rows") ? {
      generation, descriptor, rank: 0, id: descriptor.id, mode: "rows", history: "resolved", resolution: "exact", complete: true,
      items: [0, 1].map((i) => ({ step: String(i), attempt: "3", status: "available", value: 6 + i })),
    } : { generation, scan_complete: true, scan_in_progress: false, missing_ranges: [], items: [descriptor] };
    const inspect = { current: () => ({}), watch(fn) { fn({}); return () => {}; }, cancel() {} };
    const panel = modelParameters("r", { inspect, current: () => true, place: {}, onTeardown() {} }, request);
    const report = { rank: 0, attempt: 3, last_step: 8, steps: 9, training_parts: 1,
      gradient_trend: { points: 9, first_step: 0, last_step: 8, first: 5, last: 12, series: "grad_norm" } };
    const data = { runId: "r", reports: [], ranks: [{ ...report, report }] };
    await panel.begin();
    await panel.refresh(data);
    const inputs = () => Array.from(panel.element.querySelectorAll("input"));
    const editor = inputs()[1];
    editor.focus();
    editor.value = "0001";
    editor.selectionStart = 1;
    editor.selectionEnd = 3;
    const plot = panel.element.querySelector(".grid-plot");
    const scroll = panel.element.querySelector(".local-scroll");
    scroll.scrollTop = 123;
    await panel.begin();
    assert.equal(panel.element.querySelector(".parameter-results").disabled, false);
    await panel.refresh(data);
    assert.ok(inputs()[1] === editor);
    assert.ok(document.activeElement === editor);
    assert.deepEqual([editor.value, editor.selectionStart, editor.selectionEnd], ["0001", 1, 3]);
    await panel.reports({ ...data, reports: [report] });
    assert.equal(panel.element.querySelectorAll("tbody tr").length, 3);
    assert.ok(panel.element.querySelector(".grid-plot") === plot);
    assert.equal(panel.element.querySelector(".local-scroll").scrollTop, 123);
    generation = "e".repeat(32);
    await panel.begin();
    await panel.refresh(data);
    const renewed = inputs()[1];
    assert.ok(renewed !== editor && document.activeElement === renewed);
    assert.deepEqual([renewed.value, renewed.selectionStart, renewed.selectionEnd], ["0001", 1, 3]);
    assert.equal(panel.element.querySelector(".local-scroll").scrollTop, 123);
  },
  "a projected integer keeps exact cursor text and unrelated occurrences never bind by step"() {
    const huge = "9007199254740993";
    const [plot] = parameterPlots([line("positions", [["0", huge]])], true);
    const pin = point("0");
    assert.equal(plot.marks[0].text, huge);
    assert.ok(Number.isFinite(parameterCursor(plot, { pin }).amount));
    assert.equal(parameterCursor(plot, { pin: { ...pin, occurrence: "other" } }).amount, null);
    assert.equal(parameterCursor(plot, { pin: { ...pin, source: "optimizer" } }).step, null);
    for (const position of [{ ordinal: "0" }, { seq: "0" }, { occurrence: "different" }]) {
      const positioned = { ...pin, sample: { ...pin.sample, ...position } };
      assert.equal(parameterCursor(plot, { pin: positioned }).amount, null);
    }
  },
  "selected parameter evidence keeps refused measurements and their support apart from reported zero"() {
    const row = { step: "1", attached: "2", rank: 2, attempt: "19", values: [{ label: "Pre-update weight", value: 0, unit: "L2" }],
      refusals: [{ label: "Measured ratio", unit: "×", reason: "Zero reference" }], details: [], status: "available",
      context: "float32 · Positions 1" };
    const entries = parameterDetails([row]);
    assert.equal(entries[0][2], 0);
    assert.ok(entries.some((entry) => entry.includes("Zero reference") && entry.includes("Measured ratio") && !entry.includes(0)));
    assert.ok(entries.some((entry) => entry.includes(row.context)));
  },
  "parameter observations without scalar operands retain recorded comparisons"() {
    const details = [["Precision", "16-bit"], ["Element comparison", "Not checked"]];
    const readout = parameterReadout({ values: [], details });
    for (const [, value] of details) assert.ok(readout.includes(value));
  },
  async "switching parameter traces pins the new rank and attempt at the same step"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { modelParameters } = await import("../../ui/js/views/parameters.js");
    const generation = "d".repeat(32);
    const items = [0, 1].map((rank) => ({
      id: String(rank).repeat(64), entity: "projection_weight", family: "parameter", name: "grad_norms", kind: "scalar",
      status: "available", reader: "record", rank, attempt: String(3 + rank), attachment: "training", complete: true, count: 1,
    }));
    const request = async (path) => {
      const descriptor = items.find((item) => path.includes(item.id));
      if (!descriptor) return { generation, items, scan_complete: true, scan_in_progress: false, missing_ranges: [] };
      return { generation, descriptor, rank: descriptor.rank, id: descriptor.id, mode: "rows", history: "resolved", resolution: "exact",
        complete: true, items: [{ step: "0", attempt: descriptor.attempt, status: "available", value: descriptor.rank }] };
    };
    let pin;
    const inspect = { current: () => ({ pin }), watch(fn) { fn({}); return () => {}; }, cancel() {},
      choose(action, target) { if (action === "pin") pin = target; } };
    const panel = modelParameters("r", { inspect, current: () => true, place: {}, onTeardown() {} }, request);
    await panel.refresh({ reports: [] });
    const picker = panel.element.querySelector(".parameter-group select");
    for (const rank of [0, 1, 0]) {
      picker.selectedIndex = rank;
      picker.listeners.change[0]();
      const field = panel.element.querySelectorAll("input")[1];
      field.value = "0";
      field.listeners.keydown[0]({ key: "Enter", preventDefault() {} });
      assert.deepEqual([pin.rank, pin.sample.attempt, pin.sample.step], [rank, String(3 + rank), "0"]);
    }
  },
  async "parameter zoom follows new steps until explicitly narrowed and resumes after reset"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { parameterCharts } = await import("../../ui/js/views/parameters-charts.js");
    const zoom = {};
    function show(last) {
      const plots = parameterPlots([line("weight", [["0", 1], [String(last), 2]])], true);
      const view = parameterCharts(plots, { current: () => ({}) }, zoom);
      const press = (index) => view.element.querySelectorAll("button")[index].listeners.click[0]();
      return { press, close: view.close };
    }
    show(5).close();
    const extended = show(6);
    extended.press(1);
    assert.deepEqual(zoom.range, { first: 1, last: 4 });
    extended.close();
    const resumed = show(7);
    assert.deepEqual(zoom.range, { first: 1, last: 4 });
    resumed.press(3);
    resumed.close();
    const reset = show(9);
    reset.press(1);
    assert.deepEqual(zoom.range, { first: 2, last: 6 });
    reset.close();
  },
  async "a new parameter generation locks the prior snapshot before the run and detail reads finish"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { modelParameters } = await import("../../ui/js/views/parameters.js");
    let generation = "a".repeat(32), pin;
    const descriptor = { id: "e".repeat(64), entity: "projection_weight", family: "parameter", name: "grad_norms", kind: "scalar",
      status: "available", reader: "record", rank: 0, attempt: "3", attachment: "training", complete: true, count: 1 };
    let gate;
    const request = async (path) => {
      if (path.includes("mode=rows")) {
        await gate?.promise;
        return { generation, descriptor, rank: 0, id: descriptor.id, mode: "rows", history: "resolved", resolution: "exact",
          complete: true, items: [{ step: "0", attempt: "3", status: "available", value: 4 }] };
      }
      return { generation, scan_complete: true, scan_in_progress: false, missing_ranges: [], items: [descriptor] };
    };
    let draw;
    const inspect = { current: () => ({ pin }), watch(fn) { draw = fn; fn({ pin }); return () => {}; },
      choose(action, target) { pin = action === "pin" ? target : undefined; draw({ pin }); } };
    const panel = modelParameters("r", { inspect, current: () => true, place: {}, onTeardown() {} }, request);
    const data = { ranks: [], reports: [] };
    await panel.begin();
    await panel.refresh(data);
    const holder = panel.element.querySelector(".parameter-results");
    for (const next of ["b", "c"]) {
      const row = panel.element.querySelector(".parameter-point");
      row.listeners.click[0]();
      assert.equal(pin.generation, generation);
      generation = next.repeat(32);
      gate = Promise.withResolvers();
      if (next === "b") {
        await panel.begin();
        assert.equal(holder.disabled, true);
        assert.equal(pin, undefined);
      }
      const updating = panel.refresh(data);
      await new Promise((resolve) => setImmediate(resolve));
      row.listeners.click[0]();
      assert.equal(pin, undefined);
      assert.equal(holder.disabled, true);
      assert.equal(holder.inert, true);
      gate.resolve();
      await updating;
      assert.equal(holder.disabled, false);
      assert.equal(holder.inert, false);
    }
    const row = panel.element.querySelector(".parameter-point");
    row.listeners.click[0]();
    assert.equal(row.getAttribute("aria-pressed"), "true");
    generation = "d".repeat(32);
    await panel.begin();
    generation = "c".repeat(32);
    await panel.refresh(data);
    assert.equal(pin, undefined);
    assert.equal(panel.element.querySelector(".parameter-point").getAttribute("aria-pressed"), "false");
  },
  async "parameter summary disclosure, pager focus and scroll survive report and generation changes"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { modelParameters } = await import("../../ui/js/views/parameters.js");
    let generation = "a".repeat(32);
    const request = async () => ({ generation, items: [], scan_complete: true, scan_in_progress: false, missing_ranges: [] });
    const reports = Array.from({ length: 106 }, (_, rank) => ({ rank, attempt: 3, last_step: 8, steps: 9, training_parts: 1,
      gradient_trend: { points: 9, first_step: 0, last_step: 8, first: 5, last: 12, series: "grad_norm" } }));
    const data = { runId: "r", reports, ranks: reports.map((report) => ({ ...report, report })) };
    const inspect = { current: () => ({}), watch(fn) { fn({}); return () => {}; } };
    const panel = modelParameters("r", { inspect, current: () => true, place: {}, onTeardown() {} }, request);
    await panel.begin();
    await panel.refresh(data);
    const fold = () => panel.element.querySelector("details");
    fold().open = true;
    fold().querySelectorAll("button")[1].listeners.click[0]();
    const scroll = () => fold().querySelector(".local-scroll");
    scroll().scrollTop = 42;
    scroll().scrollLeft = 19;
    for (const selector of ["button", "summary", ".local-scroll"]) {
      fold().querySelector(selector).focus();
      if (selector === "button") await panel.reports({ ...data, reports: reports.slice(0, -1) });
      else {
        generation = selector === "summary" ? "b".repeat(32) : "c".repeat(32);
        await panel.begin();
        await panel.refresh(data);
      }
      assert.ok(document.activeElement === fold().querySelector(selector));
      assert.equal(fold().open, true);
      assert.deepEqual([scroll().scrollTop, scroll().scrollLeft], [42, 19]);
      assert.equal(fold().querySelectorAll("tbody tr").length, selector === "button" ? 5 : 6);
    }
  },
  async "switching between ordinary parameter siblings moves the active row and keeps comparable cursor values"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { modelParameters } = await import("../../ui/js/views/parameters.js");
    const { parameterEvidence, parameterSelection } = await import("../../ui/js/logic/parameters.js");
    const generation = "e".repeat(32);
    const attempt = "1798564797332";
    const values = [5, 3.535533905029297, 10];
    const items = ["grad_norms", "update_rms", "weight_norms"].map((name, i) => ({
      id: String(i).repeat(64), entity: "projection_weight", family: "parameter", name, kind: "scalar", source: "record", version: 1,
      status: "available", reader: "record", rank: 0, attempt, attachment: "training", complete: true, count: 1,
    }));
    const catalog = { generation, items, scan_complete: true, scan_in_progress: false, missing_ranges: [] };
    const pages = items.map((descriptor, i) => ({ generation, id: descriptor.id, descriptor, rank: 0, history: "resolved",
      mode: "rows", resolution: "exact", complete: true, items: [{ step: "0", attempt, status: "available", value: values[i] }] }));
    const evidence = parameterEvidence({ run: "r", history: "resolved", generation, catalog, pages });
    const plots = parameterPlots(parameterSelection(evidence, {}, "projection_weight").series, true);
    const request = async (path) => pages.find((page) => path.includes(page.id)) ?? catalog;
    let draw;
    const inspect = { current: () => ({}), watch(fn) { draw = fn; return () => {}; },
      choose(action, pin) {
        draw({ pin });
        assert.deepEqual(plots.map((plot) => parameterCursor(plot, { pin }).amount), values);
      } };
    const panel = modelParameters("r", { inspect, current: () => true, place: {}, onTeardown() {} }, request);
    await panel.refresh({ reports: [] });
    const buttons = Array.from(panel.element.querySelectorAll(".parameter-point"));
    assert.equal(buttons.length, 3);
    for (const active of buttons) {
      active.listeners.click[0]();
      assert.deepEqual(buttons.map((b) => b.getAttribute("aria-pressed")), buttons.map((b) => String(b === active)));
    }
  },
  async "a suspended parameter continuation keeps the visible page apart from the pin and consumes one return read"() {
    const { installFakeDom } = await import("./fake-dom.mjs");
    const { modelParameters } = await import("../../ui/js/views/parameters.js");
    for (const shell of [false, true]) {
      const doc = installFakeDom();
      let visibility, controller = new AbortController(), generation = "a".repeat(32);
      doc.addEventListener = (event, listener) => { if (event === "visibilitychange") visibility = listener; };
      const rows = [];
      const searches = [];
      const request = async (path) => {
        const query = new URL(path, "http://localhost").searchParams;
        const index = Number(query.get("id")?.[0] ?? query.get("page_token") ?? 0);
        const descriptor = { id: String(index).repeat(64), entity: "projection_weight", family: "parameter",
          name: ["grad_norms", "weight_norms", "update_rms"][index], kind: "scalar", reader: "record", rank: 0, attempt: "3",
          attachment: "training", status: "available", complete: true, count: 144 };
        if (query.has("id")) {
          rows.push(index);
          return { descriptor, id: descriptor.id, rank: 0, generation, mode: "rows", history: "resolved", resolution: "exact",
            complete: true, items: Array.from({ length: 144 }, (_, i) =>
              ({ step: String(index * 200 + i), attempt: "3", status: "available", value: i })) };
        }
        searches.push(query.get("limit"));
        const found = query.get("q") === "parameter";
        return { generation, scan_complete: true, scan_in_progress: false, missing_ranges: [], items: found ? [descriptor] : [],
          next_page_token: found && index < 2 ? String(index + 1) : null };
      };
      let pin, draw;
      const inspect = { current: () => ({ pin }), watch(fn) { draw = fn; fn({ pin }); return () => {}; },
        choose(action, target) { pin = action === "pin" ? target : undefined; draw({ pin }); } };
      const panel = modelParameters("r", { inspect, place: {}, onTeardown() {}, current: () => true,
        get signal() { return shell ? controller.signal : undefined; } }, request);
      const data = { reports: [], ranks: [] };
      const refresh = async () => { await panel.begin(); await panel.refresh(data); };
      const list = () => panel.element.querySelector(".parameter-list");
      const next = () => panel.element.querySelectorAll(".grid-bar button")[1].listeners.click[0]();
      await refresh();
      list().querySelector(".parameter-point").listeners.click[0]();
      list().querySelectorAll(".local-actions button")[1].listeners.click[0]();
      list().querySelector(".local-scroll").scrollTop = 63;
      await panel.element.querySelector("button").listeners.click[0]();
      assert.equal(list().querySelectorAll("tbody tr").length, 44);
      assert.equal(list().querySelector(".local-scroll").scrollTop, 63);
      list().querySelectorAll(".local-actions button")[0].listeners.click[0]();
      rows.length = 0;
      await next();
      assert.deepEqual(rows, [1]);
      list().querySelector(".parameter-point").listeners.click[0]();
      assert.equal(pin.sample.step, "200");
      list().querySelectorAll(".local-actions button")[1].listeners.click[0]();
      const region = list().querySelector(".local-scroll");
      region.scrollTop = 127;
      region.focus();
      async function cycle(invalidate = false) {
        doc.hidden = true;
        if (shell) controller.abort();
        visibility?.();
        assert.equal(panel.element.querySelector(".parameter-results").disabled, true);
        if (invalidate) inspect.choose("invalidate");
        doc.activeElement = doc.body = doc.documentElement;
        doc.hidden = false;
        controller = new AbortController();
        searches.length = 0;
        visibility?.();
        if (shell) await refresh();
        await new Promise((resolve) => setImmediate(resolve));
        assert.equal(panel.element.querySelector(".parameter-results").disabled, false);
      }
      for (let i = 0; i < 2; i++) {
        await cycle();
        assert.deepEqual(rows, [1]);
        assert.deepEqual(searches, shell ? ["1", "100"] : ["100"]);
        assert.ok(document.activeElement === region && list().querySelector(".local-scroll") === region);
        assert.equal(region.scrollTop, 127);
        assert.equal(list().querySelectorAll("tbody tr").length, 44);
        assert.equal(pin.sample.step, "200");
      }
      const details = () => Array.from(panel.element.querySelectorAll("details")).some((item) =>
        item.getAttribute("id") === "parameter-selected-list");
      assert.ok(details());
      await cycle(true);
      assert.ok(!details());
      assert.equal(region.scrollTop, 127);
      await next();
      assert.deepEqual(rows, [1, 2]);
      list().querySelector(".parameter-point").listeners.click[0]();
      assert.ok(pin);
      generation = "b".repeat(32);
      await cycle();
      assert.deepEqual(rows, [1, 2, 0]);
      assert.equal(pin, undefined);
    }
  },
  async "either mounted Model panel retires the other generation before pending rows publish"() {
    for (const direction of [0, 1]) {
      const { source, sides, inspect, hold, close } = await mountedModel();
      const initiator = sides[direction], peer = sides[1 - direction];
      const old = peer.pick();
      old.focus();
      old.listeners.click[0]();
      assert.equal(inspect.current().pin.generation, source.generation);
      await initiator.refresh();
      assert.equal(peer.controls.disabled, false);
      assert.ok(peer.pick() === old && document.activeElement === old);
      assert.ok(!inspect.current().pin.stale);
      source.generation = "b".repeat(32);
      hold((query) => query.has("id"));
      const loading = initiator.refresh();
      await source.enter.promise;
      assert.equal(peer.controls.disabled, true);
      assert.equal(peer.controls.inert, true);
      assert.ok(inspect.current().pin.stale);
      inspect.choose("dismiss");
      old.listeners.click[0]();
      assert.equal(inspect.current().pin, null);
      source.release.resolve();
      await loading;
      assert.equal(initiator.controls.disabled, false);
      assert.equal(peer.controls.disabled, true);
      await peer.refresh();
      assert.equal(peer.controls.disabled, false);
      peer.pick().listeners.click[0]();
      assert.equal(inspect.current().pin.generation, source.generation);
      source.generation = "a".repeat(32);
      await initiator.more();
      assert.equal(peer.controls.disabled, true);
      assert.ok(inspect.current().pin.stale);
      close();
    }
  },
  async "the mounted Model ignores canceled sibling reads, recovers conflicts and rejects late reports after rollback"() {
    for (const direction of [0, 1]) {
      const { source, sides, inspect, hold, model, data, close } = await mountedModel();
      const current = sides[direction], peer = sides[1 - direction];
      const row = peer.pick();
      let signal;
      hold((query, options) => {
        if (query.get("q") !== (direction ? "training" : "probe")) return false;
        signal = options.signal;
        return true;
      });
      const pending = peer.refresh();
      await source.enter.promise;
      source.hold = null;
      source.generation = "c".repeat(32);
      await current.refresh();
      assert.equal(signal.aborted, true);
      source.release.resolve();
      await pending;
      assert.equal(peer.controls.disabled, true);
      assert.equal(current.controls.disabled, false);
      await model.reports(data);
      assert.equal(peer.controls.disabled, true);
      await peer.refresh();
      row.listeners.click[0]();
      assert.ok(!inspect.current().pin);
      peer.pick().listeners.click[0]();
      assert.equal(inspect.current().pin.generation, source.generation);
      source.status = 409;
      await current.more();
      assert.equal(current.controls.disabled, true);
      assert.equal(peer.controls.disabled, true);
      assert.ok(inspect.current().pin.stale);
      source.status = 0;
      await model.begin();
      await model.refresh(data);
      assert.equal(current.controls.disabled, false);
      assert.equal(peer.controls.disabled, false);
      source.status = 503;
      await peer.refresh();
      assert.equal(peer.controls.disabled, true);
      assert.equal(current.controls.disabled, false);
      source.status = 0;
      hold(() => true);
      const late = peer.refresh();
      await source.enter.promise;
      close();
      source.release.resolve();
      await late;
      assert.ok(sides.every((side) => side.controls.disabled));
    }
  },
  async "a mounted Model recheck locks both panels at the first changed generation before loading the run"() {
    const { model, source, sides, inspect, data, close } = await mountedModel();
    const old = sides.map((side) => side.pick());
    old[1].listeners.click[0]();
    source.generation = "f".repeat(32);
    await model.begin();
    assert.ok(inspect.current().pin.stale);
    assert.ok(sides.every((side) => side.controls.inert));
    inspect.choose("dismiss");
    for (const button of old) button.listeners.click[0]();
    assert.equal(inspect.current().pin, null);
    await model.refresh(data);
    for (const side of sides) {
      assert.equal(side.controls.disabled, false);
      side.pick().listeners.click[0]();
      assert.equal(inspect.current().pin.generation, source.generation);
    }
    close();
  },
  async "a probe scan canceled between catalog reads cannot issue a later mounted Model request"() {
    const { probeReader } = await import("../../ui/js/probe-data.js");
    const page = { generation: "a".repeat(32), scan_in_progress: false, scan_complete: true, missing_ranges: [], items: [] };
    let reads = 0;
    const reader = probeReader("r", () => false, async () => { reads++; return page; });
    const pending = reader.load();
    await Promise.resolve();
    reader.cancel();
    assert.equal(await pending, undefined);
    assert.equal(reads, 1);
  },
};

async function mountedModel() {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { inspection } = await import("../../ui/js/selection.js");
  const { modelPanels } = await import("../../ui/js/views/run.js");
  installFakeDom();
  const teardown = [];
  const ctx = { current: () => true, place: {}, onTeardown: (stop) => teardown.push(stop) };
  ctx.inspect = inspection({}, ctx);
  const descriptors = [
    { family: "parameter", name: "grad_norms", source: "record", entity: "projection_weight", kind: "scalar" },
    { family: "measurement", name: "head", source: "probe", entity: "probe.layer", kind: "calls" },
  ].map((entry, i) => ({ ...entry, id: String(i + 1).repeat(64), rank: 0, attempt: "5", reader: "record",
    attachment: "training", version: 1, status: "available", complete: true, count: 1 }));
  const source = { generation: "a".repeat(32), status: 0 };
  const request = async (path, options) => {
    const generation = source.generation;
    const query = new URL(path, "http://localhost/").searchParams;
    const descriptor = descriptors.find((item) => item.id === query.get("id"));
    if (source.hold?.(query, options)) {
      source.enter.resolve();
      await source.release.promise;
    }
    if (source.status) {
      const { ReadFailure } = await import("../../ui/js/api.js");
      throw new ReadFailure(path, source.status);
    }
    if (descriptor) return { descriptor, generation, rank: 0, id: descriptor.id, history: "resolved", mode: "rows",
      resolution: "exact", complete: true, items: [descriptor === descriptors[0]
        ? { step: "0", attempt: "5", status: "available", value: 5 }
        : { step: "8", attempt: "5", ordinal: "0", status: "available",
          metadata: { observed_step: 0, order: 2 }, value: [{ outcome: 0, cause: 0 }] }] };
    const q = query.get("q");
    const selected = q === "parameter" ? descriptors[0] : q === "probe" ? descriptors[1] : null;
    return { generation, items: selected ? [selected] : [], scan_complete: true, scan_in_progress: false, missing_ranges: [],
      next_page_token: (q === "layer" || q === "parameter") && !query.has("page_token") ? "later" : null };
  };
  const model = modelPanels("r", ctx, request);
  const data = { runId: "r", ranks: [], reports: [] };
  await model.begin();
  await model.refresh(data);
  function panel(element) {
    const actions = element.querySelectorAll(".grid-bar button");
    return { controls: element.querySelector("fieldset"), pick: () => element.querySelector("tbody button"),
      refresh: () => actions[0].listeners.click[0](), more: () => actions[1].listeners.click[0]() };
  }
  function hold(match) {
    source.hold = match;
    source.enter = Promise.withResolvers();
    source.release = Promise.withResolvers();
  }
  return { model, data, source, hold, inspect: ctx.inspect, close: () => teardown.forEach((stop) => stop()),
    sides: [panel(model.parameters.element), panel(model.probes.element)] };
}

tests["model tools share equal visible domains, keep exact pin sources and release retired charts"] = async () => {
  const { installFakeDom, element } = await import("./fake-dom.mjs");
  installFakeDom();
  const { modelControls } = await import("../../ui/js/views/parameters-charts.js");
  const owner = { current: () => ({}) };
  const tools = modelControls(owner);
  const pins = [];
  const extent = { first: 0, last: 15 };
  function group(kind) {
    let range = extent;
    return { scope: point("0"), extent, bar: element("div"), active: () => true,
      range: () => range, setRange(next) { range = next; }, pin(step) { pins.push([kind,step]); } };
  }
  const left = group("parameters"), right = group("probes");
  const remove = tools.bind("parameters", left);
  assert.equal(tools.element.hidden,true);
  const release = modelControls(owner).bind("probes", right);
  assert.equal(tools.element.hidden,false);
  assert.ok(left.bar.hidden && right.bar.hidden);
  const input = tools.element.querySelector("input");
  input.value = "0";
  input.listeners.keydown[0]({key:"Enter",preventDefault(){}});
  tools.element.querySelector("select").value = "probes";
  input.value = "5";
  tools.element.querySelectorAll("button")[0].listeners.click[0]();
  assert.deepEqual(pins, [["parameters","0"],["probes","5"]]);
  tools.element.querySelectorAll("button")[1].listeners.click[0]();
  assert.deepEqual(left.range(),right.range());
  assert.ok(left.range().last-left.range().first < 15);
  right.setRange(extent);
  tools.sync();
  assert.ok(tools.element.hidden && !left.bar.hidden && !right.bar.hidden);
  left.setRange(extent);
  for (const change of [{run:"q"},{rank:2},{generation:"b"},{sample:{attempt:"8",step:"0"}},{history:"historical"}]) {
    right.scope = {...point("0"),...change};
    tools.sync();
    assert.equal(tools.element.hidden,true);
  }
  right.scope = point("0");
  right.active = () => false;
  tools.sync();
  assert.equal(tools.element.hidden,true);
  right.active = () => true;
  tools.sync();
  assert.equal(tools.element.hidden,false);
  release();
  tools.element.querySelectorAll("button")[0].listeners.click[0]();
  assert.equal(pins.length,2);
  assert.ok(tools.element.hidden && !left.bar.hidden);
  remove();
};
