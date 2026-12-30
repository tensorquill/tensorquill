import assert from "node:assert/strict";
import { hostReader } from "../../ui/js/host-data.js";

const generation = "a".repeat(32);
const descriptor = { reader: "record", status: "available", family: "training", kind: "scalar", source: "record",
  name: "step_time", units: "s", rank: 0, attempt: "7", attachment: "training", version: null, id: "1".repeat(64), complete: true };
const catalog = { generation, scan_complete: true, scan_in_progress: false, missing_ranges: [], items: [descriptor] };
const page = { descriptor, generation, resolution: "exact", history: "resolved", mode: "rows", complete: true,
  id: descriptor.id, rank: 0, items: [{ step: "0", attempt: "7", value: .125, status: "available" }],
  status: "available", missing_ranges: [], omitted: 0, missing_omitted: 0, projection_omitted: 0 };

export const tests = {
  async "phase bars share only a process clock and retain the exact delayed attachment"() {
    const { hostTables } = await import("../../ui/js/logic/host-view.js");
    const span = { rank: 0, attempt: "7", process: "2", attachments: ["99"], observed_step: "0",
      phase: "save", operation: "1", start_ns: "1000000000000000000", end_ns: "1000000000000000020", elapsed_ms: .00002 };
    const input = { spans: [span, { ...span, phase: "evaluation", operation: "2", start_ns: "1000000000000000015",
      end_ns: "1000000000000000045" }, { ...span, process: "3", start_ns: "0" },
    { ...span, operation: "3", end_ns: null, elapsed_ms: null, reason: "open" }], training: [], batches: [], samples: [] };
    const [table] = hostTables("trial", generation, input);
    assert.deepEqual(table.rows[0].target.sample, { attempt: "7", step: "99" });
    assert.ok(table.rows[0].cells.includes("0"));
    assert.deepEqual(table.rows.map(({ interval }) => interval && [interval.start, interval.end]), [[0, 20 / 45], [15 / 45, 1], [0, 1], undefined]);
  },
  async "host reads skip unrelated descriptors, page delayed rows and reject a changed generation"() {
    const calls = [];
    const replies = [{ ...catalog, items: [{ ...descriptor, family: "scalar" }], next_page_token: "catalog" }, catalog,
      { ...page, complete: false, next_page_token: "tail" }, { ...page, items: [{ ...page.items[0], step: "99" }] }];
    const reader = hostReader("trial", async path => {
      calls.push(new URL(path, "http://localhost").searchParams);
      return replies.shift();
    });
    const result = await reader.load(null);
    assert.equal(result.complete, true);
    assert.deepEqual(result.pages.map(p => p.items[0].step), ["0", "99"]);
    assert.deepEqual(calls.map(q => q.get("page_token")), [null, "catalog", null, "tail"]);
    replies.push(catalog, { ...page, generation: "b".repeat(32) });
    await assert.rejects(reader.load(null), { status: 409 });
  },
};

tests["host selection survives the same attachment, blocks stale interactions and discards late responses"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { hostPanel } = await import("../../ui/js/views/host.js");
  const stops = [], gate = Promise.withResolvers();
  let selection = {}, revision = generation, late = false;
  const ctx = { current: () => true, onTeardown: stop => stops.push(stop), place: {},
    inspect: { current: () => selection, watch: () => () => {}, cancel() {},
      choose(action, pin) { selection = { pin }; } } };
  const panel = hostPanel("trial", ctx, async path => late ? gate.promise :
    { ...(path.includes("mode=rows") ? page : catalog), generation: revision });
  panel.element.open = true;
  await panel.refresh();
  function openTable() {
    const fold = panel.element.querySelector("details");
    fold.open = true;
    fold.listeners.toggle[0]();
  }
  openTable();
  const pick = () => panel.element.querySelector("tbody").querySelector("button").listeners.click[0]();
  pick();
  assert.deepEqual(selection.pin.sample, { attempt: "7", step: "0" });
  revision = "b".repeat(32);
  await panel.refresh();
  assert.equal(selection.pin.generation, revision);
  openTable();
  selection = {};
  late = true;
  const read = panel.refresh();
  panel.stale();
  gate.resolve(catalog);
  await read;
  pick();
  assert.equal(selection.pin, undefined);
  assert.match(panel.element.textContent, /Last known/);
  stops.forEach(stop => stop());
};

tests["a pinned host attachment missing from a partial refresh remains unresolved until a complete read"] = async () => {
  const { hostRebind, hostNotice } = await import("../../ui/js/logic/host-view.js");
  const pin = { run: "trial", source: "host", rank: 0, generation: "old", sample: { attempt: "7", step: "0" } };
  const peers = [{ ...pin, sample: { ...pin.sample, attempt: "8" } }];
  const tables = [{ rows: [{ peers }] }];
  assert.equal(hostRebind(pin, "trial", generation, tables, true), null);
  assert.equal(hostRebind(pin, "trial", generation, tables, false), undefined);
  assert.match(hostNotice(pin, "trial", generation, false), /unresolved/);
  assert.equal(hostNotice(pin, "trial", "old", false), "");
};

tests["a host continuation stays incomplete until pages from the same generation are exhausted"] = async () => {
  let count = 0;
  let stamp = generation;
  const reader = hostReader("trial", async path => {
    if (!path.includes("mode=rows")) return { ...catalog, generation: stamp };
    count++;
    return { ...page, complete: count === 33, next_page_token: count < 33 ? "next" + count : null };
  });
  const first = await reader.load(null);
  assert.equal(first.complete, false);
  assert.equal(count, 32);
  stamp = "b".repeat(32);
  await assert.rejects(reader.load(first.next), { status: 409 });
  stamp = generation;
  const last = await reader.load(first.next);
  assert.equal(last.complete, true);
  assert.equal(last.pages.length, 33);
};

tests["host coverage preserves unrelated scoped gaps without treating them as unread transport pages"] = async () => {
  const gap = { rank: 1, attempt: "3", domain: "step", reason: "unreadable" };
  const other = { ...descriptor, rank: 1, id: "2".repeat(64), status: "unreadable", complete: false };
  for (const missing_omitted of [0, 1]) {
    const reader = hostReader("trial", async path => path.includes("mode=rows") ? { ...page, omitted: 1, complete: false } :
      { ...catalog, items: [descriptor, other], scan_complete: false, missing_ranges: [gap], missing_omitted });
    const result = await reader.load(null);
    assert.equal(result.complete, !missing_omitted);
    assert.deepEqual(result.catalogGaps, [gap]);
  }
};

tests["a replacement attempt, rebuild, rollback, stop or rank expansion supersedes a delayed host read while ordinary progress does not"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { hostPanel } = await import("../../ui/js/views/host.js");
  const { hostScope } = await import("../../ui/js/logic/host-view.js");
  const { rankReading } = await import("../../ui/js/logic/freshness.js");
  const rank = { rank: 0, state: "active", attempt: 7, last_step: 5, report: { training_parts: 1, rebuilds: 0 } };
  function scope(row, second = false) {
    const ranks = second ? [row, { ...row, rank: 100 }] : [row];
    const model = { ranks, status: { ranks, world_size: 101, summary: row.state }, token: second ? null : "more" };
    return hostScope(model, row.state === "active", rankReading(model));
  }
  for (const replacement of [scope({ ...rank, attempt: 8 }), scope({ ...rank, report: { training_parts: 1, rebuilds: 1 } }),
    scope({ ...rank, last_step: 3 }), scope({ ...rank, state: "finished" }), scope(rank, true)]) {
    installFakeDom();
    const gate = Promise.withResolvers();
    const stops = [];
    const ctx = { current: () => true, place: {}, onTeardown: stop => stops.push(stop),
      inspect: { current: () => ({}), watch: () => () => {}, cancel() {} } };
    let rows = 0;
    const panel = hostPanel("trial", ctx, async path => {
      if (!path.includes("mode=rows")) return catalog;
      if (++rows === 1) return gate.promise;
      return { ...page, items: [{ ...page.items[0], value: .456 }] };
    });
    panel.element.open = true;
    const old = panel.refresh(scope(rank));
    await new Promise(resolve => setImmediate(resolve));
    const progress = panel.refresh(scope({ ...rank, last_step: 6, report: { training_parts: 2, rebuilds: 0 } }));
    assert.equal(progress, old);
    const fresh = panel.refresh(replacement);
    gate.resolve(page);
    await Promise.all([old, fresh]);
    assert.equal(rows, 2);
    const fold = panel.element.querySelector("details");
    fold.open = true;
    fold.listeners.toggle[0]();
    assert.match(fold.textContent, /456/);
    assert.doesNotMatch(fold.textContent, /125/);
    stops.forEach(stop => stop());
  }
};

tests["expanding the rank listing enables host attachment inspection without disturbing the existing pin"] = async () => {
  const { onOpenPage } = await import("./open-page.mjs");
  await onOpenPage(async browser => {
    const first = { rank: 0, attempt: 7, state: "active", last_step: 1 };
    const next = { ...first, rank: 100 };
    const extra = { ...descriptor, rank: 100, id: "2".repeat(64) };
    browser.serve(path => {
      if (path.includes("/measurements/read?")) return path.includes(extra.id) ?
        { ...page, descriptor: extra, rank: 100, id: extra.id } : page;
      if (path.includes("/measurements?")) return { ...catalog, items: [descriptor, extra] };
      if (path.includes("page_token=")) return { ranks: [next] };
      if (path.includes("/ranks?")) return { ranks: [first], next_page_token: "more" };
      if (path.endsWith("/status")) return { summary: "active", ranks: [first, next], world_size: 101,
        server_running: true, refresh_seconds: 30, written_at_ms: Date.now() };
      return { state: "active" };
    });
    const { main, shell } = await browser.open({ view: "ranks", run: "host-expansion" }, { polls: false });
    const panel = main.querySelector(".host-timing");
    panel.open = true;
    await panel.listeners.toggle[0]();
    function choices() {
      const fold = panel.querySelector("details");
      fold.open = true;
      fold.listeners.toggle[0]();
      return [...fold.querySelector("tbody").querySelectorAll("button")];
    }
    const [listed, other] = choices();
    listed.listeners.click[0]();
    const state = () => shell.shown().ctx.inspect.current().pin;
    assert.equal(state().rank, 0);
    assert.ok(other.disabled);
    assert.equal(other.getAttribute("aria-disabled"), "true");
    other.listeners.click[0]();
    assert.equal(state().rank, 0);
    assert.match(panel.textContent, /Show more ranks/);
    await main.querySelector(".more").listeners.click[0]();
    await browser.until(() => !panel.hasAttribute("aria-busy"), () => panel.textContent);
    assert.equal(state().rank, 0);
    const pick = choices()[1];
    assert.ok(!pick.disabled);
    pick.listeners.click[0]();
    assert.equal(state().rank, 100);
  })();
};

tests["a delayed save offers both attachment steps and a failed refresh leaves the table readable without selection"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { hostPanel } = await import("../../ui/js/views/host.js");
  const stops = [];
  let selection = {};
  const ctx = { current: () => true, onTeardown: stop => stops.push(stop), place: {},
    inspect: { current: () => selection, watch: () => () => {}, cancel() {},
      choose(action, pin) { selection = { pin }; } } };
  const d = { ...descriptor, family: "measurement", name: "phase", kind: "event", units: null, source: "phases", version: 1 };
  const items = ["9", "11"].map((step, index) => ({ ...page.items[0], step, ordinal: "0", value: {
    rank: 0, process: 1, phase: "save_complete", operation: 1, checkpoint: 2, [index ? "end_ns" : "start_ns"]: index + 4 } }));
  const panel = hostPanel("trial", ctx, async path => path.includes("mode=rows") ?
    { ...page, descriptor: d, items } : { ...catalog, items: [d] });
  panel.element.open = true;
  await panel.refresh();
  const fold = panel.element.querySelector("details");
  fold.open = true;
  fold.listeners.toggle[0]();
  const picker = fold.querySelector("select");
  assert.deepEqual([...picker.children].slice(1).map(option => option.textContent), ["Step 9", "Step 11"]);
  assert.equal(selection.pin, undefined);
  picker.selectedIndex = 2;
  picker.listeners.change[0]();
  assert.equal(selection.pin.sample.step, "11");
  panel.stale();
  assert.equal(panel.element.querySelector("[inert]"), null);
  assert.ok(picker.disabled);
  picker.selectedIndex = 1;
  picker.listeners.change[0]();
  assert.equal(selection.pin.sample.step, "11");
  fold.open = false;
  fold.listeners.toggle[0]();
  fold.open = true;
  fold.listeners.toggle[0]();
  assert.ok(fold.querySelector("select").disabled);
  stops.forEach(stop => stop());
};

tests["the host panel distinguishes an empty history, scoped refusals, truncated history and a retry"] = async () => {
  const { hostModel, hostRead } = await import("../../ui/js/logic/host-view.js");
  const input = { descriptors: [], pages: [], catalogGaps: [], generation, complete: true, limited: false };
  const empty = hostModel("trial", input);
  assert.equal(empty.partial, false);
  const unreadable = hostModel("trial", { ...input, descriptors: [{ ...descriptor, status: "unreadable" }] });
  assert.equal(unreadable.partial, true);
  assert.equal(unreadable.canConfirm, false);
  assert.notEqual(unreadable.empty, empty.empty);
  const limited = hostModel("trial", { ...input, complete: false, limited: true });
  assert.ok(limited.gaps.some(gap => /retained/.test(gap)));
  assert.match(hostRead(0, false, false, "failed", null), /unavailable.*Refresh/);
  assert.match(hostRead(100, true, true, "failed", 1050), /Last known.*Partial.*2 s/);
};

tests["the last page from a superseded host continuation cannot overwrite the new terminal history"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { hostPanel } = await import("../../ui/js/views/host.js");
  const stops = [], gate = Promise.withResolvers();
  const ctx = { current: () => true, place: {}, onTeardown: stop => stops.push(stop),
    inspect: { current: () => ({}), watch: () => () => {}, cancel() {} } };
  let count = 0, stopped = false;
  const panel = hostPanel("trial", ctx, async path => {
    if (!path.includes("mode=rows")) return catalog;
    if (stopped) return { ...page, items: [{ ...page.items[0], value: .555 }] };
    if (++count === 33) return gate.promise;
    return { ...page, complete: false, next_page_token: String(count) };
  });
  const scope = { key: "running", bases: new Map(), ready: new Set([0]) };
  panel.element.open = true;
  await panel.refresh(scope);
  const more = [...panel.element.querySelectorAll("button")].find(b => b.textContent === "More observations");
  const old = more.listeners.click[0]();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(count, 33);
  stopped = true;
  await panel.refresh({ ...scope, key: "finished" });
  gate.resolve(page);
  await old;
  const fold = panel.element.querySelector("details");
  fold.open = true;
  fold.listeners.toggle[0]();
  assert.match(fold.textContent, /555/);
  assert.doesNotMatch(fold.textContent, /125/);
  assert.ok(more.hidden);
  stops.forEach(stop => stop());
};

tests["the forecast needs comparable history and forgets remaining work on unit, local source and freshness changes"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { hostPanel } = await import("../../ui/js/views/host.js");
  const { hostScope } = await import("../../ui/js/logic/host-view.js");
  const { workFixture } = await import("./work-fixture.mjs");
  const { pages, descriptors } = workFixture();
  const ranks = [{ rank: 0, attempt: 7, last_step: 9 }];
  const model = { ranks, status: { ranks, world_size: 1 } };
  const stops = [];
  let local;
  const ctx = { current: () => true, place: {}, onTeardown: stop => stops.push(stop), onLocal: listen => { local = listen; },
    inspect: { current: () => ({}), watch: () => () => {} } };
  const panel = hostPanel("trial", ctx, async path => {
    const query = new URL(path, "http://localhost").searchParams;
    return query.has("id") ? pages.find(p => p.id === query.get("id")) :
      { ...catalog, next_page_token: null, items: query.has("training") ? descriptors.slice(0, 1) : descriptors.slice(1) };
  });
  panel.element.open = true;
  await panel.refresh(hostScope(model, false, model));
  const form = panel.element.querySelector(".work-forecast");
  assert.ok(form);
  const amount = form.querySelector(".inspect-step");
  const unit = form.querySelector("select");
  const confirm = form.querySelector(".work-confirm");
  const result = form.querySelector("[role]");
  unit.selectedIndex = 0;
  function estimate() {
    amount.value = "500";
    amount.listeners.input[0]();
    assert.doesNotMatch(result.textContent, /10 s\b/);
    confirm.checked = true;
    confirm.listeners.change[0]();
    assert.match(result.textContent, /10 s\b/);
  }
  for (const reset of [() => unit.listeners.change[0](), () => local({ busy: "subject" }), panel.stale]) {
    estimate();
    amount.focus();
    reset();
    assert.equal(amount.value, "");
    assert.equal(confirm.checked, false);
    assert.ok(document.activeElement === (form.hidden ? panel.element.querySelector("button") : amount));
    assert.doesNotMatch(result.textContent, /10 s\b/);
  }
  stops.forEach(stop => stop());
};

tests["jumping to host samples opens and focuses the corresponding table without pinning a step"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { hostPanel } = await import("../../ui/js/views/host.js");
  const cpu = { ...descriptor, id: "2".repeat(64), family: "measurement", name: "host_cpu",
    kind: "sample", source: "host", version: 1, units: null };
  const sample = { ...page.items[0], ordinal: "0", value: {
    origin: "supplied", host_id: 1, observed_ns: 2000000000, busy_fraction: .4, elapsed_ns: 1000000000 } };
  const stops = [];
  const ctx = { current: () => true, onTeardown: stop => stops.push(stop), place: {},
    inspect: { current: () => ({}), watch: () => () => {}, choose() { assert.fail(); } } };
  const panel = hostPanel("trial", ctx, async path => !path.includes("mode=rows") ? { ...catalog, items: [descriptor, cpu] } :
    path.includes(cpu.id) ? { ...page, id: cpu.id, descriptor: cpu, items: [sample] } : page);
  panel.element.open = true;
  await panel.refresh();
  const fold = panel.element.querySelectorAll("details")[1];
  assert.ok(fold && !fold.open);
  const jump = panel.element.querySelector(".host-jumps");
  assert.ok(jump);
  jump.querySelectorAll("button")[1].listeners.click[0]();
  assert.equal(fold.open, true);
  assert.equal(document.activeElement, fold.querySelector("summary"));
  stops.forEach(stop => stop());
};

tests["resource plots keep observer scope, missing values, multiple observations and attachment steps distinct"] = async () => {
  const { hostTraces } = await import("../../ui/js/logic/host-view.js");
  const s = { rank: 0, attempt: "7", attachments: ["3"], origin: "linux", name: "process", host: "1",
    process: "2", cpu_percent: 147, rss_bytes: "1048576", observed_ns: "10000000000", elapsed_ns: "2000000000" };
  const traces = hostTraces("trial", generation, [
    s, { ...s, attachments: ["0"], cpu_percent: 0, rss_bytes: undefined, rss_reason: "denied" },
    { ...s, process: "3" }, { ...s, host: "2" }, { ...s, origin: "supplied" }, { ...s, attempt: "8" }, { ...s, rank: 1 },
    { ...s, attachments: ["2"] }, { ...s, attachments: ["2"], observed_ns: "10000000001" },
  ], true);
  const [cpu, rss] = traces;
  assert.equal(new Set(traces.map(t => t.key)).size, 12);
  assert.deepEqual(cpu.items.map(i => [i.step, i.value, i.join]), [["0", 0, false], ["2", null, false], ["3", 147, false]]);
  assert.deepEqual(rss.items.map(i => i.value), [null, null, 1]);
  assert.equal(cpu.pending, true);
  assert.equal(cpu.items[2].target.sample.step, "3");
};

tests["resource chart navigation follows the chosen rank and stops on a stale read"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { hostPanel } = await import("../../ui/js/views/host.js");
  const cpus = [0, 1].map(rank => ({ ...descriptor, rank, id: String(rank + 1).repeat(64), family: "measurement",
    name: "host_cpu", kind: "sample", source: "host", version: 1, units: null }));
  const item = { ...page.items[0], ordinal: "0", value: {
    origin: "linux", host_id: 1, observed_ns: 2000000000, busy_fraction: .4, elapsed_ns: 1000000000 } };
  const stops = [], selected = [];
  const ctx = { current: () => true, onTeardown: stop => stops.push(stop), place: {},
    inspect: { current: () => ({}), watch: () => () => {}, choose(action, point) { selected.push(point.rank); } } };
  const panel = hostPanel("trial", ctx, async path => {
    const cpu = cpus.find(d => path.includes(d.id));
    return cpu ? { ...page, id: cpu.id, descriptor: cpu, rank: cpu.rank, items: [item] } : { ...catalog, items: cpus };
  });
  panel.element.open = true;
  await panel.refresh();
  const select = panel.element.querySelector(".host-scope select");
  const move = () => panel.element.querySelector(".grid-plot").listeners.keydown[0]({
    key: "ArrowRight", preventDefault() {}, stopPropagation() {},
  });
  move();
  select.value = select.children[1].textContent;
  select.listeners.change[0]();
  move();
  panel.stale();
  move();
  assert.deepEqual(selected, [0, 1]);
  assert.equal(select.disabled, true);
  stops.forEach(stop => stop());
};

tests["a fractional chart release pins the same attachment that was previewed"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { trainingPlots } = await import("../../ui/js/views/training-plots.js");
  const points = ["0", "91", "92", "320"].map(step => ({ run: "run", generation, rank: 0, sample: { step, attempt: "7" } }));
  const chosen = [];
  const view = trainingPlots([{ key: "cpu", rank: 0, attempt: "7", metric: "logged",
    items: points.map(target => ({ target, step: target.sample.step, value: 10, join: false })) }],
    { current: () => ({}), watch: () => () => {}, hover(p) { chosen.push(p.sample.step); },
      choose(action, p) { chosen.push(p.sample.step); } }, points);
  const plot = view.element.querySelector(".grid-plot");
  plot.clientWidth = 401;
  plot.getBoundingClientRect = () => ({ left: 712.5, width: 401 });
  const event = { clientX: 868.75 };
  plot.listeners.pointermove[0](event);
  for (const up of plot.listeners.pointerup ?? []) up(event);
  plot.listeners.click[0]({ clientX: 868, detail: 1 });
  plot.listeners.click[0]({ clientX: 868, detail: 1 });
  assert.deepEqual(chosen, ["92", "92", "91"]);
  view.close();
};

tests["host sample gaps use verified attachment steps for hover, movement and pin"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { hostPanel } = await import("../../ui/js/views/host.js");
  const cpu = { ...descriptor, id: "2".repeat(64), family: "measurement", name: "host_cpu",
    kind: "sample", source: "host", version: 1, units: null };
  const phase = { ...descriptor, family: "measurement", name: "phase", kind: "span", source: "phases", version: 1, units: null };
  const timing = { ...page, descriptor: phase, items: ["78", "79"].map(step => ({ ...page.items[0], step, ordinal: "0",
    value: { rank: 0, process: 1, operation: Number(step), batch: 1, phase: "pause", start_ns: 1, end_ns: 2 } })) };
  const samples = { ...page, id: cpu.id, descriptor: cpu, items: ["72", "86"].map(step => ({ ...page.items[0], step, ordinal: "0",
    value: { origin: "supplied", host_id: 1, observed_ns: Number(step) * 1e9, busy_fraction: .4, elapsed_ns: 1e9 } })) };
  const stops = [], listeners = new Set();
  let queued, selection = {};
  const inspect = {
    current: () => selection,
    watch(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    choose(action, point) {
      selection = action === "pin" ? { pin: point } : { preview: point };
      for (const fn of listeners) fn(selection);
    },
    hover(point) { queued = point; return () => { queued = null; }; },
  };
  const ctx = { current: () => true, onTeardown: stop => stops.push(stop), place: {}, inspect };
  const panel = hostPanel("trial", ctx, async path => !path.includes("mode=rows") ? { ...catalog, items: [phase, cpu] } :
    path.includes(cpu.id) ? samples : timing);
  assert.ok(panel.element.hasAttribute("open"));
  panel.element.open = true;
  await panel.refresh();
  const plot = panel.element.querySelector(".grid-plot");
  plot.clientWidth = 230;
  plot.getBoundingClientRect = () => ({ left: 0, width: 230 });
  const move = step => plot.listeners.pointermove[0]({ clientX: 64 + (step - 72) * 10 + 5 });
  move(72);
  assert.equal(queued.sample.step, "72");
  move(74);
  assert.equal(queued, null);
  move(78);
  assert.equal(queued.sample.step, "78");
  inspect.choose("preview", queued);
  const key = key => plot.listeners.keydown[0]({ key, preventDefault() {}, stopPropagation() {} });
  key("ArrowRight");
  key("Enter");
  assert.equal(selection.pin.sample.step, "79");
  move(74);
  assert.equal(selection.pin.sample.step, "79");
  stops.forEach(stop => stop());
};

tests["an oversized training trace keeps the exact table path without drawing over budget"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { trainingPlots } = await import("../../ui/js/views/training-plots.js");
  const points = Array.from({length:1025}, (_, i) => ({ run: "run", generation, rank: 0, sample: { step: String(i), attempt: "7" } }));
  const view = trainingPlots([{ key: "cpu", rank: 0, attempt: "7", metric: "logged", label: "CPU",
    items: points.map(target => ({ target, step: target.sample.step, value: 10, join: false })) }],
    { current: () => ({}), watch: () => () => {} }, points);
  assert.equal(view.element.querySelectorAll(".grid-dot").length, 0);
  view.close();
};

tests["step timing traces separate clocks and do not assign a delayed interval to its observed step"] = async () => {
  const { hostTraces } = await import("../../ui/js/logic/host-view.js");
  const span = { rank: 0, attempt: "7", attachments: ["16"], process: "1",
    observed_step: "14", phase: "step", elapsed_ms: 8.125 };
  const traces = hostTraces("trial", generation, [], false,
    [span, { ...span, process: "2" }, { ...span, phase: "save" },
      { ...span, attachments: ["4", "8"] }, { ...span, attachments: ["18"], elapsed_ms: null }]);
  assert.deepEqual(traces.map(trace => trace.items.map(i => [i.step, i.value])), [
    [["16", 8.125], ["18", null]], [["16", 8.125]],
  ]);
};

tests["compact speed readings keep elapsed time between attempts and exclude incomplete counts"] = async () => {
  const { elapsedRates } = await import("../../ui/js/logic/work-rates.js");
  const steps = [
    { start: 0n, end: 1000000000n, counts: new Map([["Valid tokens", 800n],["Attempted updates",1n]]) },
    { start: 3000000000n, end: 4000000000n, counts: new Map([["Valid tokens", 200n],["Attempted updates",1n]]) },
  ];
  assert.deepEqual(elapsedRates(steps), { tokens: 250, attempts: .5 });
  steps[0].counts.delete("Valid tokens");
  assert.deepEqual(elapsedRates(steps), { tokens: null, attempts: .5 });
  assert.equal(elapsedRates([]), null);
};

tests["phase-only runs keep parallel ranks and timings distinct without inferring whole steps"] = async () => {
  const { hostTraces } = await import("../../ui/js/logic/host-view.js");
  const s = { rank: 0, attempt: "8", attachments: ["14"], process: "2", observed_step: "14", phase: "wait", elapsed_ms: 10 };
  const traces = hostTraces("trial", generation, [], false, [s, { ...s, rank: 1, elapsed_ms: 20 }, { ...s, phase: "backward", elapsed_ms: 1 }]);
  assert.deepEqual(traces.map(t => [t.rank, t.items[0].value]), [[0, 10], [1, 20], [0, 1]]);
};

tests["host highlights use only an unambiguous latest reading and never carry over a missed sample"] = async () => {
  const { hostTraces, hostHighlights } = await import("../../ui/js/logic/host-view.js");
  const s = { rank: 0, attempt: "7", attachments: ["3"], origin: "linux", name: "host_cpu", host: "1", cpu_percent: 0 };
  const read = samples => hostHighlights(hostTraces("trial", generation, samples, false));
  assert.equal(read([s])[0].step, "3");
  assert.equal(read([s])[0].value, "0");
  assert.deepEqual(read([s, { ...s, attachments: ["4"], cpu_percent: undefined, reason: "late" }]), []);
  assert.deepEqual(read([s, { ...s, host: "2" }]), []);
};

tests["an incompatible pin distinguishes the last visible resource value from a synchronized step"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { trainingPlots } = await import("../../ui/js/views/training-plots.js");
  const point = { run: "run", generation, rank: 0, history: "resolved", sample: { step: "191", attempt: "7" } };
  const trace = { key: "cpu", rank: 0, attempt: "7", metric: "logged",
    items: [{ target: point, step: "191", value: 10, text: "10 %", join: false }] };
  let state = {};
  let update;
  const view = trainingPlots([trace], { current: () => state, watch(fn) { update = fn; return () => {}; } }, [point], {}, undefined, true);
  const label = view.element.querySelector(".grid-value");
  const latest = label.textContent;
  state = { pin: { ...point, history: "historical", sample: { step: "96", attempt: "7" } } };
  update();
  assert.notEqual(label.textContent, latest);
  assert.equal(view.element.querySelector(".grid-guide"), null);
  state = { pin: point };
  update();
  assert.ok(view.element.querySelector(".grid-guide"));
  view.close();
};
