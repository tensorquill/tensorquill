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
