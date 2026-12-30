import { onOpenPage, runAnswers } from "./open-page.mjs";
import assert from "node:assert/strict";
import * as L from "../../ui/js/logic.js";

const generation = "a".repeat(32);
const scalar = {
  id: "0".repeat(64), family: "scalar", source: "record", name: "loss", entity: null,
  kind: "scalar", reader: "record", rank: 0, attempt: "7", attachment: "scalar", status: "available",
  units: null, reduction: null, count: 2, complete: true, omitted: 0,
  first: { step: "7", seq: "0", ordinal: null }, last: { step: "7", seq: "256", ordinal: null },
};
const result = (items, more = {}) => ({ generation, scan_complete: true, scan_in_progress: false,
  items, missing_ranges: [], missing_omitted: 0, next_page_token: null, ...more });

export const tests = {
  "catalog retains distinct sources, units, entity, hidden labels and request scope"() {
    const custom = { ...scalar, family: "measurement", entity: "encoder", units: "ms", source: "eval", reduction: "mean" };
    const request = { family: "request", rank: null, attempt: null, name: "router", source: "manifest",
      reader: "manifest", reason: "missing_reader", status: "unavailable", count: 0 };
    const hits = [scalar, { ...scalar, family: "backward", attachment: "training" }, custom,
      { ...custom, units: "s" }, { ...custom, name: null, label_omitted: true }, request]
      .map((item, i) => ({ ...item, id: String(i).repeat(64) }));
    const page = L.catalogPage(result(hits));
    const entries = page.groups.flatMap((group) => group.entries);
    assert.deepEqual(entries.map((entry) => entry.item.id), hits.map((item) => item.id));
    assert.equal(new Set(entries.map((entry) => entry.description)).size, hits.length);
    assert.equal(entries[0].direction, null);
    assert.equal(entries[5].readable, false);
    assert.equal(entries[5].item.reason, "missing_reader");
    assert.equal(L.catalogPage(result([])).state, "empty");
    assert.equal(L.catalogPage(result([], { scan_complete: false, missing_omitted: 1 })).state, "partial");
    assert.equal(L.catalogPage(result([], { scan_complete: false, scan_in_progress: true })).state, "scanning");
  },
  async "measurement reads preserve signed decimal limits, cancellation, busy advice and private errors"() {
    const { read } = await import("../../ui/js/api.js");
    const previous = globalThis.fetch;
    const path = "./v1/runs/test/measurements?rank=0";
    const abort = new AbortController();
    let active;
    try {
      globalThis.fetch = async (_, options) => {
        active = options.signal;
        return new Response('{"omitted":18446744073709551615,"ordinal":9223372036854775807,"zero":0}');
      };
      const value = await read(path, { signal: abort.signal });
      assert.equal(value.omitted, "18446744073709551615");
      assert.equal(value.ordinal, "9223372036854775807");
      assert.equal(value.zero, 0);
      abort.abort();
      assert(active.aborted);
      globalThis.fetch = async () => new Response('{"error":{"code":"busy","message":"private"}}',
        { status: 503, headers: { "Retry-After": "9" } });
      await assert.rejects(read(path), (error) => error.retryAfter === 9000 && !error.message.includes("private"));
    } finally {
      globalThis.fetch = previous;
    }
  },
  "sample table separates repeats by sequence and ordinal at both integer boundaries"() {
    const low = "-9223372036854775808", high = "9223372036854775807";
    const item = { ...scalar, attempt: low };
    const sample = (step, seq, ordinal, value) => ({ step, seq, ordinal, attempt: low, status: "available", value });
    const a = sample(low, null, "0", 0);
    const b = sample(high, "9007199254740992", "2", "inf");
    const c = sample(high, "9007199254740993", "2", "9223372036854775807");
    const d = sample(high, "9007199254740993", "10", null);
    const rows = L.sampleRows([d, c, b, a]);
    assert.deepEqual(rows.map((row) => row.sample), [a, b, c, d]);
    assert.deepEqual(rows.slice(0, 3).map((row) => row.value), ["0", "inf", high]);
    assert.notEqual(rows[3].value, "0");
    assert.equal(new Set(rows.map((row) => row.key)).size, 4);
    const selection = L.sampleQuery(item, generation, low, c);
    assert.equal(selection.seq, c.seq);
    assert.equal(selection.attempt, low);
    assert.equal(selection.ordinal, "2");
    assert.equal(selection.step, high);
    assert(!("to_step" in selection));
    assert(!("seq" in L.sampleQuery(item, generation, null, a)));
    assert(!("attempt" in L.sampleQuery(item, generation, null, a)));
    assert.equal(L.sampleQuery(item, generation, null, a).ordinal, "0");
  },
  async "discovery advances empty windows, ignores superseded A-B-A results and recovers a late key"() {
    const { metricReader } = await import("../../ui/js/catalog-data.js");
    const pending = [];
    const reader = metricReader("example", (path, { signal }) => new Promise((resolve, reject) =>
      pending.push({ url: new URL(path, "http://localhost"), signal, resolve, reject })));
    const search = { limit: 100, q: "loss" };
    const a = reader.load(search);
    const b = reader.load({ ...search, q: "eval" });
    const now = reader.load(search);
    assert(pending[0].signal.aborted && pending[1].signal.aborted);
    const token = "f".repeat(72);
    pending[2].resolve(result([], { scan_complete: false, scan_in_progress: true, next_page_token: token }));
    await Promise.resolve();
    assert.equal(pending[3].url.searchParams.get("page_token"), token);
    assert.equal(pending[3].url.searchParams.get("q"), "loss");
    pending[3].resolve(result([scalar], { next_page_token: "d".repeat(72) }));
    const shown = await now;
    assert.equal(shown.items[0].count, 2);
    pending[1].reject(new Error("late"));
    pending[0].resolve(result([]));
    assert.equal(await a, undefined);
    assert.equal(await b, undefined);
    const next = reader.load({ ...search, page_token: shown.next_page_token });
    pending[4].reject({ status: 409 });
    await Promise.resolve();
    assert(!pending[5].url.searchParams.has("page_token"));
    assert.equal(pending[5].url.searchParams.get("q"), "loss");
    pending[5].resolve(result([{ ...scalar, name: "a/loss" }, scalar], { generation: "b".repeat(32) }));
    const fresh = await next;
    assert.equal(fresh.items[0].name, "a/loss");
    assert.equal(fresh.restarted, true);
    const leaving = reader.load(search);
    reader.cancel();
    pending[6].resolve(result([scalar]));
    assert.equal(await leaving, undefined);
  },
  async "exact sample must match its descriptor, generation, scope and repeat across scan continuations"() {
    const { metricReader } = await import("../../ui/js/catalog-data.js");
    const sample = { ...scalar.first, attempt: "7", value: 0, status: "available", precision: "float64" };
    const query = L.sampleQuery(scalar, generation, null, sample);
    const token = "9".repeat(72);
    const reply = { ...query, history: "resolved", resolution: "exact", descriptor: scalar, complete: true,
      next_page_token: null, items: [sample], status: "available" };
    const reader = metricReader("run", async (url) => url.endsWith(token) ? reply :
      { ...reply, complete: false, items: [], next_page_token: token, status: "scanning" });
    assert.deepEqual((await reader.load(query)).items, [sample]);
    for (const change of [{ id: "8".repeat(64) }, { generation: "f".repeat(32) }, { rank: 1 },
      { descriptor: { ...scalar, id: "1".repeat(64) } }, { history: "historical" }, { items: [{ ...sample, seq: "1" }] },
      { items: [{ ...sample, attempt: "8" }] }, { items: [{ ...sample, ordinal: "0" }] }]) {
      const stale = metricReader("run", async () => ({ ...reply, ...change }));
      await assert.rejects(stale.load(query));
    }
    const ambiguous = metricReader("run", async () => ({ ...reply, status: "ambiguous", items: [], complete: false }));
    assert.equal((await ambiguous.load(query)).status, "ambiguous");
  },
  "catalog filters preserve numeric scope and reject imprecise or unsafe queries"() {
    assert.equal(L.metricSearch("eval/", "", "").q, "eval/");
    const query = L.metricSearch("eval/alpha", "0", "-9223372036854775808");
    assert.deepEqual(query, { limit: 100, q: "eval/alpha", rank: "0", attempt: "-9223372036854775808" });
    assert.deepEqual(L.metricSearch("", "", ""), { limit: 100 });
    for (const args of [["", "", "3"], ["", "1e1", ""], ["", "100000", ""], ["", "1", "9223372036854775808"],
      ["x".repeat(161), "", ""], ["<span>", "", ""], ["/private/path", "", ""]]) {
      assert(L.metricSearch(...args).error);
    }
    for (const name of ["<b>loss</b>", "score\u202e", "../out", "https://example.invalid"]) {
      assert(!L.metricEntry({ ...scalar, name }).description.includes(name));
    }
  },
  "Curves discovers lazily and pins the chosen repeat across page and generation changes": onOpenPage(async (page) => {
    const run = "catalog-run";
    const answer = runAnswers(run);
    let revision = generation;
    const point = { ...scalar.first, attempt: scalar.attempt, value: 0, status: "available", precision: "float64" };
    let rows = [point, { ...point, seq: "256", value: 32 }];
    const paths = page.serve((path) => {
      if (!path.includes("/measurements")) return answer(path);
      const params = new URL(path, "http://localhost").searchParams;
      const mode = params.get("mode");
      if (!mode) return result(params.has("q") ? [] : [scalar], { generation: revision });
      const seq = params.get("seq");
      const items = mode === "point" ? rows.filter((row) => row.seq === seq) : rows;
      return { generation: revision, id: scalar.id, mode, rank: 0, descriptor: scalar, items, actual: { from_step: "7", to_step: "8" },
        status: "available", resolution: "exact", history: "resolved", complete: true, omitted: 0, projection_omitted: 0 };
    });
    const { main, shell } = await page.open({ view: "run", run }, { polls: false });
    await new Promise(setImmediate);
    assert.deepEqual(paths.filter(path => path.includes("/measurements")).sort(), ["backward", "training"].map(
      family => "./v1/runs/" + run + "/measurements?rank=0&attempt=1&q=" + family + "&limit=100"));
    await shell.show({ view: "curves", run });
    assert(main.querySelector(".catalog"));
    await page.until(() => main.querySelector(".metric-key"), () => "no scoped measurement");
    assert(!paths.some((path) => path.includes("/measurements/read")));
    await main.querySelector(".metric-key").listeners.click[0]();
    const pins = main.querySelectorAll(".sample-pin");
    assert.equal(pins[1].getAttribute("data-seq"), "256");
    const table = main.querySelector(".sample-scroll");
    table.scrollTop = 1000;
    pins[1].focus();
    await pins[1].listeners.click[0]();
    assert.equal(main.querySelector(".sample-scroll").scrollTop, 1000);
    assert.equal(document.activeElement, main.querySelector(".sample-pin[aria-current]"));
    assert(paths.some((path) => path.includes("mode=point") && path.includes("seq=256")));
    assert.equal(main.querySelector(".sample-pin[aria-current]").getAttribute("data-seq"), "256");
    const initialScroll = window.scrollTo;
    const initialY = window.scrollY;
    window.scrollY = 735;
    window.scrollTo = (x, y) => { window.scrollY = Math.min(y, main.querySelector(".sample-scroll") ? 900 : 96); };
    try {
      await shell.show({ view: "model", run });
      await shell.show({ view: "curves", run });
      await page.until(() => main.querySelector(".metric-selection"), () => "missing pin");
      assert(main.querySelector(".sample-pin[aria-current]"));
      assert.equal(main.querySelector(".sample-scroll").scrollTop, 1000);
      assert.equal(document.activeElement, main.querySelector(".sample-pin[aria-current]"));
      assert.equal(window.scrollY, 735);
    } finally {
      window.scrollTo = initialScroll;
      window.scrollY = initialY;
    }
    revision = "b".repeat(32);
    await shell.refresh();
    await page.until(() => main.querySelector(".metric-history"), () => "pin was not marked as historical");
    assert.equal(main.querySelector(".metric-history").getAttribute("data-seq"), "256");
    assert(!main.querySelector(".sample-pin[aria-current]"));
    assert(main.querySelector(".sample-previous"));
    assert(main.querySelector(".sample-scroll"));
    assert.equal(document.activeElement, main.querySelector(".sample-current"));
    await main.querySelector(".sample-current").listeners.click[0]();
    const current = paths.filter((path) => path.includes("/measurements/read")).at(-1);
    assert(current.includes("generation=" + revision) && current.includes(scalar.id) && !current.includes("page_token"));
    assert(main.querySelector(".metric-history"));
    assert(!main.querySelector(".sample-previous"));
    assert.equal(document.activeElement, main.querySelector(".sample-pin"));
    const gap = { ...point, status: "unreadable", reason: "refused" };
    for (const [n, entries] of [[1, [gap, rows[1]]], [2, [gap]], [3, []]]) {
      rows = entries;
      revision = String(n).repeat(32);
      await shell.refresh();
      await page.until(() => main.querySelector(".sample-current"), () => "missing reread");
      const current = main.querySelector(".sample-current");
      current.focus();
      await current.listeners.click[0]();
      const available = Array.from(main.querySelectorAll(".sample-pin")).find((pin) => !pin.hasAttribute("disabled"));
      assert.equal(document.activeElement, available || main.querySelector(".sample-table h3"));
    }
  }),
  "entity and rank pickers retain exact history filters through a late insertion and an unloaded rank": onOpenPage(async (page) => {
    const run = "catalog-scope";
    const answer = runAnswers(run);
    let failPage = false;
    const row = { ...scalar, rank: 1832, attempt: "-9223372036854775808", entity: "decoder" };
    const paths = page.serve((path) => {
      if (failPage && path.includes("/ranks?") && path.includes("page_token")) return { status: 503, body: {} };
      if (path.includes("/ranks?")) return path.includes("page_token") ? { run_id: run, ranks: [{ rank: 1832 }] } :
        { run_id: run, ranks: [{ rank: 0 }], next_page_token: "ab" };
      if (path.includes("/measurements")) return result([row]);
      return answer(path);
    });
    const { main, shell } = await page.open({ view: "curves", run }, { polls: false });
    await page.until(() => main.querySelector(".metric-key"), () => "picker not ready");
    assert.equal(main.querySelector(".entity-options option")?.getAttribute("value"), "decoder");
    const rank = main.querySelector(".rank-filter input");
    await rank.listeners.focus[0]();
    assert(paths.some((path) => path.endsWith("/ranks?limit=100")));
    const moreRanks = main.querySelectorAll(".rank-pages button")[1];
    moreRanks.focus();
    await moreRanks.listeners.click[0]();
    assert.equal(document.activeElement.getAttribute("id"), "suggestions-prev");
    assert.equal(main.querySelector(".rank-options option").getAttribute("value"), "1832");
    await main.querySelector(".rank-pages button").listeners.click[0]();
    failPage = true;
    await main.querySelectorAll(".rank-pages button")[1].listeners.click[0]();
    failPage = false;
    const retry = main.querySelector(".rank-pages button");
    retry.focus();
    await retry.listeners.click[0]();
    assert.equal(main.querySelector(".rank-options option").getAttribute("value"), "1832");
    assert.equal(document.activeElement.getAttribute("id"), "suggestions-prev");
    rank.value = "1832";
    main.querySelector(".attempt-filter input").value = row.attempt;
    main.querySelector(".entity-filter input").value = "decoder";
    await main.querySelector(".metric-submit").listeners.click[0]();
    assert(paths.some((path) => path.endsWith("limit=100&q=decoder&rank=1832&attempt=-9223372036854775808")));
    const group = main.querySelector(".metric-list details");
    group.open = false;
    rank.focus();
    await shell.refresh();
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(main.querySelector(".metric-list details").open, false);
    assert(main.querySelector(".metric-list details") === group);
    assert.equal(document.activeElement, rank);
  }),
  "busy catalog keeps dated previous evidence and retries the same search only while visible": onOpenPage(async (page) => {
    const run = "catalog-down";
    const answer = runAnswers(run);
    const hold = page.hold();
    let busy = false;
    const paths = page.serve((path) => {
      if (!path.includes("/measurements")) return answer(path);
      if (busy) return { status: 503, body: { error: { code: "busy" } } };
      return result([path.includes("q=encoder") ? { ...scalar, id: "3".repeat(64) } : scalar]);
    });
    const { main, shell } = await page.open({ view: "curves", run }, { polls: false });
    await page.until(() => main.querySelector(".metric-key"), () => "missing initial results");
    busy = true;
    main.querySelector(".entity-filter input").value = "encoder";
    await main.querySelector(".metric-submit").listeners.click[0]();
    assert(main.querySelector(".metric-stale"));
    assert.equal(main.querySelector(".metric-key").getAttribute("data-id"), scalar.id);
    assert(hold.waits());
    await shell.refresh();
    assert.equal(paths.filter((path) => path.includes("/measurements")).length, 2);
    busy = false;
    await hold.fire();
    assert(!main.querySelector(".metric-stale"));
    assert.equal(main.querySelector(".metric-key").getAttribute("data-id"), "3".repeat(64));
    document.visibilityState = "hidden";
    try {
      await shell.refresh();
      assert.equal(paths.filter((path) => path.includes("/measurements")).length, 3);
    } finally {
      document.visibilityState = "visible";
    }
  }),
  async "a partial or crossed measurement reply cannot prove absence or select another scope"() {
    const { metricReader } = await import("../../ui/js/catalog-data.js");
    const query = { limit: 100, rank: "0", attempt: "7" };
    for (const page of [result([{ ...scalar, rank: 1 }]), result([{ ...scalar, attempt: "8" }]),
      result([], { generation: null }), result([], { items: null }), result([], { scan_complete: true, missing_omitted: 1 })]) {
      await assert.rejects(metricReader("r", async () => page).load(query));
    }
    const gaps = result([], { scan_complete: false, missing_ranges: [{ domain: "attempts", rank: 0,
      reason: "unreadable", fallback: "numeric" }] });
    assert.equal(L.catalogPage(await metricReader("r", async () => gaps).load(query)).state, "partial");
    assert.notEqual(L.gapText(gaps.missing_ranges[0]), L.gapText({ domain: "manifest", reason: "unreadable", rank: 0 }));
    assert.equal(L.catalogRetry({ status: 503, retryAfter: 19000 }, 0, 0), 19000);
    assert.equal(L.catalogRetry({ status: 401 }, 0, 0), null);
    assert.equal(L.catalogRetry({ status: 503 }, 9, 1), 60000);
  },
  "same key retains distinct populations, shapes, dimensions and source clocks"() {
    const base = { ...scalar, family: "measurement", units: "%", reduction: "mean", direction: "higher", cadence: "flush" };
    const variants = [{}, { population: "active" }, { shape: [2, 2] }, { dimensions: { shard: 4 } }, { version: 2 }, { attachment: "training" }];
    assert.equal(new Set(variants.map((fields) => L.metricEntry({ ...base, ...fields }).description)).size, variants.length);
    const sample = { ...base.first, attempt: base.attempt, value: 0, status: "available" };
    const delayed = { ...sample, observed_ns: "9223372036854775807" };
    const sameTime = { ...sample, observed_ns: "0" };
    const summary = (item) => L.sampleSelection({ status: "available", complete: true,
      items: [item], descriptor: base }, item, 1000);
    assert.notEqual(summary(delayed).text, summary(sameTime).text);
    assert.equal(L.metricEntry(base).direction, "higher");
  },
  "catalog markers and eligibility belong to the applied request and exact snapshot"() {
    const selected = { id: scalar.id, rank: 0, generation, pages: ["old"], history: null, at: 1000 };
    const pin = { available: true, id: scalar.id, generation, sample: { ...scalar.first, attempt: scalar.attempt } };
    const query = { limit: 100, q: "loss" };
    const state = { selected, pin, query };
    const live = L.catalogAccess(state, generation, query);
    assert.equal(live.selected, scalar.id);
    assert.equal(live.marker, "7_7_0_");
    assert.equal(live.locked, false);
    for (const draft of [{ ...query, q: "other" }, { ...query, rank: "0" }, { error: "invalid" }]) {
      assert.equal(L.catalogAccess(state, generation, draft).locked, true);
      assert.equal(L.catalogAccess(state, generation, query, draft).locked, true);
    }
    const next = L.catalogAccess(state, "c".repeat(32), query);
    assert.equal(next.marker, null);
    assert.equal(next.selected, null);
    assert(next.previous && next.historical);
    assert.equal(L.catalogAccess({ ...state, pin: { ...pin, id: "f".repeat(64) } }, generation, query).marker, null);
  },
  "a rejected inspection retains the exact prior table and a route to current evidence": onOpenPage(async (page) => {
    const run = "catalog-conflict";
    const answer = runAnswers(run);
    const point = { ...scalar.first, attempt: "7", value: 3, status: "available" };
    let next = false;
    const paths = page.serve((path) => {
      if (!path.includes("/measurements")) return answer(path);
      if (!path.includes("/read")) return next ? result([{ ...scalar, id: "d".repeat(64), attempt: "8" }],
        { generation: "b".repeat(32) }) : result([scalar]);
      if (next || path.includes("mode=point")) {
        next = true;
        return { status: 409, body: { error: { code: "view_changed" } } };
      }
      return { generation, id: scalar.id, mode: "rows", rank: 0, descriptor: scalar, items: [point],
        status: "available", resolution: "exact", history: "resolved", complete: true, next_page_token: "d".repeat(72) };
    });
    const { main, shell } = await page.open({ view: "curves", run }, { polls: false });
    await page.until(() => main.querySelector(".metric-key"), () => "no measurement");
    await main.querySelector(".metric-key").listeners.click[0]();
    await main.querySelector(".sample-pin").listeners.click[0]();
    assert(main.querySelector(".sample-previous"));
    assert(main.querySelector(".sample-conflict"));
    assert(!main.querySelector(".metric-key[aria-current]"));
    await main.querySelector(".sample-current").listeners.click[0]();
    assert(main.querySelector(".sample-conflict"));
    assert(!paths.some((path) => path.includes("id=" + "d".repeat(64))));
    await shell.refresh();
    assert(main.querySelector(".sample-conflict"));
  }),
  "dismissing a pin cancels its replacement and retry without cancelling a search": onOpenPage(async (page) => {
    const run = "catalog-dismiss";
    const answer = runAnswers(run);
    const rows = [scalar.first, scalar.last].map((position) => ({ ...position, attempt: "7", value: 0, status: "available" }));
    let blocked = false;
    const paths = page.serve((path) => {
      if (!path.includes("/measurements")) return answer(path);
      const params = new URL(path, "http://localhost").searchParams;
      if (!params.get("mode")) return result([scalar]);
      const point = params.get("mode") === "point";
      if (blocked && point) return { status: 503, body: { error: { code: "busy" } } };
      return { generation, id: scalar.id, mode: params.get("mode"), rank: 0, descriptor: scalar,
        items: point ? rows.filter((r) => r.seq === params.get("seq")) : rows,
        status: "available", resolution: "exact", history: "resolved", complete: true };
    });
    const hold = page.hold();
    const { main } = await page.open({ view: "curves", run }, { polls: false });
    await page.until(() => main.querySelector(".metric-key"), () => "no measurement");
    await main.querySelector(".metric-key").listeners.click[0]();
    const pin = (i) => main.querySelectorAll(".sample-pin")[i].listeners.click[0]();
    const dismiss = () => main.querySelector(".metric-picked button").listeners.click[0]();
    for (const delayed of [false, true]) {
      await pin(0);
      blocked = delayed;
      const pending = pin(1);
      if (delayed) await pending;
      dismiss();
      blocked = false;
      await pending;
      await hold.fire();
      assert(!main.querySelector(".metric-selection"));
      assert(!main.querySelector(".sample-pin[aria-current]"));
    }
    assert.equal(paths.filter((path) => path.includes("seq=256")).length, 2);
    await pin(0);
    main.querySelector(".entity-filter input").value = "loss";
    const submitting = main.querySelector(".metric-submit").listeners.click[0]();
    dismiss();
    await submitting;
    assert.equal(main.querySelector(".metric-applied").getAttribute("data-filtered"), "true");
  }),
  async "the grid receives the active descriptor page after next previous and a generation restart"() {
    const { metricCatalog } = await import("../../ui/js/views/catalog.js");
    const { gridPage } = await import("../../ui/js/logic/grid.js");
    const token = "a".repeat(72);
    const handlers = [], calls = [], pages = [];
    const ctx = { place: {}, current: () => true, redraw: fn => fn(), onTeardown: fn => handlers.push(fn),
      inspect: { current: () => ({}), watch() {} } };
    let restart = false;
    const catalog = metricCatalog("run", ctx, (page, query) => {
      const { groups } = gridPage(page, query);
      pages.push([query.page_token, groups[0].outside.some(slot => slot.key === "loss")]);
    }, async path => {
      const cursor = new URL(path, "http://localhost").searchParams.get("page_token");
      calls.push(cursor);
      if (restart && cursor) throw Object.assign(new Error(), { status: 409 });
      return result([scalar], { next_page_token: cursor || restart ? null : token });
    });
    const move = index => catalog.element.querySelectorAll(".metric-pages button")[index].listeners.click[0]();
    try {
      await catalog.refresh();
      await move(1);
      await catalog.refresh();
      await move(0);
      restart = true;
      await move(1);
      assert.deepEqual(calls, [null, token, token, null, token, null]);
      assert.deepEqual(pages, [[undefined, true], [token, true], [token, true], [undefined, true], [undefined, false]]);
      assert.deepEqual(ctx.place.catalog.pages, []);
    } finally {
      handlers.forEach(fn => fn());
    }
  },
  "previous results cannot supersede a busy or invalid draft while refreshing": onOpenPage(async (page) => {
    const run = "catalog-draft";
    const answer = runAnswers(run);
    const hold = page.hold();
    let busy = true;
    const paths = page.serve((path) => {
      if (!path.includes("/measurements")) return answer(path);
      if (path.includes("q=next")) return busy ? { status: 503, body: { error: { code: "busy" } } }
        : result([{ ...scalar, id: "7".repeat(64) }]);
      return result([scalar], { next_page_token: "a".repeat(72) });
    });
    const { main, shell } = await page.open({ view: "curves", run }, { polls: false });
    await page.until(() => main.querySelector(".metric-key"), () => "no measurement");
    const draft = main.querySelector(".entity-filter input");
    const submit = () => main.querySelector(".metric-submit").listeners.click[0]();
    const key = main.querySelector(".metric-key");
    const more = main.querySelectorAll(".metric-pages button")[1];
    for (const q of ["<invalid>", "next"]) {
      draft.value = q;
      await submit();
      const n = paths.filter((path) => path.includes("/measurements")).length;
      await more.listeners.click[0]();
      await key.listeners.click[0]();
      await shell.refresh();
      assert.equal(paths.filter((path) => path.includes("/measurements")).length, n);
      assert(main.querySelector(".metric-draft"));
    }
    busy = false;
    await hold.fire();
    assert.equal(main.querySelector(".metric-key").getAttribute("data-id"), "7".repeat(64));
    assert(!main.querySelector(".metric-draft"));
  }),
  "chooser, detail and pin qualify the same source beyond its visible name"() {
    const sample = { ...scalar.first, attempt: scalar.attempt, value: 0, status: "available" };
    const score = { ...scalar, name: "eval/نتيجة", source: "قياس", units: "ms", entity: "طبقة" };
    const changes = [{}, { family: "backward" }, { attachment: "training" }, { population: "rank" },
      { population: "job" }, { population: "device" }, { population: "shared" },
      { reduction: "sum" }, { axes: ["input", "output"] }, { axes: ["output", "input"] },
      { dimensions: { shard: 0 } }, { cadence: "flush" }, { id: "9".repeat(64) }, { units: "s" },
      { phase: "forward", process: 0 }, { phase: "backward", process: 0 }, { phase: "backward", process: 1 },
      { origin: "linux" }, { mount_slot: 1 }, { mount_slot: 2 }, { group: [0, 1] }, { group: [0, 2] }];
    const projections = [
      (item) => L.metricEntry(item).identity,
      (item) => L.metricDetails(L.metricEntry(item)),
      (item) => L.sampleSelection({ descriptor: item, items: [sample], status: "available" }, sample, 1000).text,
    ];
    for (const show of projections) {
      const readings = changes.map((patch) => show({ ...score, ...patch }));
      assert.equal(new Set(readings).size, changes.length);
      assert(readings[0].includes("\u2068" + score.source + "\u2069"));
      const privateIds = { launch: "private", host_id: 123, process_id: 42, device_id: 43, mount_id: 44, user_id: 45 };
      assert.equal(show({ ...score, ...privateIds }), readings[0]);
      assert.equal(show({ ...score, dimensions: privateIds }), readings[0]);
      const redacted = { ...score, label_omitted: true, name: null };
      assert.notEqual(show(redacted), show({ ...redacted, id: "a".repeat(64) }));
    }
  },
  "bounded gap records remain inspectable and keep each omission scope separate"() {
    const refusal = { ...scalar, status: "unreadable", reason: "refused", family: "router", complete: false, omitted: 4 };
    const missing = { ...refusal, rank: null, reader: "manifest", status: "unavailable", reason: "missing_reader" };
    assert(L.metricEntry(refusal).readable);
    assert(!L.metricEntry(missing).readable);
    const scope = (patch) => L.metricEntry({ ...refusal, ...patch }).support;
    assert.notEqual(scope({}), scope({ first: { ...scalar.first, step: "6" } }));
    assert.notEqual(scope({}), scope({ last: { ...scalar.last, seq: "300" } }));
    assert.notEqual(scope({}), scope({ count: 3 }));
    for (const [first, last] of [
      [{ step: "3", seq: "1" }, { step: "7", seq: "2" }],
      [{ step: "3", ordinal: "4" }, { step: "7", ordinal: "0" }],
    ]) {
      const bounds = scope({ first, last });
      for (const point of [first, last]) {
        const pin = L.sampleSelection({ descriptor: scalar, status: "available", complete: true, items: [point] }, point, 1000);
        assert(bounds.includes(pin.position));
      }
    }
    const record = { attempt: "7", step: "10", status: "available", ordinal: "2", value: 0 };
    const recorded = (omitted) => L.sampleRows([{ ...record, omitted }])[0].context;
    const page = (omitted) => L.sampleNotice({ status: "available", complete: true, omitted }, 1);
    const detail = (omitted) => L.metricDetails(L.metricEntry({ ...refusal, omitted }));
    for (const show of [(n) => scope({ omitted: n }), recorded, page, detail]) {
      assert.equal(new Set([null, 0, 4].map(show)).size, 3);
    }
    assert.notEqual(recorded(4), page(4));
    const pin = (omitted) => L.sampleSelection({ status: "available", items: [{ ...record, omitted }],
      descriptor: scalar, complete: true, omitted: 0 }, record, 1000).text;
    assert.notEqual(pin(4), pin(0));
    assert.equal(L.sampleRows([{ ...record, status: "unreadable" }])[0].canPin, false);
  },
  "a signed 4300-digit exact integer has the same bounded disclosure in its row and pin"() {
    for (const value of ["9".repeat(4300), "-" + "8".repeat(4300)]) {
      const record = { ...scalar.first, attempt: scalar.attempt, value, status: "available", precision: "int" };
      const row = L.sampleRows([record])[0];
      assert.equal(row.value.length, 160);
      assert(row.value.startsWith(value.slice(0, 159)));
      assert.equal(row.expansion, value);
      const pin = L.sampleSelection({ descriptor: scalar, items: [record], complete: true, status: "available" }, record, 1000);
      assert.equal(pin.expansion, value);
      assert.equal(pin.value, row.value);
    }
    const short = "7".repeat(160);
    const row = L.sampleRows([{ ...scalar.first, value: short, status: "available" }])[0];
    assert.equal(row.value, short);
    assert.equal(row.expansion, null);
  },
};

tests["a discovery observer ignores superseded responses and preserves the queue's live cancellation signal"] = async () => {
  const { metricReader, observeGeneration } = await import("../../ui/js/catalog-data.js");
  for (const cancel of ["owner", "queue", "reader"]) {
    for (const conflict of [true, false]) {
      const owner = new AbortController();
      const reply = Promise.withResolvers();
      const request = () => reply.promise;
      request.generation = new AbortController();
      const observed = [];
      const reader = metricReader("run", observeGeneration(request, id => observed.push(id), owner.signal));
      request.generation = new AbortController();
      const pending = reader.load({ limit: 1 });
      if (cancel === "owner") owner.abort();
      if (cancel === "queue") request.generation.abort();
      if (cancel === "reader") reader.cancel();
      if (conflict) reply.reject({ status: 409 });
      else reply.resolve(result([]));
      if (cancel === "owner" && conflict) await assert.rejects(pending, { status: 409 });
      else await pending;
      assert.deepEqual(observed, []);
    }
  }
};
