import assert from "node:assert/strict";
import { recoveryReader } from "../../ui/js/recovery-data.js";

const generation = "a".repeat(32);
const item = { id: "b".repeat(64), rank: 2, attempt: "9007199254740993", reader: "record", family: "measurement",
  attachment: "training", source: "continuity", name: "save", status: "available", kind: "calls", version: 1, count: 1 };
const catalog = { run_id: "run", generation, spans: [], spans_omitted: 0, setup_state: "not_checked", setup: null,
  scan_complete: true, scan_in_progress: false, missing_ranges: [], missing_omitted: 0, items: [item], next_page_token: null };
const params = path => new URL(path, "http://localhost").searchParams;

export const tests = {
  async "setup discovers its recorded origin lazily without projecting checkpoint rows"() {
    const requests = [];
    const reader = recoveryReader("run", async path => {
      requests.push(path);
      return { ...catalog, setup_state: "available", setup: { omissions_and_redactions: { counts: { setup_fields_omitted: 5 } } } };
    });
    assert.equal(requests.length, 0);
    const result = await reader.setup();
    assert.equal(requests.length, 1);
    assert.equal(params(requests[0]).get("recovery"), "true");
    assert.equal(result.catalog.setup.omissions_and_redactions.counts.setup_fields_omitted, 5);
    assert.equal(result.catalog.setup_state, "available");
    assert.equal(result.generation, generation);
    assert.deepEqual(result.pages, []);
    assert.equal(result.next, null);
    assert.deepEqual(await reader.setup(generation), { unchanged: true });
  },
};

const token = "f".repeat(72);
const sample = { attempt: item.attempt, step: "0", seq: null, ordinal: "0", displaced: true, status: "available",
  value: [{ event_id: 0, ordinal: 0, group: 1, before_first: true }] };
const rows = { generation, descriptor: item, id: item.id, rank: item.rank, history: "historical", mode: "rows",
  resolution: "exact", complete: true, items: [sample], next_page_token: null, status: "available",
  missing_ranges: [], missing_omitted: 0, thinned: false, projection_omitted: 0 };

tests["historical recovery holds displaced events and their origin across sparse scans and successive pages"] = async () => {
  const other = { ...item, id: "d".repeat(64), name: "receipt" };
  const span = { rank: 2, attempt: item.attempt, order: 0, order_state: "recorded",
    first_step: "0", last_step: "9", cutoff: "0", scalar: false };
  const { spans, setup, setup_state, spans_omitted, ...rest } = catalog;
  let projected = 0;
  const reader = recoveryReader("run", async path => {
    const q = params(path);
    if (!q.has("mode")) {
      assert.equal(q.get("recovery"), "true");
      if (!q.has("page_token")) return { ...rest, items: [], scan_in_progress: true, scan_complete: false, next_page_token: token };
      if (q.get("page_token") === token) return { ...catalog, spans: [span], next_page_token: "c".repeat(72) };
      assert.equal(q.get("page_token"), "c".repeat(72));
      return { ...rest, items: [other] };
    }
    projected++;
    assert.equal(q.get("mode"), "rows");
    assert.equal(q.get("generation"), generation);
    assert.equal(q.get("attempt"), item.attempt);
    assert.equal(q.get("rank"), "2");
    if (q.get("id") === other.id) return { ...rows, descriptor: other, id: other.id,
      items: [{ ...sample, step: "9", value: [{ event_id: 0, success: true }] }] };
    return rows;
  });
  const result = await reader.load();
  assert.deepEqual(result.catalog.spans, [span]);
  assert.deepEqual(result.catalog.items, [item, other]);
  assert.equal(result.catalog.next_page_token, null);
  assert.deepEqual(result.pages.map(p => p.items[0].step), ["0", "9"]);
  assert.equal(result.pages[0].items[0].displaced, true);
  assert.equal(result.partial, false);
  assert.deepEqual(result.incompleteIds, []);
  assert.deepEqual(await reader.load(null, generation), { unchanged: true });
  assert.equal(projected, 2);
};

tests["a foreign recovery scope or stale continuation never supplies setup or checkpoint evidence"] = async () => {
  const conflict = { name: "Error", status: 409 };
  for (const bad of [{ run_id: "other" }, { spans: null }, { setup_state: "other" }, { setup_state: "available" },
    { missing_omitted: -1 }, { items: [{ ...item, status: undefined }] },
    { items: [{ ...item, source: "custom" }] }, { items: [item, item] }]) {
    const reader = recoveryReader("run", async () => ({ ...catalog, ...bad }));
    await assert.rejects(reader.setup(generation), conflict);
  }
  const other = { ...item, id: "0".repeat(64) };
  for (const bad of [{ items: [other, other] }, { run_id: "other" }, { generation: "2".repeat(32) }, { items: [item] }]) {
    let count = 0;
    const reader = recoveryReader("run", async path => params(path).has("mode") ? rows :
      count++ ? { ...catalog, items: [], ...bad } : { ...catalog, next_page_token: token });
    await assert.rejects(reader.load(), conflict);
  }
  for (const bad of [{ generation: "2".repeat(32) }, { descriptor: { ...item, name: "load" } },
    { descriptor: { ...item, entity: "foreign" } },
    { items: [{ ...sample, attempt: "9007199254740992" }] }, { history: "resolved" }]) {
    const reader = recoveryReader("run", async path => params(path).has("mode") ? { ...rows, ...bad } : catalog);
    await assert.rejects(reader.load(), conflict);
  }
};

tests["recovery limits row work, resumes at the exact suffix and keeps earlier gaps explicit"] = async () => {
  const offsets = [];
  const descriptor = { ...item, count: 1280 };
  let fresh = generation;
  const reader = recoveryReader("run", async path => {
    const q = params(path);
    if (!q.has("mode")) return { ...catalog, generation: fresh, items: [descriptor] };
    const page = Number(q.get("page_token"));
    offsets.push(page);
    return { ...rows, descriptor, items: Array.from({ length: 256 }, (_, i) => ({ ...sample, step: String(256 * page + i) })),
      complete: page === 4, next_page_token: page === 4 ? null : String(page + 1).padStart(72, "0") };
  });
  const result = await reader.load();
  assert.deepEqual(offsets, [0, 1, 2, 3]);
  assert.equal(result.pages[1].request_token, "1".padStart(72, "0"));
  assert.deepEqual(result.incompleteIds, [item.id]);
  assert.equal(result.partial, true);
  await assert.rejects(recoveryReader("other", async () => catalog).load(result.next), { status: 409 });
  const suffix = await reader.load(result.next);
  assert.equal(suffix.pages[0].items[0].step, "1024");
  assert.deepEqual(suffix.incompleteIds, [item.id]);
  assert.equal(suffix.partial, true);
  assert.equal(suffix.next, null);
  fresh = "c".repeat(32);
  await assert.rejects(reader.load(result.next), { status: 409 });
  assert.deepEqual(offsets, [0, 1, 2, 3, 4]);
};

tests["cancelled discovery cannot project or publish after an abort between reads, even on the same generation"] = async () => {
  for (const cancel of ["panel", "scope", "superseded"]) {
    const deferred = Promise.withResolvers();
    let count = 0;
    const request = path => {
      if (params(path).has("mode")) {
        count++;
        return Promise.resolve(rows);
      }
      return deferred.promise;
    };
    request.generation = new AbortController();
    const reader = recoveryReader("run", request);
    const pending = reader.load();
    let replacement;
    deferred.resolve(catalog);
    queueMicrotask(() => {
      if (cancel === "scope") request.generation.abort();
      if (cancel === "panel") reader.cancel();
      if (cancel === "superseded") replacement = reader.setup();
    });
    assert.equal(await pending, undefined, cancel);
    assert.equal(count, 0);
    if (replacement) assert.equal((await replacement).generation, generation);
  }
};

tests["recovery rejects repeated continuation tokens and foreign training attachments before publishing a window"] = async () => {
  for (const stage of ["catalog", "rows", "scan", "scalar"]) {
    let reads = 0;
    const reader = recoveryReader("run", async path => {
      if (++reads > 8) throw new Error("continued a cycle");
      if (stage === "scalar") return { ...catalog, items: [{ ...item, attachment: "scalar" }] };
      if (stage === "catalog") return { ...catalog, items: [], next_page_token: token };
      if (stage === "scan") return { ...catalog, scan_complete: false, scan_in_progress: true, items: [],
        next_page_token: reads % 2 === 1 ? token : "a".repeat(72) };
      return params(path).has("mode") ? { ...rows, complete: false, next_page_token: token } : catalog;
    });
    await assert.rejects(reader.load(), { status: 409 }, stage);
  }
};

tests["recovery keeps exact wide IDs on local transport, propagates busy advice and resumes after cancellation"] = async () => {
  const original = globalThis.fetch;
  const pending = Promise.withResolvers();
  const started = Promise.withResolvers();
  let phase = "hold";
  try {
    globalThis.fetch = async (path, options) => {
      if (phase === "busy") return Response.json({ error: { code: "busy", message: "private" } },
        { status: 503, headers: { "Retry-After": "7" } });
      if (!params(path).has("mode")) return Response.json(catalog);
      if (phase === "hold") {
        started.resolve(options.signal);
        return pending.promise;
      }
      return new Response(JSON.stringify(rows).replace('"event_id":0', '"event_id":9223372036854775807'));
    };
    const reader = recoveryReader("run");
    const first = reader.load();
    const signal = await started.promise;
    reader.cancel();
    assert.ok(signal.aborted);
    pending.resolve(Response.json(rows));
    assert.equal(await first, undefined);
    phase = "busy";
    await assert.rejects(reader.setup(), e => e.status === 503 && e.retryAfter === 7000 && !e.message.includes("private"));
    phase = "ready";
    const result = await reader.load();
    assert.equal(result.pages[0].items[0].value[0].event_id, "9223372036854775807");
  } finally {
    globalThis.fetch = original;
  }
};

tests["unreadable checkpoints stay countable while a bounded recovery catalog resumes or rejects a restarted scan"] = async () => {
  let stale = false;
  const reader = recoveryReader("run", async path => {
    const q = params(path);
    assert.equal(q.has("mode"), false);
    if (stale && q.has("page_token")) throw Object.assign(new Error(), { status: 409 });
    const n = Number(q.get("page_token"));
    const refusal = { ...item, id: String(n).padStart(64, "0"), status: "unreadable", reason: "invalid", count: 1 };
    const page = { run_id: "run", generation, scan_complete: false, scan_in_progress: false,
      missing_ranges: [{ domain: "attempts", reason: "unreadable", rank: 2 }], missing_omitted: 0, items: [refusal],
      next_page_token: n < 4 ? String(n + 1).padStart(72, "0") : null };
    return n ? page : { ...catalog, ...page, setup_state: "read_error" };
  });
  const start = await reader.load();
  assert.equal(start.catalog.items.length, 4);
  assert.equal(start.partial, true);
  assert.equal(start.catalog.setup_state, "read_error");
  const rest = await reader.load(start.next);
  assert.equal(rest.catalog.items[0].id, "4".padStart(64, "0"));
  assert.equal(rest.catalog.scan_complete, false);
  assert.equal(rest.catalog.missing_ranges[0].domain, "attempts");
  assert.equal(rest.next, null);
  assert.equal(rest.partial, true);
  stale = true;
  await assert.rejects(reader.load(start.next), { status: 409 });
};

tests["only a complete chain of historical occurrences satisfies the descriptor count"] = async () => {
  const descriptor = { ...item, count: 2 };
  for (const truncated of [true, false]) {
    const reader = recoveryReader("run", async path => {
      const q = params(path);
      if (!q.has("mode")) return { ...catalog, items: [descriptor] };
      if (q.has("page_token")) return { ...rows, descriptor, items: [{ ...sample, ordinal: "1" }] };
      return { ...rows, descriptor, next_page_token: truncated ? null : token, complete: false };
    });
    const result = await reader.load();
    assert.deepEqual(result.incompleteIds, truncated ? [item.id] : []);
    assert.equal(result.partial, truncated);
    assert.equal(result.next, null);
  }
};

tests["an obsolete failure cannot replace the refreshed recovery result with an error"] = async () => {
  const deferred = Promise.withResolvers();
  let initial = true;
  const reader = recoveryReader("run", () => initial ? deferred.promise : Promise.resolve(catalog));
  const pending = reader.setup();
  initial = false;
  let replacement;
  deferred.reject(new Error("read failed"));
  queueMicrotask(() => { replacement = reader.setup(); });
  assert.equal(await pending, undefined);
  assert.equal((await replacement).generation, generation);
};

const checkpoint = { run: "run", generation, id: item.id, rank: 1, history: "historical",
  occurrence: "checkpoint/1/7/9", sample: { step: "5", attempt: "7", ordinal: "2", occurrence: true } };
const live = { runId: "run", status: { world_size: 1 }, ranks: [{ rank: 0, attempt: 9, last_step: 6 }] };

tests["a confirmed checkpoint from an earlier larger world remains inspectable without a live rank basis"] = async () => {
  const { inspection } = await import("../../ui/js/selection.js");
  const inspect = inspection({}, { current: () => true });
  inspect.observe(live);
  inspect.history("run", generation, [checkpoint]);
  inspect.choose("pin", checkpoint);
  assert.equal(inspect.current().pin, checkpoint);
  const replaced = { rank: 1, attempt: 11, last_step: 6, report: { history_changed: true } };
  inspect.observe({ ...live, ranks: [replaced], stepsChanged: true });
  assert.equal(inspect.current().pin, checkpoint);
  assert.equal(inspect.ready, false);
  inspect.choose("dismiss");
  inspect.choose("pin", checkpoint);
  assert.equal(inspect.current().pin, checkpoint);
  inspect.observe({ ...live, ranks: [replaced] });
  assert.equal(inspect.current().pin, checkpoint);
  inspect.choose("dismiss");
  inspect.choose("pin", { ...checkpoint, history: "resolved", occurrence: undefined });
  assert.ok(!inspect.current().pin);
  inspect.choose("pin", { ...checkpoint });
  assert.ok(!inspect.current().pin);
  inspect.choose("live", checkpoint);
  assert.ok(!inspect.current().following);
};

tests["history releases revoke old rows, cancel their preview and only rebind the same occurrence after remount"] = async () => {
  const { inspection } = await import("../../ui/js/selection.js");
  const state = {};
  let teardown, frame;
  const ctx = { current: () => true, signal: new AbortController().signal, onTeardown(fn) { teardown = fn; } };
  const clock = { requestAnimationFrame(fn) { frame = fn; return 1; }, cancelAnimationFrame() { frame = undefined; } };
  const inspect = inspection(state, ctx, clock);
  inspect.observe({ ...live, stepsChanged: true });
  const release = inspect.history("run", generation, [checkpoint]);
  inspect.hover(checkpoint);
  assert.ok(frame);
  release();
  assert.equal(frame, undefined);
  inspect.choose("pin", checkpoint);
  assert.ok(!inspect.current().pin);

  inspect.history("run", generation, [checkpoint]);
  inspect.hover(checkpoint);
  frame();
  assert.equal(inspect.current().preview, checkpoint);
  inspect.choose("pin", checkpoint);
  assert.equal(inspect.current().pin, checkpoint);
  teardown();
  assert.ok(state.inspection.pin.stale);
  const returned = inspection(state, ctx);
  returned.observe(live);
  const next = { ...checkpoint, generation: "c".repeat(32), displaced: true };
  for (const mismatch of [{ run: "other" }, { id: "d".repeat(64) }, { rank: 0 }, { generation },
    { sample: { ...next.sample, attempt: "6" } }, { sample: { ...next.sample, ordinal: "3" } }]) {
    const wrong = { ...next, ...mismatch };
    returned.history("run", next.generation, [wrong]);
    assert.ok(returned.current().pin.stale);
  }
  const remove = returned.history("run", next.generation, [next]);
  assert.equal(returned.current().pin, next);
  release();
  inspect.choose("dismiss");
  assert.equal(returned.current().pin, next);
  returned.observe(live, { lastGood: 12 });
  assert.ok(returned.current().pin.stale);
  returned.observe(live);
  returned.choose("pin", next);
  assert.ok(returned.current().pin.stale);
  returned.history("run", next.generation, [next]);
  remove();
  assert.equal(returned.current().pin, next);
  ctx.signal = new AbortController().signal;
  returned.observe(live);
  assert.ok(returned.current().pin.stale);
};

tests["a mismatched setup origin and unrelated continuity scalars cannot enter the recovery scope"] = async () => {
  for (const invalid of [
    { setup_state: "available", setup: { run_id: "other" } },
    { items: [{ ...item, kind: "scalar", name: "score" }] },
    { items: [{ ...item, version: 2 }] },
  ]) {
    const reader = recoveryReader("run", async () => ({ ...catalog, ...invalid }));
    await assert.rejects(reader.setup(generation), { status: 409 });
  }
  const descriptor = { ...item, family: "training", name: "checkpoint", source: "record", kind: "summary", count: 2 };
  const reader = recoveryReader("run", async path => params(path).has("mode") ? { ...rows, descriptor,
    items: ["3", "7"].map((step, index) => ({ ...sample, step, ordinal: null, training_index: String(index), value: {} })) } :
    { ...catalog, items: [descriptor], setup_state: "available", setup: { run_id: "run" } });
  const result = await reader.load();
  assert.equal(result.catalog.run_id, "run");
  assert.deepEqual(result.pages[0].items.map(row => row.training_index), ["0", "1"]);
};

tests["a delayed inspection cannot resurrect a released historical pin or overwrite its refreshed binding"] = async () => {
  const { inspection } = await import("../../ui/js/selection.js");
  const inspect = inspection({}, { current: () => true });
  inspect.observe(live);
  const release = inspect.history("run", generation, [checkpoint]);
  inspect.choose("pin", checkpoint);
  const active = { run: "run", rank: 0, sample: { step: "5", attempt: "9" } };
  const wait = Promise.withResolvers();
  let work;
  const pending = inspect.choose("move", active, async (point, signal) => {
    work = signal;
    await wait.promise;
    return point;
  });
  release();
  assert.ok(work.aborted);
  const fresh = { ...checkpoint, generation: "4".repeat(32) };
  inspect.history("run", fresh.generation, [fresh]);
  wait.resolve(active);
  await pending;
  assert.equal(inspect.current().pin, fresh);
  assert.ok(!inspect.current().preview);

  const next = Promise.withResolvers();
  const replacement = inspect.choose("pin", active, async point => { await next.promise; return point; });
  inspect.history("run", generation, [checkpoint]);
  next.resolve(active);
  await replacement;
  assert.equal(inspect.current().pin.rank, 0);
  assert.ok(!inspect.current().pin.stale);
  inspect.observe({ ...live, ranks: [{ ...live.ranks[0], attempt: 10 }] });
  assert.ok(inspect.current().pin.stale);
};
