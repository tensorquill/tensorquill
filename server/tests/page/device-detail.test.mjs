import assert from "node:assert/strict";
import { deviceCatalog, deviceDetail, deviceEvidence, deviceScope, deviceSource, deviceStatus } from "../../ui/js/logic/device-detail.js";

const incident = { rank: 2, attempt: 8, step: 259, kind: "allocator_retries", alloc_retries: 2, ooms: 0 };
const descriptor = { id: "a".repeat(64), reader: "record", source: "record", family: "system", name: "device_snapshot",
  kind: "summary", version: 1, entity: null, omitted: 0, attachment: "training", rank: 2, attempt: "8", complete: true, status: "available" };
const catalog = { generation: "1".repeat(32), items: [descriptor], scan_complete: true, missing_ranges: [], missing_omitted: 0 };
const sample = (step, value) => ({ attempt: "8", step: String(step), value, status: "available", seq: null, ordinal: null });
const counters = (step, fields) => sample(step, { cuda: { device: 0, alloc_retries: 0, ooms: 0, ...fields } });
function page(...items) {
  return { generation: catalog.generation, id: descriptor.id, descriptor, mode: "rows", status: "available", rank: 2,
    requested: { from_step: "0", to_step: String(Number(items.at(-1).step) + 1) },
    resolution: "exact", history: "resolved", complete: true, missing_ranges: [], missing_omitted: 0,
    projection_omitted: 0, omitted: 0, thinned: false, items };
}
const previous = counters(249), current = counters(259, { alloc_retries: 2 });
const read = (items, finding = incident) => deviceEvidence(finding, catalog, [page(...items)]);

export const tests = {
  "allocator findings compare observed changes at the last two verified flushes only"() {
    assert.equal(deviceSource(incident, catalog)?.id, descriptor.id);
    assert.deepEqual(read([counters(229), previous, current]), { device: "0", from: "249", step: "259", retries: 2, ooms: 0 });
    const now = counters(259, { alloc_retries: 7, ooms: 3 });
    assert.deepEqual(read([counters(249, { alloc_retries: 4, ooms: 1 }), now], { ...incident, alloc_retries: 7, ooms: 3 }),
      { device: "0", from: "249", step: "259", retries: 3, ooms: 2 });
  },
};

tests["a counter reset, device change or missing epoch leaves cumulative evidence only"] = () => {
  for (const broken of [
    { device: null }, { device: -1 }, { device: 1 }, { backend: "native" }, { total: 1024 },
    { ooms: 1 }, { alloc_retries: 3 }, { alloc_retries: -1 }, { ooms: null }, { ooms: false }, { alloc_retries: undefined },
    { alloc_retries: Number.MAX_SAFE_INTEGER + 1 }, { unavailable: { ooms: "denied" } }, { status: "timeout" },
  ]) assert.equal(read([counters(239), counters(249, broken), current]), null);
  for (const values of [[current], [previous,previous,current], [previous,current,current],
    [previous, sample(250, { nvml: { read_at: 1 } }),current], [current,previous]]) assert.equal(read(values), null);
  for (const changes of [{ alloc_retries: 1 }, { ooms: null }, { attempt: null }, { step: 249 }, { rank: 0 }]) {
    assert.equal(read([previous,current], { ...incident, ...changes }), null);
  }
};

tests["device evidence requires complete resolved observations owned by one descriptor and generation"] = () => {
  const input = page(previous,current);
  const check = (change) => deviceEvidence(incident, catalog, [{ ...input, ...change }]);
  for (const change of [{ id: "b" }, { generation: "new" }, { rank: 0 }, { history: "historical" },
    { complete: false }, { next_page_token: "more" }, { thinned: true }, { projection_omitted: 1 }, { omitted: 1 },
    { missing_ranges: [{}] }, { resolution: "latest_scalar" }, { descriptor: { ...descriptor, attempt: "2" } },
    { descriptor: { ...descriptor, name: "alloc_retries" } }, { descriptor: { ...descriptor, entity: "other" } },
    { descriptor: { ...descriptor, omitted: 2 } }, { requested: { from_step: "2", to_step: "300" } }]) assert.equal(check(change), null);
  for (const change of [{ displaced: true }, { attempt: "7" }, { status: "unavailable" }, { ordinal: "1" }, { seq: "0" }])
    assert.equal(check({ items: [{ ...previous, ...change }, current] }), null);
  for (const change of [{ scan_complete: false }, { next_page_token: "another" }, { items: [descriptor,descriptor] },
    { items: [{ ...descriptor, complete: false }] }]) assert.equal(deviceSource(incident, { ...catalog, ...change }), null);
  const first = { ...page(previous), requested: input.requested, next_page_token: "more", complete: false };
  assert.equal(deviceEvidence(incident, catalog, [first,page(current)])?.retries, 2);
};

const fault = { rank: 2, attempt: 8, step: 0, kind: "hardware_errors", xid: [79], ecc_uncorrected: 3, ecc_uncorrected_at_start: 3 };
const health = (nvml, ts = 102) => sample(0, { step_ts: ts, nvml, activity: { observed_at: 101.75 } });

tests["an Xid with flat ECC has its own observation time even when the step precedes the read"] = () => {
  const nvml = { read_at: 102.25, xid: [79], ecc_uncorrected: 3 };
  assert.deepEqual(read([health(nvml)], fault), { step: "0", observed: 102.25, age: -0.25 });
  assert.deepEqual(read([health({ read_at: 99, xid: [79] })], { ...fault, ecc_uncorrected: null }),
    { step: "0", observed: 99, age: 3 });
  for (const change of [{ xid: [31] }, { xid: [] }, { ecc_uncorrected: 4 }, { read_at: null }, { read_at: -1 }])
    assert.equal(read([health({ ...nvml, ...change })], fault), null);
  const ecc = { ...fault, xid: [], ecc_uncorrected: 4 };
  assert.deepEqual(read([health({ read_at: 100, ecc_uncorrected: 4 })], ecc), { step: "0", observed: 100, age: 2 });
  assert.equal(read([health(nvml)], ecc), null);
  assert.equal(read([health(nvml),health(nvml)], fault), null);
};

tests["only an exact matching throttle sample supplies NVML time and an absent step clock gives no age"] = () => {
  const throttle = { kind: "gpu_throttled", rank: 2, attempt: 8, step: 0, reasons: ["sw_power_cap","hw_thermal"], power_w: 300.5 };
  const nvml = { throttle: throttle.reasons, read_at: 101.875, power_w: 300.5 };
  assert.deepEqual(read([health(nvml)], throttle), { step: "0", observed: 101.875, age: 0.125 });
  assert.deepEqual(read([health(nvml, null)], throttle), { step: "0", observed: 101.875, age: null });
  for (const change of [{ throttle: ["sw_power_cap"] }, { power_w: 12 }, { read_at: undefined }])
    assert.equal(read([health({ ...nvml, ...change })], throttle), null);
};

tests["a verified allocator baseline can recover after a reset within the same attempt"] = () => {
  assert.equal(read([counters(239, { ooms: 1 }),previous,current])?.retries, 2);
  assert.equal(read([previous, counters(259, { alloc_retries: 2, unavailable: { alloc_retries: "denied" } })]), null);
  assert.equal(read([previous, counters(259, { alloc_retries: 2, unavailable: { device: "denied" } })]), null);
};

tests["flush query owns the rank and attempt and bounds the resolved support before a late attachment"] = () => {
  assert.deepEqual(deviceScope({ ...incident, step: 4096 }), { rank: 2, attempt: "8", from_step: "1025", to_step: "4097" });
  assert.deepEqual(deviceScope(fault), { rank: 2, attempt: "8", from_step: "0", to_step: "1" });
  for (const fields of [{ attempt: 0 }, { attempt: "8" }, { step: NaN }, { rank: -1 }, { rank: 100000 }])
    assert.equal(deviceScope({ ...incident, ...fields }), null);
};

tests["an unrelated catalog search hit cannot mask a device source or settle conflicting copies"] = () => {
  const scalar = { ...descriptor, id: "b".repeat(64), family: "scalar", attachment: "scalar", kind: "scalar" };
  const other = { ...scalar, name: "device_snapshot_latency" };
  for (const items of [[other, descriptor], [descriptor, scalar, other]]) {
    const found = { ...catalog, items };
    assert.equal(deviceSource(incident, found), descriptor);
    assert.equal(deviceEvidence(incident, found, [page(previous,current)])?.retries, 2);
  }
  for (const change of [{}, { complete: false }, { omitted: 1 }, { status: "unreadable" }]) {
    const copy = { ...descriptor, id: "c".repeat(64), ...change };
    assert.equal(deviceSource(incident, { ...catalog, items: [copy,other,descriptor] }), null);
  }
};

tests["device evidence keeps the signed offset, event uncertainty and bounded counter wording together"] = () => {
  const reading = read([health({ read_at: 102.25, xid: [79], ecc_uncorrected: 3 })], fault);
  const detail = deviceDetail(fault);
  assert.ok(reading);
  const text = detail.describe(reading);
  assert.match(text, /0\.25 s after/);
  assert.match(text, /Event time unknown/);
  assert.match(detail.missing, /unavailable/);
  assert.equal(deviceDetail({ ...fault, kind: "memory_pressure" }), null);
  assert.match(deviceDetail(incident).describe(read([previous,current])), /249–259.*Retries \+2.*OOMs \+0.*reset/);
  const last = { text, at: 1766620000000 };
  assert.equal(deviceStatus(null, true).includes("UTC"), false);
  assert.match(deviceStatus(last, true), /Stale.*UTC.*102\.25/);
  assert.match(deviceStatus(last, false), /Stale.*UTC.*102\.25/);
};

tests["catalog continuation keeps all and only same-generation typed candidates before uniqueness"] = () => {
  const scalar = { ...descriptor, name: "device_snapshot_latency", family: "scalar", kind: "scalar" };
  const first = { ...catalog, items: [scalar], next_page_token: "more" };
  const found = deviceCatalog(incident, catalog, deviceCatalog(incident, first));
  assert.ok(found);
  assert.equal(deviceSource(incident, found), descriptor);
  assert.equal(deviceCatalog(incident, catalog, deviceCatalog(incident, { ...first, items: [descriptor] })), null);
  for (const change of [{ generation: "other" }, { restarted: true }, { next_page_token: "more" },
    { missing_ranges: [{}] }, { scan_complete: false }]) assert.equal(deviceCatalog(incident, { ...catalog,...change }, deviceCatalog(incident, first)), null);
};

tests["device subreads retain dated evidence only for a transient failure of the same confirmed finding"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { devicePanel } = await import("../../ui/js/views/device-detail.js");
  const report = { rank: 2, run_id: "example" };
  const saved = globalThis.fetch;
  const request = new AbortController();
  let status = 200, retry, failure;
  const kept = { ctx: { current: () => true }, runPanel: async draw => {
    retry = async () => { failure = await draw(() => true, request.signal); };
    await retry();
  } };
  const scalar = { ...descriptor, id: "c".repeat(64), family: "scalar", name: "device_snapshot_latency" };
  const panel = devicePanel(incident, { runId: "example" }, { run: "example" }, kept);
  const text = () => panel.element.textContent;
  try {
    globalThis.fetch = async url => {
      if (!url.includes("/read?")) return Response.json({ ...catalog, scan_in_progress: false, items: [scalar,descriptor] });
      if (status === 0) throw Error("offline");
      if (status !== 200) return Response.json({}, { status, headers: { "Retry-After": "9" } });
      return Response.json(page(previous,current));
    };
    await panel.confirm(report);
    assert.match(text(), /Retries \+2/);
    kept.stopPanel(true);
    const retained = text();
    assert.match(retained, /Stale.*UTC.*Retries \+2/);
    for (status of [503,0]) {
      await panel.confirm(report);
      assert.equal(failure?.status, status);
      if (status) assert.equal(failure.retryAfter, 9000);
      assert.equal(text(), retained);
    }
    status = 200;
    await retry();
    assert.match(text(), /Retries \+2/);
    assert.doesNotMatch(text(), /Stale/);
    for (const lost of [409,404]) {
      status = lost;
      await panel.confirm(report);
      assert.doesNotMatch(text(), /Retries \+2/);
      status = 200;
      await panel.confirm(report);
    }
    await panel.confirm(undefined);
    assert.doesNotMatch(text(), /Retries \+2/);
    await retry();
    assert.doesNotMatch(text(), /Retries \+2/);
  } finally {
    kept.stopPanel(false);
    globalThis.fetch = saved;
  }
};

tests["a changed generation or disputed source clears retained readings before a later page stalls"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { devicePanel } = await import("../../ui/js/views/device-detail.js");
  const report = { rank: 2, run_id: "example" };
  const saved = globalThis.fetch;
  const kept = { ctx: { current: () => true }, runPanel: draw => draw(() => true, new AbortController().signal) };
  const panel = devicePanel(incident, { runId: "example" }, { run: "example" }, kept);
  let change, partial;
  try {
    globalThis.fetch = async url => {
      if (url.includes("page_token=")) return Response.json({}, { status: 503 });
      if (url.includes("/read?")) return Response.json(partial ?? page(previous,current));
      return Response.json({ ...catalog, scan_in_progress: false, ...change });
    };
    for (const fields of [{ generation: "2".repeat(32) }, { items: [descriptor,descriptor] },
      { items: [{ ...descriptor, id: "b".repeat(64) }] }, { items: [{ ...descriptor, complete: false }] }]) {
      change = {};
      await panel.confirm(report);
      assert.match(panel.element.textContent, /Retries \+2/);
      change = { ...fields, next_page_token: "more" };
      await panel.confirm(report);
      assert.doesNotMatch(panel.element.textContent, /Retries \+2/);
    }
    change = {};
    await panel.confirm(report);
    partial = { ...page(previous,current), complete: false, next_page_token: "more", missing_ranges: [{}] };
    await panel.confirm(report);
    assert.doesNotMatch(panel.element.textContent, /Retries \+2/);
  } finally {
    kept.stopPanel(false);
    globalThis.fetch = saved;
  }
};

tests["a catalog restart or changed scan withdraws the device reading before a busy continuation"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { devicePanel } = await import("../../ui/js/views/device-detail.js");
  const report = { rank: 2, run_id: "example" };
  const saved = globalThis.fetch;
  const kept = { ctx: { current: () => true }, runPanel: draw => draw(() => true, new AbortController().signal) };
  const panel = devicePanel(incident, { runId: "example" }, { run: "example" }, kept);
  const text = () => panel.element.textContent;
  const scan = { ...catalog, scan_in_progress: true, scan_complete: false, items: [], next_page_token: "scan" };
  try {
    for (const [first, retain] of [[null,true], [scan,true], [409,false], [{ ...scan, generation: "2".repeat(32) },false]]) {
      globalThis.fetch = async url => Response.json(url.includes("/read?") ? page(previous,current) :
        { ...catalog, scan_in_progress: false });
      await panel.confirm(report);
      assert.match(text(), /Retries \+2/);
      const replies = first ? [first] : [];
      let pending;
      globalThis.fetch = async () => {
        const next = replies.shift();
        if (next === 409) return Response.json({}, { status: 409 });
        if (next) return Response.json(next);
        pending = text();
        return Response.json({}, { status: 503 });
      };
      const failure = await panel.confirm(report);
      assert.equal(failure?.status, 503);
      for (const status of [pending,text()]) {
        if (retain) assert.match(status, /Stale.*UTC.*Retries \+2/);
        else assert.doesNotMatch(status, /Retries \+2/);
      }
    }
  } finally {
    kept.stopPanel(false);
    globalThis.fetch = saved;
  }
};

tests["a withdrawn catalog request cannot clear verified evidence during a subsequent busy read"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { devicePanel } = await import("../../ui/js/views/device-detail.js");
  const saved = globalThis.fetch;
  const report = { rank: 2, run_id: "example" };
  const kept = { ctx: { current: () => true }, runPanel: draw => draw(() => true, new AbortController().signal) };
  const panel = devicePanel(incident, { runId: "example" }, { run: "example" }, kept);
  try {
    globalThis.fetch = async url => Response.json(url.includes("/read?") ? page(previous,current) :
      { ...catalog, scan_in_progress: false });
    await panel.confirm(report);
    const started = Promise.withResolvers(), held = Promise.withResolvers();
    globalThis.fetch = async (_, options) => {
      started.resolve(options.signal);
      return held.promise;
    };
    const pending = panel.confirm(report);
    const signal = await started.promise;
    globalThis.fetch = async () => Response.json({}, { status: 503 });
    const replacement = panel.confirm(report);
    assert.equal(signal.aborted, true);
    held.resolve(Response.json({}, { status: 409 }));
    await pending;
    await replacement;
    assert.match(panel.element.textContent, /Stale.*UTC.*Retries \+2/);
  } finally {
    kept.stopPanel(false);
    globalThis.fetch = saved;
  }
};
