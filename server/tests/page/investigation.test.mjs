import assert from "node:assert/strict";
import * as I from "../../ui/js/logic/investigation.js";
import { onOpenPage, runAnswers, BUSY } from "./open-page.mjs";
import { incidentKey, ribbonLayout, ribbonCaptionText } from "../../ui/js/logic.js";

const call = (facts = {}) => ({
  ordinal: 1, algorithm: "norm", scope: "rank", gradients: "present", outcome: "completed",
  dtype: "float32", source: "torch", source_version: "2.6.0", norm: 2, norm_type: 2, limit: 1, ...facts,
});
const clip = (facts) => I.clippingCall(call(facts));

async function mountedInspector(page, reply) {
  const { investigation } = await import("../../ui/js/views/investigation.js");
  const { inspection } = await import("../../ui/js/selection.js");
  const state = { evidenceOpen: true };
  const ctx = { signal: new AbortController().signal, current: () => true, random: () => 0, onTeardown() {} };
  ctx.inspect = inspection(state, ctx);
  ctx.inspect.observe({ summary: {}, status: { server_running: true }, ranks: [{ rank: 0, attempt: 2, last_step: 320 }] });
  const paths = page.serve(reply);
  const view = investigation(ctx, state);
  const pin = (step, extra = {}) => ctx.inspect.choose("pin", { run: "evidence", rank: 0,
    sample: { attempt: "2", step }, at: Number(step), ...extra });
  const body = () => view.element.querySelector(".update-readings");
  return { ctx, state, paths, view, pin, body };
}

const discovery = (generation) => ({ generation: generation.repeat(32), items: [], scan_complete: true,
  scan_in_progress: false, missing_ranges: [] });

export const tests = {
  "the operation rounds in its recorded precision and never implies a stored change"() {
    const result = clip();
    assert.equal(result.threshold, "above");
    assert.equal(result.factor, 0.4999997615814209);
    assert.equal(result.origin, "calculated");
    assert.equal(result.changed, null);
    assert.equal(clip({ norm: 1 }).factor, 0.9999990463256836);
    assert.equal(clip({ norm: 1, dtype: "float16" }).factor, 1);
    assert.equal(clip({ norm: 1.75, dtype: "bfloat16", limit: 1.74999 }).factor, 0.99609375);
    assert.equal(clip({ norm: 0, limit: 0, dtype: "float64" }).factor, 0);
    assert.equal(clip({ coefficient: .5 }).reason, "conflict");
    assert.equal(clip({ dtype: "float16", norm: 1201 * 2 ** -23, limit: 1209 * 2 ** -23 }).factor, null);
    assert.equal(clip({ limit: 1e-39 }).factor, null);
    assert.equal(clip({ dtype: "float16", norm: 0, limit: 0 }).factor, null);
  },
  "failed or unsupported clipping and direct sampled change keep their independent facts"() {
    for (const bad of [{ outcome: "failed" }, { source: "manual" }, { gradients: "none" }, { scope: "mesh" },
      { norm: "inf" }, { algorithm: "value" }, { parameters: [] }, { norm_type: "nan" }, { coefficient: true },
      { source_version: "2.99.0" }, { coefficient: 1.1 }, { algorithm: "custom" }]) {
      assert.equal(clip(bad).factor, null, JSON.stringify(bad));
    }
    const explicit = clip({ source: "explicit", coefficient: .5, changed: false, comparison: "sample" });
    assert.equal(explicit.factor, .5);
    assert.equal(explicit.origin, "observed");
    assert.equal(explicit.changed, false);
    assert.equal(clip({ changed: true }).changed, null);
    assert.equal(clip({ algorithm: "value", comparison: "all", changed: true }).changed, true);
    assert.equal(clip({ outcome: "failed" }).threshold, "above");
    assert.equal(clip({ algorithm: "value" }).threshold, null);
  },
  "only a complete update owns an optimizer outcome and calls keep their own reductions"() {
    const application = (value, update) => I.optimizerOutcome({ value, update });
    assert.deepEqual(application(true, { step_skipped_by: "scaler", step_skipped_part: { skipped: 1, of: 2 } }),
      { application: "partial", reporter: "scaler", skipped: 1, of: 2 });
    assert.equal(application(true, {}).application, "skipped");
    assert.equal(application(false, {}).application, "applied");
    for (const extra of [{ unreadable: true }, { step_skipped_not_read: true }, { step_skipped_by: "caller", step_skipped_part: { skipped: 1, of: 2 } },
      { step_skipped_part: { skipped: 1, of: 1 } }, { step_skipped_by: "scaler", scaler_applied: true }, undefined]) {
      assert.equal(application(true, extra).application, "unknown");
      assert.equal(application(false, extra).application, "unknown");
    }
  },
  "an aggregate alone, missing calls and a failed second call cannot establish no reduction"() {
    const aggregate = { descriptor: { family: "training", name: "clip_grad_norm" }, items: [{ status: "available", value: 16 }] };
    const details = (...calls) => ({ descriptor: { family: "clipping", name: "calls", version: 1 }, items:
      calls.map((value) => ({ value, status: "available", ordinal: String(value.ordinal), omitted: 0 })) });
    const one = call({ norm: .5 }), failed = call({ outcome: "failed", ordinal: 2 });
    assert.equal(I.investigationEvidence([aggregate]).result, "unknown");
    assert.equal(I.investigationEvidence([details(one)]).result, "one");
    assert.equal(I.investigationEvidence([details(one)], false).result, "unknown");
    assert.equal(I.investigationEvidence([details(one, failed)]).result, "unknown");
    const partial = I.investigationEvidence([aggregate, details(failed), details(call())]);
    assert.equal(partial.result, "reduced");
    assert.equal(partial.calls[0].ordinal, 1);
    assert.equal(partial.aggregate, 16);
    assert.equal(partial.known, 1);
    assert.equal(partial.reduced, 1);
    const missing = details(one);
    missing.items[0].omitted = 1;
    assert.equal(I.investigationEvidence([missing]).result, "unknown");
    assert.equal(I.investigationEvidence([details(one), details(call())]).result, "unknown");
  },
  "activity pairs by observer, device, original poll and clock and never relabels a zero"() {
    const sample = (name, change = {}, meta = {}) => ({ descriptor: { family: "system", name, version: 1, source: "nvml",
      units: "%", population: "shared", rank: 0, clock: "unix_seconds", entity: "device", ...meta },
      items: [{ attempt: "5", step: "3", status: "available", sample_ref: "ref", observed_at: 1100,
        step_ts: 1100.75, window: null, value: name === "gpu_busy_pct" ? 0 : 87, ...change }] });
    const busy = sample("gpu_busy_pct"), memory = sample("memory_activity_pct");
    const [pair, replay] = I.deviceSamples([busy, memory, busy]);
    assert.equal(replay, undefined);
    assert.equal(pair.gpu_busy_pct, 0);
    assert.equal(pair.memory_activity_pct, 87);
    assert.equal(pair.age, .75);
    assert.equal(pair.observed, 1100);
    assert.equal(pair.step, "3");
    assert.equal(pair.stale, false);
    for (const [change, meta] of [[{ attempt: "6" }], [{ sample_ref: "other" }], [{ observed_at: 1101 }], [{ window: 1 }],
      [{}, { entity: "sibling" }], [{}, { clock: "other" }], [{}, { rank: 1 }]]) {
      assert.equal(I.deviceSamples([busy, sample("memory_activity_pct", change, meta)])[0].memory_activity_pct, undefined);
    }
    assert.equal(I.deviceSamples([sample("gpu_busy_pct", { step_ts: 1102 })])[0].stale, true);
    assert.equal(I.deviceSamples([sample("gpu_busy_pct", { step_ts: null })])[0].age, null);
    assert.equal(I.deviceSamples([sample("gpu_busy_pct", { step_ts: 1099 })])[0].age, -1);
    assert.equal(I.deviceSamples([sample("gpu_busy_pct", { status: "unavailable", reason: "denied" })])[0].gpu_busy_pct, "denied");
  },
  async "the exact inspection rejects a different generation, a misplaced call and late responses"() {
    const { loadInvestigation } = await import("../../ui/js/investigation-data.js");
    const id = "a".repeat(64), generation = "b".repeat(32);
    const point = { run: "demo", rank: 0, generation, sample: { step: "250", attempt: "7" } };
    const descriptor = { id, family: "clipping", name: "calls", reader: "record", rank: 0, attempt: "7", version: 1 };
    const catalog = { generation, items: [descriptor], scan_complete: true, scan_in_progress: false, missing_ranges: [] };
    const row = { step: "250", ordinal: "1", attempt: "7", status: "available", omitted: 0, value: call() };
    const page = { generation, rank: 0, mode: "rows", resolution: "exact", history: "resolved", descriptor,
      id, items: [row], status: "available", complete: true };
    const read = (reply, control = new AbortController()) => loadInvestigation(point, control.signal, async (path, options) => {
      assert.equal(options.inspection, true);
      if (!path.includes("/read?")) return catalog;
      const query = new URLSearchParams(path.split("?")[1]);
      assert.equal(query.get("from_step"), "250");
      assert.equal(query.get("to_step"), "251");
      if (!reply) control.abort();
      return reply ?? page;
    });
    assert.equal((await read(page)).result, "reduced");
    await assert.rejects(read({ ...page, generation: "c".repeat(32) }));
    await assert.rejects(read({ ...page, items: [{ ...row, step: "249" }] }));
    await assert.rejects(read(null));
  },
  "spike navigation names the actual listed steps and verifies the lead attempt"() {
    const incident = { kind: "grad_spike", step: 190, rank: 0, attempt: 2, spike_steps: [190, 250, 286] };
    const spikes = I.spikeOccurrences(incident);
    assert.deepEqual(spikes, ["190", "250", "286"]);
    assert.deepEqual(I.spikeOccurrences({ ...incident, spike_steps: [250, 250, null, 9007199254740992] }), ["190", "250"]);
    const point = { run: "demo", rank: 0, sample: { attempt: "2", step: "190" } };
    const rank = { rank: 0, attempt: 3, last_step: 320, report: { attempt: 3, last_step: 320 } };
    const report = { ...rank.report, rank: 0, run_id: "demo", incidents: [incident] };
    const read = (attempt) => I.occurrenceReading(point, { rows: [{ run_id: "demo", rank: 0, attempt, step: 190 }],
      stored_through: { attempt: 3, step: 320 } }, 5, { rank, incident, report });
    assert.equal(read(3).state, "unavailable");
    assert.equal(read(2).point.at, 5);
  },
  "a rejudged or missing pin cannot request the replacement as current evidence"() {
    const point = { rank: 0, run: "demo", sample: { attempt: "7", step: "190" }, at: 1 };
    assert.equal(I.inspectionStatus(point), "ready");
    assert.equal(I.inspectionStatus({ ...point, stale: true }), "previous");
    assert.equal(I.inspectionStatus({ ...point, basis: { changed: true } }), "previous");
    assert.equal(I.inspectionStatus({ ...point, pending: true }), "pending");
    assert.equal(I.inspectionStatus({ ...point, displaced: true }), "previous");
    assert.equal(I.inspectionStatus({ ...point, sample: { attempt: null, step: "190" } }), "unavailable");
  },
  async "a disabled collector and a denied field do not become missing or measured"() {
    const { loadInvestigation } = await import("../../ui/js/investigation-data.js");
    const generation = "a".repeat(32), id = "b".repeat(64);
    const point = { run: "demo", rank: 0, sample: { step: "0", attempt: "7" } };
    const item = { id, reader: "manifest", family: "request", rank: null, attempt: null, name: "system", requested: false, reason: "disabled" };
    const result = await loadInvestigation(point, new AbortController().signal, async () =>
      ({ generation, items: [item], scan_complete: true, scan_in_progress: false, missing_ranges: [] }));
    assert.equal(result.systemDisabled, true);
    const sample = { step: "26", observed: 1103.25, rank: 0, gpu_busy_pct: "denied" };
    const shown = I.investigationDisplay({ ...result, samples: [sample] });
    assert.equal(shown.samples[0].busy, "denied");
    assert.equal(shown.samples[0].memory, null);
  },
  "exact clipping reads order adjacent wide ordinals across optimizer groups without rounding omissions": onOpenPage(async (page) => {
    const { loadInvestigation } = await import("../../ui/js/investigation-data.js");
    const point = { run: "wide-clips", rank: 0, sample: { step: "250", attempt: "7" } };
    const catalog = discovery("d");
    const omitted = "9223372036854775805";
    const ordinals = ["9223372036854775807", "9223372036854775806"];
    const base = { rank: 0, attempt: "7", attachment: "training", reader: "record", family: "clipping", name: "calls",
      version: 1, kind: "calls", complete: false, reason: "omitted" };
    const descriptors = ordinals.map((ordinal, optimizer) => ({
      ...base, id: String(optimizer).repeat(64), source: "torch", status: "available",
      optimizer, group: 0, first: { step: "250", ordinal }, last: { step: "250", ordinal },
    }));
    const gap = { ...base, id: "a".repeat(64), status: "unavailable", omitted };
    page.serve((path) => {
      if (!path.includes("/read?")) {
        const items = descriptors.map((d) => {
          const position = { step: "250", ordinal: JSON.rawJSON(d.first.ordinal) };
          return { ...d, first: position, last: position };
        });
        return { ...catalog, items: [...items, { ...gap, omitted: JSON.rawJSON(omitted) }] };
      }
      const id = new URLSearchParams(path.split("?")[1]).get("id");
      const descriptor = descriptors.find((d) => d.id === id) ?? gap;
      const row = { ...point.sample, seq: null, ordinal: descriptor.first?.ordinal ?? null, omitted };
      const item = descriptor === gap ? { ...row, status: "omitted" } : { ...row, status: "available",
        value: call({ ordinal: row.ordinal, optimizer: descriptor.optimizer, group: descriptor.group, norm: .5 }) };
      return { generation: catalog.generation, id, descriptor, rank: 0, history: "resolved", mode: "rows",
        resolution: "exact", status: item.status, complete: false, omitted, items: [item] };
    });
    const evidence = await loadInvestigation(point, new AbortController().signal);
    assert.deepEqual(evidence.calls.map(({ ordinal, optimizer, group }) => [ordinal, optimizer, group]),
      [["9223372036854775806", 1, 0], ["9223372036854775807", 0, 0]]);
    assert.equal(evidence.omitted, omitted);
    assert.equal(evidence.complete, false);
    assert.equal(evidence.result, "unknown");
    const shown = I.investigationDisplay(evidence);
    assert.match(shown.summary, /9223372036854775805 calls omitted/);
    assert.equal(shown.rows[1].identity, "Call 9223372036854775807 · Optimizer 0 · Group 0");
  }),
  "clipping call identities reject rounded positions and replica arrays as optimizer groups"() {
    const descriptor = { family: "clipping", name: "calls", version: 1 };
    const read = (value) => I.investigationEvidence([{ descriptor,
      items: [{ status: "available", ordinal: String(value.ordinal), omitted: 0, value }] }]);
    for (const invalid of [{ ordinal: 2 ** 53 }, { ordinal: "9223372036854775808" }, { group: [0, 1] },
      { optimizer: 2 ** 31 }, { parameters: [2 ** 53] }]) {
      const evidence = read(call(invalid));
      assert.equal(evidence.result, "unknown");
      assert.equal(evidence.complete, false);
      assert.equal(evidence.calls.length, 0);
    }
    const slots = [0, "9223372036854775807"];
    const exact = read(call({ parameters: slots }));
    assert.equal(exact.result, "reduced");
    assert.deepEqual(exact.calls[0].parameters, slots);
  },
  "a missing ordinal or page cannot fill a complete clipping history"() {
    const item = { status: "available", ordinal: "2", omitted: 0, value: call({ ordinal: 2, norm: .25 }) };
    const descriptor = { family: "clipping", name: "calls", version: 1 };
    assert.equal(I.investigationEvidence([{ descriptor, items: [item] }]).result, "unknown");
    const first = { ...item, ordinal: "1", value: call({ norm: .25 }) };
    assert.equal(I.investigationEvidence([{ descriptor, items: [first], next_page_token: "next" }]).result, "unknown");
    const masks = { ...first, projection_omitted: true };
    assert.equal(I.investigationEvidence([{ descriptor, items: [masks] }]).result, "unknown");
  },
  "a complete empty envelope is distinct from absent and unrelated omission descriptors"() {
    const descriptor = { family: "clipping", name: "no_call", version: 1 };
    const item = { status: "available", omitted: 0, value: true, ordinal: null };
    assert.equal(I.investigationEvidence([{ descriptor, items: [item] }]).result, "no_call");
    assert.equal(I.investigationEvidence([{ descriptor, items: [] }]).result, "unknown");
    const gap = { descriptor: { ...descriptor, name: "calls", reason: "omitted" }, items: [], status: "unavailable", complete: false };
    const calls = { descriptor: { ...descriptor, name: "calls" }, items: [{ ...item, ordinal: "1", value: call({ norm: .5 }) }] };
    assert.equal(I.investigationEvidence([gap, calls]).result, "one");
  },
  "a withheld owner does not erase observed calls or substitute invalid operation inputs"() {
    const descriptor = { family: "clipping", name: "calls", version: 1, reason: "omitted" };
    const item = { status: "available", omitted: 1, value: call({ ordinal: 2 }), ordinal: "2", projection_omitted: true };
    const result = (extra) => I.investigationEvidence([{ descriptor, items: [{ ...item, ...extra }] }]).result;
    assert.equal(result({ factor_inputs_invalid: false }), "reduced");
    assert.equal(result({ factor_inputs_invalid: true }), "unknown");
    assert.equal(result({}), "unknown");
  },
  "an incomplete skip keeps the confirmed reporter and reported set size"() {
    const value = I.optimizerOutcome({ value: true, update: { step_skipped_by: "optimizer", step_skipped_not_read: true,
      step_skipped_part: { skipped: 1, of: 3 } } });
    assert.deepEqual(value, { application: "unknown", reporter: "optimizer", of: 3 });
  },
  "unreadable columns, ambiguous points and scan gaps limit only what they cover"() {
    const calls = { descriptor: { family: "clipping", name: "calls", version: 1 },
      items: [{ status: "available", ordinal: "1", omitted: 0, value: call({ norm: .5 }) }] };
    const unread = (name) => ({ descriptor: { family: "column", name }, items: [{ status: "unreadable" }] });
    const system = I.investigationEvidence([calls, unread("system_json")]);
    assert.equal(system.result, "one");
    assert.equal(system.deviceGap, "unreadable");
    assert.equal(I.investigationEvidence([calls, unread("extra_json")]).result, "unknown");
    const clash = { descriptor: { family: "system", name: "gpu_busy_pct" }, status: "ambiguous", items: [] };
    assert.equal(I.investigationEvidence([calls, clash]).deviceGap, "ambiguous");
    assert.equal(I.investigationEvidence([calls, clash]).result, "one");
    assert.equal(I.investigationEvidence([], false).deviceGap, "partial");
  },
  async "an explicit historical pin discovers the displaced attempt and reads only that scope"() {
    const { loadInvestigation } = await import("../../ui/js/investigation-data.js");
    const id = "a".repeat(64), generation = "b".repeat(32);
    const point = { run: "demo", rank: 0, generation, history: "historical", displaced: true, id, at: 5,
      sample: { step: "250", attempt: "7" } };
    assert.equal(I.inspectionStatus(point), "ready");
    assert.equal(I.inspectionStatus({ ...point, stale: true }), "previous");
    const descriptor = { id, family: "training", name: "clip_grad_norm", reader: "record", rank: 0, attempt: "7" };
    const result = await loadInvestigation(point, new AbortController().signal, async (path) => {
      const query = new URLSearchParams(path.split("?")[1]);
      assert.equal(query.get("rank"), "0");
      assert.equal(query.get("attempt"), "7");
      if (!query.has("mode")) return { generation, items: [descriptor], scan_complete: true, scan_in_progress: false, missing_ranges: [] };
      return { generation, rank: 0, mode: "point", resolution: "exact", history: "historical", descriptor, id,
        items: [{ step: "250", attempt: "7", displaced: true, value: 123, status: "available" }], status: "available", complete: true };
    });
    assert.equal(result.aggregate, 123);
  },
  "a slow series cannot keep the next poll from retiring it after a failed refresh": onOpenPage(async (page) => {
    const run = "held-incident";
    const incident = { rank: 0, attempt: 1, kind: "grad_spike", step: 5, grad_norm: 9, median: 1, threshold: 6 };
    const answers = runAnswers(run, { incidents: [incident] });
    let refuse = false, signal;
    page.serve((path) => refuse && path === "./v1/runs/" + run ? BUSY : answers(path));
    const fetch = globalThis.fetch;
    const held = Promise.withResolvers();
    globalThis.fetch = async (path, options) => {
      if (path.includes("/series")) {
        signal = options.signal;
        await held.promise;
      }
      return fetch(path, options);
    };
    const clock = page.hold();
    const opening = page.open({ view: "incident", run, key: incidentKey(incident) });
    try {
      await page.until(() => signal, () => "series never started");
      assert.equal(clock.waits(), "5000");
      await opening;
      refuse = true;
      await clock.fire();
      assert.equal(signal.aborted, false);
    } finally {
      held.resolve();
    }
    const { main } = await opening;
    await new Promise(setImmediate);
    assert.equal(main.querySelector(".read-trouble").hidden, false);
    assert.equal(main.querySelector(".chart").getAttribute("role"), "status");
    assert.equal(main.querySelector(".spike-steps button").disabled, true);
  }),
  "each plotted step needs its own exact half-step center"() {
    const end = 2 ** 52;
    assert.equal(I.preciseExtent({ first: 1, last: end - 1 }), true);
    for (const last of [end, end + 1, "9007199254740993"]) {
      assert.equal(I.preciseExtent({ first: 1, last }), false);
      assert.equal(I.preciseExtent({ first: 1, last: 5 }, [[1, 5], [last, 4]]), false);
    }
  },
  "a wide incident range keeps exact scalar reads but issues no rounded chart query": onOpenPage(async (page) => {
    const run = "exact-steps";
    const incident = { rank: 0, attempt: 1, kind: "grad_spike", step: 5, grad_norm: 9, median: 1, threshold: 6 };
    const paths = page.serve(runAnswers(run, { incidents: [incident], last: 2 ** 52 }));
    await page.open({ view: "incident", run, key: incidentKey(incident) }, { polls: false });
    assert.equal(paths.some((p) => p.includes("/series?")), false);
    assert.equal(paths.some((p) => p.includes("/rows?columns=") && p.includes("from_step=5&to_step=6")), true);
  }),
  "a secondary spike uses the resolved row only under the same current judgment"() {
    const incident = { kind: "grad_spike", rank: 0, attempt: 2, step: 190, spike_steps: [190, 250, 286] };
    const rank = { rank: 0, attempt: 3, last_step: 320, report: { attempt: 3, last_step: 320, training_parts: 2, rebuilds: 1 } };
    const point = { run: "resumed", rank: 0, sample: { step: "250" }, occurrence: incidentKey(incident) };
    const page = { rows: [{ run_id: point.run, rank: 0, attempt: 3, step: 250 }], stored_through: { attempt: 3, step: 320 } };
    const report = { rank: 0, run_id: point.run, ...rank.report, incidents: [incident] };
    const resolve = (change = {}, rows = page) => I.occurrenceReading(point, rows, 10, { rank, incident, report: { ...report, ...change } });
    assert.equal(resolve().point.sample.attempt, "3");
    for (const change of [{ run_id: "other" }, { rank: 1 }, { incidents: null }, { history_changed: "unknown" }, { behind: "unknown" }, { rebuilds: null }, { training_parts: undefined }]) {
      assert.equal(resolve(change).state, "unavailable");
    }
    for (const change of [{ rebuilds: 2 }, { training_parts: 3 }, { history_changed: true }, { behind: true },
      { incidents: [{ ...incident, attempt: 3 }] }, { incidents: [{ ...incident, spike_steps: [190, 286] }] }]) {
      assert.equal(resolve(change).state, "obsolete");
    }
    assert.equal(resolve({}, { ...page, stored_through: { attempt: 4, step: 320 } }).state, "unavailable");
    const unwatched = { ...rank, attempt: null, last_step: null, entry: null };
    const stored = (tip) => I.occurrenceReading(point, page, 10, { rank: unwatched, incident, report, stored: tip });
    assert.equal(stored(page.stored_through).state, "valid");
    const advanced = { attempt: 3, step: 321 };
    assert.equal(I.occurrenceReading(point, { ...page, stored_through: advanced }, 12,
      { rank: unwatched, incident, report, stored: advanced }).state, "unavailable");
    const retirement = (incidents) => I.spikeReport(point.run, incidentKey(incident), undefined, { rank, report: { ...report, incidents } });
    assert.equal(retirement([incident]), "obsolete");
    assert.equal(retirement([]), "valid");
    assert.equal(retirement(null), "unavailable");
    for (const tip of [null, { attempt: 3, step: 321 }, { attempt: 2, step: 320 }]) {
      assert.equal(stored(tip).state, "unavailable");
    }
  },
  "only the mounted finding restores a dated pin or reveals clipping on navigation": onOpenPage(async (page) => {
    const { ctx, view, pin, body } = await mountedInspector(page, () => discovery("a"));
    const finding = { key: "rank0:grad_spike:190~attempt=2", address: "rank0:grad_spike:190", rank: 0 };
    ctx.place = { selection: finding };
    view.element.open = false;
    view.update();
    pin("190", { occurrence: "record/0/2/layer" });
    const load = (occurrence) => ctx.inspect.choose("pin", { run: "evidence", rank: 0, occurrence,
      sample: { attempt: "2", step: "250" } }, async () => null);
    await load("probe/0/2/1/7");
    assert.equal(ctx.inspect.current().pin.sample.step, "250");
    assert.equal(view.element.open, false);
    pin("190", { occurrence: finding.key });
    await page.until(body, () => "incident pin did not reveal its evidence");
    await load(finding.address);
    assert.equal(ctx.inspect.current().pin.sample.step, "190");
    assert.equal(ctx.inspect.current().pin.stale, true);
    view.element.open = false;
    ctx.place.selection = { ...finding, lost: true };
    pin("286", { occurrence: finding.key });
    assert.equal(view.element.open, false);
  }),
  "hidden and unverified switches discard the previous pin body immediately": onOpenPage(async (page) => {
    const { state, view, pin, body } = await mountedInspector(page, () => discovery("a"));
    view.update();
    pin("250");
    await page.until(body, () => "first pin unavailable");
    const wasHidden = document.hidden;
    try {
      document.hidden = true;
      pin("286");
      assert.equal(body(), null);
      assert.equal(state.evidence, null);
    } finally {
      document.hidden = wasHidden;
    }
    view.update();
    await page.until(() => state.evidence?.point.sample.step === "286", () => "no new evidence");
    assert.ok(body());
    view.element.open = false;
    pin("250");
    assert.equal(body(), null);
  }),
  "a failed first disclosure backs off and resumes the same visible pin": onOpenPage(async (page) => {
    let failed = true;
    const clock = page.hold();
    const { state, view, pin } = await mountedInspector(page, () => failed ? BUSY : discovery("b"));
    pin("286");
    view.update();
    await new Promise(setImmediate);
    assert.equal(clock.waits(), "5000");
    failed = false;
    await clock.fire();
    await new Promise(setImmediate);
    assert.equal(state.evidence?.point.sample.step, "286");
  }),
  "discovery can refresh an unbound occurrence but never retargets a generation-bound pin": onOpenPage(async (page) => {
    let generation = "a";
    const { ctx, state, view, pin } = await mountedInspector(page, () => discovery(generation));
    pin("250");
    view.update();
    await page.until(() => state.evidence, () => "no first evidence");
    generation = "b";
    view.element.open = false;
    view.update();
    view.element.open = true;
    view.update();
    await new Promise(setImmediate);
    assert.equal(state.evidence?.generation, generation.repeat(32));
    pin("286", { generation: "a".repeat(32), id: "c".repeat(64) });
    await new Promise(setImmediate);
    assert.equal(ctx.inspect.current().pin.stale, true);
    assert.equal(state.evidence, null);
  }),
  "returning with a fresh context revalidates the same pin after an aborted read": onOpenPage(async (page) => {
    const { ctx, state, view, pin } = await mountedInspector(page, () => discovery("c"));
    const first = new AbortController();
    ctx.signal = first.signal;
    const verify = () => ctx.inspect.observe({ summary: {}, status: { server_running: true }, ranks: [{ rank: 0, attempt: 2, last_step: 320 }] });
    verify();
    pin("250");
    view.update();
    first.abort();
    ctx.signal = new AbortController().signal;
    verify();
    view.update();
    await new Promise(setImmediate);
    assert.equal(state.evidence?.point.sample.step, "250");
  }),
  async "declared scan gaps outside the selected training step cannot erase complete calls"() {
    const { loadInvestigation } = await import("../../ui/js/investigation-data.js");
    const point = { run: "holes", rank: 0, sample: { step: "2", attempt: "12" } };
    const id = "e".repeat(64), generation = "a".repeat(32);
    const descriptor = { reader: "record", rank: 0, attempt: "12", id, family: "clipping", name: "calls", version: 1 };
    const item = { status: "available", attempt: "12", ordinal: "1", step: "2", omitted: 0, value: call({ norm: .25 }) };
    const result = (steps, missing_omitted = 0) => loadInvestigation(point, new AbortController().signal, async (path) => {
      const missing_ranges = steps.map((step) => ({ domain: "step", first: step, last: step, rank: 0, attempt: "12" }));
      const gaps = { generation, missing_omitted, missing_ranges };
      return path.includes("/read?") ? { ...gaps, mode: "rows", rank: 0, resolution: "exact", history: "resolved",
        id, descriptor, items: [item], complete: false, status: "available" } :
        { ...gaps, scan_complete: false, scan_in_progress: false, items: [descriptor] };
    });
    assert.equal((await result(["1", "3"])).result, "one");
    assert.equal((await result(["2"])).result, "unknown");
    assert.equal((await result(["1"], 1)).result, "unknown");
  },
  "a changed spike judgment retires a held pin while a missing row alone leaves it intact": onOpenPage(async (page) => {
    const run = "spike-proof";
    const incident = { kind: "grad_spike", rank: 0, attempt: 1, step: 190, spike_steps: [190, 250, 286], grad_norm: 14 };
    const reply = runAnswers(run, { state: "finished", attempt: 2, last: 320, incidents: [incident], report: { run_id: run } });
    const other = runAnswers("other-run", { state: "finished", attempt: 2, last: 320, incidents: [incident] });
    let missing = false, revised = false, matched = false;
    const clock = page.hold();
    const requests = page.serve((path) => {
      if (path.startsWith("./v1/runs/other-run")) return other(path);
      if (path.includes("/measurements?")) return discovery("b");
      if (path.includes("/rows?") && path.includes("from_step=")) {
        const step = Number(new URL(path, "http://localhost").searchParams.get("from_step"));
        return { stored_through: { attempt: 2, step: 320 },
          rows: missing ? [] : [{ run_id: run, rank: 0, attempt: step === 190 ? 1 : 2, step, grad_norm: 2 }] };
      }
      const result = reply(path);
      if (path.endsWith("/report")) result.rebuilds = revised ? 1 : 0;
      if (path.endsWith("/" + run)) result.ranks[0].report.rebuilds = matched ? 1 : 0;
      return result;
    });
    const { main, shell } = await page.open({ view: "incident", key: incidentKey(incident), run });
    const control = shell.shown().ctx.inspect;
    const [, first, next] = Array.from(main.querySelectorAll(".spike-steps button"));
    await first.listeners.click[0]();
    await page.until(() => main.querySelector(".update-readings"), () => "no initial evidence");
    const previous = control.current().pin;
    assert.equal(previous.sample.step, "250");
    missing = true;
    await next.listeners.click[0]();
    assert.equal(control.current().pin, previous);
    missing = false;
    const signal = shell.shown().ctx.signal;
    revised = true;
    await next.listeners.click[0]();
    const pin = control.current().pin;
    assert.equal(pin.stale, true);
    assert.equal(pin.at, previous.at);
    assert.equal(pin.sample.step, "250");
    assert.ok(main.querySelector(".update-readings"));
    assert.equal(signal.aborted, true);
    assert.equal(first.disabled, true);
    assert.ok(main.querySelector(".coverage-now [data-last-known]"));
    assert.equal(main.querySelector(".ribbon .judged"), null);
    assert.ok(main.querySelector(".ribbon .open"));
    assert.equal(main.querySelector(".step-controls"), null);
    requests.length = 0;
    await clock.fire();
    assert.ok(requests.some((path) => path.endsWith("/report")));
    assert.equal(main.querySelector(".spike-steps button").disabled, true);
    assert.equal(main.querySelector(".ribbon .judged"), null);
    assert.ok(main.querySelector(".ribbon .open"));
    await shell.show({ view: "incident", run: "other-run", key: incidentKey(incident) });
    assert.ok(main.querySelector(".ribbon .judged"));
    requests.length = 0;
    await shell.show({ view: "incident", run, key: incidentKey(incident) });
    assert.ok(requests.some((path) => path.endsWith("/report")));
    assert.equal(main.querySelector(".ribbon .judged"), null);
    assert.equal(shell.shown().ctx.revalidating, true);
    matched = true;
    await clock.fire();
    assert.equal(main.querySelector(".spike-steps button").disabled, false);
    assert.ok(main.querySelector(".ribbon .judged"));
    assert.equal(control.current().pin.stale, true);
  }),
  "a pending replacement hides but does not erase a restored previous reading": onOpenPage(async (page) => {
    const { state, view, pin, body } = await mountedInspector(page, () => discovery("c"));
    view.update();
    pin("250");
    await page.until(body, () => "no first evidence");
    const previous = state.evidence;
    pin("286", { pending: true, at: undefined });
    assert.equal(body(), null);
    pin("250", { stale: true });
    assert.equal(state.evidence, previous);
    assert.ok(body());
  }),
  "an omission attached to other steps leaves a complete call or empty envelope conclusive"() {
    const descriptor = { family: "clipping", name: "calls", version: 1, status: "available", reason: "omitted",
      first: { step: "1" }, last: { step: "3" } };
    const outside = { descriptor, mode: "rows", items: [], status: "unavailable", complete: false, missing_ranges: [] };
    const item = { step: "2", status: "available", omitted: 0, ordinal: "1", value: call({ norm: .25 }) };
    const calls = { descriptor: { ...descriptor, reason: null }, items: [item] };
    const empty = { descriptor: { ...descriptor, name: "no_call", reason: null }, items: [{ ...item, value: true, ordinal: null }] };
    assert.equal(I.investigationEvidence([outside, calls]).result, "one");
    assert.equal(I.investigationEvidence([empty, outside]).result, "no_call");
    assert.equal(I.investigationEvidence([calls, outside], false).result, "unknown");
    assert.equal(I.investigationEvidence([calls, { ...outside, status: "ambiguous" }]).result, "unknown");
    const omitted = { ...outside, items: [{ ...item, omitted: 1, status: "omitted" }] };
    assert.equal(I.investigationEvidence([calls, omitted]).result, "unknown");
  },
  async "a training inspection excludes a broken scalar column at the same step before reading"() {
    const { loadInvestigation } = await import("../../ui/js/investigation-data.js");
    const point = { run: "broken-extra", rank: 0, sample: { attempt: "7", step: "2" } };
    const catalog = discovery("a");
    const calls = { id: "b".repeat(64), reader: "record", rank: 0, attempt: "7", attachment: "training",
      family: "clipping", name: "calls", version: 1, status: "available" };
    const column = { ...calls, id: "c".repeat(64), family: "column", name: "extra_json", attachment: "scalar", status: "unreadable" };
    const read = () => loadInvestigation(point, new AbortController().signal, async (path) => {
      if (!path.includes("/read?")) return { ...catalog, items: [column, calls] };
      const descriptor = path.includes(column.id) ? column : calls;
      assert.equal(descriptor.attachment, "training");
      const item = { step: "2", attempt: "7", status: "available", omitted: 0, ordinal: "1", value: call({ norm: .25 }) };
      return { ...catalog, mode: "rows", id: descriptor.id, descriptor, rank: 0, history: "resolved", resolution: "exact",
        items: [descriptor === calls ? item : { step: "2", attempt: "7", status: "unreadable" }] };
    });
    assert.equal((await read()).result, "one");
    column.attachment = "training";
    assert.equal((await read()).clipGap, "unreadable");
  },
  async "a displaced historical grid coordinate reads only its verified attempt without a metric selector"() {
    const { gridTraining, gridTrainingRow } = await import("../../ui/js/logic/grid.js");
    const { loadInvestigation } = await import("../../ui/js/investigation-data.js");
    const scope = gridTraining("historical", { first: 1, last: 10, ranks: [{ rank: 3, attempt: 7, last_step: 10 }] }, { attempt: "99" }, 3);
    const row = (attempt) => ({ rows: [{ run_id: "historical", step: 9, rank: 3, attempt }], stored_through: { attempt: 7, step: 10 } });
    const point = gridTrainingRow(row(99), scope.coordinate("9"), 35, row(7));
    assert.equal(point.displaced, true);
    assert.equal(I.inspectionStatus(point), "ready");
    assert.equal(I.inspectionStatus({ ...point, stale: true }), "previous");
    const descriptor = { id: "c".repeat(64), rank: 3, reader: "record", attempt: "99", family: "training", name: "clip_grad_norm" };
    const evidence = await loadInvestigation(point, new AbortController().signal, async (path) => {
      const query = new URL(path, "http://localhost").searchParams;
      assert.equal(query.get("rank"), "3");
      assert.equal(query.get("attempt"), "99");
      if (!query.has("id")) return { ...discovery("a"), items: [descriptor] };
      return { ...discovery("a"), id: descriptor.id, rank: 3, descriptor, mode: "point", history: "historical",
        resolution: "exact", status: "available", items: [{ status: "available", step: "9", attempt: "99", displaced: true, value: 12 }] };
    });
    assert.equal(evidence.aggregate, 12);
  },
  "a stored report and its rank tip support manual spikes without watcher ownership": onOpenPage(async (page) => {
    const run = "stored-spikes";
    const incident = { kind: "grad_spike", rank: 0, attempt: 1, step: 190, spike_steps: [190, 250], grad_norm: 14 };
    const answer = runAnswers(run, { state: null, attempt: 2, last: 320, incidents: [incident], report: { run_id: run } });
    const requests = page.serve((path) => {
      if (path.includes("/measurements?")) return discovery("d");
      if (path.includes("/series?")) return { points: [[190, 14], [250, 2]], of: 2 };
      if (!path.includes("/rows?")) return answer(path);
      const step = Number(new URL(path, "http://localhost").searchParams.get("from_step") ?? 1);
      return { stored_through: { attempt: 2, step: 320 },
        rows: [{ run_id: run, rank: 0, attempt: step <= 190 ? 1 : 2, step, grad_norm: step === 190 ? 14 : 2 }] };
    });
    const { main, shell } = await page.open({ view: "incident", key: incidentKey(incident), run }, { polls: false });
    const inspect = shell.shown().ctx.inspect;
    inspect.choose("pin", { run, rank: 0, sample: { attempt: "1", step: "190" }, at: 1 });
    await new Promise(setImmediate);
    assert.ok(requests.some((path) => path.endsWith("/report")));
    assert.ok(!inspect.current().pin.stale);
    const [, secondary] = Array.from(main.querySelectorAll(".spike-steps button"));
    assert.equal(secondary.disabled, false);
    await secondary.listeners.click[0]();
    assert.equal(inspect.current().pin.sample.attempt, "2");
    assert.equal(inspect.current().pin.sample.step, "250");
    assert.equal(main.querySelector(".step-controls button[aria-pressed]").disabled, true);
    assert.ok(!inspect.current().following);
  }),
  "a stored incident charts and inspects its own rank even when the listing stops earlier": onOpenPage(async (page) => {
    const run = "stored-extent";
    const incident = { rank: 1, attempt: 2, kind: "grad_spike", step: 190, spike_steps: [190, 250], grad_norm: 14 };
    const earlier = { ...incident, rank: 0, step: 5, spike_steps: [5] };
    const answer = runAnswers(run, { state: null, attempt: 2, ranks: [0, 1], last: 320,
      incidents: [earlier, incident], report: { run_id: run, incidents: [incident] } });
    let first = 101, last = 320;
    const ranges = [];
    page.serve((path) => {
      const query = new URL(path, "http://localhost").searchParams;
      if (path.includes("/measurements?")) return discovery("b");
      if (path.includes("/series?")) {
        const from = Number(query.get("from_step")), to = Number(query.get("to_step"));
        ranges.push([from, to]);
        return { points: [[190, 14], [250, 2]].filter(([step]) => step >= from && step < to), of: 2 };
      }
      if (!path.includes("/rows?")) return answer(path);
      const rank = path.includes("/ranks/1/") ? 1 : 0;
      const step = Number(query.get("from_step") ?? (rank ? first : 1));
      return { stored_through: { attempt: 2, step: rank ? last : 10 },
        rows: [{ run_id: run, rank, attempt: 2, step, grad_norm: step === 190 ? 14 : 2 }] };
    });
    const { main, shell } = await page.open({ view: "incident", key: incidentKey(incident), run }, { polls: false });
    assert.deepEqual(ranges.at(-1), [101, 321]);
    const { incidentHref } = await import("../../ui/js/dom.js");
    const visibleLinks = () => Array.from(main.querySelectorAll(".ribbon a"), (link) => link.getAttribute("href"));
    assert.deepEqual(visibleLinks(), [incidentHref(run, incidentKey(incident))]);
    assert.ok(main.querySelector(".ribbon .em .em-mark"));
    const control = shell.shown().ctx.inspect;
    main.querySelector(".inspect-step").value = "250";
    await main.querySelector(".pin-step").listeners.click[0]();
    assert.equal(control.current().pin.rank, 1);
    assert.equal(control.current().pin.sample.step, "250");
    assert.equal(control.current().pin.reading, 2);
    assert.equal(main.querySelector(".point-action[aria-current]").getAttribute("data-step"), "250");
    assert.ok(!control.current().following);
    first = 151;
    last = 330;
    await shell.refresh();
    assert.deepEqual(ranges.at(-1), [151, 331]);
    await main.querySelector(".step-zoom").listeners.click[0]();
    assert.ok(ranges.at(-1)[0] >= 151 && ranges.at(-1)[1] <= 331);
    assert.deepEqual(visibleLinks(), [incidentHref(run, incidentKey(incident))]);
    first = 180;
    last = 260;
    await shell.refresh();
    assert.deepEqual(ranges.at(-1), [180, 261]);
    last = 2 ** 52;
    const latest = ranges.at(-1);
    await shell.refresh();
    assert.equal(ranges.at(-1), latest);
    assert.equal(main.querySelector(".inspect-step"), null);
  }),
  "the ribbon clips intersecting spans and distinguishes out-of-range from undated incidents"() {
    const outside = [{ kind: "non_finite", step: 1, last_step: 99 }, { kind: "non_finite", step: 110 }];
    const incidents = [outside[0], { kind: "grad_spike", step: 95, last_step: 100 }, { kind: "grad_spike", step: null },
      outside[1], { kind: "grad_spike", step: 109, last_step: 115 }, { kind: "grad_spike", step: 97, last_step: 113 }];
    const range = { first: 100, last: 109, judged: null, ranks: [] };
    const layout = ribbonLayout({ ...range, incidents, x0: 5, x1: 105 });
    assert.deepEqual(layout.rows, ["observation"]);
    assert.deepEqual(layout.spans.map(({ index, x, w, first, last }) => [index, x, w, first, last]),
      [[1, 5, 10, 95, 100], [4, 95, 10, 109, 115], [5, 5, 100, 97, 113]]);
    assert.equal(layout.incidentLabel, "3 incidents shown. 2 incidents outside this range. 1 incident has no known step");
    assert.equal(ribbonCaptionText({ ...range, incidents: outside }), ribbonCaptionText({ ...range, incidents: [] }));
    assert.notEqual(ribbonCaptionText({ ...range, incidents }), ribbonCaptionText({ ...range, incidents: [] }));
  },
  async "a zoomed incident chart shades only intersecting steps and keeps its real lead"() {
    const { bandDrawn, incidentMarks } = await import("../../ui/js/logic/series.js");
    const span = { first: 190, last: 286 };
    const extent = { first: 101, last: 320 };
    for (const range of [{ first: 101, last: 189 }, { first: 287, last: 320 }]) {
      assert.equal(bandDrawn(span, extent, range), false);
    }
    const partial = { first: 211, last: 320 };
    assert.equal(bandDrawn(span, extent, partial), true);
    assert.equal(bandDrawn(span, extent, { first: 286, last: 286 }), true);
    assert.equal(incidentMarks(span, extent, partial),
      "The shaded band shows part of the incident (steps 190 to 286). The lead at step 190 is outside this view.");
    assert.equal(incidentMarks(span, extent, { first: 287, last: 320 }),
      "The incident covers steps 190 to 286. The lead at step 190 is outside this view.");
    assert.equal(incidentMarks(span, extent, { first: 101, last: 190 }),
      "The shaded band shows part of the incident (steps 190 to 286). The mark at the top is step 190.");
  },
  async "an offscreen selection leaves visible ribbon hits undimmed and no phantom miniature mark"() {
    const { drawRibbon, miniRibbon } = await import("../../ui/js/ribbon.js");
    const { element } = await import("./fake-dom.mjs");
    const incidents = [9, 10, 11].map((step) => ({ kind: "grad_spike", step }));
    const options = { first: 10, last: 10, incidents, run: "narrow", keys: incidents.map(incidentKey), emphasis: 0 };
    const holder = element("div");
    drawRibbon(holder, options);
    assert.equal(holder.querySelector(".has-emphasis"), null);
    assert.equal(holder.querySelectorAll(".span-hit").length, 1);
    assert.equal(miniRibbon(options).querySelectorAll(".span-observation").length, 1);
  },
  "the incident extent does not borrow listing progress for absent or unverified rank rows"() {
    const data = { first: 1, last: 10, progress: 10, status: null, statusMissing: true };
    const tip = { first: 101, step: 320, attempt: 2 };
    assert.deepEqual(I.incidentExtent(data, tip), { first: 101, last: 320 });
    assert.equal(I.incidentExtent(data, null), null);
    assert.equal(I.incidentExtent({ ...data, statusMissing: false }, null), null);
    assert.deepEqual(I.incidentExtent({ ...data, statusMissing: false, status: {} }, null), { first: 1, last: 10 });
    assert.equal(data.progress, 10);
    assert.equal(data.last, 10);
  },
};
