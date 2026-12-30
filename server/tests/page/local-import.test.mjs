import assert from "node:assert/strict";
import { localProbeTables } from "../../ui/js/logic/probes.js";
import { createHash } from "node:crypto";
import { inspectLocal, localMatch, localPanel } from "../../ui/js/logic/local.js";

const digest = (value) => createHash("sha256").update(value).digest("hex");
const bytes = (value) => new TextEncoder().encode(typeof value === "string" ? value : JSON.stringify(value));
const inspect = (value) => inspectLocal(bytes(value), "trial");
const fields = "training_loss skipped_updates gradient_trend update_trends weight_trends weight_jumps head_trends attention_trends expert_load replica activation_across_ranks batch_plan loss_weighting microbatches slices memory checkpoint_tensors resume_config resume_position";

// An undivided single-rank export with one finding, as produced by tensorquill.offline.export_summary.
function report(history = "first") {
  return {
    schema_version: 1, source_version: 1, source_kind: "rank_file", generated_at_utc: "2026-12-26T10:30:00Z",
    provenance: "user_supplied", scope: [0],
    identity: { run: digest("trial"), revision: digest("sealed"), ranks: [
      { rank: 0, launch: digest("launch"), attempt: "15", first_step: "7", last_step: "7", training_history: digest(history) },
    ] },
    omissions: { findings: 0, unsupported: 0, narrowed: 0, source_limitations: 0, not_read: 0 },
    coverage: {
      blocks: { ...Object.fromEntries(fields.split(" ").map((key) => [key, "not_recorded"])),
        watchdog: "not_from_records", flight_recorder: "not_from_records", traincheck: "not_from_records" },
      world_size: null, earlier_spans: [], recomputed: [], stored_states: [], flight_recorder: null, stale_or_unjudged_stored: [],
      unjudged: [], missing: [], lines_left_out: null, stopped: [], external: { traincheck: "not_configured", flight_recorder: "not_configured" },
      degraded: [], unread_incidents: [], records: "read", records_unreadable: [], pending: 2, optional: 40,
    },
    payload: { total: 1, findings: [
      { index: 1, kind: "non_finite", rank: 0, basis: "selected", members: [0], in_scope: [0], attempt: "15", step: "7", training_rows: 1, occurrences: null },
    ] },
  };
}

function memoryReport() {
  const doc = report();
  const peer = { ...doc.identity.ranks[0], rank: 1 };
  doc.source_kind = "records_folder";
  doc.identity.ranks.push(peer);
  doc.scope.push(1);
  for (const [k, state] of Object.entries(doc.coverage.blocks)) {
    if (state === "not_recorded") doc.coverage.blocks[k] = "not_in_judged_evidence";
  }
  const peaks = { 0: "1073741824", 1: "3221225472" };
  doc.coverage.memory_inputs = doc.scope.map((rank) => ({
    rank, state: "checked", reason: null, attempt: "15", step: "7", peak_allocated: peaks[rank],
  }));
  Object.assign(doc.coverage, { offline_checks: [{ check: "memory_imbalance", value: "checked", enough_history: true }],
    offline_waiting: [], offline_disabled: [], origins: {}, file_results: {} });
  const memory = { ranks: [1], median_peak_allocated: 2147483648, peak_allocated: peaks };
  const finding = { index: 1, kind: "memory_imbalance", rank: null, basis: "run", members: [], in_scope: [],
    attempt: null, step: "7", training_rows: null, occurrences: null, memory };
  doc.payload.findings = [finding];
  return { doc, peaks, memory, finding };
}

function researchRow(family, data) {
  const basis = report();
  const doc = { ...basis, basis, source_kind: "research", coverage: [{ rank: 0, state: "observed", records: 1, omitted: 0 }],
    payload: [{ id: digest("entry"), family, rank: 0, step: "7", status: "complete", data }] };
  delete doc.omissions;
  return doc;
}

function experiment(...rows) {
  const doc = researchRow("score", null);
  doc.identity.ranks[0].last_step = "80";
  doc.coverage[0].records = rows.length;
  doc.payload = rows.map(([family, data, step = "7", status = "complete"], i) =>
    ({ id: digest(String(i)), rank: 0, step, status, family, data }));
  return doc;
}

const checkpoint = (ordinal) => ({ checkpoint: digest("save" + ordinal), attempt: "15", ordinal: String(ordinal) });
const prefix = { launch: digest("launch"), training_history: digest("first"), through_step: "7",
  verified_from_start: true, elapsed_ns: "0", unique_valid_tokens: null };
const metric = { ...Object.fromEntries("source evaluator settings task dataset revision split scorer key reduction population"
  .split(" ").map(key => [key, digest(key)])), unit: "points", direction: "higher", count: 2, status: "complete" };
const score = (ordinal, value, extra = {}) => ({ checkpoint: checkpoint(ordinal), verified: true,
  arrived_at_utc: "2026-12-26T10:30:00Z", score: { ...metric, value }, baseline: null,
  target: 3, interval: null, ...extra });

export const tests = {
  async "supplied windows separate union overlap, work, compiler diagnostics, host waits and logical bytes by backend"() {
    const doc = report();
    const owner = { rank: 0, attempt: "15", step: "7", cycle: 0, backend: "native", version: "2.6.0",
      device: "cuda", device_index: 0, unit: "ms", clock: 1, start: "0", end: "7", state: "observed", omitted: 0 };
    const span = (activity, start, end, stream = 0) => ({ activity, start, end, stream, clock: 1, shape: null });
    const device = { ...owner, kind: "device", data: [span("communication", "0", "4"), span("communication", "2", "6", 1),
      span("compute", "3", "7", 2)], result: { events: 3, work_ms: 12, elapsed_ms: 7, communication_work_ms: 8,
      communication_ms: 6, compute_ms: 4, overlap_ms: 3, overlap_percent: 50, gaps: [] } };
    const payload = [device, { ...device, backend: "nccl", data: [span("communication", "0", null)],
      result: { events: null, work_ms: null, elapsed_ms: null, communication_work_ms: null, communication_ms: null,
        compute_ms: null, overlap_ms: null, overlap_percent: null, gaps: ["missing_endpoint"] } },
    { ...owner, kind: "host", device: "cpu", data: [span("wait", "0", "3")],
      result: { events: 1, wait_ms: 3, work_ms: 3, elapsed_ms: 3, gaps: [] } },
    { ...owner, kind: "compiler", data: { spans: [span("compile", "0", "2")], recompile: [{ at: "1", reason: "guard", shape: null }],
      graph_break: [], fallback: null }, result: { compile_ms: 2, compile_work_ms: 2, recompile: 1, graph_break: 0, fallback: null, gaps: [] } },
    { ...owner, kind: "collective", data: { input: { elements: "10", width: 4 }, output: null },
      result: { logical_input_bytes: "40", logical_output_bytes: null, gaps: [] } }];
    payload.push({ ...owner, cycle: 1, backend: "inductor", kind: "compiler",
      data: { spans: null, recompile: [{ at: "4", reason: "shape", shape: [8, 5] }],
        graph_break: [{ at: "7", reason: "control_flow", shape: null }], fallback: [{ at: "6", reason: "backend_decision", shape: null }] },
      result: { compile_ms: null, compile_work_ms: null, recompile: 1, graph_break: 0, fallback: 1, gaps: [] } });
    payload.push({ ...owner, cycle: 1, kind: "device", state: "unavailable", data: [], result: { gaps: ["unavailable"] } });
    doc.identity.ranks.push({ ...doc.identity.ranks[0], rank: 1 });
    Object.assign(doc, { source_kind: "traces", scope: [0, 1], coverage: [{ rank: 0, state: "observed", windows: payload.length },
      { rank: 1, state: "missing", windows: 0 }],
      omissions: { windows: 0 }, payload });
    const subject = await inspect(JSON.stringify(doc).replace(/("(?:\w+_ms|overlap_percent)":\d+)/g, "$1.0"));
    const { tables } = localPanel({ subject, match: "separate" }, { view: "ranks", run: "trial" });
    const rows = (title) => tables.find(t => t.title === title).rows.map(row => row.map(String));
    const deviceRows = rows("Device execution and communication");
    assert.deepEqual(deviceRows[0].slice(0, 12), ["0", "15", "7", "native", "50", "3", "6", "4", "8", "12", "7", "3"]);
    assert.deepEqual(deviceRows[1].slice(3, 5), ["nccl", "—"]);
    assert.ok(deviceRows[1].includes("missing endpoint"));
    assert.ok(deviceRows[2].includes("unavailable"));
    assert.deepEqual(rows("Source coverage")[1], ["1", "missing", "0", "0"]);
    assert.equal(deviceRows[0].at(-1), "0, 1, 2");
    assert.deepEqual(rows("Compiler diagnostics")[0].slice(4, 9), ["2", "2", "1", "0", "—"]);
    assert.equal(rows("Host execution")[0][4], "3");
    const events = rows("Reported intervals");
    assert.deepEqual(events.slice(0, 3).map(row => row.slice(4, 9)), [
      ["communication", "0", "0", "4", "1"], ["communication", "1", "2", "6", "1"], ["compute", "2", "3", "7", "1"],
    ]);
    assert.deepEqual(events[3].slice(3, 8), ["nccl", "communication", "0", "0", "—"]);
    assert.ok(events[3].includes("missing endpoint"));
    assert.deepEqual(rows("Compiler events").map(row => row.slice(3, 8)), [
      ["native", "recompile", "1", "guard", "Inside"], ["inductor", "recompile", "4", "shape", "Inside"],
      ["inductor", "graph break", "7", "control flow", "Outside"], ["inductor", "fallback", "6", "backend decision", "Inside"],
    ]);
    assert.deepEqual(rows("Collective payloads")[0].slice(4, 6), ["40", "—"]);
  },
  async "a mismatched baseline leaves the linked score eligible for ranking"() {
    const a = score(1, 0.85, { baseline: { ...metric, value: 0.8 } });
    const b = score(2, 1, { baseline: { ...metric, value: 1, split: digest("other") } });
    const doc = await inspect(experiment(["score", a], ["score", b], ["score", score(3, 2)],
      ["save", checkpoint(2)], ["save", checkpoint(1)]));
    const [positive, mismatch, absent] = doc.payload.map(row => row.result);
    assert.ok(positive.linked && positive.eligible && positive.favorable && Math.abs(positive.delta - 0.05) < 1e-15);
    assert.deepEqual(mismatch, { linked: true, eligible: true, delta: null, favorable: null });
    assert.deepEqual(absent, { linked: false, eligible: false, delta: null, favorable: null });
  },

  async "independent seed differences exclude repeats and retain one observed pair without spread"() {
    const record = (variant, seed, value) => ({ variant: digest(variant), seed: digest(seed), score: { ...metric, value } });
    const runs = [record("A", "1", 5), record("B", "2", 2), record("B", "1", 4), record("A", "2", 5)];
    const read = async (list, independent = true) => (await inspect(experiment(["seeds",
      { left: digest("A"), right: digest("B"), independent, metric, runs: list }]))).payload[0].result;
    const result = await read(runs);
    assert.deepEqual(result.pairs.map(p => Number(p.delta)).sort(), [1, 3]);
    assert.equal(result.count, 2);
    assert.equal(result.mean, 2);
    assert.equal(result.sample_sd, Math.SQRT2);
    assert.deepEqual(await read([...runs].reverse()), result);
    const retry = await read([...runs, runs[3]]);
    assert.equal(retry.count, 1);
    assert.equal(retry.mean, null);
    assert.equal(retry.sample_sd, null);
    assert.equal((await read(runs, false)).sample_sd, null);
  },

  async "save progress belongs to its original history and cannot come from a score selector"() {
    const saved = (n, changes = {}) => ["save", { ...checkpoint(n), progress: { ...prefix, ...changes } }];
    const doc = await inspect(experiment(saved(1)));
    assert.equal(doc.payload[0].data.progress.elapsed_ns, "0");
    for (const changes of [{ through_step: "8" }, { verified_from_start: 1 }, { launch: digest("b") },
      { training_history: digest("new") }, { elapsed_ns: -1 }, { unique_valid_tokens: "02" }, { extra: null }]) {
      await assert.rejects(inspect(experiment(saved(1, changes))), /invalid/);
    }
    await assert.rejects(inspect(experiment(["score", score(1, 3, { checkpoint: saved(1)[1] })])), /invalid/);
    const a = saved(1, { elapsed_ns: "8", unique_valid_tokens: "9007199254740993" });
    const b = saved(2, { elapsed_ns: null });
    for (const changes of [{ elapsed_ns: "7" }, { elapsed_ns: null, unique_valid_tokens: "9007199254740992" }]) {
      await assert.rejects(inspect(experiment(saved(3, changes), b, a)), /invalid/);
    }
  },

  async "physical counters retain device scope, directional rates and independent gaps at their measured window"() {
    const doc = report();
    const common = { rank: 0, attempt: "15", step: "7", device: "abcdef1234567890abcdef12", shared: true,
      session: 1, clock: 4, permission: "granted", state: "observed" };
    const rate = (value, reason = null) => ({ unit: "B/s", value, reason });
    const ratio = (value, reason = null) => ({ unit: "%", value, reason });
    const dcgm = { ...common, tool: "dcgm", version: "4.8.0", start_ns: "1", end_ns: "100", link: null,
      data: { accounting: "headers_and_payload", supported: [1002,1004,1009,1010,1011,1012],
        fields: [[1002,.4],[1004,.25],[1009,120],[1010,80],[1011,90]].map(([id,value]) =>
          ({ id, unit: id < 1009 ? "ratio" : "B/s", state: "observed", value })) },
      result: { sm_active: ratio(40), tensor_active: ratio(25), dram_active: ratio(null,"unsupported"),
        pcie_tx: rate(120), pcie_rx: rate(80), nvlink_tx: rate(90), nvlink_rx: rate(null,"missing") } };
    const kernel = { ...common, tool: "ncu", version: "2026.2.1", start_ns: "100", end_ns: "100000100", action: 2,
      data: { supported: true, dram_bytes: "1000000000", duration_ns: "100000000" },
      result: { dram_bandwidth: rate(10000000000) } };
    const link = { ...dcgm, link: 3, data: { ...dcgm.data, supported: [1011,1012], fields: [
      { id: 1011, unit: "B/s", state: "unreliable", value: null },
      { id: 1012, unit: "B/s", state: "observed", value: 0 }] },
      result: { nvlink_tx: rate(null,"unreliable"), nvlink_rx: rate(0) } };
    const paused = { ...kernel, action: 3, state: "paused", start_ns: "100000100", end_ns: "200000100",
      result: { dram_bandwidth: rate(null, "paused") } };
    Object.assign(doc, { source_kind: "devices", coverage: [{ rank: 0, dcgm: "observed", ncu: "observed" }],
      omissions: [], payload: [dcgm, link, kernel, paused] });
    const { tables, preview } = localPanel({ subject: await inspect(doc), match: "separate" }, { run: "trial", view: "ranks" });
    const traffic = tables.find((t) => t.columns.includes("PCIe TX (B/s)"));
    assert.deepEqual(traffic.rows[0], [common.device + " · shared", "DCGM 4.8.0 · GPU", "Clock 4 · [1, 100)", "0 / 15 / 7", 1,
      40, 25, "unsupported", 120, 80, 90, "missing"]);
    assert.equal(traffic.rows[1][1], "DCGM 4.8.0 · Link 3");
    assert.deepEqual(traffic.rows[1].slice(-2), ["unreliable", 0]);
    const kernels = tables.find((t) => t.columns.includes("DRAM bandwidth (B/s)"));
    assert.deepEqual(kernels.rows.map((row) => row.slice(-2)), [[2,10000000000],[3,"paused"]]);
    assert.ok(!preview.includes(common.device));
    dcgm.data.fields[0] = { id: 1002, unit: "ratio", state: "unreliable", value: null };
    dcgm.result.sm_active = ratio(null, "unreliable");
    const limited = localPanel({ subject: await inspect(doc), match: "separate" }, { run: "trial", view: "ranks" });
    const gpu = limited.tables.find((t) => t.columns.includes("SM active (%)")).rows[0];
    assert.deepEqual(gpu.slice(5, 10), ["unreliable", 25, "unsupported", 120, 80]);
  },
  "a fused gap preserves the observed nonfinite output but supplies no trace transition"() {
    const row = { rank: 0, step: "4", attempt: "1", kind: "operations", state: "observed", cycle: 2,
      backend: "eager", version: "2.6.0", device: "cpu", device_index: 0, start: "0", end: "9", unit: "ms",
      data: { context: { layer: 2, mode: "eval", dtype: "float32", shape: [2], stage: "activation", sampled: 2 },
        operations: [{ order: 1, operation: 4, at: "1", input: "finite", output: "nonfinite", fused: true },
          { order: 0, operation: 3, at: "0", input: "finite", output: "finite", fused: false }] },
      result: { first_nonfinite: { operation: 4, order: 1, at: "1" }, transition: null, gaps: ["fused"] } };
    const tables = localProbeTables({ source_kind: "traces", payload: [row] });
    const observed = tables.find((t) => t.columns.includes("First observed operation"));
    assert.deepEqual(observed.rows[0].slice(-4), [4, 1, "1 ms", "Unavailable"]);
    assert.deepEqual(tables.find((t) => t.columns.includes("Operation")).rows.map((r) => r[3]), [0, 1]);
  },
  async "validated representation, scale and recurrent results retain measured zeros and suppress unsupported deltas"() {
    const names = "input mask layer axes heads reader version sampling positions device stage".split(" ");
    const probe = { ...Object.fromEntries(names.map((key) => [key, digest(key)])), mode: "train", dtype: "float32",
      shape: [8, 8], rows: 4, features: 2, valid: 4, first_step: "7" };
    const result = async (family, data) => (await inspect(researchRow(family, { probe, ...data }))).payload[0].result;
    const axes = { centered_energy: [2, 2], nonzero: 4, mean_cosine: -1 / 3, mean_l2: 1 };
    assert.deepEqual(await result("representation", axes), { sampled: true, effective_rank: 2, variance: .5, pairs: 6 });
    assert.deepEqual(await result("representation", { ...axes, centered_energy: [0, 0], mean_cosine: 1 }),
      { sampled: true, effective_rank: null, variance: 0, pairs: 6 });
    const qk = { q_stage: digest("q"), k_stage: digest("k"), alpha: -.5, q_rms: 1, k_rms: 1, dimension: 4 };
    assert.equal((await result("attention", qk)).estimated_scale, -1);
    assert.equal((await result("attention", { ...qk, q_stage: null })).estimated_scale, null);
    assert.equal((await result("attention", { ...qk, alpha: 1e308, q_rms: 1e308, k_rms: 1e-310 })).estimated_scale, 1.9999999999999938e306);
    assert.equal((await result("inactivity", { probe: { ...probe, features: 8 }, always_zero: 2 })).inactive_share, .25);
    const state = { sequence: digest("s"), segment: digest("first"), index: "2", state_rms: 2,
      previous_segment: digest("first"), previous_index: "1", change_rms: 3 };
    assert.equal((await result("recurrent", state)).change_rms, 3);
    assert.equal((await result("recurrent", { ...state, previous_segment: digest("reset") })).change_rms, null);
    assert.equal((await result("recurrent", { ...state, previous_index: "0" })).change_rms, null);
    const subject = await inspect(researchRow("recurrent", { probe, ...state, change_rms: 912,
      previous_segment: digest("reset") }));
    const { tables, preview } = localPanel({ subject, match: "separate" }, { run: "trial", view: "model" });
    const stateRows = tables.find((t) => t.columns.includes("State RMS")).rows;
    assert.ok(stateRows[0].includes(2));
    const support = tables.find((t) => t.columns.includes("Valid rows"));
    assert.ok(support.rows[0].includes("unavailable"));
    assert.ok(!JSON.stringify(tables).includes("912"));
    assert.ok(!JSON.stringify(tables).includes(probe.input));
    assert.ok(!preview.includes(state.sequence));
  },
  async "a local finding at the same tip needs an independently selected training history"() {
    const first = await inspect(report());
    const later = await inspect(report("late part"));
    const prior = await inspect(report());
    assert.equal(first.payload.findings[0].step, "7");
    assert.equal(localMatch(first), "separate");
    assert.equal(localMatch(first, prior), "exact");
    assert.equal(localMatch(first, later), "separate");
    assert.equal(localMatch(first, later, prior), "historical");
    assert.throws(() => localMatch(first, prior, prior));
    await assert.rejects(inspectLocal(bytes(report()), "other"));
    assert.throws(() => { first.identity.ranks[0].attempt = "16"; });
  },
  async "local JSON bounds include whitespace, decoded keys and strings, and invalid UTF-8"() {
    const raw = JSON.stringify(report());
    const limit = 8 * 1024 * 1024;
    assert.equal((await inspect(raw.padEnd(limit))).scope[0], 0);
    for (const data of [raw.padEnd(limit + 1), raw + " {}", "\ufeff" + raw,
      raw.replace('"rank":0', '"r\\u0061nk":0,"rank":0'), raw.replace('0,"launch"', '1e999,"launch"'),
      raw.replace('"non_finite"', '"\\ud800"'), raw.replace('"non_finite"', '"' + "é".repeat(2049) + '"'),
      "[".repeat(17) + raw + "]".repeat(17), "[" + "0,".repeat(10000) + raw + "]"]) {
      await assert.rejects(inspect(data), { message: "invalid" });
    }
    await assert.rejects(inspectLocal(new Uint8Array([255]), "trial"), { message: "invalid" });
  },
  async "a closed report checks source, interval, finding and every omission before admission"() {
    const raw = JSON.stringify(report());
    await assert.rejects(inspect(raw.replace('"rank":0', '"rank":0.0')));
    for (const change of [
      (d) => { d.match = "exact"; }, (d) => { d.schema_version = 2; }, (d) => { d.source_version = true; },
      (d) => { d.generated_at_utc = "2026-02-29T00:00:00Z"; }, (d) => { d.provenance = "live"; },
      (d) => { d.identity.revision = "hidden"; }, (d) => { d.identity.ranks[0].attempt = "015"; },
      (d) => { d.identity.ranks[0].last_step = "9223372036854775808"; },
      (d) => { d.scope = [0, 0]; }, (d) => { d.omissions.narrowed = 1; }, (d) => { d.coverage.unread_incidents.push(1); },
      (d) => { d.coverage.blocks.traincheck = "carried"; }, (d) => { d.coverage.missing = [0]; },
      (d) => { d.payload.findings[0].kind = "<mark>private</mark>"; }, (d) => { d.payload.findings[0].step = "8"; },
      (d) => { d.payload.findings[0].members = [1]; }, (d) => { d.payload.findings[0].sentence = "private"; },
    ]) {
      const doc = report();
      change(doc);
      await assert.rejects(inspect(doc), { message: "invalid" });
    }
  },
  async "undated violations and missing origins stay separate from training rows and live checks"() {
    const doc = report();
    const c = doc.coverage;
    Object.assign(c, { offline_checks: [{ check: "traincheck_violation", value: "checked", enough_history: true }],
      offline_waiting: [], offline_disabled: [], origins: {}, file_results: { traincheck: { distinct_invariants_violated: 1, first_violation_step: null } } });
    c.blocks.traincheck = c.external.traincheck = "carried";
    const finding = doc.payload.findings[0];
    Object.assign(finding, { kind: "traincheck_violation", basis: "traincheck", rank: null, step: null, attempt: null,
      training_rows: null, members: [], in_scope: [], occurrences: 1,
      traincheck: { distinct_invariants_violated: 1, multiple_files: false, violations: [{ first_step: null, last_step: null, occurrences: 1 }] } });
    const imported = await inspect(doc);
    assert.equal(imported.payload.findings[0].step, null);
    assert.equal(imported.corroboration, undefined);
    finding.step = "7";
    await assert.rejects(inspect(doc));
    finding.step = null;
    c.origins.traincheck = { identity: doc.identity, version: "1", observed_ns: ["1"], latest_training_ns: "0" };
    await inspect(doc);
    c.origins.traincheck.identity = { ...doc.identity, run: digest("other") };
    assert.equal(localMatch(await inspect(doc)), "incompatible");
  },
  async "device windows retain denied readings and reject changed identities, units or observations"() {
    const doc = report();
    const row = { rank: 0, attempt: "15", step: "7", device: "abcdef1234567890abcdef12", shared: true, tool: "ncu",
      version: "2026.2.1", session: 1, clock: 0, action: 1, start_ns: "0", end_ns: "20", permission: "denied", state: "observed",
      data: { supported: true, dram_bytes: "10", duration_ns: "10" },
      result: { dram_bandwidth: { unit: "B/s", value: null, reason: "denied" } } };
    Object.assign(doc, { source_kind: "devices", coverage: [{ rank: 0, dcgm: "missing", ncu: "observed" }], omissions: [], payload: [row] });
    assert.equal((await inspect(doc)).payload[0].result.dram_bandwidth.reason, "denied");
    for (const change of [{ step: "8" }, { version: "<a>" }, { permission: "granted" },
      { result: { dram_bandwidth: { unit: "%", value: null, reason: "denied" } } }]) {
      await assert.rejects(inspect({ ...doc, payload: [{ ...row, ...change }] }));
    }
    await assert.rejects(inspect({ ...doc, payload: [row, row] }));
  },
  async "an operations envelope must agree with its original scope, timing and event owner"() {
    const summary = report();
    const risk = { state: "rank", incident: "non_finite", hours: 0, elapsed_seconds: 0, since_step: "7", until_step: "7", reason: null };
    const doc = { schema_version: 1, summary, scope: [0], risk, observations: [], stops: {}, benchmarks: [], omitted: [], history: null };
    assert.equal((await inspect(doc)).risk.hours, 0);
    await assert.rejects(inspect({ ...doc, scope: [1] }));
    await assert.rejects(inspect({ ...doc, risk: { ...risk, hours: 5 } }));
    await assert.rejects(inspect({ ...doc, observations: [{ rank: 0, source: "transport", at_ms: 4, token: "private" }] }));
    doc.history = { version: 1, cutoff_ms: 30, scope: { run: digest("trial"), launch: digest("launch"), attempt: "15" },
      incomplete: false, overflow: false, events: [{ target: "webhook", alias: 0, revision: 1, at_ms: 0, stage: "configured" }] };
    await inspect(doc);
    doc.history.scope.launch = digest("replacement");
    await assert.rejects(inspect(doc));
  },
  async "research evidence is bound to the separately validated basis, including its withheld rows"() {
    const basis = report();
    const doc = { ...basis, basis, source_kind: "research", coverage: [{ rank: 0, state: "observed", records: 1, omitted: 2 }],
      payload: [{ id: digest("row"), family: "save", rank: 0, step: "7", status: "complete",
        data: { checkpoint: digest("save"), ordinal: "1", attempt: "15" } }] };
    delete doc.omissions;
    assert.equal((await inspect(doc)).coverage[0].omitted, 2);
    await assert.rejects(inspect({ ...doc, basis: report("late") }));
    doc.payload[0].data.attempt = "14";
    await assert.rejects(inspect(doc));
    doc.payload[0].status = "refused";
    doc.payload[0].data = null;
    await inspect(doc);
    doc.payload[0].data = { reason: "<script>" };
    await assert.rejects(inspect(doc));
  },
  async "trace windows retain unavailable intervals and reject unsupported clocks, duplicates and false output"() {
    const doc = report();
    const row = { kind: "host", rank: 0, attempt: "15", step: "7", cycle: 0, backend: "native", version: "2.6.0",
      device: "cpu", device_index: 0, unit: "ms", clock: 0, start: "3", end: "8", state: "unavailable", omitted: 0, data: [], result: { gaps: ["unavailable"] } };
    Object.assign(doc, { source_kind: "traces", coverage: [{ rank: 0, state: "observed", windows: 1 }],
      omissions: { windows: 0 }, payload: [row] });
    assert.equal((await inspect(doc)).payload[0].state, "unavailable");
    for (const bad of [{ unit: "hz" }, { clock: -1 }, { end: "0" }, { result: { gaps: [] } }, { version: "secret" }]) {
      await assert.rejects(inspect({ ...doc, payload: [{ ...row, ...bad }] }));
    }
    doc.coverage[0].windows++;
    doc.payload.push(row);
    await assert.rejects(inspect(doc));
  },
  async "only a validated view fragment and a separate aggregate preview may leave the page"() {
    const { localPreview, shareView } = await import("../../ui/js/logic/local.js");
    const doc = report();
    const first = await inspect(doc);
    const preview = JSON.parse(localPreview(first));
    assert.equal(preview.findings, 1);
    assert.equal(preview.omissions.findings, 0);
    assert.equal(preview.pending, 2);
    assert.equal(preview.provenance, "user_supplied");
    for (const privateValue of ["trial", doc.identity.run, doc.identity.revision, "non_finite", "training_history"]) {
      assert.ok(!localPreview(first).includes(privateValue));
    }
    const route = { view: "incident", run: "trial", key: "rank0:non_finite:7~attempt=15", query: "hidden" };
    assert.equal(shareView(route), "#/runs/trial/incidents/rank0%3Anon_finite%3A7~attempt%3D15");
    for (const change of [{ run: "ghp_hidden" }, { run: "private.example.net" }, { run: "../root" }, { view: "local" },
      { key: "rank0:non_finite:7~param=secret" }, { key: "rank0:non_finite:9007199254740993" }, { legacy: true }]) {
      assert.equal(shareView({ ...route, ...change }), null);
    }
  },
  async "a foreign external origin cannot establish a match or hide independent rank evidence"() {
    const doc = report();
    const c = doc.coverage;
    c.blocks.traincheck = c.external.traincheck = "carried";
    const foreign = { ...doc.identity, run: digest("other") };
    Object.assign(c, { offline_checks: [], offline_waiting: [], offline_disabled: [],
      origins: { traincheck: { identity: foreign, version: "1", observed_ns: ["1"], latest_training_ns: "0" } },
      file_results: { traincheck: { distinct_invariants_violated: 0, first_violation_step: null } } });
    const imported = await inspect(doc);
    assert.equal(localMatch(imported, await inspect(report())), "incompatible");
    assert.equal(imported.payload.findings[0].kind, "non_finite");
  },
  async "removal and replacement invalidate late local reads before they can publish"() {
    const { localFiles } = await import("../../ui/js/local.js");
    let finish, published;
    const deferred = new Promise((resolve) => { finish = resolve; });
    const files = localFiles("trial", (state) => { published = state; }, (file) => file.read);
    const pending = files.choose("subject", { size: 4, read: deferred });
    assert.equal(published.busy, "subject");
    files.remove("subject");
    const current = files.choose("subject", { size: 100, read: Promise.resolve(bytes(report("second"))) });
    await current;
    finish(bytes(report("first")));
    await pending;
    assert.equal(published.subject.identity.ranks[0].training_history, digest("second"));
    await files.choose("reference", { size: 100, read: Promise.resolve(bytes(report())) });
    assert.equal(published.match, "separate");
    await files.choose("earlier", { size: 100, read: Promise.resolve(bytes(report("second"))) });
    assert.equal(published.match, "historical");
    files.remove("reference");
    assert.equal(published.match, "separate");
    assert.equal(published.earlier, undefined);
    await files.choose("subject", { size: 8388609, get read() { throw new Error("private"); } });
    assert.equal(published.error, "large");
    assert.equal(published.subject, undefined);
    files.dispose();
    await files.choose("subject", { size: 200, read: Promise.resolve(bytes(report())) });
    assert.equal(published.subject, undefined);
  },
  async "shell release discards local evidence on A to B to A, including in-flight reads"() {
    const { onOpenPage, runAnswers } = await import("./open-page.mjs");
    const original = globalThis.FileReader;
    const reads = [];
    globalThis.FileReader = class {
      readAsArrayBuffer(file) { this.result = file.data; reads.push(this); }
      abort() { this.onabort(); }
    };
    try {
      await onOpenPage(async (page) => {
        const requested = page.serve((path) => runAnswers(path.split("/")[3], { last: 7 })(path));
        const route = { view: "run", run: "trial" };
        const { main, shell } = await page.open(route, { polls: false });
        const choose = () => {
          const input = main.querySelector(".local-subject");
          const data = bytes(report());
          input.files = [{ size: data.length, data: data.buffer, name: "private" }];
          input.listeners.change[0]();
          assert.equal(input.value, "");
        };
        await new Promise(setImmediate);
        const catalogs = requested.filter(path => path.includes("/measurements?"));
        assert.deepEqual(catalogs.map(path => new URLSearchParams(path.split("?")[1]).get("q")).sort(), ["backward", "training"]);
        const before = requested.length;
        choose();
        reads[0].onload();
        await page.until(() => main.querySelector(".local-copy"), () => "local aggregate not available");
        assert.equal(requested.length, before);
        await shell.show({ view: "curves", run: "trial" });
        assert.ok(main.querySelector(".local-copy"));
        await shell.show({ view: "run", run: "other" });
        assert.equal(main.querySelector(".local-copy"), null);
        await shell.show(route);
        assert.equal(main.querySelector(".local-copy"), null);
        choose();
        await shell.show({ view: "run", run: "other" });
        reads[1].onload();
        await shell.show(route);
        assert.equal(main.querySelector(".local-copy"), null);
      })();
    } finally {
      if (original === undefined) delete globalThis.FileReader;
      else globalThis.FileReader = original;
    }
  },
  async "the comparison identifies a changed history at an identical report revision without exposing tokens"() {
    const { localPanel } = await import("../../ui/js/logic/local.js");
    const subject = await inspect(report());
    const reference = await inspect(report("late part"));
    const earlier = await inspect(report());
    const model = localPanel({ subject, reference, earlier, match: localMatch(subject, reference, earlier) }, { view: "run", run: "trial" });
    assert.equal(model.difference, "history");
    assert.ok(!JSON.stringify(model).includes(subject.identity.ranks[0].training_history));
    const revised = report();
    revised.identity.revision = digest("recomputed");
    const different = await inspect(revised);
    assert.equal(localPanel({ subject, reference: different, match: "separate" }, { view: "run", run: "trial" }).difference, "revision");
  },
  async "a claimed incident cannot place measured risk before all available training windows"() {
    const summary = report();
    const risk = { state: "rank", incident: "non_finite", hours: 0, elapsed_seconds: 0, since_step: "7", until_step: "7", reason: null };
    const doc = { schema_version: 1, summary, scope: [0], risk, observations: [], stops: {}, benchmarks: [], omitted: [], history: null };
    summary.omissions.findings = summary.omissions.unsupported = 1;
    summary.payload.findings = [];
    doc.omitted = [{ index: 1, kind: "non_finite", step: "7", members: [0] }];
    await inspect(doc);
    doc.omitted[0].step = risk.since_step = "6";
    await assert.rejects(inspect(doc));
  },
  async "a research comparison cannot borrow membership or training support from an absent peer"() {
    const basis = report();
    const peer = report();
    peer.identity.run = digest("foreign");
    const data = { primary: basis.identity, reference: peer.identity, peer, same: 0, differs: [], not_said_by: [],
      config_changes: [], state: "no_answer", common: 1, series: digest("metric"), unit: digest("unit"), first: null, points: [] };
    const doc = { ...basis, basis, source_kind: "research", coverage: [{ rank: 0, state: "observed", records: 1, omitted: 0 }],
      payload: [{ id: digest("row"), family: "comparison", rank: 0, step: "7", status: "complete", data }] };
    delete doc.omissions;
    await inspect(doc);
    data.state = "ranks_differ";
    data.common = 0;
    await assert.rejects(inspect(doc));
    data.state = "no_divergence";
    data.common = 1;
    await assert.rejects(inspect(doc));
  },
  async "a measured trace cannot have more elapsed time than the supplied work"() {
    const doc = report();
    const row = { kind: "host", rank: 0, attempt: "15", step: "7", cycle: 0, backend: "native", version: "2.6.0",
      device: "cpu", device_index: 0, unit: "ms", clock: 0, start: "3", end: "8", state: "observed", omitted: 0,
      data: [{ stream: 1, clock: 0, activity: "host", start: "3", end: "4", shape: null }],
      result: { gaps: [], events: 1, elapsed_ms: 1, work_ms: 1, wait_ms: 0 } };
    Object.assign(doc, { source_kind: "traces", coverage: [{ rank: 0, state: "observed", windows: 1 }],
      omissions: { windows: 0 }, payload: [row] });
    const wire = () => JSON.stringify(doc).replace(/("_?\w+_ms":)([0-9]+)(?=[,}])/g, "$1$2.0");
    await inspect(wire());
    await assert.rejects(inspect(doc));
    row.result.elapsed_ms = 1 + Number.EPSILON;
    await assert.rejects(inspect(wire()));
    row.result.elapsed_ms = 4;
    await assert.rejects(inspect(wire()));
  },
  async "a comparison cannot contradict its own tolerance or pair of error peaks"() {
    const doc = report();
    const context = { inputs: 0, rng: 0, weights: 0, mode: "eval", modes: 0, version: "2.6.0", positions: 0,
      mask: 0, shape: [1], sampled: 1, dtype: "float32", stage: "activation", layer: 1 };
    const item = { order: 0, kind: "output", layer: 1, shape: [1], elements: 1, max_abs: 1, max_rel: 1, outside: 1, reason: null };
    const row = { kind: "comparison", rank: 0, attempt: "15", step: "7", cycle: 0, backend: "inductor", version: "2.6.0",
      device: "cpu", device_index: 0, unit: "ms", clock: 0, start: "3", end: "8", state: "observed", omitted: 0,
      data: { context, reference: context, atol: 0, rtol: 0.5, comparisons: [item] },
      result: { gaps: [], first_difference: null, first_different_row: 0, compared: 1 } };
    Object.assign(doc, { source_kind: "traces", coverage: [{ rank: 0, state: "observed", windows: 1 }],
      omissions: { windows: 0 }, payload: [row] });
    await inspect(doc);
    row.data.rtol = 0;
    item.max_abs = 2 ** -149;
    item.max_rel = item.max_abs / 1e-12;
    await inspect(doc);
    item.max_abs = 3 * 2 ** -150;
    item.max_rel = item.max_abs / 1e-12;
    await assert.rejects(inspect(doc));
    item.max_abs = item.max_rel = 1;
    row.data.rtol = 2;
    await assert.rejects(inspect(doc));
    item.kind = "integer_buffer";
    item.max_abs = 1;
    item.max_rel = 1 / (2 ** 63);
    await inspect(doc);
    item.max_rel = 1 / (2 ** 65);
    await assert.rejects(inspect(doc));
    item.max_rel = 1.5;
    await assert.rejects(inspect(doc));
  },
  async "missing device permissions and observation gaps cannot appear as complete measurements"() {
    const { localPanel } = await import("../../ui/js/logic/local.js");
    const doc = report();
    const row = { rank: 0, attempt: "15", step: "7", device: "abcdef1234567890abcdef12", shared: true, tool: "ncu",
      version: "2026.2.1", session: 1, clock: 0, action: 1, start_ns: "0", end_ns: "20", permission: "denied", state: "observed",
      data: { supported: true, dram_bytes: "10", duration_ns: "10" },
      result: { dram_bandwidth: { unit: "B/s", value: null, reason: "denied" } } };
    Object.assign(doc, { source_kind: "devices", coverage: [{ rank: 0, dcgm: "missing", ncu: "observed" }], omissions: [], payload: [row] });
    const panel = localPanel({ subject: await inspect(doc), match: "separate" }, { run: "trial", view: "run" });
    assert.equal(JSON.parse(panel.preview).limited_observations, 1);
    assert.deepEqual(JSON.parse(panel.preview).limitations, { denied: 1 });
    row.permission = "granted";
    row.result.dram_bandwidth = { unit: "B/s", value: 1e9, reason: null };
    await inspect(doc);
    row.result.dram_bandwidth.value += 1e-7;
    await assert.rejects(inspect(doc));
    Object.assign(row.data, { dram_bytes: "10000000", duration_ns: "1" });
    row.result.dram_bandwidth.value = 1e16;
    await inspect(doc);
    await assert.rejects(inspect(JSON.stringify(doc).replace("10000000000000000", "10000000000000001")));
  },
  async "an offline peak finding keeps its table and updates provenance when an earlier reference matches"() {
    const { onOpenPage, runAnswers } = await import("./open-page.mjs");
    const original = globalThis.FileReader;
    globalThis.FileReader = class {
      readAsArrayBuffer(file) { this.result = file.data; this.onload(); }
      abort() {}
    };
    try {
      await onOpenPage(async page => {
        page.serve(runAnswers("trial", { last: 7 }));
        const { main } = await page.open({ view: "run", run: "trial" }, { polls: false });
        const choose = (role, doc) => {
          const input = main.querySelector(".local-" + role);
          const data = bytes(doc);
          input.files = [{ size: data.length, data: data.buffer }];
          input.listeners.change[0]();
        };
        const { doc } = memoryReport();
        main.querySelector(".local-toggle").listeners.click[0]();
        choose("subject", doc);
        await page.until(() => main.querySelector(".local-copy"), () => "no local report");
        const details = main.querySelector(".supplied-findings");
        assert.ok(details);
        assert.match(details.textContent, /median/i);
        const table = details.querySelector("table");
        assert.ok(table);
        choose("reference", report("later"));
        await page.until(() => main.querySelector(".local-earlier"), () => "no reference");
        choose("earlier", doc);
        await page.until(() => main.querySelector(".local-status").textContent.includes("Historical"), () => "no earlier match");
        assert.ok(main.contains(table));
        assert.match(details.textContent, /historical/i);
        assert.doesNotMatch(details.textContent, /confirmed live/i);
        choose("subject", report());
        await page.until(() => main.querySelector(".local-copy"), () => "no replacement");
        assert.ok(!main.contains(table));
      })();
    } finally {
      if (original === undefined) delete globalThis.FileReader;
      else globalThis.FileReader = original;
    }
  },
  async "a full memory comparison requires all and only peaks reaching both limits"() {
    const { doc, peaks, memory, finding } = memoryReport();
    const { tables } = localPanel({ subject: await inspect(doc), match: "separate" }, { run: "trial", view: "ranks" });
    assert.deepEqual(tables.find((t) => t.columns.includes("Peak allocated (GiB)")).rows, [[0,"15","7",1],[1,"15","7",3]]);
    doc.payload = { total: 0, findings: [] };
    await assert.rejects(inspect(doc));
    doc.coverage.memory_inputs[1].peak_allocated = peaks[1] = "3221225471";
    await inspect(doc);
    doc.payload = { total: 1, findings: [finding] };
    memory.median_peak_allocated = 2147483647.5;
    await assert.rejects(inspect(doc));
    doc.coverage.memory_inputs[0].peak_allocated = peaks[0] = "5000000000000000";
    doc.coverage.memory_inputs[1].peak_allocated = peaks[1] = "15000000000000000";
    memory.median_peak_allocated = 1e16;
    await inspect(doc);
    await assert.rejects(inspect(JSON.stringify(doc).replace("10000000000000000", "10000000000000001")));
    doc.scope = [0];
    doc.payload.findings = [];
    doc.omissions.findings = doc.omissions.narrowed = 1;
    await inspect(doc);
  },
  async "watchdog observations support risk while omitted entries must be server findings"() {
    const summary = report();
    const event = summary.payload.findings[0];
    const risk = { state: "rank", incident: "job_stalled", hours: 0, elapsed_seconds: 0, since_step: "7", until_step: "7", reason: null };
    const doc = { schema_version: 1, summary, scope: [0], risk, observations: [], stops: {}, benchmarks: [], omitted: [], history: null };
    Object.assign(event, { kind: "job_stalled", basis: "run", rank: null, attempt: null, training_rows: null, members: [], in_scope: [] });
    await inspect(doc);
    event.kind = risk.incident = "rank_silent";
    await inspect(doc);
    summary.payload.findings = [];
    summary.omissions.findings = summary.omissions.unsupported = 1;
    doc.omitted.push({ index: 1, kind: "rank_silent", step: "7", members: [0] });
    await assert.rejects(inspect(doc));
    doc.omitted[0].kind = "grad_spike";
    doc.risk = { state: "no_incident" };
    await inspect(doc);
  },
  async "a delivery preserves one finding across destinations and reports missing comparison support"() {
    const summary = report();
    const scope = { run: digest("trial"), launch: digest("launch"), attempt: "15" };
    const config = { target: "webhook", alias: 0, revision: 1, at_ms: 0, stage: "configured" };
    const match = { ...config, stage: "matched", finding: digest("A"), delivery: digest("d"), kind: "replica_drift",
      step: "7", ranks: [0], attempts_by_rank: { 0: "15" }, stopped_at: {} };
    const events = [config, match, { ...config, target: "command" }, { ...match, target: "command" }];
    const history = { version: 1, scope, incomplete: false, overflow: false, events, cutoff_ms: 1 };
    const risk = { state: "rank", incident: "non_finite", hours: 0, elapsed_seconds: 0, since_step: "7", until_step: "7", reason: null };
    const doc = { schema_version: 1, summary, scope: [0], risk, observations: [], stops: {}, benchmarks: [], omitted: [], history };
    const { localPreview } = await import("../../ui/js/logic/local.js");
    assert.equal(JSON.parse(localPreview(await inspect(doc))).history, "partial");
    events[3].finding = digest("B");
    await assert.rejects(inspect(doc));
    events[3].finding = match.finding;
    summary.payload.findings[0].kind = risk.incident = "replica_drift";
    assert.equal(JSON.parse(localPreview(await inspect(doc))).history, "supplied");
    for (const event of [events[1], events[3]]) event.kind = "memory_imbalance";
    assert.equal(JSON.parse(localPreview(await inspect(doc))).history, "partial");
  },
  async "narrowing a grouped finding preserves the representative and separates original from retained members"() {
    const { localPanel } = await import("../../ui/js/logic/local.js");
    const doc = report();
    doc.source_kind = "records_folder";
    doc.identity.ranks.push({ ...doc.identity.ranks[0], rank: 1 });
    doc.scope = [1];
    for (const [k, state] of Object.entries(doc.coverage.blocks)) {
      if (state === "not_recorded") doc.coverage.blocks[k] = "not_in_judged_evidence";
    }
    doc.coverage.lines_left_out = 3;
    Object.assign(doc.payload.findings[0], { members: [0, 1], in_scope: [1] });
    const panel = localPanel({ subject: await inspect(doc), match: "separate" }, { run: "trial", view: "run" });
    const row = panel.tables[0].rows[0];
    assert.equal(row[2], 0);
    assert.deepEqual(row.slice(-2), ["0, 1", "1"]);
    const copy = JSON.parse(panel.preview);
    assert.equal(copy.lines_left_out, 3);
    assert.equal(copy.training_ranks, 2);
    assert.equal(copy.ranks_in_scope, 1);
    assert.equal(copy.affected_ranks, 1);
  },
  async "research limitations follow the score, comparison and audit outcomes through copy"() {
    const { localPanel } = await import("../../ui/js/logic/local.js");
    const basis = report();
    const reference = { ...basis.identity, run: digest("peer") };
    const evaluation = { checkpoint: null, verified: false, arrived_at_utc: basis.generated_at_utc, score: { status: "failed" },
      baseline: null, interval: null, target: null };
    const comparison = { primary: basis.identity, reference, peer: null, same: 0, differs: [], not_said_by: ["B"],
      config_changes: [], state: "not_read", common: 0, series: digest("metric"), unit: digest("unit"), first: null, points: [] };
    const audit = { dataset: digest("d"), split: digest("s"), revision: digest("r"), source: digest("src"), window: digest("w"),
      method: digest("m"), expected_revision: digest("new"), audited_at_utc: basis.generated_at_utc, checked: 3, excluded: 1,
      hits: 1, layout: digest("l"), validated: true, observed: "target" };
    const rows = [["score", evaluation], ["comparison", comparison], ["leakage", audit]];
    const doc = { ...basis, basis, source_kind: "research", coverage: [{ rank: 0, state: "observed", records: 3, omitted: 0 }],
      payload: rows.map(([family, data]) => ({ id: digest(family), family, rank: 0, step: "7", status: "complete", data })) };
    delete doc.omissions;
    const panel = localPanel({ subject: await inspect(doc), match: "separate" }, { run: "trial", view: "run" });
    const preview = JSON.parse(panel.preview);
    assert.equal(preview.limited_observations, 3);
    assert.deepEqual(preview.results, { failed: 1, not_read: 1, historical: 1 });
    assert.deepEqual(preview.limitations, preview.results);
    assert.deepEqual(panel.tables[1].rows.map((r) => r.at(-1)), ["failed", "not read", "historical"]);
  },
  async "bounded research includes normalized probe results and permits large finite resource quantities"() {
    const basis = report();
    const d = { model: digest("m"), target: digest("t"), phase: digest("p"), window: digest("w"), start_ns: "0", end_ns: "10",
      precision: "float32", device: digest("dev"), hourly_price: null, currency: null, peak_flops: 10000000000000000 };
    const doc = { ...basis, basis, source_kind: "research", coverage: [{ rank: 0, state: "observed", records: 1, omitted: 0 }],
      payload: [{ id: digest("row"), family: "allocation", rank: 0, step: "7", status: "complete", data: d }] };
    delete doc.omissions;
    await inspect(doc);
    await inspect(JSON.stringify(doc).replace("10000000000000000", "1e16"));
    const names = "input mask layer axes heads reader version sampling positions device stage".split(" ");
    const probe = { ...Object.fromEntries(names.map((key) => [key, digest(key)])), mode: "train", dtype: "float32", shape: [2, 2],
      rows: 2, features: 2, valid: 2, first_step: "7" };
    doc.payload = Array.from({ length: 330 }, (_, n) => ({ id: digest(String(n)), family: "inactivity", rank: 0, step: "7",
      status: "complete", data: { probe, always_zero: 0 } }));
    doc.coverage[0].records = doc.payload.length;
    await assert.rejects(inspect(doc));
    doc.payload.length = doc.coverage[0].records = 300;
    await inspect(doc);
  },
  async "paired cast tails, bins, clipping and overflow must follow reachable exponent transitions"() {
    const doc = report();
    const context = { inputs: 0, rng: 0, weights: 0, mode: "eval", modes: 0, version: "2.6.0", positions: 0,
      mask: 0, shape: [6], sampled: 6, dtype: "float16", stage: "activation", layer: 1 };
    const counts = ["zero", "-inf", 15, -24, -15, 2].map((after) => ({ before: "normal", after, count: 1, clipped: after === 15 }));
    const result = { zero: 1, nan: 0, positive_inf: 0, negative_inf: 1, subnormal: 2, bins: [1, 1], under: 1, over: 1,
      zeroed: 1, overflow: 1, clipped: 1, paired: 6, gaps: [] };
    const data = { context, reference: { ...context, dtype: "float32" }, edges: [-15, 0, 2], counts };
    const row = { kind: "cast", rank: 0, attempt: "15", step: "7", cycle: 0, backend: "native", version: "2.6.0",
      device: "cpu", device_index: 0, unit: "ms", clock: 0, start: "3", end: "8", state: "observed", omitted: 0, data, result };
    Object.assign(doc, { source_kind: "traces", coverage: [{ rank: 0, state: "observed", windows: 1 }],
      omissions: { windows: 0 }, payload: [row] });
    const subject = await inspect(doc);
    const panel = localPanel({ subject, match: "separate" }, { run: "trial", view: "model" });
    const bins = panel.tables.find((t) => t.rows.some((r) => r.includes("[0, 2]") && r.includes(1)));
    assert.deepEqual(bins.histograms[0].sample.value, { edges: [-15, 0, 2], counts: [1, 1], finite: 4,
      underflow: 1, overflow: 1, nan: 0, posinf: 0, neginf: 1 });
    for (const patch of [{ bins: [0, 2] }, { under: 0, over: 2 }, { overflow: 0 }, { clipped: 0 }, { subnormal: 1 }, { zeroed: 0 }]) {
      row.result = { ...result, ...patch };
      await assert.rejects(inspect(doc));
    }
    row.result = result;
    counts[1].before = "subnormal";
    await assert.rejects(inspect(doc));
  },
  async "direct rounding respects the dtype, single position and application policy"() {
    const doc = report();
    const context = { inputs: 0, rng: 0, weights: 0, mode: "eval", modes: 0, version: "2.6.0", positions: 0,
      mask: 0, shape: [2], sampled: 2, dtype: "float16", stage: "parameter", layer: 1 };
    const data = { context, reference: context, master_policy: "direct", rounding: "nearest_even", applied: true, zero_lr: false,
      reason: "nonfinite", counts: { skipped: 0, untouched: 0, zero_lr: 0, zero_intent: 0, changed: 0, rounded_away: 1, master_only: 0, unavailable: 1 },
      direct_nonzero: { denominator: 1, below_spacing: 1, below_half: 0, ties: 1, rounded_away: 1 },
      spacing: [2 ** -24, 2 ** -24], previous: { unchanged: 1, denominator: 1 }, start: { unchanged: 0, denominator: 0 } };
    const result = { rounded_away_percent: 100, gaps: ["nonfinite"], start_changed: null, previous_changed: 0 };
    const row = { kind: "rounding", rank: 0, attempt: "15", step: "7", cycle: 0, backend: "native", version: "2.6.0",
      device: "cpu", device_index: 0, unit: "ms", clock: 0, start: "3", end: "8", state: "observed", omitted: 0, data, result };
    Object.assign(doc, { source_kind: "traces", coverage: [{ rank: 0, state: "observed", windows: 1 }],
      omissions: { windows: 0 }, payload: [row] });
    const wire = () => JSON.stringify(doc).replace('"rounded_away_percent":100', '"rounded_away_percent":100.0');
    await assert.rejects(inspect(doc));
    await inspect(wire());
    for (const spacing of [[64, 64], [2 ** -24, 1], [2 ** -25, 2 ** -25]]) {
      row.data = { ...data, spacing };
      await assert.rejects(inspect(wire()));
    }
    row.data = { ...data, reason: "unknown_application" };
    result.gaps = [row.data.reason];
    await assert.rejects(inspect(wire()));
  },
  async "an unchanged local selection keeps its open table, paging, scroll and focus across comparisons and views"() {
    const { onOpenPage, runAnswers } = await import("./open-page.mjs");
    const original = globalThis.FileReader;
    globalThis.FileReader = class {
      readAsArrayBuffer(file) { this.result = file.data; this.onload(); }
      abort() {}
    };
    try {
      await onOpenPage(async (page) => {
        page.serve((path) => runAnswers(path.split("/")[3], { last: 7 })(path));
        const route = { view: "run", run: "trial" };
        const { main, shell } = await page.open(route, { polls: false });
        const choose = (role, doc) => {
          const input = main.querySelector(".local-" + role);
          const data = bytes(doc);
          input.files = [{ size: data.length, data: data.buffer }];
          input.listeners.change[0]();
        };
        const basis = report();
        const doc = { ...basis, basis, source_kind: "research", coverage: [{ rank: 0, state: "observed", records: 140, omitted: 0 }],
          payload: Array.from({ length: 140 }, (_, n) => ({ id: digest(String(n)), family: "score", rank: 0, step: "7",
            status: "unavailable", data: null })) };
        delete doc.omissions;
        main.querySelector(".local-toggle").listeners.click[0]();
        choose("subject", doc);
        await page.until(() => main.querySelector(".local-copy"), () => "no selection");
        const results = main.querySelector(".local-results");
        const opened = results.querySelectorAll("details")[1];
        opened.open = true;
        const next = opened.querySelectorAll("button")[1];
        next.focus();
        next.listeners.click[0]();
        const previous = opened.querySelector("button");
        assert.equal(previous.disabled, false);
        const scroll = opened.querySelector(".local-scroll");
        scroll.scrollTop = 48;
        scroll.focus();
        choose("reference", basis);
        await page.until(() => main.querySelector(".local-earlier"), () => "no reference");
        for (const view of ["curves", "run"]) {
          await shell.show({ view, run: route.run });
          assert.ok(main.contains(opened));
          assert.ok(opened.open && !previous.disabled && next.disabled);
          assert.equal(scroll.scrollTop, 48);
          assert.ok(document.activeElement === scroll);
        }
        choose("subject", basis);
        await page.until(() => main.querySelector(".local-copy"), () => "no replacement");
        assert.ok(!main.contains(opened));
        const window = { model: digest("m"), target: digest("t"), phase: digest("p"), window: digest("w"),
          start_ns: "0", end_ns: "3600000000000", precision: "bfloat16" };
        const allocation = { ...window, device: digest("dev"), hourly_price: 3, currency: "USD", peak_flops: 200 };
        const work = { ...window, partition: digest("part"), convention: digest("count"), active_experts: 2,
          unit: "valid_token", units: "500000000", passes: "forward_backward", recomputation: false, flops_per_unit: .00072 };
        const rates = experiment(["allocation", allocation], ["work", work]);
        choose("subject", rates);
        await page.until(() => main.querySelector(".local-copy"), () => "no work summary");
        assert.doesNotMatch(main.querySelector(".resource-rates").textContent, /50%/);
        choose("reference", rates.basis);
        await page.until(() => main.querySelector(".local-earlier"), () => "no matching reference");
        assert.match(main.querySelector(".resource-rates").textContent, /50%/);
        choose("reference", basis);
        assert.doesNotMatch(main.querySelector(".resource-rates").textContent, /50%/);
      })();
    } finally {
      if (original === undefined) delete globalThis.FileReader;
      else globalThis.FileReader = original;
    }
  },
  async "partial rank hours and failed service reads retain support and reasons without rank identifiers"() {
    const { localPanel } = await import("../../ui/js/logic/local.js");
    const summary = report();
    summary.source_kind = "records_folder";
    summary.identity.ranks.push({ ...summary.identity.ranks[0], rank: 1 });
    summary.scope.push(1);
    for (const [k, state] of Object.entries(summary.coverage.blocks)) {
      if (state === "not_recorded") summary.coverage.blocks[k] = "not_in_judged_evidence";
    }
    Object.assign(summary.payload.findings[0], { members: [0, 1], in_scope: [0, 1] });
    const risk = { state: "run", since_rank: 0, since_step: "7", rank_hours: null, ranks: { 0: 0.15 },
      unavailable: { 1: "missing_clock" }, ranks_unknown: [], ranks_without_incident: [] };
    const observations = [{ rank: 0, at_ms: 1, source: "trainer", read_error: true }];
    const doc = { schema_version: 1, summary, scope: [0, 1], risk, observations, stops: {}, benchmarks: [], omitted: [], history: null };
    const copy = async () => JSON.parse(localPanel({ subject: await inspect(doc), match: "separate" }, { run: "trial", view: "run" }).preview);
    const partial = await copy();
    assert.deepEqual(partial.risk_coverage, { measured: 1, unavailable: { missing_clock: 1 }, unknown: 0, without_incident: 0 });
    assert.deepEqual(partial.limitations, { read_error: 1 });
    assert.equal(partial.ranks_with_observations, 0);
    Object.assign(risk, { rank_hours: 0.25, ranks: { 0: 0.15, 1: 0.1 }, unavailable: {} });
    observations[0] = { rank: 0, at_ms: 1, source: "trainer", training_step: "7" };
    const full = await copy();
    assert.deepEqual(full.risk_coverage, { measured: 2, unavailable: {}, unknown: 0, without_incident: 0 });
    assert.equal(full.limited_observations, 0);
  },
  async "a divergence needs numerically distinct points across integer and floating encodings"() {
    const doc = researchRow("comparison", null);
    doc.identity.ranks[0].last_step = doc.payload[0].step = "39";
    const peer = structuredClone(doc.basis);
    peer.identity.run = digest("peer");
    const point = { step: "37", a: 9007199254740992, b: 9007199254740992 };
    doc.payload[0].data = { primary: doc.identity, reference: peer.identity, peer, same: 0, differs: [], not_said_by: [],
      config_changes: [], state: "diverged", common: 33, series: digest("series"), unit: digest("unit"), first: "37", points: [point] };
    const wire = JSON.stringify(doc).replace('"b":9007199254740992', '"b":9007199254740992.0');
    await inspect(wire.replace('"a":9007199254740992', '"a":9007199254740993'));
    await assert.rejects(inspect(wire));
  },
  async "update and attention require finite final results only for supported measurements"() {
    const fields = "optimizer group aliases shard positions sampling boundary".split(" ");
    const support = { ...Object.fromEntries(fields.map((key) => [key, digest(key)])), elements: 4, sampled: 4, dtype: "float64", step: "7", attempt: "15" };
    const update = { left: support, right: support, basis: "measured", applied: true, update_rms: 1e308, pre_l2: 1e308 };
    await inspect(researchRow("update", update));
    await assert.rejects(inspect(researchRow("update", { ...update, pre_l2: 1 })));
    await inspect(researchRow("update", { ...update, pre_l2: 1, applied: false }));
    await inspect(researchRow("update", { ...update, pre_l2: 1e-308, update_rms: 1e-308 }));
    const names = "input mask layer axes heads reader version sampling positions device stage".split(" ");
    const probe = { ...Object.fromEntries(names.map((key) => [key, digest(key)])), mode: "train", dtype: "float32", shape: [2, 2],
      rows: 2, features: 2, valid: 2, first_step: "7" };
    const data = { probe, q_stage: digest("q"), k_stage: digest("k"), alpha: 1e308, q_rms: 1, k_rms: 1, dimension: 4 };
    await assert.rejects(inspect(researchRow("attention", data)));
    await inspect(researchRow("attention", { ...data, q_stage: null }));
    await inspect(researchRow("attention", { ...data, q_rms: 1e308, k_rms: 1e-310 }));
    await inspect(researchRow("attention", { ...data, alpha: 1e-308, k_rms: 1e-308 }));
    const alignment = { left: support, right: support, norm_a: 1e-308, norm_b: 1e-308, dot: 0,
      common_scale: true, pre_clip: true, decomposed: true, reduction: "float64", microbatch_a: 1, microbatch_b: 2 };
    await inspect(researchRow("alignment", alignment));
    await assert.rejects(inspect(researchRow("alignment", { ...alignment, dot: 1e-308 })));
  },
  async "independent seed dispersion must be finite after centering the compatible pairs"() {
    const keys = "source evaluator settings task dataset revision split scorer key reduction population".split(" ");
    const metric = { ...Object.fromEntries(keys.map((key) => [key, digest(key)])), status: "complete", count: 1, unit: "points", direction: "higher" };
    const left = digest("A"), right = digest("B");
    const runs = [0, 1].flatMap((n) => [left, right].map((variant) => ({
      seed: digest(String(n)), variant, score: { ...metric, value: variant === right ? 0 : 1.5e308 },
    })));
    const data = { left, right, independent: true, metric, runs };
    await inspect(researchRow("seeds", data));
    runs[0].score.value *= -1;
    await assert.rejects(inspect(researchRow("seeds", data)));
    await inspect(researchRow("seeds", { ...data, independent: false }));
  },
  async "local ratios round once at the smallest binary64 spacing"() {
    const { quotient } = await import("../../ui/js/logic/local-json.js");
    assert.equal(quotient(1n, 1n << 1074n), Number.MIN_VALUE);
    assert.equal(quotient(1n, 1n << 1075n), 0);
    assert.equal(quotient(3n, 1n << 1075n), 2 * Number.MIN_VALUE);
    assert.equal(quotient(1n << 1080n, 1n << 1081n), 0.5);
  },
};

export { report, researchRow, experiment, score, metric, checkpoint, prefix, digest, inspect };
