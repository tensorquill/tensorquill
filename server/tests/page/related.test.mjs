import assert from "node:assert/strict";
import { displayIncident } from "../../ui/js/logic/register.js";
import { batchContext, loads, relatedCoverage, relatedDetail } from "../../ui/js/logic/related.js";

const data = { runId: "test", reports: [], ranks: [], incidents: [], summary: {} };
function detail(kind, fields, run = data) {
  return relatedDetail(displayIncident({ kind, step: 5, rank: 0, ...fields }), run);
}

export const tests = {
  "packed checks retain the selected training microbatch at a repeated step"() {
    const hit = { attempt: 1, train_mb: 0, mb: 2, position_policy: "reset", alignment: "model",
      checked: 5, violations: 2, total_violations: 7, affected_microbatches: 3 };
    const later = { ...hit, kind: "packed_position_mismatch", rank: 0, step: 5, attempt: 2, train_mb: 8, checked: 98 };
    const panel = detail("packed_position_mismatch", hit, { ...data, reports: [{ rank: 0, incidents: [later] }] });
    assert.deepEqual(panel.facts.slice(0, 2), [["Training microbatch", "0"], ["Microbatch in step", "2"]]);
    assert.deepEqual(panel.facts.find(([key]) => key === "Positions checked"), ["Positions checked", "5"]);
    assert.equal(panel.links[0].href, "#/runs/test/data");
  },

  "batch results keep counts with their own role and make missing inputs explicit"() {
    for (const [kind, fields, key, value, remove] of [
      ["repeated_steps", { steps: [5, 8], repeated: 2 }, "Repeated steps", "5, 8", "steps"],
      ["data_stalled", { batch_hash: "v2:0000000000001009", through_step: 12 }, "Batch hash", "v2:0000000000001009", "batch_hash"],
      ["epoch_order_repeated", { previous_epoch: 0, epoch: 1, batches_compared: 3 }, "Prefix batches", "3", "batches_compared"],
      ["loss_mask_empty", { microbatches: [{ mb: 1, loss_tokens: 0, pad_tokens: 8 }], label_convention: "labels_ignore_-100" },
        "Label convention", "labels_ignore_-100", "label_convention"],
      ["reply_terminator_masked", { eligible: 4, masked: 1, microbatches: [0, 2] }, "Eligible endings", "4", "eligible"],
      ["packed_position_mismatch", { checked: 5 }, "Positions checked", "5", "checked"],
      ["packed_first_token_supervised", { checked: 2 }, "First tokens checked", "2", "checked"],
      ["packed_padding_supervised", { checked: 3 }, "Padding sites checked", "3", "checked"],
      ["loss_weighting_mismatch", { target_count: 40, loss_sum: 50, observed: 1.5, expected: 1.25 }, "Independent loss sum", "50", "loss_sum"],
      ["batch_plan_mismatch", { category: "units", unit: "rows", planned: 16, observed: 24, ranks: [0, 1] }, "Planned", "16", "planned"],
    ]) {
      const read = input => Object.fromEntries(detail(kind, input).facts)[key];
      assert.equal(read(fields), value, kind);
      assert.equal(read({ ...fields, [remove]: undefined }), "Unknown", kind);
    }
    const mask = detail("loss_mask_empty", { microbatches: [{ mb: 0, loss_tokens: 0 }, { mb: 1, pad_tokens: 4 }] });
    assert.deepEqual(mask.facts.filter(([k]) => k.includes("Supervised")), [["Supervised · microbatch 0", "0"], ["Supervised · microbatch 1", "Unknown"]]);
    const plan = detail("batch_plan_mismatch", { category: "total_updates", lower_bound: true, observed: 4 });
    assert.deepEqual(plan.facts.find(([key]) => key === "Observed"), ["Observed", "At least 4"]);
    assert.equal(detail("duplicate_batches", {}), null);
  },

  "resume comparisons preserve each attempt at the same step and leave missing values unknown"() {
    const first = { rank: 0, step: 5, attempt: 2, previous_attempt: 1 };
    const second = { rank: 0, step: 5, attempt: 3, previous_attempt: 2 };
    for (const [kind, fields, key, expected] of [
      ["resume_lr_change", { expected_lr: [0.00095, 0], resumed_lr: [0.001, 0.01] }, "Group 0 · expected", "0.00095"],
      ["resume_data_mismatch", { finding: "repeated", matched_step: 0, resumed_hash: "v2:0000000000001002" }, "Matched step", "0"],
      ["resume_incomplete", { source: "save", saved_after_step: 0, findings: [{ component: "optimizer", finding: "missing" }] },
        "Saved after step", "0"],
      ["resume_config_mismatch", { checkpoint: { after_step: 4, attempt: 1, id: "/private/raw" }, fields_compared: 3 },
        "Saved after step", "4"],
    ]) {
      const panel = detail(kind, { changes: [{ ...first, ...fields }, second], resumes: 2 });
      assert.equal(panel.facts.find(([label]) => label === key)?.[1], expected, kind);
      const boundaries = panel.facts.filter(([label]) => label === "Occurrence");
      assert.deepEqual(boundaries.map(pair => pair[1]), ["Rank 0 · Attempt 2 · Step 5", "Rank 0 · Attempt 3 · Step 5"]);
      assert.equal(JSON.stringify(panel).includes("/private/raw"), false);
      assert.match(JSON.stringify(detail(kind, {})), /Unknown/);
    }
  },

  "each load retains its own save boundary even with a later save at the same resume step"() {
    const base = { rank: 0, step: 5, source: "save" };
    const panel = detail("resume_incomplete", { resumes: 4, changes: [
      { ...base, attempt: 2, saved_after_step: 1 },
      { ...base, attempt: 3, saved_after_step: 4 },
      { ...base, attempt: 4, saved_after_step: null },
      { ...base, attempt: 5 },
    ] });
    assert.deepEqual(panel.facts.filter(([key]) => key === "Saved after step").map(([, position]) => position),
      ["1", "4", "Before first step", "Unknown"]);
  },

  "restoration shows independent component counts and scaler evidence without tensor names"() {
    const panel = detail("resume_incomplete", { changes: [{ step: 7, rank: 0, attempt: 1, inside: true,
      position: { step: 3, from: "global_step" }, findings: [
        { component: "model", finding: "missing_tensors", count: 3, tensors: ["private-key"] },
        { component: "optimizer", finding: "empty", entries_after: 2 },
        { component: "scaler", finding: "initial_scale", scale: 512, expected_scale: 256 },
      ] }] });
    const facts = Object.fromEntries(panel.facts);
    assert.equal(facts["Resumed at step"], "3");
    assert.equal(facts.Count, "3");
    assert.equal(facts["Entries after"], "2");
    assert.equal(facts.Scale, "512");
    assert.equal(facts["Expected scale"], "256");
    assert.equal(JSON.stringify(panel).includes("private-key"), false);
  },

  "incomparable rates and one-sided settings remain separate from numeric differences"() {
    const rates = detail("resume_lr_change", { changes: [{ expected_lr: [1, 2], resumed_lr: [3] }] });
    assert.equal(Object.fromEntries(rates.facts)["Comparable groups"], "Unknown");
    const settings = detail("resume_config_mismatch", { changes: [{ differences: [
      { field: "learning_rate", saved: 0.001, current: 0.0005 },
      { field: "api_key", saved: 123456, current: 789012 },
    ], only_saved: [], only_current: ["total_steps"] }] });
    assert.equal(JSON.stringify(settings).includes("123456"), false);
    const facts = Object.fromEntries(settings.facts);
    assert.equal(facts["learning_rate · saved"], "0.001");
    assert.equal(facts["learning_rate · current"], "0.0005");
    assert.equal(facts["Saved only"], "None listed");
    assert.equal(facts["Current only"], "total_steps");
  },

  "a job plan preserves the reported rank contributions and keeps an absent rank absent"() {
    const hit = { category: "units", unit: "rows", planned: 16, observed: 24, ranks: [0, 1], by_rank: { 0: 12, 1: 12 } };
    const facts = Object.fromEntries(detail("batch_plan_mismatch", hit).facts);
    assert.equal(facts["Rank 0"], "12");
    assert.equal(facts["Rank 1"], "12");
    assert.equal(facts["Rank 2"], undefined);
  },

  "the detector's pending categories and missing resume reasons remain scoped to matched reports"() {
    const entry = { rank: 0, attempt: 1, last_step: 5, state: "finished" };
    const report = { ...entry, run_id: "test", incidents: [], training_parts: 1, judge_revision: 9, kind_checks: {
      batch_plan_mismatch: { value: "checked", pending: ["units"] },
      resume_incomplete: { value: "unavailable", reason: "manifest missing" },
    }, batch_plan: { categories: { units: { waits_for: "batch_ranks_missing" } } } };
    const run = { ...data, status: { ranks: [entry] }, incidents: [], summary: { run_id: "test" }, reports: [report],
      ranks: [{ ...entry, entry, report: { ...entry, training_parts: 1, threshold_group: 0 } }] };
    const panel = kind => relatedCoverage({ kind, rank: 0, step: 5 }, run, report).join(" ");
    assert.match(panel("batch_plan_mismatch"), /units.*every rank/);
    assert.match(panel("resume_incomplete"), /manifest missing/);
    report.attempt = 2;
    assert.doesNotMatch(panel("resume_incomplete"), /manifest missing/);
  },

  "the repeat writer belongs to the lowest step only, even when the reported list is partial"() {
    const panel = detail("repeated_steps", { step: 0, steps: [0, 1], attempt: 2, repeated: 4 });
    assert.equal(Object.fromEntries(panel.facts)["Lowest repeated step"], "0");
    assert.equal(Object.fromEntries(panel.facts)["First repeat writer"], "2");
    assert.equal(Object.fromEntries(panel.facts)["Repeat count"], "4");
  },

  "an end-of-run load retains independent optimizer counters and defers save position to the receipt"() {
    const panel = detail("resume_incomplete", { changes: [{ step: 7, attempt: 1, rank: 0, source: "load",
      after_step: true, findings: [{ component: "optimizer", finding: "not_loaded",
        checkpoint_step: 12, step_after: 4 }] }] });
    const facts = Object.fromEntries(panel.facts);
    assert.equal(facts.Load, "After the final step");
    assert.equal(facts["Saved after step"], undefined);
    assert.equal(facts["Checkpoint step"], "12");
    assert.equal(facts["Step after"], "4");
  },

  "empty-mask counts are restricted to the measured microbatches until coverage is complete"() {
    for (const complete of [false, null, true]) {
      const panel = detail("loss_mask_empty", { coverage_complete: complete, batches_counted: 1,
        batches: complete ? 1 : 2, step_loss_tokens: 0, step_input_tokens: 32, step_pad_tokens: 8 });
      const facts = Object.fromEntries(panel.facts);
      assert.equal(facts[complete ? "Step loss tokens" : "Counted loss tokens"], "0");
      if (!complete) assert.equal(facts["Step input tokens"], undefined);
    }
  },

  "different job plans retain declaration groups and count launches separately from rank updates"() {
    const fields = { category: "plan_inconsistent", affected_updates: 1, keys: ["rows"], ranks: [0, 1],
      plans: [{ ranks: [0], plan: { rows: 16, scope: "job" } }, { ranks: [1], plan: { rows: 4, scope: "job" } }] };
    const facts = Object.fromEntries(detail("batch_plan_mismatch", fields).facts);
    assert.equal(facts["Differing keys"], "rows");
    assert.equal(facts["Ranks 0 · rows"], "16");
    assert.equal(facts["Ranks 1 · rows"], "4");
    assert.equal(facts["Affected launches"], "1");
    assert.equal(facts["Affected updates"], undefined);
    const local = detail("batch_plan_mismatch", { category: "plan_inconsistent", unit: "updates", observed: 5, planned: 3 });
    assert.equal(Object.fromEntries(local.facts).Observed, "5");
  },

  "a configuration change keeps precision and exposes unresolved differences without exposing private values"() {
    const panel = detail("resume_config_mismatch", { changes: [{ differences_count: 3, differences: [
      { field: "precision", saved: "bf16-mixed", current: "fp16-mixed" },
      { field: "private_credential", saved: "/private/raw", current: "/private/other" },
    ] }] });
    const facts = Object.fromEntries(panel.facts);
    assert.equal(facts["precision · current"], "fp16-mixed");
    assert.equal(facts["Differences listed"], "2");
    assert.doesNotMatch(JSON.stringify(panel), /private_credential|\/private\//);
  },

  "load position comes from the unique receipt at the change rank, attempt and attachment"() {
    const item = displayIncident({ kind: "resume_incomplete", rank: 0, step: 5, changes: [
      { rank: 0, attempt: 2, step: 5, source: "load" },
    ] });
    const selected = { rank: 0, attempt: "2", attached: "5", kind: "load", eventId: "7", position: "Before step 5",
      savedPosition: "After step 0", link: "unknown", components: [], details: [] };
    const other = { ...selected, eventId: "9", savedPosition: "After step 4" };
    const read = (rows, complete = true) => Object.fromEntries(loads(item, { rows, complete, gaps: [] }));
    const exact = read([selected, { ...other, kind: "save" }, { ...other, attempt: "1" }, { ...other, rank: 1 }]);
    assert.equal(exact["Saved position"], "After step 0");
    assert.equal(exact["Load position"], "Before step 5");
    assert.equal(exact["Parent link"], "unknown");
    for (const position of ["Before first", "Unknown", "After step 3"]) {
      assert.equal(read([{ ...selected, savedPosition: position }])["Saved position"], position);
    }
    for (const failed of [read([]), read([selected, other]), read([selected], false)]) {
      assert.equal(failed["Saved position"], undefined);
      assert.ok(failed["Load record"]);
    }
  },

  "recorded packing requires the exact data note, training offset and supported position check"() {
    const hit = { kind: "packed_position_mismatch", rank: 0, attempt: 1, step: 3, mb: 1, train_mb: 1,
      checked: 5, violations: 2, position_policy: "reset", alignment: "model" };
    const note = { mb: 1, train_mb: 1, source: "lengths", padding_side: "right", alignment: "model",
      position_policy: "reset", position: { checked: 5, violations: 2, reasons: [] } };
    const first = { ...note, mb: 0, train_mb: 0, padding_side: "left" };
    const read = (packed, item = hit) => Object.fromEntries(batchContext(displayIncident(item),
      training([[3, { batches: 2, train_batches: 2, packed }]])));
    const exact = read([first, note]);
    assert.equal(exact["Layout source"], "lengths");
    assert.equal(exact["Padding side"], "right");
    for (const failed of [read([first]), read([note, note]), read([first, note], { ...hit, mb: 0 }),
      read([first, note], { ...hit, attempt: 2 }), read([first, note], { ...hit, checked: 7 })]) {
      assert.equal(failed["Padding side"], undefined);
    }
  },

  "reply exclusions retain their actual batch scope and require the reported first microbatch"() {
    const hit = { kind: "reply_terminator_masked", rank: 0, attempt: 1, step: 3, first_microbatch: 1, microbatches: [1],
      eligible: 4, masked: 1, supervised: 3, shift: "model", policy: "require", boundary: "reply_mask" };
    const data = { batches: 2, reply_endings: { eligible: 4, masked: 1, supervised: 3, excluded: 2, truncated: 1, unread: 0,
      masked_mbs: [1], first_masked_mb: 1, shift: "model", policy: "require", boundary: "reply_mask" } };
    const read = item => Object.fromEntries(batchContext(displayIncident(item), training([[3, data]])));
    assert.equal(read(hit).Excluded, "2");
    assert.equal(read(hit).Truncated, "1");
    assert.equal(read(hit).Scope, "All notes");
    assert.equal(read({ ...hit, first_microbatch: 0 }).Excluded, undefined);
  },

  "batch prefixes follow epoch and step order and retain scoped digest gaps"() {
    const hit = displayIncident({ kind: "epoch_order_repeated", rank: 0, attempt: 1, step: 4, through_step: 5,
      previous_epoch: 0, epoch: 1, batches_compared: 2 });
    const row = (epoch, key) => ({ epoch, batches: 1, batch_hash: key });
    const first = "v2:000000000000aaaa", second = "0000000000000000";
    const input = training([[5, row(1, second)], [2, row(0, second)], [4, row(1, first)], [0, row(0, first)]]);
    const read = () => Object.fromEntries(batchContext(hit, input));
    assert.equal(read()["Epoch 0 · batch 2"], "Step 2 · " + second);
    assert.equal(read()["Epoch 1 · batch 1"], "Step 4 · " + first);
    input.pages[0].items[2].value.data.batch_hash = "/private/raw";
    assert.doesNotMatch(JSON.stringify(read()), /private/);
    input.pages[0].generation = "other";
    assert.equal(read()["Epoch 0 · batch 2"], undefined);
  },
};

function training(records) {
  const descriptor = { family: "training", name: "boundary", rank: 0, attempt: "1", source: "record", id: "b", version: 1,
    reader: "record", kind: "summary", status: "available", attachment: "training", count: records.length };
  const fields = { run: "test", generation: "g", history: "resolved", complete: true };
  return { ...fields, descriptors: [descriptor], pages: [{ ...fields, id: "b", descriptor, rank: 0, mode: "rows",
    resolution: "exact", status: "available", missing_ranges: [], next_page_token: null,
    items: records.map(([step, data]) => ({ attempt: "1", step: String(step), status: "available",
      value: { microbatches: 2, data }, displaced: false })) }] };
}

tests["grouped settings preserve pairs, false values and declared changes separately"] = () => {
  const hit = { changes: [{ differences_count: 4, differences: [
    { field: "packing", saved: true, current: false },
    { field: "betas", saved: [[0.9, 0.95], [0.8, 0.95]], current: [[0.8, 0.9], [0.8, 0.99]] },
    { field: "eps", saved: 1e-7, current: 1e-8 },
    { field: "weight_decay", saved: 0.1, current: 0 },
  ], allowed: [{ field: "warmup_steps", saved: 10, current: 0 }] }] };
  const facts = Object.fromEntries(detail("resume_config_mismatch", hit).facts);
  assert.equal(facts["packing · current"], "false");
  assert.equal(facts["betas · saved"], "[0.9, 0.95], [0.8, 0.95]");
  assert.equal(facts["eps · current"], "1e-8");
  assert.equal(facts["weight_decay · current"], "0");
  assert.equal(facts["Allowed warmup_steps · current"], "0");
};

tests["padding checks can be recorded without a declared position policy"] = () => {
  const item = displayIncident({ kind: "packed_padding_supervised", rank: 0, attempt: 1, step: 3, mb: 0,
    train_mb: 0, position_policy: null, checked: 3, violations: 1, alignment: "caller" });
  const packed = [{ mb: 0, train_mb: 0, source: "offsets", padding_side: "left", alignment: "caller",
    padding: { checked: 3, violations: 1, reasons: [] } }];
  const facts = Object.fromEntries(batchContext(item, training([[3, { batches: 1, train_batches: 1, packed }]])));
  assert.equal(facts["Padding side"], "left");
};

tests["a step-wide reply count survives absent microbatch indices without attributing an ending"] = () => {
  const counts = { eligible: 4, masked: 1, supervised: 3, shift: "model", policy: "require", boundary: "reply_mask" };
  const item = displayIncident({ ...counts, kind: "reply_terminator_masked", rank: 0, attempt: 1, step: 3 });
  const input = training([[3, { batches: 2, reply_endings: { ...counts, excluded: 1 } }]]);
  const facts = Object.fromEntries(batchContext(item, input));
  assert.equal(facts.Excluded, "1");
  assert.equal(facts["Masked microbatches"], "Unknown");
};

tests["earlier batch prefixes do not claim absent observations from mismatched or cut windows"] = () => {
  const item = displayIncident({ kind: "epoch_order_repeated", step: 1, through_step: 1, attempt: 1,
    rank: 0, previous_epoch: 0, epoch: 1, batches_compared: 1 });
  const fields = { batches: 1, batch_hash: "v2:000000000000aaaa" };
  const input = training([[0, { ...fields, epoch: 0 }], [1, { ...fields, epoch: 1 }]]);
  for (const invalid of [{ limited: true, rangeComplete: false }, { history: "historical" }, { attachment: "1" }]) {
    assert.doesNotMatch(JSON.stringify(batchContext(item, { ...input, ...invalid })), /aaaa/);
  }
};

tests["count labels agree in the primary detail and the expanded proof across measured scope and plan units"] = async () => {
  const { findingProof } = await import("../../ui/js/logic/register.js");
  for (const [item, label, value] of [
    [{ kind:"loss_mask_empty", coverage_complete:false, batches:2, batches_counted:1, step_loss_tokens:0 }, "Counted loss tokens", "0"],
    [{ kind:"loss_mask_empty", coverage_complete:true, batches:2, batches_counted:2, step_non_pad_tokens:24 }, "Step non-padding tokens", "24"],
    [{ kind:"loss_mask_empty", coverage_complete:true, batches:2, batches_counted:1, step_input_tokens:32 }, "Counted input tokens", "32"],
    [{ kind:"loss_mask_empty", step_pad_tokens:8 }, "Counted padding tokens", "8"],
    [{ kind:"batch_plan_mismatch", category:"plan_inconsistent", ranks:[0,1], affected_updates:1 }, "Affected launches", "1"],
    [{ kind:"batch_plan_mismatch", category:"plan_inconsistent", unit:"updates", affected_updates:1 }, "Affected updates", "1"],
    [{ kind:"batch_plan_mismatch", category:"units", ranks:[0,1], unit:"rows", affected_updates:3 }, "Affected updates", "3"],
  ]) {
    const hit = { step:0, ...item };
    assert.equal(Object.fromEntries(relatedDetail(displayIncident(hit), data).facts)[label], value);
    assert.equal(Object.fromEntries(findingProof(hit, false).facts)[label], value);
  }
};

function historyReader(problem) {
  const calls = [];
  const descriptor = { ...training([]).descriptors[0], count: 4116, id: "a".repeat(64) };
  const generation = "b".repeat(32);
  async function read(path) {
    const query = Object.fromEntries(new URL(path, "http://localhost").searchParams);
    calls.push(query);
    const meta = { generation, missing_ranges: [], missing_omitted: 0, next_page_token: null };
    if (!query.mode) {
      const other = { ...descriptor, family:"scalar", name:"boundary_loss", id:"c".repeat(64) };
      return { ...meta, scan_complete:true, scan_in_progress:false, items:[other, descriptor] };
    }
    const {from_step, to_step} = query;
    const values = [];
    for (let i = Number(from_step); i < Number(to_step); i++) {
      const epoch = i < 3800 ? 0 : i < 4100 ? 1 : 2;
      const index = i < 4100 ? i - 3800 : i - 4100;
      values.push([i, { epoch, batches:1, batch_hash: (10000 + index).toString().padStart(16,"0") }]);
    }
    const page = { ...training(values).pages[0], ...meta, descriptor, id:descriptor.id, requested:{from_step,to_step},
      projection_omitted:0, thinned:false };
    problem?.(page, query);
    return page;
  }
  return { calls, read };
}

const late = { kind:"epoch_order_repeated", rank:0, attempt:1, step:4100, through_step:4102, previous_epoch:1, epoch:2, batches_compared:3 };

tests["late epoch evidence pages back to the genuine start and ignores unrelated scalar volume"] = async () => {
  const { readRelated } = await import("../../ui/js/related-data.js");
  const { calls, read } = historyReader();
  const facts = await readRelated("run", late, read, new AbortController().signal, () => {});
  assert.equal(Object.fromEntries(facts)["Epoch 1 · batch 1"], "Step 3800 · 0000000000010000");
  assert.deepEqual(calls[0], { training:"true", q:"boundary", rank:"0", attempt:"1", limit:"100" });
  assert.deepEqual(calls.slice(1).map(q => [q.from_step,q.to_step]), [["3847","4103"],["3591","3847"]]);
  assert.ok(calls.slice(1).every(q => q.id === "a".repeat(64) && q.generation === "b".repeat(32)));
};

tests["a late stall reads only its own range without depending on a closed run"] = async () => {
  const { readRelated } = await import("../../ui/js/related-data.js");
  const { calls, read } = historyReader();
  const facts = await readRelated("run", { ...late, kind:"data_stalled" }, read, new AbortController().signal, () => {});
  assert.equal(facts[0][0], "Step 4100");
  assert.deepEqual(calls.slice(1).map(q => [q.from_step,q.to_step]), [["4100","4103"]]);
};

tests["a gap or mismatched interval cannot turn an observed epoch tail into a prefix"] = async () => {
  const { readRelated } = await import("../../ui/js/related-data.js");
  for (const mutate of [
    page => page.missing_ranges.push({ domain:"step", first:"3799", last:"3799" }),
    page => { page.requested.from_step = "3801"; },
    page => { page.items[0].displaced = true; },
    page => { page.descriptor = { ...page.descriptor, name:"other" }; },
    page => { page.complete = false; },
  ]) {
    const { read } = historyReader((page,q) => { if (q.from_step === "3591") mutate(page); });
    const facts = await readRelated("run", late, read, new AbortController().signal, () => {});
    assert.match(facts[0][1], /Incomplete/);
    assert.doesNotMatch(JSON.stringify(facts), /0000000000010000/);
  }
};

tests["a replaced catalog retires batch proof before busy or delayed rows can return"] = async () => {
  const { installFakeDom } = await import("./fake-dom.mjs");
  installFakeDom();
  const { relatedPanel } = await import("../../ui/js/views/related-detail.js");
  const kept = { runPanel: draw => draw(() => true, new AbortController().signal) };
  const panel = relatedPanel({ ...late, kind:"data_stalled" }, data, kept);
  const report = { run_id:"test", rank:0 };
  const { read } = historyReader();
  const saved = globalThis.fetch;
  let generation = "b".repeat(32), busy = false;
  const started = Promise.withResolvers(), delayed = Promise.withResolvers();
  try {
    globalThis.fetch = async path => {
      const page = await read(path);
      if (page.mode && busy === "pause") {
        started.resolve();
        await delayed.promise;
      } else if (page.mode && busy) return Response.json({}, { status:503 });
      return Response.json({ ...page, generation });
    };
    await panel.confirm(report);
    assert.match(panel.element.textContent, /0000000000010000/);
    busy = true;
    await panel.confirm(report);
    assert.match(panel.element.textContent, /0000000000010000.*Last known/);
    generation = "f".repeat(32);
    await panel.confirm(report);
    assert.doesNotMatch(panel.element.textContent, /0000000000010000|Last known/);
    busy = "pause";
    const pending = panel.confirm(report);
    await started.promise;
    kept.stopPanel(false);
    delayed.resolve();
    await pending;
    assert.doesNotMatch(panel.element.textContent, /0000000000010000/);
  } finally {
    delayed.resolve();
    kept.stopPanel(false);
    globalThis.fetch = saved;
  }
};

tests["run-wide inventory gaps outside a stall interval do not hide available rank evidence"] = async () => {
  const { readRelated } = await import("../../ui/js/related-data.js");
  for (const gap of [{ domain:"seq", rank:0 }, { domain:"step", rank:1, first:"4100", last:"4100" },
    { domain:"step", rank:0, first:"0", last:"4099" }, { domain:"manifest" }]) {
    const { read } = historyReader();
    const request = async path => {
      const response = await read(path);
      response.missing_ranges = [gap];
      if (response.mode) response.complete = false;
      else response.scan_complete = false;
      return response;
    };
    const facts = await readRelated("run", { ...late, kind:"data_stalled" }, request, new AbortController().signal, () => {});
    assert.equal(facts[0][0], "Step 4100");
  }
};

tests["a high starting step uses the catalog boundary and requires terminal continuation evidence"] = async () => {
  const { readRelated } = await import("../../ui/js/related-data.js");
  const first = 500000;
  const item = { ...late, step:first+2, through_step:first+3, epoch:1, previous_epoch:0, batches_compared:2 };
  const replies = [];
  const { read, calls } = historyReader();
  const request = async path => {
    const page = await read(path);
    const descriptor = page.mode ? page.descriptor : page.items[1];
    descriptor.first = { step:String(first) };
    if (page.mode) {
      if (calls.length > 3) throw Error("widened beyond first recorded boundary");
      const all = page.items.filter(r => Number(r.step) >= first);
      all.forEach((r,i) => { r.value.data.epoch = i < 2 ? 0 : 1; });
      if (!calls.at(-1).page_token) {
        page.items = all.slice(0,2);
        page.complete = false;
        page.next_page_token = "a".repeat(72);
      } else page.items = all.slice(2);
      replies.push(page);
    }
    return page;
  };
  const facts = await readRelated("run", item, request, new AbortController().signal, () => {});
  assert.equal(replies.length, 2);
  assert.equal(calls[1].from_step, String(first));
  assert.match(Object.fromEntries(facts)["Epoch 0 · batch 1"], /^Step 500000 /);
};

for (const recovery of [false, true]) {
  tests[(recovery ? "checkpoint" : "batch") + " history withdraws prior facts after a catalog conflict even if the restart is busy"] = async () => {
    const { installFakeDom } = await import("./fake-dom.mjs");
    installFakeDom();
    const { relatedPanel } = await import("../../ui/js/views/related-detail.js");
    const report = { run_id:"test", rank:0 };
    const hit = recovery ? { kind:"resume_incomplete", rank:0, step:5, changes:[{ rank:0, attempt:1, step:5, source:"load" }] }
      : { ...late, kind:"data_stalled" };
    const kept = { runPanel: draw => draw(() => true, new AbortController().signal) };
    const panel = relatedPanel(hit, data, kept);
    const saved = globalThis.fetch;
    const { read } = historyReader();
    const proof = recovery ? /After step 0/ : /0000000000010000/;
    const descriptor = { ...training([]).descriptors[0], id:"c".repeat(64), name:"checkpoint", count:1 };
    const meta = { generation:"b".repeat(32), next_page_token:null, missing_ranges:[], missing_omitted:0 };
    const catalog = { ...meta, run_id:"test", scan_complete:true, scan_in_progress:false, items:[descriptor], setup:null,
      spans_omitted:0, setup_state:"not_checked", spans:[{ rank:0, attempt:"1", order:0, order_state:"recorded",
        first_step:"0", last_step:"5", cutoff:null, scalar:false }] };
    const page = { ...training([[5, {}]]).pages[0], ...meta, history:"historical", descriptor, id:descriptor.id,
      items:[{ attempt:"1", step:"5", seq:null, ordinal:null, training_index:"5", status:"available", value:{ load:{ saved_after_step:0 } } }] };
    const replies = [];
    try {
      globalThis.fetch = async path => {
        const next = replies.shift();
        if (next === "scan") return Response.json({ ...catalog, items:[], scan_complete:false,
          scan_in_progress:true, next_page_token:"d".repeat(72) });
        if (next) return Response.json({}, { status:next });
        return Response.json(recovery ? path.includes("/read?") ? page : catalog : await read(path));
      };
      await panel.confirm(report);
      assert.match(panel.element.textContent, proof);
      replies.push(503);
      assert.equal((await panel.confirm(report)).status, 503);
      assert.match(panel.element.textContent, /Last known/);
      assert.match(panel.element.textContent, proof);
      for (const sequence of [[409,503], ["scan",409,503]]) {
        replies.push(...sequence);
        assert.equal((await panel.confirm(report)).status, 503);
        assert.equal(replies.length, 0);
        assert.doesNotMatch(panel.element.textContent, proof);
        assert.doesNotMatch(panel.element.textContent, /Last known/);
        await panel.confirm(report);
        assert.match(panel.element.textContent, proof);
      }
    } finally {
      kept.stopPanel(false);
      globalThis.fetch = saved;
    }
  };
}
