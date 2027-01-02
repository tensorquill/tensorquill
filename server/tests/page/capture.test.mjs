import assert from "node:assert/strict";
import { retryDocument } from "./service-health.test.mjs";
import { inspect, report, digest, researchRow } from "./local-import.test.mjs";
import { captureModel, runCaptures } from "../../ui/js/logic/capture.js";
import { atFixedClock } from "./fake-dom.mjs";
import { readerFor } from "../../ui/js/run-data.js";
import { onOpenPage, runAnswers } from "./open-page.mjs";
import { incidentKey } from "../../ui/js/logic/incidents.js";
import { localJSON } from "../../ui/js/logic/local-json.js";
import { signature } from "../../ui/js/views/run.js";
import { modelDetail } from "../../ui/js/logic/model-detail.js";
import { capturePanel } from "../../ui/js/views/local.js";
import { localPreview } from "../../ui/js/logic/local.js";

const rank = 0;
const history = value => ({ rows: [{ rank, attempt: "15", step: "7", value }], not_checked: {}, omitted: 0 });
const projection = (kind, data, selection = {}) => captureModel(kind, [{ rank, [kind]: data }], selection);
const rows = (model, index) => model.tables[index].rows;
function local(capture) {
  const doc = report();
  doc.payload.capture = capture;
  if (capture.some(v => v.training_diagnostics || v.numerical_health)) doc.identity.ranks[0].first_step = "2";
  if (capture.some(v => v.integrity)) doc.coverage.earlier_spans = [
    { rank, attempt: "14", first_step: "6", last_step: "6", superseded_from_step: "7" }];
  return doc;
}

function expert() {
  return history({ v: 1, scope: "rank", status: "not_checked", reason: "incomplete_shard", omitted: 0,
    timing: { grad_l2: "optimizer_pre", weight_l2: "step_commit", update_rms: "optimizer_pre_to_post" },
    units: { grad_l2: "gradient_l2", weight_l2: "parameter_l2", update_rms: "parameter_rms" },
    parameters: { down_proj: { source: "explicit", layout: "stacked", n_experts: 128, expert_ids: [7, 92],
      elements: 16, grad_l2: [0, 91], weight_l2: [9, 1], update_rms: [null, null], missing: { update_rms: "skipped" } } } });
}

function passes() {
  const call = (pass, l2) => ({ forward: 1, ordinal: pass, pass, l2, elements: 1, mean: l2, std: 0, amax: l2, zero_fraction: 0 });
  return history({ block: "block", expected: 3, same_population: true, forwards: [3], bypasses: {}, not_checked: ["unobserved"],
    targets: [{ kind: "activation", name: "child", expected_calls: null, observed: 2, readable: 2, missing: 1, paired: 1,
      omitted: 0, peak_ratio: 3, calls: [call(1, 2), { forward: 1, ordinal: 2, pass: 2, reason: "unobserved" }, call(3, 6)],
      by_pass: [{ pass: 1, observed: 1, readable: 1, peak: 2, peak_forward: 1 }, { pass: 2, observed: 0, readable: 0 },
        { pass: 3, observed: 1, readable: 1, peak: 6, peak_forward: 1 }],
      pairs: [{ forward: 1, earlier: 2, later: 6, change: 4, ratio: 3 }] }] });
}

function retention() {
  const save = n => ({ rank, attempt: "15", ordinal: n, event_id: n, after_step: "7" });
  const score = { source: "inspect_ai", source_status: "success", domain: "math", unit: "percent", direction: "higher",
    value: 77, count: 100, planned: 100, completed: 100, reported: null, unscored: 0, logged: null, status: "complete",
    ...Object.fromEntries("task dataset revision split population scorer filter key reduction evaluator settings observation configuration samples origin".split(" ").map(k => [k, digest(k)])) };
  const earlier = { ...score, value: 80, observation: digest("earlier") };
  return { omissions: [], observations: [{ rank, step: "7", checkpoint: save("2"), baseline: save("1"), arrived_at: 25,
    linked: true, conflict: false, reason: null, score, baseline_score: earlier,
    delta: -3, delta_unit: "percentage_points", favorable: false },
    { rank, step: "7", checkpoint: save("1"), baseline: null, arrived_at: 26,
      linked: true, conflict: false, reason: "missing_baseline", score: earlier, baseline_score: null,
      delta: null, delta_unit: null, favorable: null }] };
}

function diagnostics() {
  const point = (step, value) => ({ attempt: "15", step, value });
  const trace = { first: point("5", 3), peak: point("6", 8), latest: point("7", 4), observed: 3, change: -4, nonfinite: null };
  const factor = { adapter: "default", role: "q", factor: "b", shape: [64,4], trainable: true, scale: 1, peers: 1, missing: 0 };
  return { v: 1, rank, not_checked: { eligibility: 1 },
    early: { kind: "canary", start: "5", stop: "8", first: "5", last: "7", observed: 3, complete: true,
      loss: trace, gradient: { ...trace, timing: "pre_clip", unit: "gradient_l2" },
      clipped: 1, clip_checked: 2, skipped: 0, outcome_checked: 3 },
    gradients: { step: "7", attempt: "15", timing: "optimizer_pre", unit: "gradient_l2", omitted: 0, factors: [
      { ...factor, name: "layer0.q", norm: 0, median: 2, relative: 0, reason: null },
      { ...factor, name: "layer1.q", norm: 2, median: 0, relative: null, reason: "zero_reference" }] },
    starvation: { eligible: 2, omitted: 0, segments: [
      { router: "gate", expert: 7, attempt: "15", first: "5", last: "6", consecutive: 2,
        recovery: null, warmup: false, point: "requested", count: 4, parameters: [{ name: "down_proj", grad_l2: 0.75, update_rms: 0 }] }] } };
}

function integrity() {
  const data = history({
    sequence: [{ microbatch: 0, unit: "document", stage: "model_input", limit: 4, maximum: 5, over: 1, count: 2 }],
    padding: [{ microbatch: 0, convention: "binary", padded: 2, visible: 1 }],
    mode: { eligible: 1, unexpected: 1, first: 0 },
    schedule: [{ group: 0, advances: 3, expected: 0.02, observed: 0.01, atol: 0.0001, mismatch: true }],
    adam: [{ group: 0, configured: 0.999, arithmetic: "bf16", effective: 1, complement: 0,
      complement_from: "effective", rounded: true, source: "declared" }], not_checked: {},
  });
  data.rows.unshift({ rank, attempt: "14", step: "6", value: { ...data.rows[0].value,
    sequence: [{ microbatch: 0, unit: "packed_row", stage: "model_input", limit: 8, maximum: 8, over: 0, count: 1 }],
    padding: [], mode: { eligible: 1, unexpected: 0, first: null }, not_checked: { padding: "incompatible" } } });
  data.not_checked = { padding: 1 };
  return data;
}

function numerical() {
  const at = { attempt: "15", step: "7" };
  const streak = { attempt: "15", first: "4", last: "5", count: 2, timing: "pre_clip", scope: "job" };
  return { v: 1, rank, not_checked: { gap: 1, experts: 1 }, omitted: { peaks: 5 },
    streaks: [streak, { ...streak, first: "7", last: "7", count: 1, timing: "post_clip", scope: "rank" }],
    weights: [{ ...at, method: "equal_l2_f64", unchanged: 2, comparable: 4, excluded: 1, unreadable: 1, share: 0.5 }],
    experts: [{ ...at, parameter: "out", minimum_id: 0, minimum: 1, median: 2, ratio: 0.5, observed: 3, population: 3, reason: null },
      { ...at, parameter: "other", minimum_id: 1, minimum: 0, median: 2, ratio: null, observed: 2, population: 3, reason: "incomplete" }],
    peaks: [{ ...at, module: "out", dtype: "float16", peak: 65504, limit: 65504, at_limit: true, spike: true }],
    loss: { attempt: "15", objective: "train/loss", size: 3, duration: 1, change: 2, ratio: 2, reason: null,
      reference: { first: "2", last: "4", median: 2 }, recent: { first: "5", last: "7", median: 4 } } };
}

function widePasses() {
  const data = passes();
  const value = data.rows[0].value;
  const counts = Array(128).fill(1);
  const ids = Array.from({length: 32}, (_, i) => i + 1);
  value.forwards = ids.map(() => 3);
  value.not_checked = [];
  value.targets = [{ name: "gate", kind: "routing", experts: 128, top_k: 1, expected_calls: null,
    observed: 96, readable: 96, missing: 0, paired: 32, omitted: 0,
    by_pass: [1,2,3].map(pass => ({ pass, observed: 32, readable: 32 })),
    calls: ids.flatMap(forward => [1,2,3].map(pass =>
      ({ forward, ordinal: pass, pass, point: "requested", form: "indices", tokens: 128, counts }))),
    pairs: ids.map(forward => ({ forward, distance: 0, totals: [128,128], changes: counts.map(() => 0) })) }];
  return data;
}

export const tests = {
  async "a failed or conflicting save cannot supply a linked score or baseline"() {
    const stale = retention();
    const [after, prior] = stale.observations;
    Object.assign(prior, { linked:false, reason:"checkpoint_failed" });
    Object.assign(after, { reason:"unverified_baseline", baseline_score:null, delta:null, delta_unit:null, favorable:null });
    const file = await inspect(local([{rank,retention:stale}]));
    const model = captureModel("retention", file.payload.capture);
    assert.deepEqual(rows(model, 0)[0].slice(2,5), ["77 percent", "—", "unverified baseline"]);
    assert.equal(rows(model, 1)[1][3], "checkpoint failed");
    for (const change of [
      (a,b) => b.reason = "checkpoint_failed", (a,b) => b.reason = "checkpoint_pending",
      (a,b) => b.reason = "checkpoint_conflict", (a,b) => b.reason = "unverified_checkpoint",
      (a,b) => b.reason = "selected_baseline", (a,b) => b.reason = "ambiguous_baseline",
      (a,b) => Object.assign(b, {linked:false,reason:"checkpoint_failed"}),
      (a,b) => Object.assign(a, {reason:"missing_baseline_score", delta:null, delta_unit:null, favorable:null}),
      (a,b) => b.baseline_score = a.score, (a,b) => b.checkpoint = null,
    ]) {
      const data = retention();
      change(...data.observations);
      assert.equal(projection("retention", data).tables.length, 0, String(change));
      await assert.rejects(inspect(local([{rank,retention:data}])), /invalid/);
    }
  },
  async "each forward covers every ordinal in order including missing children and numbered invocations"() {
    const data = passes();
    const value = data.rows[0].value, t = value.targets[0];
    value.forwards.unshift(0);
    value.not_checked = ["ambiguous_boundary","unexpected_pass_count","unobserved"];
    for (const call of t.calls) call.forward = 2;
    t.pairs[0].forward = 2;
    t.pairs.unshift({forward:1, reason:"unexpected_pass_count"});
    t.omitted = 1;
    for (const row of t.by_pass) if (row.peak_forward) row.peak_forward = 2;
    const f = await inspect(local([{rank,passes:data}]));
    const model = captureModel("passes", f.payload.capture);
    assert.equal(rows(model, 1)[0].at(-1), "unexpected pass count");
    assert.deepEqual(rows(model, 1)[1], [2,"2","6","+4","3×","—"]);
    for (const change of [
      (x,reasons) => { x.calls.splice(1,1); x.missing = 0; reasons.pop(); },
      x => { x.calls.splice(1,0,x.calls[1]); x.missing++; },
      x => x.calls.reverse(), x => x.calls[0].invocation = 1, x => x.calls[1].invocation = 2,
      x => { x.pairs.shift(); x.omitted = 0; },
      (x,reasons) => { reasons[1] = x.pairs[0].reason = "unreadable"; reasons.sort(); },
    ]) {
      const broken = structuredClone(data);
      change(broken.rows[0].value.targets[0], broken.rows[0].value.not_checked);
      assert.equal(projection("passes", broken).tables.length, 0, String(change));
      await assert.rejects(inspect(local([{rank,passes:broken}])), /invalid/);
    }
    const group = [1,2].map(invocation => ({ forward:2, ordinal:2, pass:2, invocation, reason:"unreadable" }));
    t.calls.splice(1,1,...group);
    Object.assign(t, { observed:4, missing:0 });
    t.by_pass[1].observed = 2;
    value.not_checked = ["ambiguous_boundary","multiple_calls","unexpected_pass_count","unreadable"];
    const calls = rows(projection("passes", data), 2);
    assert.deepEqual(calls.map(row => row[3]), ["—",1,2,"—"]);
    group[1].invocation = 3;
    assert.equal(projection("passes", data).tables.length, 0);
    const unknown = passes();
    const raw = unknown.rows[0].value;
    const target = raw.targets[0];
    raw.expected = null;
    raw.not_checked = ["unknown_expectation", "unobserved"];
    for (const call of target.calls) call.pass = null;
    Object.assign(target, { by_pass: [], peak_ratio: null, paired: 0, omitted: 1, pairs: [{forward:1, reason:"unknown_expectation"}] });
    const unpaired = projection("passes", unknown);
    assert.ok(unpaired.tables.length);
    assert.equal(rows(unpaired, 0)[0].at(-1), "unknown expectation");
    assert.deepEqual(rows(unpaired, 1).map(c => c[2]), ["Unknown","Unknown","Unknown"]);
    raw.not_checked.pop();
    assert.equal(projection("passes", unknown).tables.length, 0);
  },
  "later evaluation coverage withdraws and restores comparisons at an unchanged training revision": onOpenPage(async ui => {
    const run = "late-retention", summary = { judge_revision:9, training_parts:1, attempt:15, last_step:7, threshold_group:0 };
    const report = { ...summary, run_id:run };
    const replica = { covers: { 0: [15,7] } };
    const reply = runAnswers(run, { last:7, attempt:15, report, status: { replica },
      summary: { ranks:[{ rank, attempt:15, state:"active", last_step:7, report:summary }] } });
    let unavailable = false;
    const paths = ui.serve(path => unavailable && path.endsWith("/report")
      ? { status:503, body:{ error:{ code:"busy" } } } : reply(path));
    const {main,shell} = await ui.open({view:"curves",run}, {polls:false});
    const reads = () => paths.filter(p => p.endsWith("/report")).length;
    const panel = () => main.querySelector("details.capture-panel");
    const rendered = () => panel()?.querySelector("tbody tr")?.textContent ?? "";
    function expand() {
      panel().open = true;
      panel().listeners.toggle[0]();
    }
    async function refresh() {
      const previous = panel();
      const before = reads();
      await shell.refresh();
      assert.equal(reads(), before + 1);
      await ui.until(() => panel() !== previous, () => panel()?.textContent + paths);
      expand();
    }
    expand();
    assert.equal(rendered(), "");
    report.retention = retention();
    await refresh();
    assert.match(rendered(), /-3/);
    report.evaluation_gap = true;
    report.retention.omissions = ["incomplete_history"];
    for (const row of report.retention.observations) Object.assign(row,
      { linked:false, baseline_score:null, reason:"incomplete_history", delta:null, delta_unit:null, favorable:null });
    await refresh();
    assert.match(rendered(), /77/);
    assert.doesNotMatch(rendered(), /-3/);
    report.retention = { observations:[], omissions:["incomplete_history"] };
    await refresh();
    assert.equal(panel().querySelector("table"), null);
    report.retention = retention();
    delete report.evaluation_gap;
    await refresh();
    assert.match(rendered(), /-3/);
    const timers = ui.hold();
    unavailable = true;
    await refresh();
    assert.match(rendered(), /-3/);
    assert.match(panel().querySelector("summary").textContent, /last known.*rank 0.*UTC/i);

    Object.assign(replica, { v:1, training_parts:{0:1}, made_with:{judge_revision:9} });
    const clock = Date.now() + 20000;
    unavailable = false;
    await atFixedClock(clock, refresh);
    assert.match(rendered(), /-3/);
    unavailable = true;
    await atFixedClock(clock + 1000, refresh);
    const dated = () => {
      assert.match(rendered(), /-3/);
      assert.ok(panel().querySelector("summary").textContent.includes(new Date(clock).toISOString().slice(0,19).replace("T", " ")));
      const result = readerFor(run).reportsNow([{ rank, attempt:15, last_step:7, report:summary }]);
      assert.deepEqual(result.reports, []);
      assert.deepEqual(result.reading.failed, [rank]);
    };
    dated();
    const before = reads();
    await atFixedClock(clock + 5000, () => shell.refresh());
    assert.equal(reads(), before);
    dated();
    await atFixedClock(clock + 11000, () => timers.fire());
    assert.equal(reads(), before + 1);
    dated();
    replica.made_with.judge_revision++;
    await atFixedClock(clock + 16000, () => shell.refresh());
    assert.equal(reads(), before + 1);
    expand();
    assert.equal(panel().querySelector("table"), null);
    unavailable = false;
    report.retention = { observations:[], omissions:["incomplete_history"] };
    report.evaluation_gap = true;
    await atFixedClock(clock + 22000, refresh);
    assert.equal(panel().querySelector("table"), null);
    unavailable = true;
    await atFixedClock(clock + 23000, refresh);
    assert.equal(panel().querySelector("table"), null);
  }),
  async "a repeated training step retains each occurrence through selection and file import"() {
    const data = expert();
    const next = structuredClone(data.rows[0]);
    next.value.parameters.down_proj.grad_l2[1] = 6;
    data.rows.push(next);
    const file = await inspect(local([{rank, expert_parameters: data}]));
    const model = captureModel("expert_parameters", file.payload.capture);
    const choice = model.choices.find(c => c.key === "step");
    assert.equal(new Set(choice.options).size, 2);
    assert.equal(rows(model, 0)[0][1], "6");
    const selected = { step: choice.keys[1] };
    assert.equal(rows(projection("expert_parameters", data, selected), 0)[0][1], "91");
    data.rows.shift();
    data.omitted++;
    assert.equal(projection("expert_parameters", data, selected).tables.length, 0);
  },
  async "training coordinates obey retained windows while historical save links survive rollback"() {
    const item = {rank, passes: passes(), integrity: integrity(), retention: retention()};
    const doc = local([item]);
    const older = doc.coverage.earlier_spans[0];
    older.last_step = "9";
    item.retention.observations[0].checkpoint.attempt = "14";
    const parsed = await inspect(doc);
    assert.equal(parsed.payload.capture[0].integrity.rows[0].step, "6");
    assert.equal(parsed.payload.capture[0].retention.observations[0].delta, -3);
    for (const edit of [r => r.passes.rows[0].attempt = "16", r => r.passes.rows[0].step = "8",
      r => r.integrity.rows[0].step = "7", r => r.integrity.rows[0].step = "06"]) {
      const copy = structuredClone(doc);
      edit(copy.payload.capture[0]);
      await assert.rejects(inspect(copy), /invalid/);
    }
    const all = local([{rank, training_diagnostics: diagnostics(), numerical_health: numerical()}]);
    await inspect(all);
    for (const edit of [t => t.gradients.attempt = "14", t => Object.assign(t.starvation.segments[0], {first:"6", last:"7", recovery:"8"}),
      t => t.early.loss.latest.attempt = "14", t => t.early.first = "1",
      (_,n) => n.loss.attempt = "14", (_,n) => Object.assign(n.streaks[0], {first:"1", last:"2"}),
      (_,n) => Object.assign(n.streaks[0], {first:"7", last:"8"}),
      (_,n) => n.weights[0].step = "8", (_,n) => n.peaks[0].attempt = "14"]) {
      const copy = structuredClone(all);
      const v = copy.payload.capture[0];
      edit(v.training_diagnostics, v.numerical_health);
      await assert.rejects(inspect(copy), /invalid/);
    }
  },
  async "large pass readings keep a shared bounded allowance in operations and research"() {
    const entry = {rank, passes:widePasses()};
    const operations = retryDocument();
    const peer = report();
    peer.identity.run = digest("peer");
    const comparison = { primary: report().identity, reference: peer.identity, peer, same: 0, differs: [], not_said_by: [],
      config_changes: [], state: "not_read", common: 0, series: digest("metric"), unit: digest("unit"), first: null, points: [] };
    const research = researchRow("comparison", comparison);
    for (const doc of [operations.summary, research.basis, peer]) doc.payload.capture = [entry];
    for (const doc of [operations,research]) {
      const parsed = await inspect(doc);
      const records = (parsed.summary ?? parsed.basis).payload.capture;
      assert.equal(rows(captureModel("passes", records), 2).length, 128);
    }
    const parse = doc => localJSON(new TextEncoder().encode(JSON.stringify(doc)));
    assert.equal(parse(research).payload[0].data.peer.payload.capture.length, 1);
    operations.observations = Array(10000).fill(null);
    assert.throws(() => parse(operations), /invalid/);
    await assert.rejects(inspect(operations), /invalid/);
    entry.passes.rows = Array(16).fill(entry.passes.rows[0]);
    assert.throws(() => parse(research), /invalid/);
    await assert.rejects(inspect(research), /invalid/);
  },
  async "contradictory comparisons are withheld from run reports and normalized files"() {
    for (const [family, sample, edits] of [
      ["passes", passes, [v => v.targets[0].peak_ratio = v.targets[0].pairs[0].ratio = 900, v => v.targets[0].pairs[0].change = -4,
        v => v.targets[0].peak_ratio = 22, v => v.targets[0].by_pass[0].peak = 3,
        v => v.targets[0].readable = 3]],
      ["passes", widePasses, [v => v.targets[0].pairs[0].distance = 1, v => v.targets[0].pairs[0].totals[1] = 10,
        v => v.targets[0].pairs[0].changes[0] = 1]],
      ["retention", retention, [v => v.observations[0].delta = 3, v => v.observations[0].delta = -99,
        v => v.observations[0].favorable = true, v => v.observations.pop(),
        v => v.observations[0].score.observation = v.observations[1].score.observation]],
      ["training_diagnostics", diagnostics, [v => v.gradients.factors[0].relative = 7,
        v => v.gradients.factors[0].median = 9, v => v.early.loss.change = -1]],
      ["integrity", integrity, [v => v.schedule[0].mismatch = false, v => v.adam[0].complement = 1]],
      ["numerical_health", numerical, [v => v.weights[0].share = 1, v => v.experts[0].ratio = 1,
        v => v.peaks[0].dtype = "float32", v => v.loss.ratio = 1, v => v.loss.change = 3]],
    ]) for (const edit of edits) {
      const data = sample();
      edit(data.rows?.at(-1).value ?? data);
      assert.equal(projection(family, data).tables.length, 0, String(edit));
      await assert.rejects(inspect(local([{rank,[family]:data}])), /invalid/);
    }
  },
  async "a frozen expert retains the unavailable optimizer comparison without covering measured peers"() {
    const data = expert();
    const params = data.rows[0].value.parameters;
    Object.assign(params.down_proj, { grad_l2: [null,null], missing: { grad_l2:"frozen", update_rms:"optimizer_not_observed" } });
    const doc = local([{rank,expert_parameters:data}]);
    const file = await inspect(doc);
    assert.deepEqual(rows(captureModel("expert_parameters", file.payload.capture), 0)[0],
      [7,"frozen","9","optimizer not observed"]);
    params.other = structuredClone(params.down_proj);
    params.other.update_rms = [1,2];
    delete params.other.missing.update_rms;
    await assert.rejects(inspect(doc), /invalid/);
  },
  async "reduced Inspect scores distinguish scored samples from completed executions"() {
    const data = retention();
    const row = data.observations[0];
    row.checkpoint = { ...row.baseline, attempt: "16" };
    for (const s of [row.score, row.baseline_score]) Object.assign(s, { count:2, planned:2, reported:4, completed:4, logged:4 });
    const file = await inspect(local([{rank,retention:data}]));
    const model = captureModel("retention", file.payload.capture);
    assert.match(rows(model, 0)[0][6], /2\/2.*4\/4/s);
    assert.match(rows(model, 0)[0][1], /16/);
    assert.match(rows(model, 0)[1][1], /15/);
    for (const edit of [{reported:3,completed:3,logged:3}, {completed:2}, {logged:2}, {configuration:null}, {reduction:null}]) {
      const invalid = structuredClone(data);
      Object.assign(invalid.observations[0].score, edit);
      await assert.rejects(inspect(local([{rank,retention:invalid}])), /invalid/);
    }
  },
  async "a refused optimizer schedule or unverified step cannot supply measured integrity rows"() {
    const data = integrity();
    const current = data.rows.at(-1).value;
    current.not_checked.adam = "unsupported";
    await inspect(local([{rank,integrity:data}]));
    for (const [key, reason] of [["schedule","missing"],["schedule","skipped"],["adam","unknown_outcome"],
      ["adam","skipped"],["sequence","unknown_outcome"],["padding","skipped"]]) {
      const bad = structuredClone(data);
      bad.rows.at(-1).value.not_checked[key] = reason;
      assert.equal(projection("integrity", bad).tables.length, 0, key + "/" + reason);
      await assert.rejects(inspect(local([{rank,integrity:bad}])), /invalid/);
    }
    Object.assign(current, { schedule:[], adam:[], not_checked:{ schedule:"skipped", adam:"skipped" } });
    const file = await inspect(local([{rank,integrity:data}]));
    assert.equal(captureModel("integrity", file.payload.capture).tables.length, 2);
  },
  async "integrity preserves step identity, usable measurements and refusal reasons through both routes"() {
    const data = integrity();
    const file = await inspect(local([{rank, integrity: data}]));
    const source = runCaptures({ reports: [{ rank, integrity: data }] }, "model", false).find(s => s.family === "integrity");
    const read = state => captureModel(source.family, source.reports, state);
    const current = read();
    assert.deepEqual(captureModel("integrity", file.payload.capture), current);
    assert.ok(current.facts.some(f => f.includes("1 of 1") && f.includes("microbatch 0")));
    assert.deepEqual(rows(current, 0)[0], [0,"document","model input",4,5,1,2]);
    assert.deepEqual(rows(current, 1)[0], [0,"binary",2,1]);
    assert.deepEqual(rows(current, 2)[0], [0,3,"0.02","0.01","1e-4","Yes"]);
    assert.equal(rows(read({ exact: true }), 2)[0][4], "0.0001");
    assert.deepEqual(rows(current, 3)[0], [0,"0.999","bf16","1","Yes","0","effective","declared"]);
    const prior = read({ step: "14/6" });
    assert.deepEqual(rows(prior, 0)[0], [0,"packed row","model input",8,8,0,1]);
    assert.ok(prior.facts.some(f => f.includes("padding") && f.includes("incompatible")));
    assert.equal(read({step: "15/6"}).tables.length, 0);
    const first = data.rows[0].value;
    first.mode = null;
    first.not_checked.mode = "missing";
    first.sequence[0].microbatch = 2;
    assert.equal(rows(read({step: "14/6"}), 0)[0][0], 2);
  },
  async "numerical observations retain separate spans, comparison bases, partial populations and actual peaks"() {
    const data = numerical();
    const file = await inspect(local([{rank, numerical_health: data}]));
    const read = () => projection("numerical_health", data, { exact: true });
    const model = read();
    assert.deepEqual(captureModel("numerical_health", file.payload.capture, { exact: true }), model);
    assert.deepEqual(rows(model, 0)[0], ["train/loss","15",3,"2–4","2","5–7","4","+2","2×",1]);
    assert.deepEqual(rows(model, 1), [["pre clip","job","15","4","5",2],["post clip","rank","15","7","7",1]]);
    assert.deepEqual(rows(model, 2)[0], ["7","15",2,4,"0.5",1,1]);
    assert.deepEqual(rows(model, 3), [["out","7","15",0,"1","2","0.5×",3,3],["other","7","15",1,"0","2","incomplete",2,3]]);
    assert.deepEqual(rows(model, 4)[0], ["out","7","15","float16","65504","65504","Yes","Yes"]);
    assert.ok(model.facts.some(f => f.includes("gap") && f.includes("1")));
    assert.ok(model.facts.some(f => f.includes("peaks") && f.includes("5")));
    Object.assign(data.weights[0], { unchanged: 0, comparable: 0, share: null });
    Object.assign(data.loss, { ratio: null, change: 4, reason: "zero_baseline" });
    data.loss.reference.median = 0;
    assert.equal(rows(read(), 0)[0][8], "zero baseline");
    assert.equal(rows(read(), 2)[0][4], "—");
  },
  "an activation spike annotation requires the reported module, attempt, rank, step and spike flag"() {
    const data = numerical();
    const incident = { kind: "activation_spike", rank, step: 7, attempt: 15, modules: [{ module: "out", value: 9 }] };
    const report = { run_id: "peak", rank, numerical_health: data };
    const facts = edit => modelDetail({ ...incident, ...edit }, { runId: "peak" }, report).facts;
    const annotated = edit => facts(edit).some(([,v]) => v.includes("65504") && v.includes("float16"));
    assert.ok(annotated());
    for (const edit of [{rank: 1}, {step: 8}, {attempt: 16}, {attempt: undefined}, {modules: [{module: "other"}]}]) {
      assert.equal(annotated(edit), false);
    }
    report.run_id = "another";
    assert.equal(annotated(), false);
    report.run_id = "peak";
    data.peaks[0].spike = false;
    assert.equal(annotated(), false);
  },
  "an unchanged step refreshes when the rank supplies missing integrity or numerical observations"() {
    const entry = { rank };
    const run = { reports: [entry], incidents: [], summary: {}, ranks: [] };
    const snapshot = () => JSON.stringify(signature(run, "model"));
    const before = snapshot();
    entry.integrity = integrity();
    const first = snapshot();
    assert.notEqual(first, before);
    entry.numerical_health = numerical();
    assert.notEqual(snapshot(), first);
  },
  "the spike panel waits for a verified rank report before annotating the module" : onOpenPage(async ui => {
    const run = "peak-at-limit";
    const item = { rank, step: 7, attempt: 15, kind: "activation_spike", class: "anomaly", modules: [{module: "out", stat: "abs_max", value: 65504}] };
    const reply = runAnswers(run, { last: 8, attempt: 15, incidents: [item],
      report: { run_id: run, judge_revision: 8, numerical_health: numerical() } });
    ui.serve(reply);
    const { main } = await ui.open({ view: "incident", run, key: incidentKey(item) }, { polls: false });
    await ui.until(() => main.querySelector(".family-values")?.textContent.includes("float16"), () => main.textContent);
  }),
  async "invalid measurement scopes and untrusted fields cannot supply run or file detail"() {
    for (const [family, sample, edits] of [
      ["integrity", integrity, [v => v.rows[1].value.mode.first = 2, v => v.rows[0].value.not_checked = {},
        v => v.rows[1].value.sequence[0].tokens = [9], v => v.rows[1].value.padding[0].visible = 3,
        v => v.rows[1].value.schedule[0].group = 32, v => v.rows[1].value.adam[0].arithmetic = "unknown",
        v => v.rows[1].value.adam[0].rounded = false, v => v.rows[1].rank++, v => v.not_checked.prompt = 1]],
      ["numerical_health", numerical, [v => v.rank++, v => v.streaks[0].last = "6", v => v.weights[0].comparable = 1,
        v => v.experts[1].ratio = 0, v => v.peaks[0].module = "privateKey", v => v.peaks[0].at_limit = false,
        v => v.experts[1].reason = "unsupported", v => v.loss.duration = 0,
        v => v.loss.reference = {first:"3",last:"5",median:2}, v => v.loss.objective = "../path", v => v.loss.objective = "job/-loss",
        v => v.loss.reason = "zero_baseline", v => v.omitted.secret = 2,
        v => v.peaks = Array(33).fill(v.peaks[0])]],
    ]) for (const edit of edits) {
      const bad = sample();
      edit(bad);
      await assert.rejects(inspect(local([{ rank, [family]: bad }])), /invalid/);
      assert.equal(projection(family, bad).tables.length, 0);
    }
  },
  "the grouped B layout needs explicit ownership even for an entire expert axis"() {
    const data = expert();
    const p = data.rows[0].value.parameters.down_proj;
    Object.assign(p, { layout: "lora_b_grouped", n_experts: 2, expert_ids: [0, 1] });
    assert.deepEqual(rows(projection("expert_parameters", data), 0)[0], [1, "91", "1", "skipped"]);
    p.source = "peft";
    assert.equal(projection("expert_parameters", data).tables.length, 0);
  },
  async "training diagnostics preserve step-local readings, denominators and missing recovery on both routes"() {
    const value = diagnostics();
    const file = await inspect(local([{ rank, training_diagnostics: value }]));
    value.gradients.factors.reverse();
    const model = projection("training_diagnostics", value);
    assert.deepEqual(captureModel("training_diagnostics", file.payload.capture), model);
    assert.deepEqual(rows(model, 0)[0].slice(1), ["3 · step 5\nattempt 15", "8 · step 6\nattempt 15", "4 · step 7\nattempt 15", "-4", 3, "—"]);
    assert.ok(model.facts.some(f => f.includes("1 of 2") && f.includes("0 of 3")));
    assert.deepEqual(rows(model, 1).map(r => r.slice(0,5)), [["layer0.q","0","2","0×","—"],["layer1.q","2","0","—","zero reference"]]);
    assert.deepEqual(rows(model, 2)[0].slice(0,7), ["gate",7,"15","5","6",2,"Unconfirmed"]);
    assert.deepEqual(rows(model, 3)[0], ["gate",7,"15","6","down_proj","0.75","0"]);
    value.starvation.segments[0].recovery = "7";
    value.early.loss = { ...value.early.loss, first: null, nonfinite: {step:"5", attempt:"15", value:"inf"} };
    const later = projection("training_diagnostics", value);
    assert.equal(rows(later, 2)[0][6], "7");
    assert.equal(rows(later, 0)[0].at(-1), "inf · step 5\nattempt 15");
    for (const change of [v => v.rank++, v => v.gradients.factors[0].name = "privateKey",
      v => v.starvation.segments[0].parameters[0].prompt = "private", v => v.early.clipped = 3,
      v => v.starvation.segments[0].recovery = "5", v => v.not_checked.secret = 1,
      v => v.gradients.factors[0].median = 1, v => v.early.observed = 2]) {
      const copy = structuredClone(value);
      change(copy);
      await assert.rejects(inspect(local([{rank, training_diagnostics: copy}])), /invalid/);
      assert.equal(projection("training_diagnostics", copy).tables.length, 0);
    }
  },
  "the preflight exposes only scoped trainer observations and safe versions"() {
    const supplied = { trainer: "SFTTrainer", patch_state: "trainer_methods", save_configured: "synchronous",
      save_observed: "unknown", import_order: "conflict", batching: "padding_free", versions: { transformers: "5.27.1", torch: "2.15.0+cpu" } };
    const data = { reports: [], runId: "trial", summary: { manifest: { run_id: "trial", config: { tensorquill_unsloth: supplied, path:"/private" } } } };
    const preflight = () => runCaptures(data, "model", false).find(s => s.family === "training_diagnostics").preflight;
    assert.match(JSON.stringify(preflight()), /5\.27\.1/);
    assert.match(JSON.stringify(preflight()), /conflict/);
    assert.doesNotMatch(JSON.stringify(preflight()), /private/);
    supplied.versions.torch = "2.15.0+secret";
    supplied.save_observed = "<img>";
    assert.doesNotMatch(JSON.stringify(preflight()), /secret|img/);
    data.summary.manifest.run_id = "other";
    assert.deepEqual(preflight(), []);
  },
  "a missing child leaves the final pass, pair and activation peak in place"() {
    const model = projection("passes", passes());
    assert.deepEqual(rows(model, 0).map(r => r.slice(0, 4)), [[1, 1, 1, "2"], [2, 0, 0, "—"], [3, 1, 1, "6"]]);
    assert.deepEqual(rows(model, 1)[0], [1, "2", "6", "+4", "3×", "—"]);
    assert.equal(rows(model, 2)[1].at(-1), "unobserved");
    const malformed = passes();
    malformed.rows[0].value.targets[0].calls[2] = { forward: 1, pass: 3, ordinal: 3, reason: "unreadable" };
    assert.equal(projection("passes", malformed).tables.length, 0);
    const moved = projection("passes", passes(), { step: "14/7" });
    assert.equal(moved.tables.length, 0);
  },
  "routing displays requested counts and signed changes on the correct expert"() {
    const data = passes();
    const call = (pass, counts) => ({ forward: 1, ordinal: pass, pass, point: "requested", form: "indices", tokens: 10, counts });
    const t = data.rows[0].value.targets[0];
    delete t.peak_ratio;
    Object.assign(t, { kind: "routing", experts: 2, top_k: 1, calls: [call(1, [8,2]), t.calls[1], call(3, [2,8])],
      by_pass: t.by_pass.map(({pass, observed, readable}) => ({pass, observed, readable})),
      pairs: [{ forward: 1, distance: 0.6, totals: [10,10], changes: [-6,6] }] });
    const model = projection("passes", data);
    assert.deepEqual(rows(model, 1)[0], [1, 10, 10, "0.6", "—"]);
    assert.deepEqual(rows(model, 2), [[0, 8, "—", 2, "-6"], [1, 2, "—", 8, "+6"]]);
    t.pairs[0].distance = 0;
    assert.equal(projection("passes", data).tables.length, 0);
  },
  "sorting keeps expert identity and all metrics, preserving zero and a skipped update"() {
    const data = expert();
    const model = projection("expert_parameters", data);
    assert.deepEqual(rows(model, 0), [[92,"91","1","skipped"], [7,"0","9","skipped"]]);
    assert.deepEqual(rows(projection("expert_parameters", data, { sort: "weight_l2" }), 0)[0], [7,"0","9","skipped"]);
    const sample = data.rows[0].value.parameters.down_proj;
    sample.source = "inkling2";
    assert.equal(projection("expert_parameters", data).tables.length, 0);
    sample.source = "explicit";
    sample.expert_ids[0] = 92;
    assert.equal(projection("expert_parameters", data).tables.length, 0);
  },
  "a baseline delta stays attached to its evaluated save and never appears for changed splits"() {
    const data = retention();
    const values = () => rows(projection("retention", data), 0)[0];
    assert.deepEqual(values().slice(0, 5), ["math", "7 · save 2\nattempt 15", "77 percent", "80 percent", "-3 percentage points · unfavorable"]);
    const row = data.observations[0];
    const selected = row.baseline;
    row.baseline = row.checkpoint;
    assert.equal(projection("retention", data).tables.length, 0);
    row.baseline = selected;
    row.score.split = digest("test");
    assert.equal(projection("retention", data).tables.length, 0);
    Object.assign(row, { delta: null, favorable: null, delta_unit: null, reason: "changed_split" });
    assert.deepEqual(values().slice(2, 5), ["77 percent", "80 percent", "changed split"]);
  },
  "a forward change updates the requested count table without collapsing the inspection"() {
    const data = passes();
    const t = data.rows[0].value.targets[0];
    data.rows[0].value.forwards = [3, 3];
    delete t.peak_ratio;
    Object.assign(t, { kind: "routing", experts: 2, top_k: 1, observed: 4, readable: 4, missing: 2, paired: 2,
      calls: [1, 2].flatMap(forward => [1,2,3].map(pass => pass === 2 ? { ...t.calls[1], forward } :
        { forward, pass, ordinal: pass, tokens: 10, point: "requested", form: "indices", counts: [forward, 10-forward] })),
      by_pass: t.by_pass.map(({pass}) => ({pass, observed: pass === 2 ? 0 : 2, readable: pass === 2 ? 0 : 2})),
      pairs: [1, 2].map(forward => ({ forward, distance: 0, totals: [10,10], changes: [0,0] })) });
    const panel = capturePanel(runCaptures({reports: [{rank, passes: data}]}, "model", false)[0]);
    panel.open = true;
    panel.listeners.toggle[0]();
    const loads = () => panel.querySelectorAll("details")[2];
    loads().open = true;
    loads().listeners.toggle[0]();
    const forward = panel.querySelector("select");
    forward.selectedIndex = 1;
    forward.listeners.change[0]();
    assert.ok(loads().hasAttribute("open"));
    assert.deepEqual(Array.from(loads().querySelector("tbody tr").children, n => n.textContent), ["0","2","—","2","0"]);
  },
  async "an absent expert projection supplies no aggregate history count"() {
    const data = expert();
    Object.assign(data.rows[0].value, { parameters: {}, reason: "absent" });
    const read = () => inspect(local([{ rank, expert_parameters: data }]));
    assert.equal((await read()).payload.capture[0].expert_parameters.rows[0].value.reason, "absent");
    data.not_checked.absent = 1;
    await assert.rejects(read(), /invalid/);
    assert.equal(projection("expert_parameters", data).facts.some(f => f.includes("invalid")), true);
  },
  async "local captures respect rank scope and the closed schema and stay off the clipboard"() {
    const entry = { rank, passes: passes(), expert_parameters: expert(), retention: retention() };
    entry.passes.rows[0].value.block = "model/stack.1";
    const doc = await inspect(local([entry]));
    assert.equal(doc.payload.capture[0].passes.rows[0].value.targets[0].peak_ratio, 3);
    assert.equal(localPreview(doc), localPreview(await inspect(report())));
    for (const alter of [v => v.rank++, v => v.retention.observations[0].rank++, v => v.passes.rows[0].rank++,
      v => v.passes.rows[0].value.targets[0].name = "api_key",
      v => v.passes.rows[0].value.targets[0].name = "block/../other",
      v => v.passes.rows[0].value.targets[0].name = "block/sampleId", v => v.retention.observations[0].score.prompt = "private",
      v => v.expert_parameters.rows[0].value.parameters.down_proj.grad_l2.pop()]) {
      const copy = structuredClone(entry);
      alter(copy);
      await assert.rejects(inspect(local([copy])), /invalid/);
    }
  },
};
