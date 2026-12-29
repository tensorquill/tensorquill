import assert from "node:assert/strict";
import * as catalog from "../../ui/js/logic/catalog.js";
import * as p from "../../ui/js/logic/parameters.js";

const scope = { run: "run", generation: "first", history: "resolved" };
const item = (family, name, extra) => ({
  id: family + "/" + name, status: "available", kind: "scalar", reader: "record", attachment: "training",
  rank: 0, attempt: "2", source: "record", family, name, ...extra,
});
const row = (step, value, extras) => ({ step: String(step), attempt: "2", status: "available", value, ...extras });
const page = (descriptor, ...items) => ({
  ...scope, descriptor, rank: descriptor.rank, id: descriptor.id, mode: "rows", resolution: "exact", complete: true, items,
});
const input = (...pages) => ({ ...scope, catalog: { generation: scope.generation, scan_complete: true,
  items: pages.map(({ descriptor, items }) => ({ ...descriptor, count: items.length })) }, pages });
const read = (...pages) => p.parameterEvidence(input(...pages));
const point = (step, extra) => ({ ...scope, rank: 0, sample: { step: String(step), attempt: "2" }, ...extra });
const value = (observation, label) => observation.values.find((v) => v.label === label)?.value;

const optimizer = (entity, name = "parameter") => item("measurement", name, {
  id: name + "/" + entity, kind: "calls", source: "optimizer", entity, version: 1,
});
const facts = { observed_step: 0, group: 2, optimizer: 3, group_id: 0, revision: 1, shard: 0, trainable: true,
  dtype: 32, count: 100, size: 100, pre_l2: 5, post_l2: 6, applied: true, displacement_rms: 0.1, predicted_rms: 0.25 };
const sample = (n, header, aliases = [1], ordinal = "0") =>
  row(n, [header, ...aliases.map((alias_id) => ({ alias_id }))], { ordinal });

export const tests = {
  "a parameter check keeps rank totals, pre-clip observations and named norms separate at the original steps"() {
    const gradient = item("training", "grad_norm");
    const weight = item("parameter", "weight_norms", { entity: "w" });
    const evidence = read(page(gradient, row(1, 5)), page(item("training", "clip_grad_norm"), row(1, 12)),
      page(weight, row(0, 10), row(2, 0)), page(item("parameter", "grad_norms", { entity: "w" }), row(1, 4)));
    assert.equal(evidence.complete, true);
    assert.deepEqual(evidence.rows.map((r) => r.values[0].value).sort((a, b) => a - b), [0, 4, 5, 10, 12]);
    const at = p.parameterSelection(evidence, { pin: point(1) });
    assert.equal(at.series.length, 4);
    assert.deepEqual(at.selected.map((r) => r.values[0].value).sort((a, b) => a - b), [4, 5, 12]);
    const named = p.parameterSelection(evidence, { pin: point(1) }, "w");
    assert.deepEqual(named.selected.map((r) => r.values[0].value), [4]);
    assert.deepEqual(named.entities, ["w"]);
  },

  "the catalog refuses a displaced, stale, malformed or ambiguous occurrence and reports missing coverage"() {
    const d = item("parameter", "grad_norms", { entity: "q" });
    const exact = page(d, row(1, 3));
    for (const mismatch of [{ rank: 2 }, { generation: "late" }, { mode: "overview" },
      { history: "historical" }, { descriptor: { ...d, entity: "other" } }, { items: [row(1, 2, { attempt: "3" })] },
      { items: [row(1, 2, { displaced: true })] }, { items: [row(1, 2, { seq: "8" })] },
      { items: [row(1, 2), row(1, 3)] }, { items: [row(1, -1)] }, { items: [row(1, false)] }]) {
      const rejected = p.parameterEvidence({ ...input(exact), pages: [{ ...exact, ...mismatch }] });
      assert.equal(rejected.complete, false);
      assert.deepEqual(rejected.rows, []);
    }
    const denied = read(page({ ...d, status: "unreadable", reason: "refused", first: { step: "1" } }));
    assert.equal(denied.complete, false);
    assert.equal(denied.tables.length, 1);
    assert.equal(denied.rows.length, 0);
    const evidence = read(exact);
    for (const boundary of [{ run: "different" }, { history: "historical" }, { rank: 5 }, { generation: "late" },
      { stale: true }, { pending: true }, { displaced: true }, { occurrence: "parameter-missing" }]) {
      assert.deepEqual(p.parameterSelection(evidence, { pin: point(1, boundary) }).selected, []);
    }
    assert.equal(p.parameterSelection(evidence, { pin: point(0), preview: point(1) }).selected.length, 1);
    assert.equal(p.parameterSelection(evidence, { pin: point(1) }, null).rows.length, 0);
  },

  "optimizer continuations retain a matching prefix once and reject a suffix after a restart"() {
    const first = { ...page(optimizer("w"), sample(1, facts)), complete: false, next_page_token: "next" };
    const last = { ...page(optimizer("w"), sample(4, { ...facts, observed_step: 3 })), request_token: "next" };
    const a = input(first);
    a.catalog.items[0].count = 2;
    const prefix = p.parameterWindow({ ...a, incompleteIds: [first.id] });
    const next = { ...a, pages: [last], incompleteIds: [first.id] };
    const included = p.parameterWindow(next, prefix.carry);
    assert.deepEqual(included.pages.map((q) => q.items[0].step), ["1", "4"]);
    assert.deepEqual(included.incompleteIds, []);
    assert.equal(p.parameterWindow({ ...next, run: "another" }, prefix.carry).limited, true);
    const replayed = p.parameterWindow(next, included.carry);
    assert.equal(replayed.pages.length, 2);
    assert.equal(p.parameterWindow({ ...next, pages: [{ ...last, history: "historical" }] }, prefix.carry).limited, true);
  },

  "reader snapshots require current rank marks and matching cross-rank parts even at the same step"() {
    const report = { rank: 0, attempt: 2, last_step: 9, training_parts: 3 };
    const whole_norms = { v: 1, groups: [] };
    const replica = { whole_norms, made_with: { whole_norms: 1 }, covers: { 0: [2, 9] }, training_parts: { 0: 3 } };
    const data = { runId: "run", reports: [report], ranks: [{ ...report, report }], status: { replica } };
    const current = () => p.currentParameterReports(data);
    assert.deepEqual(current().reports, [report]);
    assert.equal(current().whole, whole_norms);
    replica.training_parts[0] = 2;
    assert.equal(current().whole, null);
    report.history_changed = true;
    assert.deepEqual(current().reports, []);
  },

  "local replay keeps alignment and estimated or measured block ratios separate with explicit unavailable outcomes"() {
    const support = { dtype: "float32", sampled: 100, elements: 500, step: "7", attempt: "15" };
    const pair = { left: support, right: support };
    const alignment = { ...pair, reduction: "float32", norm_a: 5, norm_b: 10, dot: 50, common_scale: true,
      decomposed: true, pre_clip: true, microbatch_a: 1, microbatch_b: 2 };
    const delta = { ...pair, basis: "measured", pre_l2: 5, update_rms: 0.1, applied: true };
    const imported = (family, data, outcome = "complete") => ({ family, data, rank: 0, step: "7", outcome });
    const tables = p.parameterResearch({ source_kind: "research", payload: [
      imported("alignment", alignment), imported("alignment", { ...alignment, norm_a: 0 }, "unavailable"),
      imported("alignment", { ...alignment, dot: -0.5, norm_a: 1e300, norm_b: 1e-300 }),
      imported("update", delta), imported("update", { ...delta, basis: "predicted", pre_l2: 1e308, update_rms: 1e308 }),
      imported("update", { ...delta, right: { ...support, dtype: "float16" } }, "unavailable"),
      imported("update", null, "refused"),
    ] });
    const [cosines, ratios] = tables;
    assert.deepEqual(cosines.rows.map((r) => r.at(-1)), [1, null, -0.49999999999999994]);
    assert.deepEqual(ratios.rows.map((r) => r.at(-1)), [0.2, 10, null, null]);
    assert.ok(ratios.rows[0].includes("measured") && ratios.rows[1].includes("predicted"));
    assert.deepEqual(p.parameterResearch({ source_kind: "traces", payload: [] }), []);
  },

  "a delayed tied update uses just its own positive pre-update reference and keeps the estimate separate"() {
    const d = optimizer("w");
    const zero = { ...facts, observed_step: 1, pre_l2: 0, post_l2: 1 };
    const skipped = { ...facts, observed_step: 2, applied: false };
    delete skipped.displacement_rms;
    const measured = read(page(d, sample(1, facts, [2, 1]), sample(1, facts, [1, 2], "1"),
      sample(2, zero), sample(3, skipped)), page(item("parameter", "weight_norms", { entity: "w" }), row(1, 8)));
    const selected = (n) => p.parameterRowsAt(measured, { pin: point(n) }, "w");
    assert.equal(selected(0).length, 1);
    const [first] = selected(0);
    assert.equal(first.attached, "1");
    assert.equal(value(first, "Measured ratio"), 0.2);
    assert.equal(value(first, "Measured displacement"), 0.1);
    assert.equal(value(first, "Estimated update"), 0.25);
    assert.equal(value(first, "Pre-update weight"), 5);
    assert.equal(value(first, "Post-update weight"), 6);
    assert.equal(selected(1).length, 2);
    assert.ok(selected(1).every((r) => value(r, "Measured ratio") == null));
    assert.equal(value(selected(2)[0], "Measured displacement"), undefined);
    assert.equal(value(selected(2)[0], "Estimated update"), 0.25);
    assert.equal(selected(3).length, 0);
  },

  "skips keep lazy, unsupported and observed moments distinct across ownership, precision and trainability changes"() {
    const d = optimizer("w");
    const idle = { ...facts, applied: false, post_l2: 5, dtype: 17, compared: 100, changed: 0 };
    delete idle.displacement_rms;
    const observed = { ...idle, moment_dtype: 32, state_step: 1, bias1: 0.5, bias2: 0.25, first_rms: 1, second_rms: 1 };
    const reopened = { ...observed, observed_step: 2, optimizer: 6, revision: 2, trainable: false, changed: 1 };
    const unsupported = { ...idle, observed_step: 3, moment_supported: false, grad_unavailable: true, scale: 2, pre_clip: false };
    const result = read(page(d, sample(1, idle), sample(2, { ...observed, observed_step: 1 }),
      sample(3, reopened), sample(4, unsupported)));
    const [lazy, held, changed, unknown] = result.rows.map((r) => Object.fromEntries(r.details));
    assert.deepEqual([lazy.Moments, held.Moments, unknown.Moments], ["Unavailable", "Observed", "Unsupported"]);
    assert.deepEqual([held["State step"], held["Moment precision"], held.Precision], [1, "float32", "bfloat16"]);
    assert.equal(value(result.rows[1], "First moment"), 1);
    assert.equal(value(result.rows[1], "Measured displacement"), undefined);
    assert.equal(changed["Changed positions"], 1);
    assert.equal(changed.Trainable, "No");
    assert.notEqual(result.rows[1].support, result.rows[2].support);
    assert.equal(unknown.Gradient, "Unavailable");
    assert.equal(read(page(d, sample(0, { ...observed, moment_supported: false }))).rows.length, 0);
  },

  "tied storage disputes are confined to the owning group, shard and update"() {
    const result = read(page(optimizer("a"), sample(1, facts, [1, 2])),
      page(optimizer("b"), sample(1, { ...facts, optimizer: 5 }, [2, 3], "1")),
      page(optimizer("c"), sample(1, { ...facts, shard: 1 }, [1, 2], "2")));
    assert.equal(result.complete, false);
    assert.deepEqual(result.rows.map((r) => r.entity), ["c"]);
    assert.equal(result.tables[0].rows.length, 2);
  },

  "the increment is the normalized difference across consecutive pre-clip accumulation boundaries"() {
    const data = { observed_step: 5, group: 2, optimizer: 3, group_id: 0, revision: 1, shard: 0, trainable: true,
      dtype: 32, count: 1, size: 3, positions_id: 0, mb: 2, scale: 1, pre_clip: true, reduction_id: 0,
      decomposed: true, increment_mean: 3, increment_rms: 3 };
    const evaluate = (extra) => read(page(optimizer("q", "increment"), sample(6, { ...data, ...extra })));
    const [result] = evaluate({}).rows;
    assert.equal(value(result, "Increment mean"), 3);
    assert.equal(value(result, "Increment RMS"), 3);
    assert.equal(result.step, "5");
    for (const bad of [{ scale: 0 }, { scale: null }, { decomposed: false }, { pre_clip: false }, { mb: 0 },
      { positions_id: undefined }, { trainable: false }, { increment_rms: 2 }, { increment_rms: 4 }]) {
      assert.equal(evaluate(bad).rows.length, 0);
    }
  },

  "only a consistent same-sample displacement supports a ratio including common-scale and extreme magnitudes"() {
    const base = { ...facts, count: 2, size: 2, pre_l2: 3, post_l2: 5, displacement_rms: Math.SQRT2, compared: 2, changed: 1 };
    const withFacts = (data) => read(page(optimizer("q"), sample(1, data))).rows;
    assert.ok(Math.abs(value(withFacts(base)[0], "Measured ratio") - 2 / 3) < 1e-15);
    for (const bad of [{ pre_l2: undefined }, { compared: 3 }, { applied: false }, { applied: null }, { optimizer: undefined },
      { displacement_rms: 0 }, { displacement_rms: 1 }, { changed: 0 }, { size: 3 }, { count: 4097, size: 4097 },
      { post_l2: 0 }, { scaled_post_l2: 0 }]) assert.deepEqual(withFacts({ ...base, ...bad }), []);
    const max = { ...base, count: 4, size: 4, compared: 4, pre_l2: 1e308, post_l2: 1e308, displacement_rms: 1e308, dtype: 64 };
    assert.equal(value(withFacts(max)[0], "Measured ratio"), 2);
    const tiny = Number.MIN_VALUE;
    const rounded = { ...max, replay: true, pre_l2: tiny, post_l2: tiny, displacement_rms: tiny };
    assert.ok(value(withFacts(rounded)[0], "Measured ratio") == null);
    const shifted = tiny * 2 ** 64;
    const scaled = { ...rounded, scaled_pre_l2: Math.SQRT2 * shifted, scaled_post_l2: Math.SQRT2 * shifted,
      scaled_displacement_rms: shifted };
    assert.ok(Math.abs(value(withFacts(scaled)[0], "Measured ratio") - Math.SQRT2) < 1e-15);
    assert.equal(withFacts({ ...scaled, scaled_pre_l2: 0 }).length, 0);
    const overflow = { ...base, pre_l2: 1e-300, displacement_rms: 1e308, dtype: 64 };
    delete overflow.post_l2;
    assert.ok(value(withFacts(overflow)[0], "Measured ratio") == null);
  },

  "a frozen check keeps actual changes without treating missing, baselined or refused samples as unchanged"() {
    const d = item("training", "frozen_check", { version: 1, kind: "summary", refused_count: 1, reason: "partial" });
    const one = { since: 0, positions_changed: 1, positions_compared: 2, first_position: 0, max_abs_diff: 2, norm_changed: false };
    const data = { watched: 2, compared: 2, samples: 2, baselined: 0, elements: 100, positions: 4, changed: 2, parameters: { w: one } };
    const partial = read(page(d, row(3, data, { projection_omitted: true })));
    const [detail] = p.parameterRowsAt(partial, { pin: point(3) }, "w");
    assert.equal(partial.complete, false);
    assert.deepEqual([value(detail, "Changed positions"), value(detail, "Compared positions")], [1, 2]);
    assert.equal(Object.fromEntries(detail.details)["Norm changed"], "No");
    const [summary] = p.parameterRowsAt(partial, { pin: point(3) }, null);
    assert.equal(value(summary, "Refused tensors"), 1);
    assert.equal(value(summary, "Unnamed changes"), 1);
    const baseline = read(page(d, row(0, { watched: 2, compared: 0, baselined: 2, positions: 0, changed: 0 })));
    assert.equal(value(baseline.rows[0], "Changed tensors"), undefined);
    for (const missing of [{ status: "unavailable", reason: "unavailable" }, { status: "unreadable", reason: "denied" }]) {
      const failed = read(page({ ...d, ...missing }, row(4, data)));
      assert.deepEqual(failed.rows, []);
      assert.equal(failed.complete, false);
    }
    const malformed = read(page(d, row(3, { ...data, parameters: { w: { ...one, positions_changed: 4 } } })));
    assert.deepEqual(p.parameterRowsAt(malformed, { pin: point(3) }, "w"), []);
  },

  "the plot shows changing trainability, sampled pre-clip data and observed versus estimated updates under matching ownership"() {
    const d = { ...facts, size: 500, positions_id: 2, scale: 2, grad_l2: 5, pre_clip: true };
    const early = sample(1, d);
    const late = sample(3, { ...d, observed_step: 2, optimizer: 8, revision: 2, trainable: false });
    const { series } = p.parameterSelection(read(page(optimizer("w"), early, late)), {});
    const trace = (label) => series.filter((s) => s.label === label);
    assert.deepEqual(trace("Trainable").flatMap((t) => t.items.map((r) => r.value)), [1, 0]);
    assert.equal(trace("Pre-clip gradient").length, 2);
    assert.notEqual(trace("Pre-clip gradient")[0].context, trace("Pre-clip gradient")[1].context);
    assert.equal(trace("Estimated update").length, 2);
    assert.equal(trace("Measured displacement").length, 2);
    assert.ok(series.every((s) => s.items[0].status === "available"));
    assert.equal(read(page(optimizer("w"), sample(1, { ...d, grad_unavailable: true }))).rows.length, 0);
  },

  "whole norms preserve the judge's huge slice combination and refused parameters independently of trend windows"() {
    const group = { ranks: [0, 1], step: 9, grad_norm: { whole: 5, by_rank: { 0: 3, 1: 4 }, slice: true },
      params: { w: { grad_norm: { whole: 5, slice: true } } },
      weights: { step: 4, params: { v: { whole: 1e308, by_rank: { 0: 6e307, 1: 8e307 }, slice: true } } } };
    const whole = { v: 1, groups: [group], not_checked: [{ why: "weights_not_read", step: 4, ranks: [1], parameters: ["w"] }] };
    const gradient_trend = { points: 6, first_step: 0, last_step: 9, first: 1.5, last: 4.5, series: "grad_norm", growth: 3, per_100_steps: 25 };
    const reports = [{ rank: 0, attempt: 2, gradient_trend },
      { rank: 1, attempt: 2, gradient_trend: { ...gradient_trend, points: 5, first: 99 } }];
    const result = p.parameterEvidence({ ...input(), reports, whole });
    const values = result.tables.flatMap((t) => t.rows);
    assert.ok(values.some((r) => r.includes(4) && r.includes(1e308) && r.includes("v")));
    assert.ok(values.some((r) => r.includes(9) && r.includes(5) && r.includes("w")));
    assert.ok(values.some((r) => r.includes("weights_not_read") && r.includes("w")));
    assert.ok(values.some((r) => r.includes(6) && r.includes(1.5) && r.includes(4.5) && r.includes(25)));
    assert.equal(values.some((r) => r.includes(99)), false);
    const old = p.parameterEvidence({ ...input(), history: "historical", reports, whole });
    assert.equal(old.tables.length, 0);
  },

  "full skips veto measured applications only at the observed step, partial skips allow an explicitly owned update"() {
    const skipped = item("training", "step_skipped");
    const details = { update: { step_skipped_by: "scaler" } };
    const delta = page(optimizer("q"), sample(1, facts));
    const skippedNow = read(delta, page(skipped, row(0, true, details)));
    assert.equal(skippedNow.complete, false);
    assert.ok(skippedNow.rows.every((r) => value(r, "Measured ratio") == null && value(r, "Measured displacement") == null));
    for (const other of [row(1, true, details), row(0, true, { update: { step_skipped_part: { skipped: 1, of: 2 } } })]) {
      const admitted = read(delta, page(skipped, other));
      assert.equal(value(admitted.rows.find((r) => r.entity === "q"), "Measured ratio"), 0.2);
    }
  },

  "pending alias pages, unreadable columns and incomplete chains keep ambiguous optimizer evidence out of exact selections"() {
    const d = optimizer("w");
    const first = input(page(d, sample(1, facts)));
    for (const pending of [{ catalog: { ...first.catalog, optimizerPending: true } }, { incompleteIds: [d.id] },
      { catalog: { ...first.catalog, scan_complete: false } }, { pages: [{ ...first.pages[0], request_token: "suffix" }] },
      { pages: [{ ...first.pages[0], missing_ranges: [{ rank: 0 }] }] }]) {
      const evidence = p.parameterEvidence({ ...first, ...pending });
      assert.equal(evidence.complete, false);
      assert.deepEqual(evidence.rows, []);
    }
    const disputed = read(page(d, sample(1, facts)), page(optimizer("peer"), sample(2, { ...facts, optimizer: 7 })));
    assert.equal(disputed.rows.length, 0);
    const omitted = read(page(d, sample(1, facts)), page(item("column", "extra_json", { status: "unreadable" })));
    assert.equal(omitted.complete, false);
    assert.equal(omitted.tables.length, 1);
  },

  "the local replay explains missing operands without presenting an unmatched pair as one sample"() {
    const left = { sampled: 10, elements: 10, step: "9", attempt: "5", dtype: "float32" };
    const delta = { basis: "measured", applied: true, pre_l2: 5, update_rms: 0.1, left };
    const payload = [{ right: { ...left, step: "8" } }, { right: left, pre_l2: 0 }, { right: left, applied: false }]
      .map((change) => ({ rank: 0, step: "9", family: "update", outcome: "unavailable", data: { ...delta, ...change } }));
    const [ratios] = p.parameterResearch({ source_kind: "research", payload });
    assert.equal(new Set(ratios.rows.map((r) => r[4])).size, 3);
    assert.equal(ratios.rows[0].includes("10 / 10"), false);
    assert.ok(ratios.rows.every((r) => r.at(-1) === null));
  },

  "projected large integer identities stay exact, and distinct optimizer groups cannot share an ambiguous point"() {
    const a = { ...facts, size: 5000, positions_id: "7970786640812384001", observed_step: "9007199254740993" };
    const d = optimizer("selected");
    const evidence = read(page(d, sample("9007199254740995", a, [10, 2]),
      sample("9007199254740995", { ...a, group: 3 }, [10, 2], "1")));
    const { rows, series } = p.parameterSelection(evidence, {});
    assert.equal(rows[0].step, "9007199254740993");
    assert.equal(Object.fromEntries(rows[0].details)["Position set"], "7970786640812384001");
    assert.equal(Object.fromEntries(rows[0].details).Aliases, "2, 10");
    assert.ok(series.every((s) => s.items.length === 1));
    assert.equal(new Set(series.map((s) => s.context)).size, 2);
    assert.equal(p.parameterRowsAt(evidence, { pin: rows[1].target }).length, 1);
    assert.equal(read(page(d, sample(1, { ...a, positions_id: Number(a.positions_id) }))).rows.length, 0);
  },

  "additional optimizer support and crossed run identities cannot turn nearby observations into confirmed facts"() {
    const d = optimizer("weight");
    for (const extra of [{ dimensions: { stale: 1 } }, { units: "coins" }, { cadence: "never" }, { reduction: "sum" },
      { population: "other" }, { attachment: "scalar" }, { version: 7 }]) {
      assert.deepEqual(read(page({ ...d, ...extra }, sample(1, facts))).rows, []);
    }
    const report = { rank: 0, attempt: 2, last_step: 1, run_id: "other" };
    const data = { runId: "r", ranks: [{ ...report, report }], reports: [report] };
    assert.equal(p.currentParameterReports(data).reports.length, 0);
    const valid = read(page(d, sample(1, facts)));
    for (const pin of [point(0, { group: "different" }), point(0, { launch: "other" })]) {
      assert.equal(p.parameterRowsAt(valid, { pin }).length, 0);
    }
  },

  "only display labels and typed refusal categories leave the whole-norm reader"() {
    const secret = "/Users/example/private.ini";
    const unsafe = "password.value";
    const whole = { v: 1, groups: [{ ranks: [0, 1], step: 2, params: {
      [secret]: { grad_norm: { slice: true, whole: 10 } },
      [unsafe]: { grad_norm: { slice: true, whole: 1 } },
    } }], not_checked: [{ why: "grads_not_read", reason: secret, parameters: [unsafe], ranks: [0] }] };
    const output = JSON.stringify(p.parameterEvidence({ ...input(), whole }));
    assert.ok(output.includes("grads_not_read"));
    assert.ok(!output.includes(secret) && !output.includes(unsafe));
  },

  "catalog rows cannot pin an optimizer attachment and the inspector respects observed ownership"() {
    const d = optimizer("projection_weight");
    const delayed = sample(1, facts);
    const other = sample(1, { ...facts, observed_step: 1, pre_l2: 10, post_l2: 10 }, [1], "1");
    const source = page(d, delayed, other);
    assert.equal(catalog.optimizerCatalog(d), true);
    assert.deepEqual(catalog.sampleRows(source.items, d).map((r) => r.canPin), [false, false]);
    assert.equal(catalog.sampleSelection(source, delayed, 0), null);
    const ordinary = item("parameter", "weight_norms", { entity: d.entity });
    assert.equal(catalog.sampleRows([row(1, 10)], ordinary)[0].canPin, true);
    const evidence = read(source);
    const [first, second] = evidence.rows;
    assert.equal(value(first, "Measured ratio"), 0.2);
    assert.equal(value(second, "Measured ratio"), 0.1);
    assert.deepEqual(p.parameterRowsAt(evidence, { pin: first.target }), [first]);
    for (const pin of [point(1, { source: "optimizer", id: d.id, sample: delayed }),
      point(1, { occurrence: "different" }), { ...first.target, rank: 1 }, { ...first.target, displaced: true },
      { ...first.target, history: "historical" }, { ...first.target, sample: second.target.sample }]) {
      assert.deepEqual(p.parameterRowsAt(evidence, { pin }), []);
    }
  },

  "a late skip or unfinished training page withholds only the affected application and releases a proven partial"() {
    const skipped = item("training", "step_skipped", { version: 1 });
    const delta = page(optimizer("projection_weight"), sample(18, { ...facts, observed_step: 17 }));
    const partial = row(17, true, { update: { step_skipped_by: "scaler", step_skipped_part: { of: 2, skipped: 1 } } });
    const prior = row(16, false, { update: {} });
    const first = { ...page(skipped, prior), complete: false, next_page_token: "last" };
    const batch = input(delta, first, page(item("training", "grad_norm"), row(17, 12)));
    batch.catalog.items[1].count = 2;
    const prefix = p.parameterWindow(batch);
    function held(evidence) {
      const owner = evidence.rows.find((r) => r.entity);
      assert.equal(evidence.complete, false);
      assert.equal(value(owner, "Measured displacement"), undefined);
      assert.equal(value(owner, "Measured ratio"), undefined);
      assert.equal(value(owner, "Estimated update"), 0.25);
      assert.equal(value(owner, "Pre-update weight"), 5);
      assert.equal(Object.fromEntries(owner.details).Applied, "Unknown");
    }
    const early = p.parameterEvidence({ ...batch, ...prefix });
    held(early);
    assert.ok(early.rows.some((r) => value(r, "Gradient total") === 12));
    const finish = (last) => p.parameterEvidence({ ...batch,
      ...p.parameterWindow({ ...batch, pages: [{ ...page(skipped, last), request_token: "last" }] }, prefix.carry) });
    const final = finish(partial);
    assert.equal(value(final.rows[0], "Measured ratio"), 0.2);
    assert.equal(Object.fromEntries(final.rows[0].details).Reporter, "scaler");
    assert.equal(Object.fromEntries(final.rows[0].details).Skipped, "1 of 2");
    for (const update of [{ step_skipped_by: "scaler" }, { unreadable: true }, { step_skipped_not_read: true },
      { ...partial.update, step_skipped_by: "caller" }, { ...partial.update, scaler_applied: true }, undefined]) {
      held(finish({ ...partial, update }));
    }
    held(finish({ ...partial, status: "unreadable" }));
    held(read(delta, page({ ...skipped, status: "unavailable" })));
    const more = input(delta);
    held(p.parameterEvidence({ ...more, catalog: { ...more.catalog, optimizerPending: false, trainingPending: true } }));
    for (const foreign of [{ attempt: "1" }, { rank: 1 }]) {
      const foreignSkip = page({ ...skipped, ...foreign }, row(17, true, { attempt: foreign.attempt ?? "2", update: {} }));
      assert.equal(value(read(delta, foreignSkip).rows[0], "Measured ratio"), 0.2);
    }
  },

  "a known refusal remains visible at the observed step while an absent sample stays absent"() {
    const zero = { ...facts, pre_l2: 0, post_l2: 1, moment_supported: false };
    const later = { ...facts, observed_step: 2, moment_supported: false };
    const result = p.parameterSelection(read(page(optimizer("w"), sample(1, zero), sample(3, later))), {});
    const items = (label) => result.series.find((s) => s.label === label).items.map((i) => [i.step, i.value, i.status]);
    assert.deepEqual(items("Measured ratio"), [["0", null, "Zero reference"], ["2", 0.2, "available"]]);
    assert.deepEqual(items("First moment"), [["0", null, "Unsupported"], ["2", null, "Unsupported"]]);
    assert.ok(!result.rows.some((r) => r.step === "1"));
  },

  "support separates source, aliases, positions, scale, moment precision and whole job clipping"() {
    const changes = [{}, { positions_id: 4 }, { scale: 4 }, { pre_clip: false }, { replay: true }, { moment_dtype: 17 }];
    const d = { ...facts, size: 500, positions_id: 2, scale: 2, grad_l2: 5, pre_clip: true,
      moment_dtype: 32, state_step: 1, bias1: 0.5, bias2: 0.25, first_rms: 1, second_rms: 1 };
    const pre = page(optimizer("w"), ...changes.map((extra, i) => sample(i, { ...d, observed_step: i, ...extra })),
      sample(6, { ...d, observed_step: 6 }, [2]));
    const traces = p.parameterSelection(read(pre), {}).series.filter((s) => s.label === "Measured ratio");
    assert.equal(new Set(traces.map((s) => s.support)).size, 7);
    assert.equal(new Set(traces.map((s) => s.context)).size, 7);
    const local = item("training", "clip_grad_norm", { population: "rank" });
    const job = { ...local, population: "job", id: "job" };
    const clip = p.parameterSelection(read(page(local, row(0, 5)), page(job, row(1, 12))), {}).series;
    assert.deepEqual(clip.map((s) => s.context), ["Rank local", "Whole job"]);
    assert.equal(new Set(clip.map((s) => s.key)).size, 2);
  },

  "wide integer operands keep their exact value and support the reader's relative displacement"() {
    const wide = "9007199254740993";
    const header = { ...facts, pre_l2: wide, post_l2: wide, displacement_rms: wide, count: 4, size: 4 };
    const [r] = read(page(optimizer("w"), sample(1, header))).rows;
    assert.equal(value(r, "Pre-update weight"), wide);
    assert.equal(value(r, "Measured ratio"), 2);
    for (const bad of ["1", "9223372036854775808", "-9007199254740993"]) {
      assert.deepEqual(read(page(optimizer("w"), sample(1, { ...header, pre_l2: bad }))).rows, []);
    }
    const unequal = { ...header, displacement_rms: 0, post_l2: "9007199254740992" };
    assert.deepEqual(read(page(optimizer("w"), sample(1, unequal))).rows, []);
  },

  "reader trend names and whole exclusions honor overlapping private fields and only known reasons"() {
    const hidden = ["secret_value", "server_pid", "stash_host_name", "private_key", "userSampleId", "sampleIdSlot",
      "patHostName", "patHost_name", "patHostNameSlot", "apiKey", "workerToKen", "pİd", "pıd", "ſampleId",
      "opt\u0345", "πHostName", "promptness", "auth_secret", "filePath", "passwords", "workerURL"];
    const allowed = ["patHostNick", "token_entropy", "sampleIdentity", "mask_token_ids", "layer.0.weight"];
    for (const name of [...hidden, ...allowed]) {
      const report = { rank: 0, attempt: 2, update_trends: { judged: 1, parameters: 1,
        lowest: [{ name, step: 3, update_rms: 1, baseline: 4, ratio: 0.25 }] },
        weight_jumps: { checks: 2, parameters: 1, largest: [{ name, previous_step: 1, step: 2, before: 1, after: 2, ratio: 2 }] } };
      const whole = { v: 1, groups: [{ ranks: [0, 1], step: 2, params: { [name]: { grad_norm: { whole: 1, slice: true } } } }],
        not_checked: [{ why: "grads_not_read", parameters: [name] }, { why: "privateDiagnostic" }],
        not_combined: { [name]: "privateDiagnostic" } };
      const result = p.parameterEvidence({ ...input(), reports: [report], whole });
      const rows = result.tables.flatMap((table) => table.rows);
      const label = hidden.includes(name) ? "Withheld" : name;
      assert.equal(rows.filter((r) => r.includes(label)).length, 5 + Number(label === "Withheld"), name);
      if (hidden.includes(name)) assert.ok(!JSON.stringify(result).includes(name));
      assert.ok(!JSON.stringify(result).includes("privateDiagnostic"));
    }
  },

  "summary comparisons require a positive rank attempt and training part basis across same-step changes"() {
    const report = { rank: 0, attempt: 2, last_step: 9, training_parts: 3 };
    const data = { runId: "r", reports: [report], ranks: [{ ...report, report }] };
    for (const change of [{ old: true }, { stepsChanged: true }, { status: { run_id: "other" } },
      { ranks: [{ ...report, attempt: 3, report }] }, { ranks: [{ ...report, report: { ...report, training_parts: 4 } }] },
      { ranks: [{ ...report, report: { ...report, rank: 1 } }] }, { reports: [report, report] }]) {
      assert.deepEqual(p.currentParameterReports({ ...data, ...change }).reports, []);
    }
    for (const change of [{ training_parts: undefined }, { training_parts: 0 }, { attempt: undefined }]) {
      const legacy = { ...report, ...change };
      assert.equal(p.currentParameterReports({ ...data, reports: [legacy], ranks: [{ ...legacy, report: legacy }] }).reports.length, 0);
    }
  },

  "ordinary unchanged norms distinguish absent checks from empty lists, precision and hidden names without claiming unchanged elements"() {
    const dtype = item("training", "weight_dtypes", { kind: "summary" });
    const summary = item("training", "weights_unchanged", { kind: "summary" });
    const mixed = { weight_dtypes: { bfloat16: 2, float32: 1 }, weights_unchanged_16bit: ["low", null] };
    const evidence = read(page(dtype, row(0, { bfloat16: 2, float32: 1 })), page(summary,
      row(1, []), row(2, ["low", "other", null], { ...mixed, projection_omitted: true }),
      row(3, ["low"], { weight_dtypes: { float16: 4 } }), row(4, ["low"])));
    const at = (n, entity) => p.parameterRowsAt(evidence, { pin: point(n) }, entity);
    assert.equal(value(at(0, null)[0], "bfloat16"), 2);
    assert.equal(value(at(0, null)[0], "Unchanged norms"), undefined);
    assert.equal(value(at(1, null)[0], "Unchanged norms"), 0);
    assert.equal(value(at(2, null)[0], "Unchanged norms"), 3);
    assert.equal(value(at(2, null)[0], "Withheld names"), 1);
    assert.equal(evidence.complete, false);
    const facts = (step, name) => Object.fromEntries(at(step, name)[0].details);
    assert.equal(facts(2, "low").Precision, "16-bit");
    assert.equal(facts(2, "other").Precision, "Unknown");
    assert.equal(facts(3, "low").Precision, "float16");
    assert.equal(facts(4, "low").Precision, "Unknown");
    assert.equal(facts(2, "low")["Element comparison"], "Not checked");
    assert.equal(value(at(2, "low")[0], "Changed positions"), undefined);
  },

  "an ordinary custom update reader records the pre-storage direction and only its own trend baseline"() {
    const recorded = 0.008660528808832169;
    const parameter = item("parameter", "update_rms", { entity: "0.weight" });
    const report = { rank: 0, attempt: 2, update_trends: { judged: 1, parameters: 1,
      lowest: [{ name: "0.weight", step: 3, update_rms: recorded, baseline: 2 * recorded, ratio: 0.5 }] } };
    const result = p.parameterEvidence({ ...input(page(parameter, row(3, recorded))), reports: [report] });
    const [reading] = result.rows;
    assert.equal(value(reading, "Pre-storage direction"), recorded);
    assert.equal(reading.values[0].unit, "RMS");
    assert.equal(value(reading, "Measured displacement"), undefined);
    assert.equal(value(reading, "Estimated update"), undefined);
    assert.deepEqual(result.tables[0].rows[0].slice(4, 7), [recorded, 2 * recorded, 0.5]);
    assert.ok(result.tables[0].title.includes("pre-storage direction"));
  },

  "signed increments and adjacent wide integer observations retain the transport's exact operands"() {
    const before = "9007199254740993";
    const after = "9007199254740992";
    const header = { ...facts, pre_l2: before, post_l2: after, count: 1, size: 1, displacement_rms: 1 };
    const [r] = read(page(optimizer("q"), sample(1, header))).rows;
    assert.equal(value(r, "Measured ratio"), 1 / Number(before));
    assert.equal(value(r, "Post-update weight"), after);
    const increment = { observed_step: 3, group: 2, optimizer: 3, group_id: 0, revision: 1, shard: 0, trainable: true,
      dtype: 64, count: 1, size: 1, positions_id: 0, mb: 1, scale: before, pre_clip: true, reduction_id: 3,
      decomposed: true, increment_mean: "-" + before, increment_rms: before };
    const measured = read(page(optimizer("q", "increment"), sample(4, increment),
      sample(5, { ...increment, reduction_id: 4, observed_step: 4 })));
    assert.equal(value(measured.rows[0], "Increment mean"), "-" + before);
    assert.equal(value(measured.rows[0], "Increment RMS"), before);
    assert.notEqual(measured.rows[0].support, measured.rows[1].support);
    assert.notEqual(measured.rows[0].context, measured.rows[1].context);
  },

  "a refused skip cannot taint verified outcomes at another position or act as affirmative evidence"() {
    const d = optimizer("projection_weight");
    const skip = item("training", "step_skipped", { version: 1 });
    const application = page(d, sample(1, facts), sample(1, { ...facts, observed_step: 1 }, [1], "1"));
    const decisions = { ...page(skip, row(0, null, { status: "unreadable" }), row(1, false, { update: {} })),
      complete: false, projection_omitted: 1 };
    const result = read(application, decisions);
    assert.equal(value(result.rows[0], "Measured ratio"), undefined);
    assert.equal(value(result.rows[1], "Measured ratio"), 0.2);
    assert.equal(result.complete, false);
    const wrong = { ...input(application), pages: [{ ...application, descriptor: { ...d, population: "job" } }] };
    assert.equal(p.parameterEvidence(wrong).rows.length, 0);
    for (const sample of [{ ordinal: "0" }, { seq: "0" }, { occurrence: true }]) {
      assert.deepEqual(p.parameterRowsAt(result, { pin: point(1, { sample: { step: "1", attempt: "2", ...sample } }) }), []);
    }
  },

  "a pending skip descriptor with known support blocks only observations in its range"() {
    const d = optimizer("w");
    const delta = page(d, sample(4, facts), sample(5, { ...facts, observed_step: 3 }));
    const source = input(delta);
    const withheld = item("training", "step_skipped", { first: { step: "1" }, last: { step: "3" }, count: 2 });
    source.catalog.items.push(withheld);
    const result = p.parameterEvidence(source);
    assert.equal(result.complete, false);
    assert.equal(value(result.rows[0], "Measured ratio"), 0.2);
    assert.equal(value(result.rows[1], "Measured ratio"), undefined);
  },

  "a supplied estimate without an application has an unavailable measured ratio at that observation"() {
    const unknown = { ...facts };
    delete unknown.applied;
    delete unknown.displacement_rms;
    const applied = { ...unknown, observed_step: 1, applied: true };
    const evidence = read(page(optimizer("w"), sample(1, unknown), sample(2, applied)));
    const series = p.parameterSelection(evidence, {}).series;
    const values = (label) => series.find((s) => s.label === label).items.map((i) => [i.value, i.status]);
    assert.deepEqual(values("Estimated update"), [[0.25, "available"], [0.25, "available"]]);
    assert.deepEqual(values("Measured ratio"), [[null, "Application unknown"], [null, "Not measured"]]);
  },

  "a named scalar pin keeps its exact occurrence first and shares only the verified update with ordinary peers"() {
    const entity = "projection_weight";
    const metric = (name, value, extra = {}) => page(item("parameter", name, { entity, version: 1, ...extra }), row(0, value));
    const gradient = metric("grad_norms", 5);
    const weight = metric("weight_norms", 10);
    const direction = metric("update_rms", 3.535533905029297);
    const other = metric("grad_norms", 7, { entity: "low", id: "other" });
    const attached = page(optimizer(entity), sample(1, facts));
    const result = read(weight, direction, gradient, other, attached);
    const [w, u, g, low, replay] = result.rows;
    const selected = (pin) => p.parameterRowsAt(result, { pin });
    assert.deepEqual(selected(g.target), [g, w, u]);
    assert.deepEqual(selected(u.target), [u, w, g]);
    assert.deepEqual(selected(replay.target), [replay]);
    assert.deepEqual(selected(low.target), [low]);
    assert.deepEqual(p.parameterRowsAt(result, { pin: g.target }, "low"), []);
    assert.deepEqual(p.parameterRowsAt(result, { pin: g.target, preview: u.target }, entity), [u, w, g]);
    for (const change of [{ generation: undefined }, { generation: "later" }, { rank: 1 }, { history: "historical" },
      { run: "another" }, { sample: { attempt: "3", step: "0" } }, { occurrence: "parameter/missing" },
      { sample: { ...g.target.sample, ordinal: "1" } }, { sample: { ...g.target.sample, seq: "1" } }]) {
      assert.deepEqual(selected({ ...g.target, ...change }), []);
    }
  },

  "a rank total can read matching local clip and rate at a shared step without crossing job scope or version"() {
    const totals = page(item("training", "grad_norm", { version: 1 }), row(19, 0.7071061330103648));
    const clip = item("training", "clip_grad_norm", { version: 1, population: "rank" });
    const rates = page(item("training", "lr", { version: 1, entity: "0" }), row(19, 0.05));
    const result = read(totals, page(clip, row(19, 1.6795956608704645)), rates,
      page({ ...clip, id: "job", population: "job" }, row(19, 7)),
      page({ ...clip, id: "old", version: 0 }, row(19, 8)));
    const [grad, local, rate, job, old] = result.rows;
    const at = (r) => p.parameterSelection(result, { pin: r.target }, null).selected;
    assert.deepEqual(at(local), [local, grad, rate]);
    assert.deepEqual(at(grad), [grad, local, rate]);
    assert.deepEqual(at(job), [job]);
    assert.deepEqual(at(old), [old]);
  },

  "a peer needs unique evidence on both sides while its own occurrence stays selectable"() {
    const gradient = item("parameter", "grad_norms", { entity: "w" });
    const weight = item("parameter", "weight_norms", { entity: "w" });
    const peer = page(weight, row(0, 5));
    const first = page(gradient, row(0, 4));
    const second = page({ ...gradient, id: "second" }, row(0, 8));
    for (const evidence of [
      read(peer, first, second),
      read(peer, first, { ...second, complete: false, next_page_token: "more" }),
      read(peer, { ...first, complete: false, next_page_token: "next" }),
      read(peer, { ...first, missing_ranges: [{ rank: 0 }] }),
      p.parameterEvidence({ ...input(peer, first), incompleteIds: [weight.id] }),
    ]) {
      for (const r of evidence.rows) assert.deepEqual(p.parameterRowsAt(evidence, { pin: r.target }), [r]);
    }
  },
};
