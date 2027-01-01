import assert from "node:assert/strict";
import { expertGap, expertGroup, expertMode, expertQuery, expertValues } from "../../ui/js/logic/experts.js";

const descriptor = (name, extra = {}) => ({
  id: name, family: "router", kind: "scalar", entity: "gate", source: "record", name,
  reader: "record", attachment: "training", rank: 0, attempt: "5", status: "available", ...extra,
});
const row = (step, value, extra) => ({ step: String(step), value, status: "available", attempt: "5", ...extra });
const page = (item, items, extra) => ({
  descriptor: item, rank: item.rank, id: item.id, generation: "one", resolution: "exact", history: "resolved", items,
  complete: true, mode: "rows", next_page_token: null, ...extra,
});
const vector = (items, extra, name = "counts") => {
  const n = items[0].value.length;
  return page(descriptor(name, { kind: "vector", axes: ["expert"], top_k: 1, shape: [n], ...extra }),
    items, { mode: "tile", expert_from: 0, expert_to: n, total_experts: n });
};

const matrix = (value, dims = {}, metadata = {}, options = {}) => {
  const dimensions = { experts: 3, router_id: 2, config_id: 4, mask_id: 8, expert_set: 6, top_k: 1,
    stage: 0, scoring: 0, ...dims };
  const shape = [dimensions.experts, value.length / dimensions.experts];
  const item = descriptor("assignments/2", { id: JSON.stringify(dimensions), version: 1, family: "measurement",
    source: "routing", kind: "matrix", population: "assignments", dtype: "number", entity: null, dimensions,
    shape, axes: ["expert", "field"], ...options });
  return page(item, [row(10, value, { mask: value.map(x => x !== null), ordinal: "0", attempt: item.attempt,
    metadata: { observed_step: 9, call: 0, eligible: 6, ...metadata } })],
    { mode: "tile", expert_from: 0, expert_to: shape[0], total_experts: shape[0] });
};

export const tests = {
  "router columns keep exact assignments and zero traffic distinct from absence and logits"() {
    const counts = vector([row(0, [0, 1, 3]), row(1, [0, 2, 4]), row(2, [0, 0, 0])]);
    assert.equal(expertQuery(counts.descriptor), "router");
    assert.equal(expertMode(counts.descriptor), "tile");
    assert.equal(expertGroup(counts.descriptor), expertGroup(descriptor("token_entropy")));
    const { columns } = expertValues([counts], true).segments[0];
    assert.deepEqual(columns[0].cells.map(cell => cell.share), [0, .25, .75]);
    assert.equal(columns[0].tokenEntropy, null);
    assert.equal(columns[0].eligible, null);
    assert.equal(columns[1].peak, 2);
    assert.equal(columns[1].maxVio, 1);
    assert.equal(columns[1].minOverMedian, 0);
    assert.equal(columns[1].dead, 1);
    assert.equal(columns[2].assignments, "0");
    assert.deepEqual(columns[2].cells.map(cell => cell.share), [null, null, null]);
    assert.equal(columns[2].peak, null);
    assert.equal(columns[2].maxVio, null);
    assert.equal(columns[2].dead, 0);
  },
  "a missing tile leaves the last cell unknown and withholds the global peak until the authoritative tile arrives"() {
    const first = vector([row(23, Array(128).fill(1))], { shape: [129] });
    first.total_experts = 129;
    first.next_page_token = "tail";
    first.complete = false;
    const tail = { ...first, expert_from: 128, expert_to: 129, items: [row(23, ["9007199254740993"])],
      next_page_token: null, complete: true };
    const part = expertValues([first], false).segments[0];
    assert.equal(part.columns[0].peak, null);
    assert.equal(part.columns[0].cells[128].count, null);
    assert.equal(part.window, null);
    const full = expertValues([tail, first], true).segments[0].columns[0];
    assert.equal(full.assignments, "9007199254741121");
    assert.equal(full.max, "9007199254740993");
    assert.equal(full.cells[128].expert, 129);
    assert.ok(full.peak > 128);
    assert.equal(expertValues([first, { ...tail, generation: "other" }], true).segments.length, 0);
    assert.equal(expertValues([first, { ...tail, items: [row(23, [0], { attempt: "7" })] }], true)
      .segments[0].columns[0].peak, null);
  },
  "routing uses declared choices and token support separately from excluded traffic and loss denominators"() {
    const recorded = matrix([0, 0, 0, null, null, 2, 0, .5, -2, 1, 4, 0, 3.5, 8, 4, null, 1, null, null, null],
      { experts: 4, has_exclusions: 1, has_scores: 1, top_k: 2, stage: 1,
        loss_id: 18, loss_reduction: 1, auxiliary_id: 17, auxiliary_reduction: 2 },
      { eligible: 4, dropped: 1, excluded: 2, unassigned: 1, unrouted: 0, entropy_support: 4,
        entropy_sum: 2, masked_logits: 2, max_abs_logit: 3, z_loss_sum: 12, auxiliary_sum: 6, auxiliary_support: 1.5 });
    assert.equal(expertQuery(recorded.descriptor), "routing");
    assert.equal(expertMode(recorded.descriptor), "tile");
    const segment = expertValues([recorded], true).segments[0];
    const [c] = segment.columns;
    assert.equal(c.step, "9");
    assert.equal(c.sample.step, "10");
    assert.equal(c.eligible, "4");
    assert.equal(c.assignments, "6");
    assert.equal(c.peak, 2);
    assert.equal(c.dead, 1);
    assert.equal(c.cells[3].excluded, true);
    assert.equal(c.cells[3].count, null);
    assert.equal(c.cells[2].score, 3.5);
    assert.equal(c.tokenEntropy, .5);
    assert.equal(c.maskedLogits, "2");
    assert.equal(c.zLoss, 3);
    assert.equal(c.maxAbsLogit, 3);
    assert.equal(c.cells[0].loss, null);
    assert.equal(c.cells[2].loss.id, "18");
    assert.equal(c.cells[2].loss.mean, 2);
    assert.equal(c.cells[1].loss.mean, -2);
    assert.equal(c.auxiliary.mean, 4);
    assert.deepEqual(c.counters, { excluded: "2", dropped: "1", unassigned: "1", unrouted: "0", leftOut: "not_recorded" });
    const broken = structuredClone(recorded);
    delete broken.descriptor.dimensions.loss_id;
    assert.equal(expertValues([broken], true).segments.length, 0);
  },
  "a rank window weights token entropy by its own support and keeps starvation independent of final load"() {
    const counts = vector([row(7, [0, 1]), row(8, [3, 0])]);
    const extra = (field, x, y) => page(descriptor(field, { scoring: "softmax" }), [row(8, y), row(7, x)]);
    const incidents = [{ kind: "starved_experts", rank: 0, attempt: 5, step: 6,
      experts: [{ router: "other", step: 6, expert: 1 }, { router: "gate", step: 7, expert: 1, window_share: .01 }] }];
    const result = expertValues([extra("token_entropy", 0, Math.LN2), extra("tokens", 1, 3),
      extra("max_abs_logit", 30, 0), extra("z_loss", 4, 8), vector([row(7, [2, 1]), row(8, [3, 2])], {}, "moe_left_out"),
      extra("moe_unassigned", 0, -1), counts], true, incidents);
    const { window, columns, scoring } = result.segments[0];
    assert.equal(scoring, "softmax");
    assert.equal(columns[0].tokenEntropy, 0);
    assert.equal(window.tokenEntropy, .75 * Math.LN2);
    assert.equal(window.entropySupport, "4");
    assert.equal(window.maxAbsLogit, 30);
    assert.equal(window.zLoss, 7);
    assert.equal(window.dead, 0);
    assert.equal(window.counters.unassigned, "invalid");
    assert.equal(window.cells[1].leftOut, "3");
    assert.equal(window.peak, 1.5);
    assert.deepEqual(result.starved, [{ router: "gate", rank: 0, attempt: "5", step: "7", expert: 1, share: .01, window: null }]);
  },
  "configuration changes split within an update and repeated calls cannot invent a second population"() {
    const first = matrix([1, 1, 0], { top_k: 2 }, { eligible: 1 });
    const retry = structuredClone(first);
    retry.items[0].ordinal = "1";
    const second = matrix([1, 1, 0], { scoring: 1 }, { eligible: 2, call: 1, entropy_support: 2,
      entropy_sum: 1, max_abs_logit: 4 });
    const observed = expertValues([first, second, retry], true);
    assert.equal(observed.segments.length, 2);
    const [a, b] = observed.segments;
    assert.equal(a.window.assignments, "2");
    assert.equal(a.window.eligible, "1");
    assert.equal(a.window.loadEntropy, Math.LN2);
    assert.equal(a.window.tokenEntropy, null);
    assert.equal(b.window.eligible, "2");
    assert.equal(b.scoring, "sigmoid");
    assert.equal(b.window.tokenEntropy, .5);
    assert.equal(b.window.zLoss, null);
    retry.items[0].value = [0, 1, 1];
    const conflict = expertValues([first, second, retry], true);
    assert.deepEqual(conflict.segments.map(s => s.call), ["1"]);
    assert.ok(conflict.issues.length);
    const changed = expertValues([vector([row(1, [0, 1]), row(3, [1, 0])]),
      vector([row(2, [1, 1])], { id: "second", top_k: 2 })], true);
    assert.deepEqual(changed.segments.map(s => [s.topK, s.window.assignments]), [[1, "1"], [2, "2"], [1, "1"]]);
  },
  "aligned sparse ranks pool before division and equal endpoints with unequal interior steps do not"() {
    const zero = row(3, [0, 0, 0]);
    const first = vector([row(1, [0, 0, 6]), zero, row(9, [0, 0, 3])]);
    const missed = page(descriptor("moe_unassigned"), [row(1, 1), row(3, 0), row(9, 0)]);
    const peer = (interior) => vector([row(1, [3, 0, 0]), row(interior, [0, 0, 0]), row(9, [0, 0, 0])]
      .map(item => ({ ...item, attempt: "99" })), { rank: 1, attempt: "99" });
    const pair = [first, peer(3), missed];
    const reports = [5, 99].map((attempt, rank) => ({ rank, attempt: String(attempt),
      report: { rank, attempt, expert_load: { routers: { gate: { complete: true } } } } }));
    const pooled = (pages, ranks = [0, 1]) => expertValues(pages, true, [], ranks, reports).segments.find(s => s.rank === null);
    const { window, columns, members } = pooled(pair);
    const vectors = [5, 99].map((attempt, rank) => ({ family: "router", name: "moe_source", entity: "gate",
      rank, attempt: String(attempt), routing_form: "counts", routing_point: "dispatched", status: "available" }));
    const changed = [...vectors, { ...vectors[0], routing_form: "indices", routing_point: "requested" }];
    const isolated = expertValues(pair, true, [], [0, 1], reports, undefined, changed).segments;
    assert.equal(isolated.length, 2);
    assert.equal(isolated.find(s => s.rank === 0).window, null);
    assert.equal(isolated.find(s => s.rank === 0).columns.length, 3);
    assert.equal(isolated.find(s => s.rank === 1).window.assignments, "3");
    const separate = expertValues(pair, true, [], [0, 1], reports, undefined, vectors);
    assert.deepEqual(separate.segments.map(s => s.rank).sort(), [0, 1]);
    assert.deepEqual(members, [{ rank: 0, attempt: "5" }, { rank: 1, attempt: "99" }]);
    assert.equal(window.assignments, "12");
    assert.equal(window.peak, 2.25);
    assert.equal(window.maxVio, 1.25);
    assert.equal(window.counters.unassigned, "rank_missing_counter");
    assert.equal(columns[1].assignments, "0");
    assert.equal(columns[1].peak, null);
    assert.deepEqual(columns[1].contributors, [
      { rank: 0, attempt: "5", id: "counts", step: "3", ordinal: null, seq: null },
      { rank: 1, attempt: "99", id: "counts", step: "3", ordinal: null, seq: null },
    ]);
    assert.equal(pooled([first, peer(5)]), undefined);
    assert.equal(pooled(pair, [0, 1, 2]), undefined);
    assert.equal(pooled(pair, []), undefined);
    assert.equal(pooled([first, { ...peer(3), descriptor: { ...peer(3).descriptor, top_k: 2 } }]), undefined);
    assert.equal(pooled([first, peer(3), vector([row(12, [2, 2, 0], { attempt: "8" })], { attempt: "8" })]), undefined);
  },
  "two disjoint input partitions and a proven replica retain unique support and combine owned losses"() {
    const routing = (shard_id, replica_id, counts, auxiliary_sum, auxiliary_support, rank) =>
      matrix(counts.flatMap(n => [n, n === 2 ? auxiliary_sum : null, n === 2 ? auxiliary_support : null]),
        { experts: 4, top_k: 2, shard_id, replica_id, auxiliary_id: 7, auxiliary_reduction: 1, loss_id: 9, loss_reduction: 1 },
        { eligible: 2, auxiliary_sum, auxiliary_support }, { rank });
    const a = routing(10, 11, [2, 2, 0, 0], 6, 2, 0);
    const b = routing(20, 21, [2, 0, 2, 0], 4, 8, 1);
    const copy = routing(10, 12, [2, 2, 0, 0], 6, 2, 2);
    const pooled = (pages) => expertValues(pages, true, [], [0, 1, 2]).segments.find(s => s.rank == null);
    copy.items[0].step = "13";
    const { window, columns } = pooled([copy, b, a]);
    assert.deepEqual(columns[0].contributors.map(c => [c.rank, c.step]), [[0, "10"], [1, "10"], [2, "13"]]);
    assert.deepEqual(window.cells.map(c => c.count), ["4", "2", "2", "0"]);
    assert.equal(window.eligible, "4");
    assert.equal(window.assignments, "8");
    assert.equal(window.loadEntropy, 1.5 * Math.LN2);
    assert.ok(Math.abs(window.diversity - Math.sqrt(8) / 4) < 1e-12);
    assert.equal(window.auxiliary.mean, 1);
    assert.equal(window.cells[0].loss.mean, 1);
    assert.equal(window.cells[1].loss, null);
    const incompatible = structuredClone(b);
    incompatible.descriptor.dimensions.loss_id = 5;
    assert.equal(pooled([a, incompatible, copy]).window.cells[0].loss, null);
    const changed = routing(10, 12, [2, 0, 2, 0], 6, 2, 2);
    assert.equal(pooled([a, b, changed]), undefined);
    delete copy.descriptor.dimensions.shard_id;
    assert.equal(pooled([a, b, copy]), undefined);
  },
  "unrecorded counters do not turn supplied fields into valid observations when the token population is impossible"() {
    const observed = (values, settings, metadata) => expertValues([matrix(values, settings, metadata)], true);
    const absent = observed([1, 2, 0], { stage: 1, top_k: 2 }, { eligible: 3, dropped: 2, unrouted: 1, invalid_counters: 4 });
    assert.equal(absent.segments[0].window.peak, 2);
    assert.equal(absent.segments[0].window.counters.unassigned, "invalid");
    assert.equal(absent.segments[0].window.counters.excluded, "not_recorded");
    for (const invalid of [
      observed([1, 1, 0], { top_k: 2 }, { eligible: 0 }),
      observed([0, 0, 4], { top_k: 2 }, { eligible: 2 }),
      observed([1, 1, 0], {}, { eligible: 2, dropped: 1 }),
      observed([1, 1, 0], {}, { eligible: 3, unassigned: 0 }),
      observed([1, 2, 0], { top_k: 2 }, { eligible: 3, unrouted: 2 }),
      observed([1, 1, 0], {}, { eligible: 2, masked_logits: 4, entropy_support: 2, entropy_sum: Math.LN2, max_abs_logit: 1 }),
      observed([1, 0, null, 1, null, 1], { top_k: 2, has_exclusions: 1 }, { eligible: 1, unassigned: 0 }),
    ]) assert.equal(invalid.segments.length, 0);
  },
  "rounded top-k weights retain their own precision, pairing and logit masks"() {
    const step = (weights, dims = {}, meta = {}) => expertValues([matrix(weights.flatMap(weight => [1, weight]),
      { experts: weights.length, has_scores: 1, top_k: 2, ...dims }, { eligible: 2, ...meta })], true).segments;
    assert.equal(step([.7, .7, .6]).length, 0);
    assert.equal(step([1, .4, .6])[0].columns[0].cells[2].score, .6);
    assert.equal(step([.7, null], {}, { eligible: 1, masked_logits: 1, entropy_support: 1,
      max_abs_logit: 1, entropy_sum: 0 }).length, 0);
    assert.equal(step([.9], { top_k: 1 }).length, 0);
    const half = (1 + 2 ** -7) / 2;
    for (const [value, valid] of [[half, 1], [half + Number.EPSILON, 0]]) {
      assert.equal(step([value, value, 0, value, 1 - value, 0], { top_k: 3 }, { score_bits: 8 }).length, valid);
    }
  },
  "masked and empty observations have no entropy weight and a shared omission never licenses a complete window"() {
    const full = matrix([1, 2, 1], { top_k: 2 }, { eligible: 2, entropy_support: 2, entropy_sum: 1,
      max_abs_logit: 3, z_loss_sum: 4, masked_logits: 0 });
    const empty = matrix([0, 0, 0], { top_k: 2 }, { eligible: 0, observed_step: 11 });
    empty.items[0].step = "11";
    const segment = expertValues([full, empty], true).segments[0];
    assert.equal(segment.columns[1].tokenEntropy, null);
    assert.equal(segment.window.tokenEntropy, .5);
    assert.equal(segment.window.zLoss, 2);
    assert.equal(segment.window.entropySupport, "2");
    const limited = structuredClone(full);
    limited.items[0].omitted = 1;
    const partial = expertValues([limited], false);
    assert.equal(partial.segments[0].columns[0].assignments, "4");
    assert.equal(partial.segments[0].window, null);
    assert.ok(partial.issues.length);
  },
  "the typed reader retains large integer loss sums and entropy support without rounding"() {
    const wide = "9007199254740993";
    const observed = matrix([1, "-" + wide, 1, 0, null, null, 0, null, null], { loss_id: 2, loss_reduction: 1 });
    assert.equal(expertValues([observed], true).segments[0].window.cells[0].loss.sum, "-" + wide);
    const entropy = page(descriptor("token_entropy", { scoring: "sigmoid" }), [row(1, 1)]);
    const support = page(descriptor("tokens", { scoring: "sigmoid" }), [row(1, wide)]);
    const counts = vector([row(1, [wide, 0, 0])]);
    const window = expertValues([counts, entropy, support], true).segments[0].window;
    assert.equal(window.entropySupport, wide);
    assert.equal(window.zLoss, null);
    assert.equal(window.minOverMedian, null);
  },
  "unscoped omission and unreadable record descriptors stay visible without claiming another router"() {
    const omitted = descriptor("measurements", { family: "measurement", status: "unavailable" });
    assert.equal(expertGap(omitted), true);
    assert.equal(expertGap({ ...omitted, attachment: "scalar" }), false);
    assert.equal(expertGap({ ...omitted, source: "optimizer" }), false);
    assert.equal(expertGap({ ...omitted, family: "column", name: "extra_json" }), true);
    assert.equal(expertGap({ ...omitted, source: "routing", name: "r/x/0/1" }), true);
    assert.equal(expertGap({ ...omitted, source: "routing", name: "r/2/0/1" }), false);
    assert.equal(expertGroup({ ...omitted, source: "routing", name: "r/2/0/1" }), "Router 2");
  },
  "a resolved omission belonging to another source leaves full support while projection loss withholds it"() {
    const full = matrix([0, 2, 4]);
    full.items[0].omitted = 1;
    assert.equal(expertValues([full], true).segments[0].window.assignments, "6");
    full.projection_omitted = 1;
    assert.equal(expertValues([full], true).segments[0].window, null);
  },
  "invalid legacy counter and unavailable logit pages leave the assignment ratios and the other counter intact"() {
    const counts = vector([row(1, [1, 3])]);
    const bad = page(descriptor("moe_left_out", { status: "unreadable", kind: "vector" }),
      [row(1, undefined, { status: "unreadable", reason: "invalid" })], { complete: false, projection_omitted: 1 });
    const counters = page(descriptor("moe_unassigned"), [row(1, 0)]);
    const entropy = page(descriptor("token_entropy", { status: "unavailable" }),
      [row(1, undefined, { status: "unavailable", reason: "held" })], { complete: false, projection_omitted: 1 });
    const window = expertValues([bad, counts, counters, entropy], true).segments[0].window;
    assert.equal(window.peak, 1.5);
    assert.equal(window.counters.leftOut, "invalid");
    assert.equal(window.counters.unassigned, "0");
    assert.equal(window.tokenEntropy, null);
  },
  "an impossible legacy mean or negative logit maximum cannot establish a routing statistic"() {
    const counts = vector([row(1, [1, 2, 3])]);
    const field = (key, value) => page(descriptor(key, { scoring: "softmax" }), [row(1, value)]);
    const { window } = expertValues([counts, field("token_entropy", 2), field("tokens", 6), field("max_abs_logit", -2)], true).segments[0];
    assert.equal(window.peak, 1.5);
    assert.equal(window.tokenEntropy, null);
    assert.equal(window.maxAbsLogit, null);
  },
  "a missing measurement keeps verified router coordinates and rejects malformed ownership"() {
    const omission = descriptor("r/2/42/1", { family: "measurement", kind: "omission", source: "routing", status: "unavailable" });
    assert.equal(expertGap({ ...omission, name: "r/2/42" }), true);
    assert.equal(expertGap({ ...omission, name: "r/02/42/1" }), true);
    assert.equal(expertGap({ ...omission, name: "assignments/9223372036854775808" }), true);
    assert.equal(expertGap({ ...omission, name: "r/2/x/1" }), false);
    const gap = page(omission, [row(53, undefined, { status: "omitted", reason: "array_limit" })]);
    const data = expertValues([gap], true);
    assert.equal(data.segments.length, 0);
    assert.match(data.issues[0], /42.*1.*53.*array_limit/);
  },
  "zero token support without a scoring field stays observed and a missing column stays unavailable"() {
    const counts = vector([row(1, [0, 0])]);
    const zero = page(descriptor("tokens"), [row(1, 0)]);
    for (const reason of ["held", "no_tokens"]) {
      const idle = page(descriptor("token_entropy", { status: "unavailable" }),
        [row(1, undefined, { status: "unavailable", reason })], { complete: false, projection_omitted: 1 });
      const result = expertValues([idle, counts], true).segments[0];
      assert.equal(result.window.entropySupport, "0");
      assert.equal(result.columns[0].tokenEntropy, null);
    }
    assert.equal(expertValues([counts, zero], true).segments[0].window.entropySupport, "0");
    assert.equal(expertValues([counts], true).segments[0].window.entropySupport, null);
  },
  "two matching count sets cannot hide a training update without measurements"() {
    const pair = [0, 1].map(rank => vector([row(0, [0, 2]), row(2, [2, 0])], { rank }));
    const proof = (rank, training) => ({ rank, attempt: "5", training });
    const report = (rank, complete) => ({ rank, attempt: "5", report: { rank, attempt: 5,
      expert_load: { routers: { gate: { complete } } } } });
    const grouped = support => expertValues(pair, true, [], [0, 1], support).segments.find(s => s.rank == null);
    const valid = proof(0, ["0", "2"]);
    assert.equal(grouped([valid, proof(1, ["0", "1", "2"])]), undefined);
    assert.equal(grouped([valid, proof(1, ["0", "0", "2"])]), undefined);
    assert.equal(grouped([valid, proof(1, ["0", "0"])]), undefined);
    assert.equal(grouped([valid, proof(1, ["0", "1"])]), undefined);
    assert.equal(grouped([valid, report(1, false)]), undefined);
    assert.equal(grouped([valid]), undefined);
    assert.equal(grouped([valid, proof(1, ["2", "0"])]).window.peak, 1);
    assert.equal(grouped([report(0, true), report(1, true)]).window.assignments, "8");
    const changed = report(1, true);
    changed.report.attempt = 8;
    assert.equal(grouped([valid, changed]), undefined);
    changed.report.attempt = 5;
    changed.report.history_changed = true;
    assert.equal(grouped([valid, changed]), undefined);
    const local = expertValues(pair, true, [], [0, 1], [valid]).segments;
    assert.equal(local.length, 2);
    assert.equal(local[1].window.peak, 1);
  },
  "a reported starvation span is the verified sample count and never an inferred number of consecutive steps"() {
    const event = { rank: 1, attempt: 5, kind: "starved_experts", step: 50,
      experts: [{ router: "gate", expert: 2, step: 50, window_share: 1 / 193 }] };
    const support = { rank: 1, attempt: "5", report: { rank: 1, attempt: 5, thresholds: { starve_window: 50 } } };
    const result = proof => expertValues([vector([row(0, [1, 2]), row(50, [1, 2])])], true, [event], [], proof).starved[0];
    assert.equal(result([support]).window, 50);
    assert.equal(result([support]).step, "50");
    assert.equal(result([]).window, null);
    assert.equal(result([{ ...support, attempt: "12" }]).window, null);
    assert.equal(result([{ ...support, rank: 0 }]).window, null);
    assert.equal(result([{ ...support, report: { ...support.report, behind: true } }]).window, null);
    assert.equal(result([{ ...support, report: { ...support.report, thresholds: { starve_window: -1 } } }]).window, null);
  },
  "routing rejects extra entry fields and invalid loss ownership even for an entirely masked loss"() {
    const counts = [1, null, null, 0, null, null, 0, null, null];
    const read = (extra = {}, loss_reduction = 1) => expertValues([
      matrix(counts, { loss_id: 7, loss_reduction }, { eligible: 1 }, extra),
    ], true);
    assert.equal(read({ units: null, entity: null, reduction: null, cadence: null }).segments.length, 1);
    for (const fields of [{ units: "kg" }, { entity: "other" }, { reduction: "mean" }, { cadence: "batch" }]) {
      assert.equal(read(fields).segments.length, 0);
    }
    assert.equal(read({}, 3).segments.length, 0);
    assert.equal(read({}, 2).segments.length, 1);
  },
  "retry and replica equality compare complete score and loss claims before summarizing the window"() {
    const scored = (bits, dims = {}, rank = 0) => matrix([1, .5, 1, .5, 0, 0], { top_k: 2, has_scores: 1, ...dims },
      { eligible: 1, ...(bits == null ? {} : { score_bits: bits }) }, { rank });
    const retry = (a, b) => {
      b.items[0].ordinal = "1";
      return expertValues([a, b], true).segments;
    };
    assert.equal(retry(scored(8), scored(24)).length, 0);
    assert.equal(retry(scored(null), scored(24)).length, 1);
    const empty = id => matrix([1, null, null, 0, null, null, 0, null, null], { loss_id: id, loss_reduction: 1 });
    assert.equal(retry(empty(1), empty(2)).length, 0);
    assert.equal(retry(matrix([1, 0, 0]), empty(1)).length, 0);
    const masked = matrix([1, 0, 0, 0, 0, 0], { has_exclusions: 1 });
    assert.equal(retry(matrix([1, 0, 0]), masked).length, 1);
    const peer = (bits) => expertValues([scored(24, { shard_id: 1, replica_id: 1 }),
      scored(bits, { shard_id: 1, replica_id: 2 }, 1)], true, [], [0, 1]).segments.find(s => s.rank === null);
    assert.equal(peer(8), undefined);
    assert.equal(peer(null).window.assignments, "2");
  },
  "partial legacy logits keep the full assignment population without combining incompatible known scoring"() {
    const first = vector([row(1, [0, 2]), row(2, [2, 0])]);
    const peer = vector([row(1, [1, 3]), row(2, [1, 3])], { rank: 1 });
    const scores = (field, scoring, rank, ...rows) => page(descriptor(field, { scoring, rank }), rows);
    const absent = page(descriptor("token_entropy", { status: "unreadable" }),
      [row(2, undefined, { status: "unreadable", reason: "refused" })], { projection_omitted: 1, complete: false });
    const support = [0, 1].map(rank => ({ rank, attempt: "5", training: ["1", "2"] }));
    const observed = (mode) => expertValues([first, peer, absent, scores("token_entropy", "softmax", 0, row(1, .1)),
      scores("tokens", "softmax", 0, row(1, 2)), scores("tokens", mode, 1, row(1, 4), row(2, 4)),
      scores("token_entropy", mode, 1, row(1, .4), row(2, .5))], true, [], [0, 1], support);
    const aligned = observed("softmax").segments;
    assert.equal(aligned[0].window.assignments, "4");
    assert.equal(aligned[0].partialScoring, true);
    assert.equal(aligned[0].columns[0].tokenEntropy, .1);
    assert.equal(aligned[0].window.tokenEntropy, null);
    assert.equal(aligned[2].window.assignments, "12");
    assert.equal(aligned[2].window.peak, 4 / 3);
    assert.equal(aligned[2].window.tokenEntropy, null);
    assert.equal(observed("sigmoid").segments.some(s => s.rank === null), false);
  },
  "resolved pooled steps retain the actual occurrence of each rank across reordered and remapped pages"() {
    const a = matrix([4, 2, 0], { shard_id: 3 }, {}, { id: "A", rank: 0, attempt: "5" });
    const b = matrix([1, 2, 3], { shard_id: 8 }, {}, { id: "B", rank: 1, attempt: "7" });
    Object.assign(b.items[0], { step: "12", ordinal: "1" });
    const pooled = (pages, ranks = [0, 1]) => expertValues(pages, true, [], ranks).segments.find(s => s.rank === null);
    const group = pooled([b, a]);
    const [column] = group.columns;
    assert.equal(column.step, "9");
    assert.deepEqual(column.cells.map(c => c.count), ["5", "4", "3"]);
    assert.deepEqual(group.members, [{ rank: 0, attempt: "5" }, { rank: 1, attempt: "7" }]);
    assert.deepEqual(column.contributors, [
      { rank: 0, attempt: "5", id: "A", step: "10", ordinal: "0", seq: null },
      { rank: 1, attempt: "7", id: "B", step: "12", ordinal: "1", seq: null },
    ]);
    assert.deepEqual(pooled([a, b], [1, 0]), group);
    const shard = matrix([2, 2, 2], { shard_id: 4 }, {}, { id: "C" });
    shard.items[0].step = "11";
    const expanded = pooled([shard, a, b]);
    assert.deepEqual(expanded, pooled([b, a, shard]));
    assert.deepEqual(expanded.members, group.members);
    assert.equal(expanded.window.assignments, "18");
    assert.deepEqual(expanded.columns[0].contributors.map(c => c.id), ["A", "C", "B"]);
    for (const change of [{ step: "9007199254740993" }, { ordinal: "2" }, { id: "replacement" }, { attempt: "8" }]) {
      const other = structuredClone(b);
      if (change.id) other.id = other.descriptor.id = change.id;
      else Object.assign(other.items[0], change);
      if (change.attempt) other.descriptor.attempt = change.attempt;
      const replacement = pooled([a, other]);
      assert.deepEqual(replacement.window, group.window);
      assert.deepEqual(replacement.columns[0].contributors,
        [column.contributors[0], { ...column.contributors[1], ...change }]);
      assert.equal(replacement.members[1].attempt, other.descriptor.attempt);
    }
    assert.equal(pooled([a]), undefined);
    assert.equal(pooled([a, { ...b, generation: "two" }]), undefined);
    for (const change of [{ displaced: true }, { seq: "4" }, { attempt: "8" }]) {
      assert.equal(pooled([a, { ...b, items: [{ ...b.items[0], ...change }] }]), undefined);
    }
  },
};
