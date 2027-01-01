import assert from "node:assert/strict";
import { probeEvidence, probePanel } from "../../ui/js/logic/probes.js";

const generation = "a".repeat(32);
const replay = { family: "measurement", source: "probe", version: 1, kind: "distribution", name: "activation",
  units: "value", reduction: "float64", dimensions: { d0: 4, axis: 0, device: 0, dtype: 2, mapping: 0, mode: 0,
    reader: 0, reader_version: 1, replay: 1, sampling: 0 }, edges: [-1, 0, 1] };
const metadata = { observed_step: 0, order: 0, fingerprint: 7, mask_id: 3, mask_digest: "852741724121444372", cohort: 4,
  sampled: 4, masked: 0, mean: 0, std: Math.sqrt(2), abs_max: 2, rms: Math.sqrt(2), zeros: 2, p01: -2, p50: 0, p99: 2 };
const value = { edges: replay.edges, counts: [0, 2], finite: 4, nan: 0, posinf: 0, neginf: 0, underflow: 1, overflow: 1 };
const sample = (step, changes = {}) => ({ step: "2", metadata: { ...metadata, observed_step: step }, value, ...changes });
function page(fields, items, id = "1") {
  const descriptor = { rank: 0, attempt: "9", reader: "record", status: "available", attachment: "training",
    entity: "block", id: id.repeat(64), complete: true, count: items.length, omitted: 0, ...fields };
  return { generation, history: "resolved", resolution: "exact", mode: "rows", id: descriptor.id, rank: descriptor.rank,
    descriptor, complete: true, status: "available", missing_ranges: [], next_page_token: null,
    items: items.map((row, i) => ({ status: "available", ordinal: String(i), attempt: descriptor.attempt, ...row })) };
}

function evidence(pages, options = {}) {
  const catalog = { generation, scan_complete: true, items: pages.map((p) => p.descriptor) };
  return probeEvidence({ run: "run", generation, catalog, pages, ...options });
}

export const tests = {
  "probe points belong to observed steps, keep both finite tails and never fill a gap"() {
    const data = evidence([page(replay, [sample(2), sample(0)])]);
    const panel = probePanel(data);
    assert.deepEqual(panel.rows.map((r) => [r.step, r.attachment]), [["0", "2"], ["2", "2"]]);
    const point = panel.rows[0].target;
    assert.equal(point.sample.step, "0");
    const { detail } = probePanel(data, { pin: point });
    assert.deepEqual(detail.histogram.bins, [["[-1, 0)", 0], ["[0, 1]", 2]]);
    assert.deepEqual(detail.histogram.tails.slice(0, 2), [["Below", 1], ["Above", 1]]);
    assert.equal(Object.fromEntries(detail.facts)["Zero share"], .5);
    const between = { ...point, sample: { attempt: "9", step: "1" } };
    assert.equal(probePanel(data, { pin: between }).detail, null);
  },
  "input identity, rank cohort, support and stage control pairing across delayed attachments"() {
    const first = page(replay, [sample(0), sample(2), sample(6, { metadata: { ...metadata, observed_step: 6, fingerprint: 8 } })]);
    const peer = page({ ...replay, rank: 1, attempt: "3" }, [sample(0)], "2");
    const other = page({ ...replay, rank: 2 }, [sample(0, { metadata: { ...metadata, cohort: 5 } })], "3");
    const changed = page({ ...replay, name: "gradient_after_clip" }, [sample(9)], "4");
    const data = evidence([changed, first, peer, other]);
    const panel = probePanel(data, { pin: data.rows[0].target });
    assert.deepEqual(panel.comparisons.filter((c) => c.eligible).map((c) => c.key), [data.rows[1].key, data.rows[3].key]);
    const partial = evidence([{ ...first, next_page_token: "more" }, peer]);
    assert.ok(!probePanel(partial, {}, partial.rows[0].key).comparisons.some((c) => c.eligible));
    const stale = { ...data.rows[0].target, generation: "b".repeat(32) };
    assert.equal(probePanel(data, { pin: stale }).detail, null);
  },

  "identical probe retries collapse, disagreement across stages suppresses the occurrence in either order"() {
    const a = page(replay, [sample(0), sample(0, { step: "4" })]);
    assert.equal(evidence([a]).rows.length, 1);
    const b = page({ ...replay, name: "logits" }, [sample(0)], "2");
    for (const pages of [[a, b], [b, a]]) {
      const panel = probePanel(evidence(pages));
      assert.equal(panel.rows.length, 1);
      assert.match(panel.rows[0].status, /conflict/);
      assert.equal(panel.detail.histogram, null);
    }
  },
  "supplied attention excludes masked rows and head precision keeps a zero reference distinct from a fused refusal"() {
    const fields = { ...replay, kind: "calls", name: "attention", units: null, edges: undefined, reduction: "float32",
      dimensions: { ...replay.dimensions, reader: 3, dtype: 0, d1: 2, axis: 1 } };
    const call = (step, data) => sample(step, { metadata: { observed_step: step, order: 0, fingerprint: 7, mask_id: 0 }, value: [data] });
    const att = { head: 0, rows: 4, query_len: 4, key_len: 2, valid_rows: 4, rich_rows: 4, invalid_rows: 0, masked_rows: 0,
      q_stage: 2, k_stage: 3, scale: .5, q_rms: 1, k_rms: 1, head_dim: 4 };
    const head = { vocab: 2, positions: 2, overflow_positions: 1, nonfinite_positions: 1, calls: 2, norm: 4, mean: -2,
      log_z: 3, gap: .1, reference: 2, reference_rms: 2 };
    const a = page(fields, [call(4, { ...att, entropy: Math.log(2), entropy_share: 1 }),
      call(5, { ...att, valid_rows: 0, rich_rows: 0, masked_rows: 4 })]);
    const b = page({ ...fields, name: "head" }, [call(7, head), call(9, { ...head, reference_rms: 0 })], "2");
    const c = page({ family: "measurement", source: "probe", version: 1, name: "head", kind: "calls" },
      [sample(10, { metadata: { observed_step: 10, order: 0 }, value: [{ outcome: 0, cause: 0 }] })], "3");
    const data = evidence([a, b, c]);
    const [valid, masked, reference, zero, refused] = data.rows;
    assert.equal(valid.summary.entropy_share, 1);
    assert.equal(valid.summary.estimated_scale, 1);
    assert.equal(masked.summary.entropy, undefined);
    assert.equal(reference.summary.gap_relative, .05);
    assert.equal(zero.summary.gap_relative, null);
    assert.match(refused.status, /fused/);
    assert.ok(!probePanel(data, {}, valid.key).comparisons.some((o) => o.eligible));
    assert.equal(probePanel(data, {}, reference.key).comparisons.find((o) => o.key === zero.key).eligible, true);
  },
  "paired moments require finite support and exponent bins exclude zeros from their mass"() {
    const before = { finite: 4, zeros: 0, nan: 0, posinf: 0, neginf: 0, mean: 2, rms: 2, abs_max: 2, std: 0,
      p01: 2, p50: 2, p99: 2 };
    const after = { ...before, mean: 4, rms: 4, abs_max: 4, p01: 4, p50: 4, p99: 4 };
    const pair = { observed_step: 0, order: 0, fingerprint: 7, mask_id: 3, mask_digest: 8, sampled: 4, masked: 0, input_dtype: 2 };
    const fields = { ...replay, kind: "calls", name: "residual", units: null, edges: undefined };
    const a = page(fields, [{ step: "2", metadata: pair, value: [before, after] }]);
    const b = page({ ...fields, name: "normalization" }, [{ step: "2", metadata: { ...pair, order: 1, epsilon: 3 },
      value: [before, after] }], "2");
    const c = page({ ...replay, units: "exponent" }, [sample(2, { value: { ...value, underflow: 0, overflow: 0, finite: 2 } })], "3");
    const data = evidence([a, b, c]);
    assert.equal(data.rows[0].summary.rms_ratio, 2);
    assert.equal(data.rows[1].settings.epsilon, 3);
    assert.equal(data.rows[2].summary.zero_fraction, .5);
    assert.equal(probePanel(data, {}, data.rows[1].key).detail.tables[0].rows.find(([key]) => key === "RMS")[2], 4);
    const zero = { ...before, zeros: 4, mean: 0, rms: 0, abs_max: 0, p01: 0, p50: 0, p99: 0 };
    a.items[0].value = [zero, after];
    assert.equal(evidence([a]).rows[0].summary.rms_ratio, null);
  },
  "live attention keeps a same-module pooled map and the measured head spread ratio separate from supplied evidence"() {
    const legacy = { family: "probe", kind: "summary", source: "record" };
    const data = evidence([
      page({ ...legacy, name: "attention" }, [{ step: "4", value: { rows: 4, masked_rows: 2, invalid_rows: 1,
        query_len: 2, key_len: 2, entropy: [0, "nan"], entropy_share: [0, "nan"], max_logit: [1, "-inf"] } }]),
      page({ ...legacy, name: "map", kind: "matrix", shape: [2, 2] }, [{ step: "4", value: [[1, 0], [0, 0]] }], "2"),
      page({ ...legacy, name: "head" }, [{ step: "5", value: { positions: 16, calls: 1, vocab: 32, nonfinite_positions: 0,
        mean: -1, norm: 2, log_z: 3, gap: .1, gap_relative: .125 } }], "3"),
    ]);
    const first = probePanel(data, {}, data.rows[0].key);
    assert.deepEqual(first.detail.map, [[1, 0], [null, null]]);
    assert.deepEqual(first.detail.matrix.sample.mask, [true, true, false, false]);
    assert.deepEqual(first.detail.tables[1].rows, [[1, 1, 0], [2, "Unavailable", "Unavailable"]]);
    assert.equal(Object.fromEntries(first.detail.facts)["Valid rows"], 1);
    assert.deepEqual(first.detail.tables[0].rows[1], [1, "nan", "nan", "-inf"]);
    assert.equal(data.rows.at(-1).summary.gap_relative, .125);
    assert.deepEqual(probePanel(data).comparisons, []);
  },
  "layer history preserves finite maxima beside a reduction overflow and excludes unread layers"() {
    const layer = { family: "layer", kind: "scalar", source: "record" };
    const data = evidence([
      page({ ...layer, name: "abs_max" }, [{ step: "2", value: 1e35 }]),
      page({ ...layer, name: "std" }, [{ step: "2", value: "inf" }], "2"),
      page({ ...layer, name: "layers", entity: "unread", status: "unreadable", reason: "refused" }, [], "3"),
    ], { reports: [{ rank: 0, attempt: 9, not_checked: [{ check: "layer_overflow", coverage: "partial",
      overflowed: { block: { step: 2, stats: ["std"], abs_max: 1e35 } }, steps: 1, last_step: 2 }] }] });
    const panel = probePanel(data);
    assert.equal(panel.series.find((s) => s.key === "max").items[0].value, 1e35);
    assert.equal(panel.series.find((s) => s.key === "std").items[0].value, "inf");
    assert.deepEqual(panel.rows.map((r) => r.layer), ["block"]);
    assert.ok(panel.tables.some((t) => t.rows.some((r) => r.includes(1e35))));
  },
  "a gap in one layer keeps its series anchored even when another probe has a sample there"() {
    const a = page(replay, [sample(0), sample(2)]);
    const b = page({ ...replay, name: "logits" }, [sample(1)], "2");
    const data = evidence([a, b]);
    const target = data.rows[0].target;
    const point = { ...target, occurrence: "probe-gap", series: target.occurrence, sample: { ...target.sample, step: "1" } };
    const panel = probePanel(data, { pin: target, preview: point }, data.rows[1].key);
    assert.equal(panel.detail, null);
    assert.deepEqual(panel.series[0].items.map((x) => x.step), ["0", "2"]);
    assert.match(panel.status, /Earlier 0.*Later 2/);
  },
  "typed probe membership rejects impossible summaries without losing valid adjacent samples"() {
    const unsupported = [
      sample(1, { metadata: { ...metadata, observed_step: 1, std: -2 } }),
      sample(2, { metadata: { ...metadata, observed_step: 2, p50: 1 } }),
      sample(3, { metadata: { ...metadata, observed_step: 3, unexpected: 1 } }),
      sample(4, { metadata: { ...metadata, observed_step: 4, rms: 0 } }),
      sample(5, { value: { ...value, counts: [2, 0] } }),
      sample(6, { metadata: { ...metadata, observed_step: 6, p01: 2, p99: -2 } }),
    ];
    const data = evidence([page(replay, [sample(0), ...unsupported])]);
    assert.deepEqual(data.rows.map((r) => r.step), ["0"]);
    assert.equal(data.complete, false);
    assert.equal(data.tables[0].rows.length, unsupported.length);
  },
  "bucket-only percentiles are ranges, changed bins block overlay and a missing finite sample has no fraction"() {
    const { fingerprint, mask_id, sampled, masked, order, zeros } = metadata;
    const sparse = { ...replay, dimensions: { ...replay.dimensions, reader: 2 } };
    const bare = { fingerprint, mask_id, sampled, masked, order, zeros, observed_step: 0 };
    const a = page(sparse, [sample(0, { metadata: bare })]);
    const edges = [-1, 0, 1.5];
    const b = page({ ...sparse, edges }, [sample(1, { metadata: { ...bare, observed_step: 1 }, value: { ...value, edges } })], "2");
    const c = page(sparse, [sample(2, { metadata: { ...bare, observed_step: 2, zeros: 0, masked: 4 },
      value: { ...value, counts: [0, 0], finite: 0, underflow: 0, overflow: 0 } })], "3");
    const data = evidence([a, b, c]);
    assert.equal(data.rows[0].summary.p50, "[0, 1]");
    assert.equal(data.rows[2].summary.zero_fraction, null);
    assert.ok(probePanel(data, {}, data.rows[0].key).comparisons.every((r) => !r.eligible));
  },
  "a stale occurrence cannot silently become a new reading and a scalar never supplies a probe"() {
    const data = page(replay, [sample(0), sample(1)]);
    const scalar = page({ ...replay, attachment: "scalar" }, [sample(4, { seq: "1" })], "2");
    const r = evidence([data, scalar]);
    assert.deepEqual(r.rows.map((x) => x.step), ["0", "1"]);
    const missing = { ...r.rows[0].target, occurrence: "probe/0/9/0/7" };
    assert.equal(probePanel(r, { pin: missing }).detail, null);
    for (const patch of [{ history: "historical" }, { generation: "c".repeat(32) }, { rank: 2 }, { mode: "overview" }]) {
      assert.equal(evidence([{ ...data, ...patch }]).rows.length, 0);
    }
    assert.equal(evidence([{ ...data, complete: false }]).complete, false);
    const unsupported = page({ ...replay, population: "unverified" }, [sample(0)]);
    assert.equal(evidence([unsupported]).rows.length, 0);
  },
  "matching residual samples compare both branches and avoid a rounded subnormal ratio"() {
    const branch = { finite: 4, nan: 0, posinf: 0, neginf: 0, zeros: 0, rms: 2, mean: 2, std: 0, abs_max: 2 };
    const entry = (step, n) => ({ step: "2", metadata: { observed_step: step, order: 0, mask_id: 1, fingerprint: 7,
      input_dtype: 0, sampled: 4, masked: 0 }, value: [branch, { ...branch, rms: n, mean: n, abs_max: n }] });
    const item = { ...replay, kind: "calls", name: "residual", units: null, edges: undefined, reduction: "float16",
      dimensions: { ...replay.dimensions, dtype: 0, reader: 1 } };
    const data = evidence([page(item, [entry(0, 4), entry(1, 2 ** -24)])]);
    assert.equal(data.rows[1].summary.rms_ratio, null);
    const peer = probePanel(data, {}, data.rows[0].key).comparisons[0];
    assert.ok(peer.eligible);
    assert.ok(peer.values.some(([, a, b]) => a === 4 && b === 2 ** -24));
  },
  "consumed probe continuations preserve comparisons while unresolved competing rows block them"() {
    const records = Array.from({ length: 257 }, (_, i) => sample(i, { step: String(i) }));
    const first = page(replay, records);
    const { descriptor } = first;
    const parts = [{ ...first, complete: false, next_page_token: "more", items: first.items.slice(0, 256) },
      { ...first, items: first.items.slice(256) }];
    const other = page({ family: "layer", name: "mean" }, [{ step: "1", value: 7 }], "2").descriptor;
    const catalog = { generation, scan_complete: true, items: [descriptor, other] };
    const loaded = evidence(parts, { catalog, incompleteIds: [other.id] });
    const panel = probePanel(loaded, {}, loaded.rows[0].key);
    assert.equal(panel.comparisons.filter((r) => r.eligible).length, 256);
    assert.equal(evidence(parts, { catalog: { ...catalog, items: [descriptor] } }).complete, true);
    const partial = evidence([parts[0]], { catalog });
    assert.ok(!probePanel(partial, {}, partial.rows[0].key).comparisons.some((r) => r.eligible));
    parts[1].items = [sample(0, { step: "256", ordinal: "0", attempt: "9", status: "available",
      metadata: { ...metadata, fingerprint: 9 } })];
    assert.match(evidence(parts, { catalog }).rows[0].status, /conflict/);
  },
  "shared unknown omissions count once and cannot establish absence or support a comparison"() {
    const gap = { family: "measurement", source: "record", name: "measurements", status: "unavailable",
      entity: null, first: { step: "2" }, last: { step: "6" }, reason: "omitted", count: 2, omitted: 7 };
    for (const descriptor of [gap, { ...gap, omitted: 0, reason: "unsafe_name", kind: "omission" },
      { ...gap, omitted: 0, source: "probe", name: "residual", reason: "byte_limit" },
      { ...gap, omitted: 0, family: "column", name: "extra_json", reason: "unreadable" }]) {
      const omitted = descriptor.family === "column" ? 0 : descriptor.omitted || 1;
      const data = page(replay, [sample(0, { omitted }), sample(1, { omitted })]);
      const missing = page(descriptor, [], "9");
      const result = evidence([data, missing, missing]);
      assert.equal(result.complete, false);
      const [row] = result.tables[0].rows;
      assert.equal(result.tables[0].rows.length, 1);
      assert.deepEqual(row.slice(0, 8), [0, "9", descriptor.source, descriptor.name, "—", "2", "6", descriptor.omitted || 2]);
      const panel = probePanel(result, {}, result.rows[0].key);
      assert.equal(panel.comparisons[0].eligible, false);
      const pin = { ...result.rows[0].target, sample: { attempt: "9", step: "3" } };
      assert.equal(probePanel(result, { pin }).reading, "unknown");
    }
  },
  "legacy gaps and other ranks cannot veto fully read structured pairs"() {
    const matched = page(replay, [sample(0), sample(1)]);
    const missing = [{ family: "probe", name: "attention_not_read" }, { family: "layer", name: "layers" },
      { family: "column", name: "probe_json" }, { family: "measurement", source: "probe", name: "activation", rank: 2 }]
      .map((item, i) => page({ source: "record", ...item, count: 3, status: "unreadable", reason: "refused" }, [], String(i+2)));
    const data = evidence([matched, ...missing]);
    const panel = probePanel(data);
    assert.deepEqual(data.tables[0].rows.map((r) => r[3]), missing.map((p) => p.descriptor.name));
    assert.ok(panel.comparisons[0].eligible);
    assert.deepEqual(panel.comparisons[0].table.rows.map((r) => r.slice(1)),
      [[0, 0], [2, 2], [1, 1], [1, 1], [0, 0], [0, 0], [0, 0]]);
  },
  "malformed recorded populations never create a reading and keep independently valid siblings"() {
    const source = { family: "probe", source: "record", version: 1, kind: "summary" };
    for (const [name, value] of [["head", { positions: 0, gap: .2 }], ["head", { positions: 1, not_read: true }],
      ["head", { positions: 1, norm: null, gap_relative: null }],
      ["attention", { entropy: [1], max_logit: [1, 2] }], ["attention", { rows: 2, masked_rows: 2, invalid_rows: 1 }],
      ["attention", { rows: 2, masked_rows: 2, entropy: [1] }], ["map", [[1, -.1]]],
      ["histogram", { lo: 0, hi: 1, counts: [2, 3], nonfinite: 0, finite: 4 }]]) {
      const bad = page({ ...source, name, shape: [1, 2] }, [{ step: "1", value }]);
      const good = page({ ...source, name: "attention" }, [{ step: "2", value: { max_logit: [1, 2] } }], "2");
      const result = evidence([bad, good]);
      assert.deepEqual(result.rows.map((r) => r.step), ["2"]);
      assert.equal(result.complete, false);
    }
  },
  "a masked map stays unavailable in either delivery order and does not erase valid support"() {
    const source = { family: "probe", source: "record", version: 1, kind: "summary" };
    const summary = page({ ...source, name: "attention" }, [{ step: "3",
      value: { rows: 2, masked_rows: 2, invalid_rows: 0, entropy: ["nan"] } }]);
    const map = page({ ...source, name: "map", shape: [1, 2] }, [{ step: "3", value: [[1, 0]] }], "2");
    for (const parts of [[map, summary], [summary, map]]) {
      const data = evidence(parts);
      assert.equal(data.complete, false);
      assert.equal(data.rows[0].summary.valid_rows, 0);
      assert.equal(probePanel(data).detail.matrix, null);
    }
  },
  "only consumed page chains with checked rows permit pairing"() {
    const pair = page(replay, [sample(0), sample(1)]);
    const catalog = { generation, scan_complete: true, items: [pair.descriptor], next_page_token: "layer", probePending: false };
    const allowed = (pages, options = {}) => probePanel(evidence(pages, { catalog, ...options })).comparisons.some((x) => x.eligible);
    assert.ok(allowed([pair], { partial: true }));
    assert.ok(!allowed([pair], { catalog: { ...catalog, probePending: true } }));
    assert.ok(!allowed([pair], { incompleteIds: [pair.id] }));
    for (const reason of [{ missing_ranges: [{}] }, { projection_omitted: 1 }, { omitted: 1 }, { missing_omitted: 1 }]) {
      const first = { ...pair, ...reason, items: pair.items.slice(0, 1), next_page_token: "more", complete: false };
      assert.ok(!allowed([first, { ...pair, items: pair.items.slice(1) }]));
    }
    const shared = { ...pair, items: pair.items.map((row) => ({ ...row, omitted: 2 })) };
    assert.ok(!allowed([shared]));
    const gaps = evidence([shared]).tables[0].rows;
    assert.deepEqual(gaps.map((row) => row.slice(5, 8)), [["2", "2", 2]]);
    const refused = page({ family: "measurement", source: "probe", version: 1, name: "head", kind: "calls" },
      [sample(10, { metadata: { observed_step: 10, order: 0 }, value: [{ outcome: 0, cause: 0 }] })]);
    assert.equal(probePanel(evidence([refused])).reading, "unavailable");
  },
  "an invalid attention row can have a visible finite maximum without entropy or map support"() {
    const props = { family: "probe", source: "record", version: 1, name: "attention", kind: "summary" };
    const invalid = { rows: 1, invalid_rows: 1, masked_rows: 0, entropy: ["nan"], entropy_share: ["nan"],
      query_len: 1, key_len: 2, max_logit: [1] };
    const inputs = [invalid, { ...invalid, max_logit: [-3] }, { ...invalid, invalid_rows: 0, masked_rows: 1 },
      { ...invalid, entropy: [0] }, { ...invalid, max_logit: ["-inf"] }];
    const data = evidence([page(props, inputs.map((value, i) => ({ step: String(i), value }))),
      page({ ...props, name: "map", kind: "matrix", shape: [1, 2] }, [{ step: "0", value: [[0,0]] }], "2")]);
    assert.deepEqual(data.rows.map((r) => [r.step, r.summary.max_logit]), [["0", [1]], ["1", [-3]], ["4", ["-inf"]]]);
    const { detail } = probePanel(data, {}, data.rows[0].key);
    assert.deepEqual(detail.matrix.sample.mask, [false, false]);
    assert.deepEqual(detail.tables[0].rows[0], [0, "nan", "nan", 1]);
    assert.equal(data.rows[0].summary.valid_rows, 0);
  },
  "a constant outside bin resolution retains its exact value and finite count without fabricated edges"() {
    const props = { family: "probe", source: "record", version: 1, name: "histogram", kind: "distribution" };
    const valid = [2 ** 54, -(2 ** 54), 2 ** 52, -(2 ** 52)];
    const same = (x) => ({ lo: x - .5, hi: x + .5, counts: [0, 0, 2, 0], nonfinite: 1 });
    const inputs = [...valid.map(same), { ...same(2 ** 54), counts: [0, 2, 0, 0] }, { ...same(1), lo: 1, hi: 1 },
      { ...same(2 ** 54), finite: 3 }, { lo: 0, hi: 0, counts: [0, 0, 0, 0], nonfinite: 3 }];
    const data = evidence([page(props, inputs.map((value, i) => ({ step: String(i), value })))]);
    assert.deepEqual(data.rows.map((r) => r.step), ["0", "1", "2", "3", "7"]);
    for (const [i, constant] of valid.entries()) {
      const { detail } = probePanel(data, {}, data.rows[i].key);
      assert.deepEqual(detail.facts.map(([, value]) => value), [constant, 2, 1]);
      assert.ok(!detail.histogram);
    }
    const { histogram } = probePanel(data).detail;
    assert.deepEqual(histogram.bins, []);
    assert.equal(histogram.tails[0][1], 3);
  },
  async "successive probe windows retain evidence and revoke a conflicting pin beyond the row budget"() {
    const { probeWindow } = await import("../../ui/js/logic/probes.js");
    const records = Array.from({ length: 1024 }, (_, i) => sample(i, { step: String(i) }));
    const input = page(replay, [...records, sample(0, { step: "1024" })]);
    const window = (i) => ({ ...input, items: input.items.slice(i * 256, (i + 1) * 256),
      complete: i === 4, request_token: i ? String(i) : null, next_page_token: i === 4 ? null : String(i + 1) });
    const catalog = { generation, scan_complete: true, items: [input.descriptor] };
    const base = { run: "r", generation, catalog, incompleteIds: [input.id], partial: true };
    const first = probeWindow({ ...base, pages: [0, 1, 2, 3].map(window) });
    const data = probeEvidence({ ...base, ...first });
    assert.equal(data.rows[0].checked, false);
    const pin = data.rows[0].target;
    const last = window(4);
    const finish = (pages, carry = first.carry) => probeWindow({ ...base, pages }, carry);
    const result = finish([last]);
    const full = probeEvidence({ ...base, ...result });
    assert.equal(full.rows.length, 1024);
    assert.ok(full.rows.every((row) => row.checked));
    assert.equal(probePanel(full, { pin }).detail.key, pin.occurrence);
    assert.equal(finish([last], result.carry).pages.length, result.pages.length);
    const changed = { ...last, items: [{ ...last.items[0], metadata: { ...metadata, fingerprint: 8 } }] };
    const conflict = probeEvidence({ ...base, ...finish([changed]) });
    assert.match(conflict.rows[0].status, /conflict/);
    assert.equal(probePanel(conflict, { pin }).detail, null);
    assert.equal(probePanel(conflict, { pin }).reading, "unavailable");
    assert.equal(data.rows[0].status, "available");
    assert.equal(probePanel(probeEvidence({ ...base, ...finish([changed], result.carry) }), { pin }).detail, null);
    const gap = finish([{ ...changed, request_token: "missing" }]);
    assert.ok(gap.limited);
    assert.equal(probePanel(probeEvidence({ ...base, ...gap }), { pin }).detail, null);
    const moved = probeWindow({ ...base, run: "other", pages: [changed] }, first.carry);
    assert.ok(!moved.pages.some((p) => p.items.length > 1));
  },
  async "repeated search pages reconcile overlapping descriptors until relevant chains are known"() {
    const { probeWindow } = await import("../../ui/js/logic/probes.js");
    const first = page(replay, [sample(0), sample(1)]);
    const other = page({ ...replay, name: "logits" }, [sample(0)], "2");
    const input = { run: "r", generation, catalog: { generation, scan_complete: true, probePending: true,
      items: [first.descriptor] }, pages: [first] };
    const a = probeWindow(input);
    assert.equal(probeEvidence({ ...input, ...a }).rows[0].checked, false);
    const result = (items, pages) => {
      const next = { ...input, pages, catalog: { ...input.catalog, probePending: false, items } };
      return probeEvidence({ ...next, ...probeWindow(next, a.carry) });
    };
    assert.equal(probePanel(result([], [])).comparisons[0]?.eligible, true);
    assert.equal(probePanel(result([other.descriptor], [])).comparisons[0].eligible, false);
    assert.match(result([other.descriptor], [other]).rows[0].status, /conflict/);
  },
  async "an exhausted reconciliation budget cannot republish a replacement or poison an independent rank"() {
    const { probeWindow } = await import("../../ui/js/logic/probes.js");
    const large = page(replay, Array.from({ length: 4097 }, (_, i) => sample(i)));
    const peer = page({ ...replay, rank: 1 }, [sample(0), sample(1)], "2");
    const catalog = { generation, scan_complete: true, items: [large.descriptor, peer.descriptor] };
    const input = { generation, catalog, run: "r" };
    let prior;
    for (let i = 0; i < large.items.length - 1; i += 256) {
      const page = { ...large, items: large.items.slice(i, i + 256), complete: false,
        request_token: i ? String(i) : null, next_page_token: String(i + 256) };
      prior = probeWindow({ ...input, pages: [page] }, prior).carry;
    }
    const suffix = { ...large, items: large.items.slice(-1), request_token: "4096" };
    const first = probeWindow({ ...input, pages: [suffix, peer] }, prior);
    const next = probeWindow({ ...input, pages: [{ ...suffix, request_token: null }] }, first.carry);
    for (const result of [first, next]) {
      assert.ok(result.limited && result.partial);
      const data = probeEvidence({ ...input, ...result });
      assert.deepEqual(data.rows.map((row) => row.rank), [1, 1]);
      assert.ok(probePanel(data).comparisons[0].eligible);
    }
  },
};

tests["matched histogram counts use one scale for both observations including zero bins and tails"] = async () => {
  const { matchedCounts } = await import("../../ui/js/logic/probes.js");
  const counts = matchedCounts({bins:[["[0, 2]",0]], tails:[["Above",4]]},
    {bins:[["[0, 2]",2]], tails:[["Above",2]]});
  assert.deepEqual(counts.map(r => [r.label,r.selected,r.comparison,r.left,r.right]),
    [["[0, 2]",0,2,0,.5],["Above",4,2,1,.5]]);
  const empty = {bins:[["[0, 2]",0]], tails:[]};
  assert.equal(matchedCounts(empty,empty)[0].left,0);
};

tests["occupied bins and tails keep wide integer edges on the correct side of a float64 sample"] = () => {
  for (const x of [2n**60n,-(2n**60n)]) {
    const bound = 2n**61n;
    const read = (edges, counts, underflow, overflow, quantiles=true) => {
      const fields = {...replay, edges:edges.map(String), dimensions:{...replay.dimensions, d0:1, dtype:3, reader:1}};
      const metadata = {observed_step:1, order:0, mask_id:0, fingerprint:5, sampled:1, masked:0, zeros:0,
        ...(quantiles && {p01:Number(x), p50:Number(x), p99:Number(x)})};
      const value = {edges:fields.edges, counts, finite:1, nan:0, posinf:0, neginf:0, underflow, overflow};
      return evidence([page(fields,[{step:"2",value,metadata}])]).rows.map(r=>r.summary.distribution);
    };
    const next = [-bound,x+1n,bound], previous = [-bound,x-1n];
    assert.deepEqual(read(next,[1,0],0,0)[0].counts,[1,0]);
    assert.deepEqual(read(next,[0,1],0,0),[]);
    assert.equal(read(previous,[0],0,1)[0].overflow,1);
    assert.deepEqual(read(previous,[1],0,0),[]);
    assert.equal(read([x+1n,bound],[0],1,0)[0].underflow,1);
    assert.deepEqual(read([x+1n,bound],[1],0,0),[]);
    assert.deepEqual(read([-bound,x,bound],[0,1],0,0)[0].counts,[0,1]);
    assert.deepEqual(read([-bound,x,bound],[1,0],0,0),[]);
    assert.deepEqual(read([-bound,x],[1],0,0)[0].counts,[1]);
    assert.deepEqual(read([-bound,x],[0],0,1),[]);
    assert.deepEqual(read([x+1n,x+2n],[1],0,0,false),[]);
  }
};
