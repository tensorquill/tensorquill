import assert from "node:assert/strict";
import { checkpoint, digest, experiment, inspect, metric, prefix, score } from "./local-import.test.mjs";
import { evaluations } from "../../ui/js/logic/evaluations.js";

// Both runs originally covered ranks 0 and 1. The primary file has since been narrowed.
export function comparedRanks(a = null, b = null, missing = false) {
  const doc = experiment(["comparison", null, "80"]);
  for (const [key, value] of Object.entries(doc.basis.coverage.blocks)) {
    if (value === "not_recorded") doc.basis.coverage.blocks[key] = "not_in_judged_evidence";
  }
  doc.basis.source_kind = "records_folder";
  doc.identity.ranks.push({ ...doc.identity.ranks[0], rank: 1 });
  doc.basis.payload = { findings: [], total: 0 };
  const peer = structuredClone(doc.basis);
  peer.identity.run = digest("peer");
  if (missing) {
    peer.identity.ranks.pop();
    peer.coverage.missing = [1];
    peer.coverage.unjudged = [{ rank: 1, state: "nothing_stored" }];
  } else peer.scope = [0, 1];
  doc.payload[0].rank = a ?? 0;
  doc.scope = doc.basis.scope = [a ?? 0];
  doc.coverage = [0, 1].map(rank => ({ rank, records: 1, state: "observed", omitted: 0 }));
  doc.payload[0].data = { primary: doc.identity, reference: peer.identity, peer, same: 0, differs: [], not_said_by: [],
    ranks_read: { A: a, B: b }, config_changes: [], state: a === b ? "no_divergence" : "ranks_differ",
    common: a === b ? 33 : 0, series: digest("metric"), unit: digest("unit"), first: null, points: [] };
  return doc;
}

function seedValues(a, b, c, d) {
  const left = digest("A"), right = digest("B");
  const row = (seed, variant, value) => ({ seed: digest(seed), variant, score: { ...metric, value } });
  return { left, right, independent: true, metric, runs: [
    row("a", left, a), row("a", right, b), row("b", left, c), row("b", right, d),
  ] };
}

export const tests = {
  async "mixed operands retain a one-point difference for baselines, endpoints and seed pairs"() {
    const a = score(1, 101, { baseline: { ...metric, value: 102 } });
    const b = score(2, 102);
    const doc = experiment(["score", a], ["score", b], ["save", checkpoint(1)], ["save", checkpoint(2)],
      ["seeds", seedValues(101, 102, 102, 101)]);
    const wire = JSON.stringify(doc).replaceAll('"value":101', '"value":9007199254740993')
      .replaceAll('"value":102', '"value":9007199254740992.0');
    const { series: [reading], seeds: [seed] } = evaluations(await inspect(wire));
    assert.equal(reading.points[0].result.delta, 1);
    assert.equal(reading.points[0].result.favorable, true);
    assert.equal(reading.window.change, -1);
    assert.deepEqual(seed.result.pairs.map(p => p.delta).sort(), [-1, 1]);
    assert.equal(seed.result.sample_sd, Math.SQRT2);
  },

  async "a floating zero keeps both the seed mean and the window mean on the floating grid"() {
    const doc = experiment(["score", score(1, 101)], ["score", score(2, 102)],
      ["save", checkpoint(1)], ["save", checkpoint(2)], ["seeds", seedValues(101, 0, 102, 0)]);
    const wire = JSON.stringify(doc).replaceAll('"value":101', '"value":18014398509481986');
    for (const [token, mean] of [["0", 9007199254740993n], ["0.0", 9007199254740992]]) {
      const decoded = await inspect(wire.replaceAll('"value":102', '"value":' + token));
      const { series, seeds } = evaluations(decoded);
      assert.equal(seeds[0].result.mean, mean);
      assert.equal(series[0].window.mean, mean);
      assert.equal(series[0].window.median, mean);
    }
  },

  async "each supplied seed exposes its unit and the reason it did or did not produce a pair"() {
    const left = digest("A"), right = digest("B");
    const run = (seed, variant, fields = {}) => ({ seed: digest(seed), variant, score: { ...metric, value: 1, ...fields } });
    const runs = [run("paired", left), run("paired", right), run("repeat", left), run("repeat", right), run("repeat", left),
      run("missing", right), run("foreign", right), run("foreign", left, { unit: "fraction", value: 0.85 }),
      run("mix", left), run("mix", right, { evaluator: digest("other"), revision: null, population: null })];
    const [reading] = evaluations(await inspect(experiment(["seeds", { left, right, independent: true, metric, runs }]))).seeds;
    assert.equal(reading.result.count, 1);
    assert.equal(reading.runs[7].score.unit, "fraction");
    assert.deepEqual(reading.runs.map(run => run.reason), [null, null, "Repeated variant", "Counterpart excluded",
      "Repeated variant", "Missing counterpart", "Counterpart excluded", "Incompatible unit",
      "Counterpart excluded", "Incompatible evaluator, revision, population"]);
  },

  async "comparison sides preserve original rank selections, omissions and unjudged members"() {
    for (const [a, b] of [[1, 0], [0, 1]]) {
      const [row] = evaluations(await inspect(comparedRanks(a, b))).comparisons;
      assert.equal(row.rank, a);
      assert.deepEqual(row.scope.A, { selected: a, ranks: [a], omitted: [], missing: [], unjudged: [] });
      assert.deepEqual(row.scope.B, { selected: b, ranks: [b], omitted: [], missing: [], unjudged: [] });
    }
    const [row] = evaluations(await inspect(comparedRanks(null, null, true))).comparisons;
    assert.equal(row.data.state, "no_divergence");
    assert.deepEqual(row.scope.A, { selected: null, ranks: [0, 1], omitted: [1], missing: [], unjudged: [] });
    assert.deepEqual(row.scope.B.ranks, [0, 1]);
    assert.deepEqual(row.scope.B.missing, [1]);
    assert.equal(row.scope.B.unjudged.length, 1);
    assert.equal(row.scope.B.unjudged[0].state, "nothing_stored");
  },

  async "wide floating scores stay finite where supported and a repeated save cannot order a change"() {
    const rows = [["save", checkpoint(1)], ["score", score(1, 1.5e308)], ["score", score(1, 1.5e308)]];
    const read = async () => evaluations(await inspect(experiment(...rows))).series[0].window;
    assert.equal((await read()).mean, 1.5e308);
    rows[2][1].score.value = -1.5e308;
    assert.equal((await read()).change, null);
    rows[2][1].score.value = 4;
    assert.equal((await read()).change, null);
    rows.push(["save", checkpoint(2)]);
    rows[2][1] = score(2, -1.5e308);
    assert.equal((await read()).change, null);
  },

  async "local comparisons retain the supplied divergence and only subtract observed finite pairs"() {
    const doc = experiment(["comparison", null], ["comparison", null], ["score", null, "7", "refused"]);
    const peer = structuredClone(doc.basis);
    peer.identity.run = digest("other");
    doc.coverage[0].omitted = 1;
    const data = { primary: doc.identity, reference: peer.identity, peer, same: 0, differs: [], not_said_by: [],
      config_changes: [digest("setup")], state: "diverged", common: 33, series: digest("metric"), unit: digest("unit"),
      first: "37", points: [{ step: "36", a: 1, b: 1 }, { step: "37", a: 4, b: 1 },
        { step: "38", a: null, b: 1 }, { step: "39", a: "inf", b: "-inf" }] };
    doc.payload[0].step = "80";
    doc.payload[0].data = data;
    doc.payload[1].data = { ...data, state: "not_read", peer: null, common: 0, points: [], first: null,
      not_said_by: ["B"], config_changes: [] };
    const result = evaluations(await inspect(doc));
    const [compared, absent] = result.comparisons;
    assert.equal(compared.data.first, "37");
    assert.deepEqual(compared.deltas, [0, 3, null, null]);
    assert.deepEqual(absent.deltas, []);
    assert.deepEqual(absent.data.not_said_by, ["B"]);
    assert.equal(result.omitted, "1");
    assert.equal(result.unavailable[0].status, "refused");
    const mixed = JSON.stringify(doc).replace('"a":4,"b":1', '"a":9007199254740993,"b":9007199254740992.0');
    assert.equal(evaluations(await inspect(mixed)).comparisons[0].deltas[1], 1);
    doc.payload[0].data.primary = peer.identity;
    await assert.rejects(inspect(doc), /invalid/);
  },

  async "learning windows and first crossings follow verified saves despite late score arrival"() {
    const progress = { ...prefix, through_step: "10", elapsed_ns: "8000000000", unique_valid_tokens: "300" };
    const arrival = "2026-12-27T00:00:00Z";
    const task = (n, value, fields) => ["score", score(n, value, fields), "10"];
    const rows = [task(3, 3), task(2, 3, { arrived_at_utc: arrival }),
      ["score", score(1, 1)], ["save", checkpoint(3), "10"], ["save", checkpoint(1)],
      ["save", { ...checkpoint(2), progress }, "10"],
      task(2, 9, { score: { ...metric, value: 9, split: digest("other") } }),
      task(2, 4, { score: { ...metric, value: 4, direction: null } }), task(4, 17)];
    for (const input of [rows, [...rows].reverse()]) {
      const { series } = evaluations(await inspect(experiment(...input)));
      assert.equal(series.length, 3);
      const main = series.find(s => s.metric.direction && s.metric.split === metric.split);
      assert.deepEqual(main.best.map(r => r.data.checkpoint.ordinal), ["2", "3"]);
      assert.equal(main.window.count, 3);
      assert.equal(main.window.change, 2);
      const [hit] = main.crossings;
      assert.ok(hit.first);
      assert.equal(hit.first.data.arrived_at_utc, arrival);
      assert.equal(hit.elapsed_ns, "8000000000");
      assert.equal(hit.unique_valid_tokens, "300");
      assert.equal(series.find(s => !s.metric.direction).best.length, 0);
      assert.equal(series.find(s => s.metric.split !== metric.split).window.mean, 9);
    }
  },

  async "a two-score lower-is-better window preserves zero time and missing token support"() {
    const rows = [1, 3].flatMap((value, i) => [
      ["save", { ...checkpoint(i), progress: prefix }],
      ["score", score(i, value, { target: 1, score: { ...metric, value, direction: "lower" } })],
    ]);
    const [series] = evaluations(await inspect(experiment(...rows))).series;
    assert.deepEqual(series.window, { count: 2, mean: 2, median: 2, min: 1, max: 3, change: 2 });
    assert.equal(series.crossings[0].elapsed_ns, "0");
    assert.equal(series.crossings[0].unique_valid_tokens, null);
    assert.equal(series.best[0].data.score.value, 1);
  },
};
