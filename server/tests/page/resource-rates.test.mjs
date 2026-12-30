import assert from "node:assert/strict";
import { digest, experiment, inspect } from "./local-import.test.mjs";
import { localMatch } from "../../ui/js/logic/local.js";
import { resourceRates } from "../../ui/js/logic/resource-rates.js";

const common = {
  model: digest("model"), phase: digest("training"), target: digest("target"), window: digest("window"),
  start_ns: "0", end_ns: "3600000000000", precision: "bfloat16",
};
const a = { ...common, device: digest("a"), hourly_price: 3, currency: "USD", peak_flops: 100 };
const b = { ...a, device: digest("b") };
const work = {
  ...common, unit: "valid_token", units: "500000000", partition: digest("partition"), convention: digest("count"),
  active_experts: 2, flops_per_unit: 0.00072, passes: "forward_backward", recomputation: false,
};

async function read(...rows) {
  const doc = experiment(...rows.map(data => [data.device ? "allocation" : "work", data]));
  const subject = await inspect(doc);
  const reference = await inspect(doc.basis);
  return resourceRates({ subject, reference, match: localMatch(subject, reference) }).groups;
}

export const tests = {
  async "supplied work counts each device and partition once over the same wall hour"() {
    const [job] = await read(a, b, a, work, work);
    assert.equal(job.units, 500000000n);
    assert.equal(job.deviceHours, 2);
    assert.equal(job.cost, 6);
    assert.equal(job.currency, "USD");
    assert.equal(job.costPerBillion, 12);
    assert.equal(job.achievedFlops, 100);
    assert.equal(job.peakFlops, 200);
    assert.equal(job.mfu, 50);
  },

  async "device time integrates staggered allocations, repeated segments and price changes at exact boundaries"() {
    const earlier = { ...a, hourly_price: 2 };
    const later = { ...b, hourly_price: 4, start_ns: "1800000000000" };
    for (const devices of [[earlier, earlier, later], [later, { ...earlier, end_ns: "2700000000000" },
      { ...earlier, start_ns: "900000000000" }]]) {
      const [job] = await read(...devices, { ...work, units: "2000000000", flops_per_unit: 5 });
      assert.equal(job.deviceHours, 1.5);
      assert.equal(job.cost, 4);
      assert.equal(job.costPerBillion, 2);
      assert.equal(job.peakFlops, 150);
      assert.ok(job.mfu > 100 && job.reasons.length);
    }
    const [changes] = await read({ ...a, end_ns: later.start_ns }, { ...later, device: a.device, peak_flops: 300 }, work);
    assert.equal(changes.deviceHours, 1);
    assert.equal(changes.cost, 3.5);
    assert.equal(changes.mfu, 50);
  },

  async "supplied price, capacity and work assumptions withhold only dependent estimates"() {
    const [priced] = await read(a, { ...b, precision: null, peak_flops: null }, work);
    assert.equal(priced.cost, 6);
    assert.equal(priced.achievedFlops, 100);
    assert.equal(priced.mfu, null);
    for (const changed of [[a, { ...b, hourly_price: null, currency: null }], [a, { ...b, currency: "GBP" }],
      [a, b, { ...b, hourly_price: 5 }], [{ ...b, hourly_price: 5 }, b, a]]) {
      const [job] = await read(...changed, work);
      assert.equal(job.cost, null);
      assert.equal(job.costPerBillion, null);
      assert.equal(job.deviceHours, 2);
      assert.equal(job.mfu, 50);
    }
    const [counted] = await read(a, b, { ...work, flops_per_unit: null });
    assert.equal(counted.costPerBillion, 12);
    assert.equal(counted.achievedFlops, null);
    assert.equal(counted.peakFlops, 200);
    const [zero] = await read(a, { ...work, units: "0" });
    assert.equal(zero.costPerBillion, null);
    assert.equal(zero.mfu, 0);
    assert.equal(zero.achievedFlops, 0);
    const [conflict] = await read(a, b, work, { ...work, units: "3" });
    assert.equal(conflict.units, null);
    assert.equal(conflict.cost, 6);
    assert.equal(conflict.costPerBillion, null);
    assert.equal(conflict.achievedFlops, null);
    const [peak] = await read(a, { ...a, peak_flops: 5 }, work);
    assert.equal(peak.peakFlops, null);
    assert.equal(peak.cost, 3);
    const [gap] = await read({ ...a, start_ns: "1" }, work);
    assert.equal(gap.mfu, null);
    assert.equal(gap.costPerBillion, null);
    assert.equal(gap.achievedFlops, 100);
    assert.ok(gap.deviceHours < 1);
    assert.equal(gap.cost, 2.999999999999167);
  },

  async "separate work windows and units never share a numerator or borrow another target's allocation"() {
    for (const field of ["target", "window", "phase", "model"]) {
      const groups = await read(a, { ...work, [field]: digest("changed") });
      assert.equal(groups.length, 2);
      const onlyWork = groups.find(g => g.units !== null);
      assert.equal(onlyWork.costPerBillion, null);
      assert.equal(onlyWork.mfu, null);
      assert.equal(onlyWork.achievedFlops, 100);
      assert.equal(groups.find(g => g.units === null).cost, 3);
    }
    const rates = await read(a, work, { ...work, partition: digest("second") }, { ...work, unit: "slot", units: "2" });
    assert.equal(rates.length, 2);
    assert.equal(rates.find(g => g.unit === "slot").costPerBillion, null);
    assert.equal(rates.find(g => g.unit === "valid_token").costPerBillion, 3);
    const half = "1800000000000";
    const split = await read(a, { ...work, end_ns: half }, { ...work, start_ns: half, precision: "float16" });
    assert.equal(split.length, 2);
    assert.equal(split[0].cost, 1.5);
    assert.equal(split[1].mfu, null);
    assert.equal(split[0].mfu, 200);
  },

  async "offline work follows the exact reference and exposes gaps in allocation and work separately"() {
    const doc = experiment(["allocation", a], ["work", work]);
    const subject = await inspect(doc);
    const reference = await inspect(doc.basis);
    const exact = { subject, reference, match: localMatch(subject, reference) };
    const [job] = resourceRates(exact).groups;
    assert.ok(job.detail.tables.some(t => t.rows.some(row => row.includes(work.passes))));
    assert.ok(job.detail.tables.some(t => t.rows.some(row => row.includes(a.end_ns))));
    const changed = structuredClone(doc.basis);
    changed.identity.revision = digest("changed");
    const newer = await inspect(changed);
    const older = { subject, reference: newer, earlier: reference, match: localMatch(subject, newer, reference) };
    for (const state of [older, { subject, match: "separate" }, { ...exact, busy: "reference" }, { ...exact, error: "invalid" }]) {
      const result = resourceRates(state);
      assert.equal(result.groups.length, 0);
      assert.ok(result.note);
    }
    for (const family of ["allocation", "work"]) {
      const partial = await inspect(experiment(["allocation", a], ["work", work], [family, null, "7", "refused"]));
      const [group] = resourceRates({ ...exact, subject: partial }).groups;
      assert.equal(group.costPerBillion, null);
      assert.equal(group.mfu, null);
      assert.equal(group.cost, family === "allocation" ? null : 3);
      assert.equal(group.achievedFlops, family === "work" ? null : 100);
    }
    doc.coverage[0].omitted = 1;
    const [omitted] = resourceRates({ ...exact, subject: await inspect(doc) }).groups;
    assert.equal(omitted.mfu, null);
    assert.equal(omitted.cost, null);
  },

  async "exact peak and contradictory work precision keep the independent measured capacity visible"() {
    const [full] = await read(a, work);
    assert.equal(full.mfu, 100);
    assert.deepEqual(full.detail.gaps, []);
    for (const precision of [null, "float16"]) {
      const [job] = await read(a, { ...work, precision });
      assert.equal(job.peakFlops, 100);
      assert.equal(job.mfu, null);
      assert.equal(job.cost, 3);
      assert.equal(job.achievedFlops, 100);
      assert.ok(job.detail.gaps.length);
    }
  },

  async "peer replays use shared partitions and exact launches with no inferred coverage"() {
    const doc = experiment(["allocation", a], ["allocation", b], ["work", work], ["work", work]);
    doc.identity.ranks.push({ ...doc.identity.ranks[0], rank: 1, attempt: "16", training_history: digest("other") });
    for (const [key, value] of Object.entries(doc.basis.coverage.blocks)) {
      if (value === "not_recorded") doc.basis.coverage.blocks[key] = "not_in_judged_evidence";
    }
    doc.basis.source_kind = "records_folder";
    doc.basis.payload = { findings: [], total: 0 };
    doc.basis.coverage.world_size = 2;
    doc.payload[1].rank = doc.payload[3].rank = 1;
    doc.scope = doc.basis.scope = [0, 1];
    doc.coverage = doc.scope.map(rank => ({ rank, records: 2, state: "observed", omitted: 0 }));
    async function groups() {
      const subject = await inspect(doc), reference = await inspect(doc.basis);
      return resourceRates({ subject, reference, match: localMatch(subject, reference) }).groups;
    }
    const [replay] = await groups();
    assert.equal(replay.mfu, 50);
    assert.equal(replay.units, 500000000n);
    doc.payload[3].data = { ...work, units: "200000000", partition: digest("independent") };
    const [independent] = await groups();
    assert.equal(independent.units, 700000000n);
    assert.equal(independent.mfu, 70);
    assert.equal(independent.achievedFlops, 140);
    doc.identity.ranks[1].launch = digest("restart");
    assert.equal((await groups()).length, 2);
    doc.identity.ranks.pop();
    doc.scope = doc.basis.scope = [0];
    doc.basis.coverage.unjudged = [{ rank: 1, state: "nothing_stored" }];
    doc.basis.coverage.missing = [1];
    doc.payload = doc.payload.filter(row => !row.rank);
    doc.coverage.pop();
    const [missing] = await groups();
    assert.equal(missing.mfu, null);
    assert.equal(missing.achievedFlops, null);
  },

  async "displaced work boundaries never interpolate tokens or claim complete rates for partial partitions"() {
    for (const partition of [work.partition, digest("second")]) {
      const groups = await read(a, work, { ...work, start_ns: "1", partition });
      assert.equal(groups.length, 2);
      for (const job of groups) {
        assert.equal(job.achievedFlops, null);
        assert.equal(job.costPerBillion, null);
        assert.ok(job.cost > 0);
        assert.ok(job.detail.gaps.length);
      }
    }
  },

  async "a known peer missing from a rank file precludes promotion of the visible slice"() {
    const doc = experiment(["allocation", a], ["work", work]);
    doc.basis.coverage.world_size = 2;
    const subject = await inspect(doc), reference = await inspect(doc.basis);
    const [group] = resourceRates({ subject, reference, match: localMatch(subject, reference) }).groups;
    assert.equal(group.mfu, null);
    assert.equal(group.costPerBillion, null);
    assert.equal(group.achievedFlops, null);
    assert.ok(group.detail.gaps.length);
  },

  async "unambiguous prices in different currencies have separate subtotals and no converted total"() {
    const part = { ...a, end_ns: "1800000000000" };
    const gbp = { ...a, start_ns: part.end_ns, currency: "GBP", hourly_price: 4 };
    const [job] = await read(part, b, gbp, part, work);
    assert.equal(job.cost, null);
    assert.equal(job.costPerBillion, null);
    assert.deepEqual(job.subtotals, [["GBP", 2], ["USD", 4.5]]);
    assert.equal(job.mfu, 50);
    const [conflicting] = await read(part, b, { ...part, currency: "GBP" }, work);
    assert.equal(conflicting.cost, null);
    assert.deepEqual(conflicting.subtotals, []);
  },

  async "model assumptions and exact high-epoch segment prices are independently checked"() {
    for (const change of [{ passes: "forward" }, { recomputation: true }, { active_experts: 4 },
      { convention: digest("algorithm") }, { flops_per_unit: 0.00073 }]) {
      const [job] = await read(a, work, { ...work, ...change });
      assert.equal(job.achievedFlops, null);
      assert.equal(job.mfu, null);
      assert.equal(job.costPerBillion, 6);
    }
    const high = { start_ns: "9223372036854775806", end_ns: "9223372036854775807" };
    const [tiny] = await read({ ...a, ...high, peak_flops: 2e9, hourly_price: 0 },
      { ...work, ...high, units: "1", flops_per_unit: 1 });
    assert.equal(tiny.elapsed, 1e-9);
    assert.equal(tiny.cost, 0);
    assert.equal(tiny.mfu, 50);
    const [large] = await read({ ...a, hourly_price: Number.MAX_VALUE }, work);
    assert.equal(large.cost, Number.MAX_VALUE);
    assert.ok(!large.detail.tables[0].rows.flat().join(" ").includes("Infinity"));
    assert.equal(large.costPerBillion, null);
  },

  async "work windows leave billable heads, gaps and tails with all overlapping allocation claims"() {
    const h = i => String(i * 3600000000000);
    const span = (row, start, end) => ({ ...row, start_ns: h(start), end_ns: h(end) });
    const full = span(a, 0, 5);
    const attempts = [span(work, 1, 2), span(work, 3, 4)];
    for (const claims of [[full], [span(a, 0, 2), span(a, 2, 5)], [full, span(a, 3, 5), span(a, 0, 2)]]) {
      for (const order of [[...claims, ...attempts], [...attempts, ...claims].reverse()]) {
        const groups = await read(...order);
        assert.equal(groups.length, 5);
        assert.equal(groups.filter(g => g.units !== null).length, 2);
        assert.equal(groups.reduce((sum, g) => sum + g.deviceHours, 0), 5);
        assert.equal(groups.reduce((sum, g) => sum + g.cost, 0), 15);
        for (const job of groups.filter(g => g.unit === null)) {
          assert.equal(job.costPerBillion, null);
          assert.equal(job.mfu, null);
        }
      }
    }
    for (const change of [{ hourly_price: 5 }, { currency: "GBP" }, { peak_flops: 200 }]) {
      const tail = { ...span(a, 1, 2), ...change };
      for (const claims of [[tail, span(a, 0, 2)], [span(a, 0, 2), tail]]) {
        const groups = await read(...claims, work);
        const billed = groups.find(g => g.unit !== null);
        const rest = groups.find(g => g.unit === null);
        assert.equal(billed.cost, 3);
        assert.equal(billed.mfu, 100);
        assert.equal(rest.deviceHours, 1);
        assert.equal(rest.cost, change.peak_flops ? 3 : null);
        assert.equal(rest.peakFlops, change.peak_flops ? null : 100);
        assert.deepEqual(rest.subtotals, []);
      }
    }
  },

  async "matching identities cannot override incomplete membership from either supplied report"() {
    for (const [basisSize, referenceSize] of [[null, 2], [2, null], [1, 2], [2, 1], [1, null], [null, 1]]) {
      const doc = experiment(["allocation", a], ["work", work]);
      doc.basis.coverage.world_size = basisSize;
      const subject = await inspect(doc);
      doc.basis.coverage.world_size = referenceSize;
      const reference = await inspect(doc.basis);
      const match = localMatch(subject, reference);
      assert.equal(match, "exact");
      const [group] = resourceRates({ subject, reference, match }).groups;
      const missing = basisSize === 2 || referenceSize === 2;
      assert.equal(group.achievedFlops, missing ? null : 100);
      assert.equal(group.mfu, missing ? null : 100);
      assert.equal(group.costPerBillion, missing ? null : 6);
      assert.equal(group.deviceHours, missing ? null : 1);
      assert.equal(group.units, missing ? null : 500000000n);
      assert.equal(group.devices, 1);
      assert.equal(group.partitions, 1);
      assert.equal(group.detail.tables.length, 3);
      assert.equal(group.detail.gaps.some(gap => gap.includes("rank coverage")), missing);
    }
  },
};
