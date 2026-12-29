import assert from "node:assert/strict";
import { element, installFakeDom } from "./fake-dom.mjs";
import { roundingLines } from "../../ui/js/logic.js";
import { draw } from "../../ui/js/views/runs.js";

function report() {
  return {
    experimental: true, name: "<img src=x>.weight", layer: "<img src=x>", dtype: "bfloat16", master_policy: "direct",
    status: "measured", reason: null, sampled: 2, requested: 2, numel: 200, applied: true,
    rounding: "nearest_even", lr: 1, shape: [200], device: "cpu", attempt: 0,
    counts: { skipped: 0, untouched: 0, zero_lr: 0, zero_intent: 1, changed: 0, master_only: 0, rounded_away: 1, unavailable: 0 },
    previous: { unchanged: 2, denominator: 2 }, start: { unchanged: 1, denominator: 2 },
    direct_nonzero: { rounded_away: 1, denominator: 1, below_half: 1, below_spacing: 1, ties: 0 },
    samples: [
      { index: 1, outcome: "rounded_away", old: 1, initial: 1, stored: 1, touched: true, delta: 1/512, pre_round: 1+1/512, spacing: 1/128 },
      { index: 100, outcome: "zero_intent", old: 1, initial: 2, stored: 1, touched: true, delta: 0, pre_round: 1 },
    ],
  };
}

export const tests = {
  "rounding fractions reject inconsistent evidence and explain empty denominators"() {
    const row = report();
    const text = roundingLines(row).join(" ");
    for (const expected of ["2 of 200", "1 of 1", "2 of 2", "1 of 2", "50.00%"]) assert.ok(text.includes(expected));
    for (const invalid of [null, {}, { ...row, sampled: 0 }, { ...row, previous: { unchanged: 1, denominator: 1 } },
      { ...row, direct_nonzero: { ...row.direct_nonzero, denominator: 2 } }, { ...row, counts: { ...row.counts, changed: 5 } }]) {
      assert.match(roundingLines(invalid).join(" "), /unavailable/i);
      assert.doesNotMatch(roundingLines(invalid).join(" "), /%/);
    }
    row.master_policy = "fp32_master";
    for (const sample of row.samples) {
      sample.master_old = 1;
      sample.master_new = sample.pre_round;
    }
    row.samples[0].outcome = "master_only";
    row.counts.master_only = 1;
    row.counts.rounded_away = 0;
    row.direct_nonzero = { rounded_away: 0, denominator: 0, below_half: 0, below_spacing: 0, ties: 0 };
    assert.match(roundingLines(row).join(" "), /direct updates.*unavailable.*no comparable/);
  },

  "an unavailable local sample cannot become a measured update"() {
    const row = report();
    for (const bad of [{ ...row, status: "unavailable" }, { ...row, status: "partial" }, { ...row, layer: [] },
      { ...row, name: "雪".repeat(100) }, { ...row, direct_nonzero: { ...row.direct_nonzero, ties: 200 } },
      { ...row, samples: [{ ...row.samples[0], delta: null }, row.samples[1]] },
      { ...row, samples: [{ ...row.samples[0], outcome: { toString: null } }, row.samples[1]] }]) {
      assert.doesNotMatch(roundingLines(bad).join(" "), /%/);
    }
    const pending = { experimental: true, status: "unavailable", reason: "pending", samples: [] };
    assert.match(roundingLines(pending).join(" "), /pending/);
    assert.ok(roundingLines(row).join(" ").includes("Layer <img src=x>"));
  },

  async "local rounding results render as text and late reads cannot overwrite a newer selection"() {
    installFakeDom();
    const target = element("main");
    draw(target, {}, { entries: [] }, null);
    const input = target.querySelector("input");
    assert.equal(input.getAttribute("type"), "file");
    function select(text, size = 30) {
      input.files = [{ text, size }];
      return input.listeners.change[0]();
    }
    let finish;
    const older = select(() => new Promise((resolve) => { finish = resolve; }));
    await select(async () => JSON.stringify(report()));
    assert.ok(target.textContent.includes("<img src=x>.weight"));
    assert.equal(target.querySelector("img"), null);
    assert.ok(target.textContent.includes("1 of 1"));
    finish("bad");
    await older;
    assert.ok(target.textContent.includes("1 of 1"));
    await select(async () => { throw Error("unreadable"); });
    assert.match(target.textContent, /unavailable/i);
    assert.ok(!target.textContent.includes("1 of 1"));
    let read = false;
    await select(() => { read = true; }, 2097153);
    assert.equal(read, false);
    await select(async () => "{");
    assert.match(target.textContent, /unavailable/i);
  },
};
