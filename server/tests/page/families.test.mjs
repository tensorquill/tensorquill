import assert from "node:assert/strict";
import { familyDetail } from "../../ui/js/logic/families.js";
import { displayIncident } from "../../ui/js/logic/register.js";
import { incidentSentence, locationText, scalarRows, incidentKey, seriesFor, heatmapTitle } from "../../ui/js/logic.js";
import { BUSY, onOpenPage, runAnswers } from "./open-page.mjs";

function examples(cases) {
  for (const [kind, input, expected, gap] of cases) {
    const detail = fields => familyDetail(displayIncident({ kind, rank: 0, step: 7, ...fields }), { runId: "reader" });
    const current = detail(input);
    assert.ok(current, kind);
    assert.deepEqual(Object.fromEntries(current.facts)[expected[0]], expected[1], kind);
    assert.equal(Object.fromEntries(detail({}).facts)[gap], "Unavailable", kind);
  }
}

export const tests = {
  "a partial allocator report never promotes the missing counter to zero in its headline"() {
    for (const fields of [{ alloc_retries: 2, ooms: null }, { alloc_retries: null, ooms: 2 }]) {
      const item = displayIncident({ kind: "allocator_retries", step: 8, ...fields, sentence: "2 known and 0 absent" });
      const header = incidentSentence(item);
      assert.match(header, /2/);
      assert.match(header, /unavailable/i);
      assert.doesNotMatch(header, /\b0\b/);
    }
    assert.match(incidentSentence({ kind: "allocator_retries", alloc_retries: 2, ooms: 0, sentence: "2 retries and 0 OOMs" }), /0 OOMs/);
    const stalled = familyDetail(displayIncident({ kind: "stalled_weights" }), { runId: "weights" });
    assert.match(stalled.heading, /norm/i);
  },

  "a raw router or parameter name cannot travel through the finding or its subreads": onOpenPage(async page => {
    for (const kind of ["moe_imbalance", "grad_spike"]) {
      const run = "private-source-" + kind;
      const name = "sample_id.9912345";
      const item = { rank: 0, step: 2, kind, attempt: 1, sentence: "Changed at " + name,
        ...kind === "moe_imbalance" ? { router: name } : { parameters: [{ name, ratio: 12 }] } };
      const paths = page.serve(runAnswers(run, { incidents: [item] }));
      const { main } = await page.open({ view: "incident", run, key: incidentKey(item), local: true }, { polls: false });
      assert.doesNotMatch(main.textContent, /9912345/);
      assert.doesNotMatch(paths.join(" "), /9912345/);
      assert.doesNotMatch(incidentSentence(item), /9912345/);
      assert.doesNotMatch(locationText({ name, more: 0 }), /9912345/);
      assert.doesNotMatch(JSON.stringify(scalarRows({ [name]: 9912345 }, {})), /9912345/);
    }
  }),

  "unsupported Xid telemetry remains unknown alongside a reported ECC rise": onOpenPage(async page => {
    const run = "unknown-xid";
    const item = { rank: 0, step: 2, attempt: 1, kind: "hardware_errors", xid: [], ecc_uncorrected_at_start: 0, ecc_uncorrected: 3 };
    const not_checked = [{ check: "nvml", metric: "xid", kinds: ["hardware_errors"], step: 0, reason: "unsupported" }];
    page.serve(runAnswers(run, { incidents: [item], report: { run_id: run, judge_revision: 8, not_checked } }));
    const { main } = await page.open({ view: "incident", run, key: incidentKey(item) }, { polls: false });
    assert.match(main.querySelector(".family-detail").textContent, /Xid eventsUnavailable.*Uncorrected ECC3/);
  }),

  "a temporary summary outage revalidates an unchanged panel but a changed finding retires it": onOpenPage(async page => {
    const run = "counter-outage";
    const item = { rank: 0, step: 2, attempt: 1, kind: "allocator_retries", alloc_retries: 3, ooms: 0 };
    const answer = runAnswers(run, { incidents: [item], report: { run_id: run, judge_revision: 8 } });
    let busy = false;
    const paths = page.serve(path => busy && path.endsWith("/" + run) ? BUSY : answer(path));
    const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(item) }, { polls: false });
    const first = main.querySelector(".device-detail");
    assert.ok(first);
    busy = true;
    await shell.refresh();
    busy = false;
    await shell.refresh();
    assert.ok(main.querySelector(".device-detail") === first);
    assert.equal(paths.filter(path => path.endsWith("/report")).length, 2);
    item.alloc_retries = 4;
    await shell.refresh();
    assert.ok(main.querySelector(".device-detail") !== first);
  }),

  "returning from an evidence jump restores the detail link even when the navigation shares its destination": onOpenPage(async page => {
    const run = "jump-back";
    const item = { rank: 0, step: 2, attempt: 1, kind: "non_finite", training_loss: { name: "train/loss", value: "nan" } };
    const route = { view: "incident", run, key: incidentKey(item) };
    page.serve(runAnswers(run, { incidents: [item] }));
    const { main, shell } = await page.open(route, { polls: false });
    main.querySelector(".family-detail a").focus();
    await shell.show({ view: "curves", run });
    await shell.show(route);
    assert.ok(document.activeElement === main.querySelector(".family-detail a"));
  }),

  "stalled parameters keep optimizer ownership and classification separate from onset"() {
    const item = displayIncident({ kind: "stalled_weights", rank: 0, step: 7, parameters: ["a"],
      classed_at: { a: 8 }, optimizer: { state: "known", held_count: 0, not_held_count: 1 } });
    const detail = familyDetail(item, { runId: "weights" });
    const facts = Object.fromEntries(detail.facts);
    assert.equal(facts["Held by a stepping optimizer"], "0");
    assert.equal(facts["Classified at step"], "a · 8");
  },

  "an isolated ECC sample shows its value and step without suggesting a trend": onOpenPage(async page => {
    const run = "one-counter";
    const item = { rank: 0, step: 7, attempt: 1, kind: "hardware_errors", xid: [], ecc_uncorrected: 4, ecc_uncorrected_at_start: 3 };
    const answer = runAnswers(run, { incidents: [item] });
    page.serve(path => path.includes("/series?") ? { points: [[7, 4]], of: 1, downsampled: false } : answer(path));
    const { main } = await page.open({ view: "incident", run, key: incidentKey(item) }, { polls: false });
    assert.match(main.querySelector(".no-series").textContent, /step 7.*4/);
    assert.equal(main.querySelector(".chart").getAttribute("role"), "status");
  }),

  "a reported ECC increase remains visible when the selected range has no samples": onOpenPage(async page => {
    const run = "empty-range";
    const item = { rank: 0, step: 7, attempt: 1, kind: "hardware_errors", xid: [], ecc_uncorrected: 4, ecc_uncorrected_at_start: 3 };
    const answer = runAnswers(run, { incidents: [item] });
    const requests = page.serve(path => path.includes("/series?") ? { points: [], of: 0, downsampled: false } : answer(path));
    const { main } = await page.open({ view: "incident", run, key: incidentKey(item) }, { polls: false });
    assert.ok(requests.some(path => path.includes("name=ecc_uncorrected")));
    assert.match(main.querySelector(".family-detail").textContent, /Xid eventsNone listed.*Uncorrected ECC4/);
    assert.doesNotMatch(main.querySelector(".no-series").textContent, /capture did not record/);
    assert.equal(main.querySelector(".chart").getAttribute("role"), "status");
  }),

  "a selected later spike does not relabel the reported comparison or hide omitted named parameters"() {
    const parameters = ["a", "b", "c", "d"].map(name => ({ name, update_rms: 1, previous: 0 }));
    const detail = familyDetail(displayIncident({ kind: "update_spike", step: 7, spike_steps: [7, 9], rank: 0,
      change: 1, threshold: 0.8, parameters }), { runId: "updates" });
    assert.match(detail.heading, /step 7/);
    assert.equal(Object.fromEntries(detail.facts)["Change threshold"], "0.8");
    assert.match(detail.note, /3 of 4/);
  },

  "router history identifies the assignment denominator separately from token entropy"() {
    assert.match(heatmapTitle("gate"), /assignment.*gate/i);
  },

  "device and wait evidence distinguishes counters, events, observation scope and absent readings"() {
    examples([
      ["memory_growth", { first_step: 0, readings: 6, allocated_first: 64, allocated: 100 }, ["First flush step", "0"], "Allocated bytes"],
      ["memory_pressure", { reserved: 96, total: 100, fraction: 0.96 }, ["Reserved fraction", "0.96"], "Total bytes"],
      ["allocator_retries", { alloc_retries: 2, ooms: 0 }, ["Out-of-memory events", "0"], "Allocator retries"],
      ["hardware_errors", { xid: [79, 79], ecc_uncorrected: 0 }, ["Xid events", "79, 79"], "Uncorrected ECC"],
      ["gpu_throttled", { reasons: ["hw_thermal", "gpu_idle"], sm_clock_mhz: 0 }, ["Flags", "hw_thermal, gpu_idle"], "Power limit (W)"],
      ["input_starvation", { median_share: 0.4, baseline_share: 0.05, window: 20 }, ["Baseline share", "0.05"], "Median wait share"],
    ]);
    assert.doesNotMatch(seriesFor({ kind: "hardware_errors" }).none, /fired on Xid/);
  },

  "a rank 2 event leads without an ECC history or readings on another rank": onOpenPage(async page => {
    const run = "early-fault";
    const item = { rank: 2, kind: "hardware_errors", step: 0, attempt: 1, xid: [79] };
    const paths = page.serve(runAnswers(run, { incidents: [item], ranks: [0, 2], summary: { world_size: 3 } }));
    const { main } = await page.open({ view: "incident", run, key: incidentKey(item) }, { polls: false });
    const detail = main.querySelector(".family-detail");
    assert.match(detail.textContent, /Xid events79/);
    assert.equal(detail.querySelector("a").getAttribute("href"), "#/runs/early-fault/ranks/2");
    assert.equal(paths.some(path => path.includes("/series?")), false);
  }),

  "numerical details keep named comparisons, zeros and missing readings separate"() {
    examples([
      ["grad_spike", { grad_norm: 0, parameters: [{ name: "head.w", grad_norm: 2, baseline: 0.1, ratio: 20 }] },
        ["head.w", "2 · baseline 0.1 · ratio 20"], "Total norm"],
      ["update_spike", { update_rms: 10, change: 3.5, previous: 6.5, parameters: [{ name: "out", previous: 1, update_rms: 2 }] },
        ["out", "1 → 2"], "Change threshold"],
      ["stalled_weights", { weight_dtypes: { float32: 2 }, consecutive: 3 }, ["Trainable parameters by dtype", "float32 × 2"], "Consecutive checks"],
      ["frozen_weights_changed", { evidence: { w: { since: 0, positions_changed: 0, positions_compared: 64, norm_changed: true } } },
        ["w", "Step 0 · 0 of 64 positions changed · norm changed"], "Baseline step"],
      ["loss_scale_trouble", { consecutive_skips: 10, grad_scale: 0 }, ["Loss scale", "0"], "Consecutive skips"],
      ["non_finite", { gradients: ["out"], layers: ["head"] }, ["Layers", "head"], "Affected values"],
    ]);
  },

  "a loss-only occurrence opens its objective before the chart and links to optimizer context": onOpenPage(async page => {
    const run = "bad-objective";
    const item = { rank: 0, step: 2, attempt: 1, kind: "non_finite", training_loss: { name: "train/loss", value: "nan" } };
    item.training_loss.contributions = 2;
    item.step_skipped = false;
    const paths = page.serve(runAnswers(run, { incidents: [item] }));
    const { main } = await page.open({ view: "incident", run, key: incidentKey(item) }, { polls: false });
    const detail = main.querySelector(".family-detail");
    assert.ok(main.querySelector(".finding-proof details"));
    assert.match(detail.textContent, /train\/loss.*nan.*Contributions2.*Update skippedNo/);
    assert.equal(detail.querySelector("a").getAttribute("href"), "#/runs/bad-objective/curves");
    assert.equal(paths.some(path => path.includes("/series?")), false);
  }),
};
