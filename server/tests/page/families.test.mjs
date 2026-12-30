import assert from "node:assert/strict";
import { readersKept } from "../../ui/js/run-data.js";
import { openRoute } from "../../ui/js/dom.js";
import { familyDetail } from "../../ui/js/logic/families.js";
import { displayIncident } from "../../ui/js/logic/register.js";
import { incidentSentence, locationText, scalarRows, incidentKey, seriesFor, heatmapTitle } from "../../ui/js/logic.js";
import { atFixedClock } from "./fake-dom.mjs";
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

function comparison(run) {
  const duplicate = { step: 6, ranks: [0, 1], ranks_compared: [0, 1], duplicated_steps: 4 };
  const item = { kind: "duplicate_batches", ...duplicate };
  const made_with = { judge_revision: 9, activation_compare: 1, columns_not_read: 8, duplicate_window: 4096,
    numerical_settings: 2, batch_plan: 1, loss_weighting: 1, whole_norms: 1, drift_tolerance: 1e-6 };
  const replica = { v: 1, tolerance: 1e-6, made_with, covers: { 0: [1, 9], 1: [1, 9] }, training_parts: { 0: 1, 1: 1 } };
  const thresholds = { drift_tolerance: 1e-6 };
  const answers = runAnswers(run, { ranks: [0, 1], status: { ranks_compared: [0, 1], replica,
    duplicate_batches: duplicate, incidents: [item] }, report: { run_id: run, judge_revision: 9, training_parts: 1, thresholds } });
  function answer(path) {
    const response = answers(path);
    if (path.endsWith("/" + run)) for (const row of response.ranks) row.report.training_parts = 1;
    return response;
  }
  return { item, answer, thresholds, replica };
}

export const tests = {
  "a busy comparison keeps the last verified detail and obeys report retry advice between polls": onOpenPage(async page => {
    const run = "busy-duplicate";
    const prior = readersKept();
    const { item, answer } = comparison(run);
    const timers = page.hold();
    let reads = 0;
    globalThis.fetch = async path => {
      if (path.endsWith("/1/report") && ++reads === 2)
        return new Response(JSON.stringify(BUSY.body), { status: 503, headers: { "Retry-After": "25" } });
      return new Response(JSON.stringify(answer(path)));
    };
    const { main, shell } = await atFixedClock(1000000, () => page.open({ view: "incident", run, key: incidentKey(item) }));
    const first = main.querySelector(".family-values");
    assert.match(first.textContent, /Step 6/);
    assert.equal(timers.waits(), "5000");
    await atFixedClock(1005000, () => timers.fire());
    assert.ok(main.contains(first));
    assert.match(main.querySelector(".coverage-now").textContent, /last known/i);
    assert.match(main.querySelector(".read-trouble").textContent, /25 s/);
    assert.equal(timers.waits(), "25000");
    await atFixedClock(1010000, () => shell.refresh());
    assert.equal(reads, 2);
    assert.equal(timers.waits(), "20000");
    assert.ok(main.contains(first));
    await atFixedClock(1030000, () => timers.fire());
    assert.equal(reads, 3);
    assert.match(main.querySelector(".family-values").textContent, /Step 6/);
    assert.doesNotMatch(main.querySelector(".coverage-now").textContent, /last known/i);
    assert.equal(timers.waits(), "5000");
    shell.leave();
    assert.equal(timers.waits(), "");
    assert.equal(readersKept(), prior);
  }),

  "an unverified comparison cannot bring back a retired selection or cross a run switch": onOpenPage(async page => {
    const run = "retired-comparison";
    const { item, answer, replica } = comparison(run);
    const other = runAnswers("another-run", { incidents: [] });
    let busy = false;
    const started = Promise.withResolvers();
    const late = Promise.withResolvers();
    let hold = false;
    page.serve(path => {
      if (path.includes("/another-run")) return other(path);
      if (path.endsWith("/1/report")) {
        if (hold) {
          started.resolve();
          return late.promise;
        }
        if (busy) return BUSY;
      }
      return answer(path);
    });
    const route = { view: "incident", run, key: incidentKey(item) };
    const { main, shell } = await page.open(route, { polls: false });
    assert.ok(main.querySelector(".family-values"));
    replica.training_parts[1]++;
    busy = true;
    await shell.refresh();
    assert.ok(main.querySelector(".recovery-link"));
    replica.training_parts[1]--;
    await shell.refresh();
    assert.ok(!main.querySelector(".family-values"));
    assert.match(main.querySelector(".headline").textContent, /report|comparison/i);
    await shell.show({ view: "run", run: "another-run" });
    busy = false;
    await shell.show(route);
    assert.ok(main.querySelector(".family-values"));
    hold = true;
    const refresh = shell.refresh();
    await started.promise;
    await shell.show({ view: "run", run: "another-run" });
    late.resolve(BUSY);
    await refresh;
    assert.ok(!main.querySelector(".family-values"));
    assert.ok(main.querySelector(".read-trouble").hidden);
  }),

  "a partial probe names the participants in the headline and keeps exclusions in detail": onOpenPage(async page => {
    const run = "partial-probe";
    const group = [0, 1, 2];
    const key = { launch: "L1", step: 7, group };
    const hit = { ...key, kind: "replica_activation_mismatch", blocks: ["out"],
      numbers: { out: { 0: { std: 0.5 }, 1: { std: 0.75 } } } };
    const entry = { ...key, result: "differ", compared: [0, 1], missing: [2], can_raise: true,
      blocks_differ: ["out"], blocks_compared: 1, blocks_not_compared: { left: "dtype", right: "shape" } };
    const probe = { v: 2, steps: { count: 1 }, compared: { count: 1, can_raise: 1 },
      incidents: [hit], differ: { count: 1, entries: [entry] } };
    page.serve(runAnswers(run, { ranks: group, status: { replica: { probe, covers: { 0: [1, 9], 1: [1, 9], 2: [1, 9] } } } }));
    const { main } = await page.open({ view: "incident", run, key: incidentKey(hit) }, { polls: false });
    const headline = main.querySelector(".headline").textContent;
    assert.match(headline, /ranks 0, 1/);
    assert.doesNotMatch(headline, /0, 1, 2/);
    assert.equal(main.querySelectorAll(".affected-rank").length, 2);
    const facts = main.querySelector(".family-values").textContent;
    assert.match(facts, /Missing peers2/);
    assert.match(facts, /dtype/i);
    assert.match(facts, /shape/i);
  }),

  "a missing peer before the first observation has no step and a new attempt retires its selection": onOpenPage(async page => {
    const run = "missing-at-start";
    const item = { kind: "rank_silent", step: 0, ranks: [], missing_ranks: [1], assessment: "ranks_never_connected" };
    const peer = { rank: 0, state: "active", attempt: 8, last_step: null, attempt_without_steps: true };
    const status = { summary: "degraded", ranks: [peer], missing_ranks: [1], incidents: [item], world_size: 2 };
    page.serve(runAnswers(run, { status, attempt: 8, last: null, judged: null }));
    const { main, shell } = await page.open({ view: "incidents", run }, { polls: false });
    const link = main.querySelector(".detector-event");
    assert.doesNotMatch(link.textContent, /step 0/i);
    await shell.show(openRoute(link.getAttribute("href")));
    assert.match(main.querySelector(".family-values").textContent, /Never connected/);
    assert.doesNotMatch(main.querySelector(".headline").textContent, /step 0/i);
    assert.ok(!main.querySelector(".ribbon-holder"));
    peer.last_step = 0;
    peer.attempt_without_steps = false;
    await shell.refresh();
    assert.match(main.querySelector(".incident-meta").textContent, /Job step 0/);
    await shell.show({ view: "incidents", run });
    const dated = main.querySelector(".detector-event");
    assert.match(dated.textContent, /Job step 0/);
    assert.match(main.querySelector(".incident-row .steps").textContent, /Job step 0/);
    await shell.show(openRoute(dated.getAttribute("href")));
    peer.attempt++;
    await shell.refresh();
    assert.ok(main.querySelector(".recovery-link"));
  }),

  "a refreshed duplicate and a return to its detail cannot switch the affected pair": onOpenPage(async page => {
    const run = "duplicate-scope";
    const ranks = [0, 1, 2, 3];
    const item = { kind: "duplicate_batches", step: 6, ranks: [0, 1], ranks_compared: ranks, duplicated_steps: 1 };
    page.serve(runAnswers(run, { ranks, status: { ranks_compared: ranks, duplicate_batches: item, incidents: [item] } }));
    const route = { view: "incident", run, key: incidentKey(item) };
    const { main, shell } = await page.open(route, { polls: false });
    assert.match(main.querySelector(".family-values").textContent, /Step 6.*0, 1/);
    item.duplicated_steps = 2;
    await shell.refresh();
    assert.ok(main.querySelector(".family-values"));
    item.ranks = [2, 3];
    await shell.refresh();
    assert.ok(main.querySelector(".recovery-link"));
    await shell.show({ view: "incidents", run });
    assert.match(main.querySelector(".detector-event").textContent, /2, 3/);
    await shell.show(route);
    assert.ok(main.querySelector(".recovery-link"));
  }),

  "a direct comparison rechecks changed report settings even while both rank summaries stay equal": onOpenPage(async page => {
    const run = "duplicate-settings";
    const { item, answer, thresholds } = comparison(run);
    page.serve(answer);
    const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(item) }, { polls: false });
    assert.match(main.querySelector(".family-values").textContent, /Step 6/);
    thresholds.drift_tolerance = 0.01;
    await shell.refresh();
    assert.ok(!main.querySelector(".family-values"));
    assert.ok(main.querySelector(".recovery-link"));
    thresholds.drift_tolerance = 1e-6;
    await shell.refresh();
    assert.match(main.querySelector(".family-values").textContent, /Step 6/);
  }),

  "a matched group finding never borrows a scalar from the first peer": onOpenPage(async page => {
    const run = "group-duplicate";
    const duplicate = { step: 6, ranks: [0, 1], ranks_compared: [0, 1], duplicated_steps: 4 };
    const item = { kind: "duplicate_batches", ...duplicate };
    const paths = page.serve(runAnswers(run, { ranks: [0, 1],
      status: { ranks_compared: [0, 1], duplicate_batches: duplicate, incidents: [item] } }));
    const { main } = await page.open({ view: "incident", run, key: incidentKey(item) }, { polls: false });
    assert.match(main.querySelector(".family-values").textContent, /Step 6.*0, 1/);
    assert.ok(!paths.some(path => path.includes("columns=scalars")));
    assert.ok(!main.querySelector(".at-step"));
  }),

  "the watchdog link keeps its exact episode and refreshes inactivity without losing rank navigation": onOpenPage(async page => {
    const run = "stall-episode";
    const peer = { rank: 0, state: "silent", attempt: 5, last_step: 2, seconds_since_progress: 18,
      silence_threshold_seconds: 12, critical_after_seconds: 90, severity: "warning" };
    const item = { kind: "job_stalled", class: "observation", step: 2, assessment: "suspected_hang",
      ranks: [peer], severity: "warning", written_at_ms: Date.now() };
    const answers = runAnswers(run, { state: "stalled", attempt: 5, last: 2,
      status: { ranks: [peer], incidents: [item], written_at_ms: item.written_at_ms } });
    let busy = false;
    const paths = page.serve(path => busy ? BUSY : answers(path));
    const { main, shell } = await page.open({ view: "incidents", run }, { polls: false });
    const destination = openRoute(main.querySelector(".detector-event").getAttribute("href"));
    assert.equal(destination.key, incidentKey(item));
    await shell.show(destination);
    assert.ok(!paths.some(path => path.includes("columns=scalars")));
    assert.ok(!main.querySelector(".at-step"));
    const link = main.querySelector(".detector-ranks");
    link.focus();
    assert.match(main.querySelector(".family-values").textContent, /18 s/);
    peer.seconds_since_progress = 23;
    await shell.refresh();
    assert.match(main.querySelector(".family-values").textContent, /23 s/);
    assert.ok(main.contains(link) && document.activeElement === link);
    busy = true;
    await shell.refresh();
    assert.match(main.querySelector(".family-values").textContent, /Last known.*23 s/i);
  }),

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
