// The run view's Setup part, from the run's manifest alone; and the thresholds the ranks' reports were judged under, said on
// the run view where they differ.

import { readFileSync } from "node:fs";

import { atFixedClock } from "./fake-dom.mjs";
import { BUSY, NONE, onOpenPage, runAnswers } from "./open-page.mjs";
import * as L from "../../ui/js/logic.js";

function equal(actual, expected, what) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    throw new Error((what ? what + ": " : "") + "got " + JSON.stringify(actual) + ", wanted " + JSON.stringify(expected));
  }
}

function check(ok, what) {
  if (!ok) throw new Error(what);
}

const OTHER_LEAD = "No rank has a current report from the judge (the ranks' reports were not judged under the same thresholds), so nothing here says whether the run is healthy.";

// A finished run stored and judged through step 12 on each of `ranks`, whose reports lay `report(rank)` over the stand-in's.
function thresholdRun(run, report, ranks = [0, 1]) {
  const answers = runAnswers(run, { state: "finished", ranks, last: 12, judged: 12, report });
  return (path) => {
    const answer = answers(path);
    if (path.endsWith("/" + run)) {
      for (const row of answer.ranks) {
        row.report.threshold_group = ranks.find((rank) => report(rank).thresholds.grad_spike === report(row.rank).thresholds.grad_spike);
      }
    }
    return answer;
  };
}

// What the run view says of how far the run is judged, part by part.
function runViewSays(main) {
  const all = (selector) => Array.from(main.querySelectorAll(selector), (node) => node.textContent);
  const facts = all(".facts dt");
  const incidents = [...main.querySelectorAll("section")].find(part => part.getAttribute("aria-labelledby") === "incidents-head");
  return {
    verdict: all(".verdict").join(" | "),
    caption: all(".ribbon-caption").join(" | "),
    dashed: main.querySelector(".ribbon").getAttribute("aria-label").includes("dashed outline over steps 0 to 12"),
    incidents: incidents.querySelector("p").textContent,
    thresholds: all(".thresholds").join(" | "),
    legend: all(".checked-legend span").filter((text) => text).join(" | "),
    bar: main.querySelector(".checked-bar").getAttribute("aria-label"),
    headings: all(".checked-lists h3"),
    kinds: all(".checked-lists li.code"),
    judged: all(".facts dd")[facts.indexOf("Judged through")],
  };
}

function saysNoneOf(main) {
  const said = [main.textContent, ...Array.from(main.querySelectorAll("[aria-label]"), (node) => node.getAttribute("aria-label"))].join("\n").toLowerCase();
  for (const words of ["up to date", "every stored step judged", "checked and clear", "nothing fired"]) check(!said.includes(words), "the run view says " + words + ": " + said);
}

// What the server served as the manifest of a plain loop of two layers on the CPU, started twice under one run ID by the
// suite's real-server harness (GET /v1/runs/{id}): the second start's facts, the first start's creation time.
const SERVED = {"capture": {"auto_step": true, "data_wait": false, "every": 1, "frozen_check": false, "grads": 1, "layers": "blocks", "mode": "full", "pinned_flush_requested": "default", "pinned_flush_resolved": false, "probe": false, "probe_every": 1000, "reader_matches": {}, "reader_overrides": [], "replica": false, "replica_every": 50, "system": false, "token_entropy": false, "updates": false, "weights": 50}, "config": {"lr": 0.02}, "created_at": "2026-12-25T10:26:28Z", "group": null, "hardware": {"accelerator": {"not_read": "the model is on cpu, and accelerators are read only for the device the model is on"}, "cpu_count": {"source": "os.cpu_count()", "value": 8}, "device_count": {"not_read": "the model is on cpu, and accelerators are read only for the device the model is on"}, "device_type": {"value": "cpu"}, "machine": {"source": "platform.machine()", "value": "arm64"}, "memory_per_device_bytes": {"not_read": "the model is on cpu, and accelerators are read only for the device the model is on"}, "platform": {"source": "platform.system(), platform.release()", "value": "Darwin 27.3.0"}, "read_at": "init", "runtime_version": {"not_read": "the model is on cpu, and accelerators are read only for the device the model is on"}}, "name": "plain-setup", "numerical_settings": {"origin": "74a2c69191d0709262152ce1c9d833f4", "origin_start": 2, "read_at": "init", "read_at_utc": "2026-12-25T10:26:28Z", "settings": {"os.environ.get('CUBLAS_WORKSPACE_CONFIG')": {"value": null}, "os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')": {"value": null}, "torch.are_deterministic_algorithms_enabled()": {"value": false}, "torch.backends.cuda.matmul.allow_tf32": {"value": false}, "torch.backends.cuda.matmul.fp32_precision": {"value": "none"}, "torch.backends.cudnn.allow_tf32": {"value": true}, "torch.backends.cudnn.benchmark": {"value": false}, "torch.backends.cudnn.deterministic": {"value": false}, "torch.is_deterministic_algorithms_warn_only_enabled()": {"value": false}, "torch.utils.deterministic.fill_uninitialized_memory": {"value": true}}, "starts": 2}, "pinned_flush": false, "project": "demo", "python_version": "3.12.3", "readers": {"attention": [], "checkpoint": ["huggingface", "accelerate", "lightning", "peft", "torchdata"], "dataset": ["huggingface"], "gradient": ["megatron"], "router": [], "update": []}, "role": "trainer", "run_id": "plain-setup", "run_id_source": "explicit", "schema_version": 1, "sdk_version": "0.1.0", "tags": [], "torch_version": "2.15.0", "world_size": 1};

export const tests = {
  "the setup of a run is said from its manifest in a fixed order, dated in UTC, its labels left out and past 40 lines folded"() {
    const setup = L.setupView(SERVED, null, 0);
    const all = [...setup.shown, ...setup.folded];
    equal(setup.heading, "Setup");
    equal(all[0], "As the run's manifest gives it (the run started at 2026-12-25 10:26:28 UTC; the numerical settings shown were first read at 2026-12-25 10:26:28 UTC):");
    equal(all.slice(1, 4), ["sdk_version: 0.1.0", "python_version: 3.12.3", "torch_version: 2.15.0"], "versions first");
    check(all.includes("capture.reader_matches: none") && all.includes("capture.mode: full"), "capture said by dotted names");
    check(all.includes("numerical_settings.settings.torch.backends.cudnn.allow_tf32.value: true"), "a setting said by its dotted name");
    check(all.includes("hardware.accelerator.not_read: the model is on cpu, and accelerators are read only for the device the model is on"), "a fact not read");
    check(all.includes("readers.checkpoint: huggingface, accelerate, lightning, peft, torchdata"), "a list");
    // capture 19 lines, numerical settings 15, hardware 12, readers 6: with the date, the versions, run_id_source and what is
    // not recorded, 58 lines, 40 shown.
    equal([all.length, setup.shown.length, setup.more], [58, 40, "18 more lines"], "folded");
    equal(all.slice(-2), ["run_id_source: explicit", "Not recorded: versions, distributed, git."]);
    check(!all.some((line) => /^(project|name|group|role|tags|config)\b/.test(line)), "a label said as setup");
  },

  "a withheld value, a fact not recorded, earlier starts and a run with no manifest are each said so"() {
    const earlier = { sdk_version: "0.0.9", torch_version: "2.15.0", python_version: "3.12.3", world_size: 1, pinned_flush: false, hardware: SERVED.hardware };
    const planted = { ...SERVED, git: { commit: "abc123", remote: "<redacted:credential>" }, earlier_attempts: [
      { created_at: "2026-12-24T08:00:00Z", ...earlier },
      { ...earlier, sdk_version: "0.1.0", hardware: { ...SERVED.hardware, cpu_count: { source: "os.cpu_count()", value: 4 } } },
    ] };
    delete planted.readers;
    const all = (manifest) => { const setup = L.setupView(manifest, null, 0); return [...setup.shown, ...setup.folded]; };
    const lines = all(planted);
    check(lines.includes("git.remote: withheld when it was recorded (a credential)"), "the withheld value: " + lines.filter((line) => line.startsWith("git")));
    equal(lines.slice(-3), ["Not recorded: versions, distributed, readers.",
      "An earlier start had sdk_version 0.0.9 then 0.1.0.",
      "An earlier start had hardware."], "absent and earlier starts");
    equal(all(null), ["The server holds no manifest of this run, so how it was set up is not known."], "none");
    equal(all({}), ["The server holds no manifest of this run, so how it was set up is not known."], "empty");
    equal(L.setupView(SERVED, { lastGood: 1000 }, 31000).shown[1], "Last known, read 30 s ago: sdk_version: 0.1.0", "last known");
  },

  "after a restart the setup says when the run first started, claims no time for the setup shown and none for an earlier start"() {
    // A start with 2 ranks at 08:00 UTC, then one with 4: the manifest keeps the first start's created_at, and the entry
    // of the earlier start holds its facts and no time (as the SDK's and the server's merges write it).
    const facts = { sdk_version: "0.1.0", torch_version: "2.15.0", python_version: "3.12.3", pinned_flush: false, hardware: SERVED.hardware };
    const restarted = { ...SERVED, ...facts, created_at: "2026-12-25T08:00:00Z", world_size: 4, earlier_attempts: [{ ...facts, world_size: 2 }] };
    delete restarted.numerical_settings;
    const lines = L.setupView(restarted, null, 0);
    const all = [...lines.shown, ...lines.folded];
    equal(all[0], "As the run's manifest gives it (the run first started at 2026-12-25 08:00:00 UTC):");
    equal(all[all.length - 1], "An earlier start had world_size 2 then 4.");
    check(!all.some((line) => /written at|time not recorded/.test(line)), "a time claimed: " + all.filter((line) => /written|not recorded/.test(line)).join(" | "));
  },

  "one start, three starts and no creation time are each dated by what the manifest gives and nothing more"() {
    const first = (manifest) => L.setupView(manifest, null, 0).shown[0];
    const all = (manifest) => { const setup = L.setupView(manifest, null, 0); return [...setup.shown, ...setup.folded]; };
    equal(first(SERVED), "As the run's manifest gives it (the run started at 2026-12-25 10:26:28 UTC; the numerical settings shown were first read at 2026-12-25 10:26:28 UTC):", "one start");
    const facts = { sdk_version: "0.1.0", torch_version: "2.15.0", python_version: "3.12.3", pinned_flush: false, hardware: SERVED.hardware };
    const three = { ...SERVED, ...facts, world_size: 4, earlier_attempts: [{ ...facts, world_size: 2 }, { ...facts, attempt: 2, world_size: 3 }] };
    equal(first(three), "As the run's manifest gives it (the run first started at 2026-12-25 10:26:28 UTC; the numerical settings shown were first read at 2026-12-25 10:26:28 UTC):", "three starts");
    equal(all(three).slice(-2), ["An earlier start had world_size 2 then 4.", "An earlier start, attempt 2, had world_size 3 then 4."], "the earlier starts");
    const undated = { ...SERVED };
    delete undated.created_at;
    equal(first(undated), "As the run's manifest gives it (the numerical settings shown were first read at 2026-12-25 10:26:28 UTC):", "no created_at");
    delete undated.numerical_settings;
    equal(first(undated), "As the run's manifest gives it:", "no time at all");
    check(!all(undated).some((line) => /started|written at|not recorded:? (at|a time)|time not recorded/.test(line)), "a time said of nothing: " + all(undated).join(" | "));
  },

  "the run view draws the setup as text, also run text that holds markup, and says it as last known after a failed read": onOpenPage(async (page) => {
    const hostile = { ...SERVED, run_id: "setup-run", sdk_version: "<img src=x onerror=alert(1)>" };
    const answers = runAnswers("setup-run", { state: "active", summary: { manifest: hostile } });
    let refuse = false;
    page.serve((path) => (refuse && path === "./v1/runs/setup-run" ? BUSY : answers(path)));
    const clock = page.hold();
    let opened = null;
    await atFixedClock(Date.UTC(2026, 11, 25, 11, 0, 0), async () => { opened = await page.open({ view: "run", run: "setup-run" }); });
    const { main, text } = opened;
    check(text(".setup h2").startsWith("Setup"), "no Setup part: " + text(".setup"));
    check(text(".setup").includes("sdk_version: <img src=x onerror=alert(1)>"), "the run text is not said as written");
    equal(main.querySelectorAll(".setup img").length, 0, "markup made from run text");
    equal(main.querySelectorAll(".setup details li").length, 18, "the folded lines");
    refuse = true;
    await atFixedClock(Date.UTC(2026, 11, 25, 11, 0, 30), async () => {
      await clock.fire();
      await page.until(() => text(".setup li").startsWith("Last known, read 30 s ago: "), () => "the setup after a failed read: " + text(".setup li"));
    });
  }),

  "the run view says thresholds that differ between ranks and a report judged under other thresholds than the first read": onOpenPage(async (page) => {
    // The judge's next reports, through step 12, list grad_spike 9 for rank 0.
    const judgedAt = (last, grad) => runAnswers("threshold-run", { state: "active", ranks: [0, 1], last, judged: last,
      report: (rank) => ({ thresholds: { spike_sustain: 3, grad_spike: rank === 1 ? 8 : grad, loss_spike: 4 } }) });
    let answers = judgedAt(9, 6);
    page.serve((path) => answers(path));
    const clock = page.hold();
    const { text } = await page.open({ view: "run", run: "threshold-run" });
    await page.until(() => text(".thresholds").includes("not judged under the same thresholds"), () => "no line for the ranks' thresholds: " + text("main"));
    equal(text(".thresholds"), "The ranks' reports were not judged under the same thresholds: rank 0 lists grad_spike 6; rank 1 lists grad_spike 8.");
    answers = judgedAt(12, 9);
    await clock.fire();
    await page.until(() => text(".thresholds").includes("other thresholds than its first report"), () => "no line for the change: " + text(".thresholds"));
    check(text(".thresholds").includes("grad_spike 6 then 9. Findings made under the two are not the same judgment."), text(".thresholds"));
  }),

  "reports judged under thresholds that differ are not current on the run view, which says the threshold line is why the run is not judged whole": onOpenPage(async (page) => {
    // Two ranks, both reports of the status's attempt through the stored step, as the SDK's readers find none of them current.
    page.serve(thresholdRun("differ-two", (rank) => ({ thresholds: { spike_sustain: 3, grad_spike: rank === 1 ? 8 : 6, loss_spike: 4 } })));
    const { main, text } = await page.open({ view: "run", run: "differ-two" });
    await page.until(() => text(".verdict").startsWith("No rank"), () => "the run view after the reports were read: " + text(".verdict"));
    equal(runViewSays(main), {
      verdict: OTHER_LEAD,
      caption: "No step is judged for every rank: the ranks' reports were not judged under the same thresholds (the dashed outline).",
      dashed: true,
      incidents: "No current judge report is available.",
      thresholds: "The ranks' reports were not judged under the same thresholds: rank 0 lists grad_spike 6; rank 1 lists grad_spike 8.",
      legend: "0 fired | 2 not judged whole: the ranks' reports were not judged under the same thresholds | 0 not checked",
      bar: "0 fired, 2 not judged whole: the ranks' reports were not judged under the same thresholds, 0 not checked",
      headings: ["Fired", "Not judged whole: the ranks' reports were not judged under the same thresholds", "Not checked"],
      kinds: ["grad_spike", "non_finite"],
      judged: "not judged: no rank has a current report",
    });
    saysNoneOf(main);
  }),

  "of three ranks two of which were judged under the same thresholds, none has a current report on the run view, as the SDK's readers hold": onOpenPage(async (page) => {
    page.serve(thresholdRun("differ-three", (rank) => ({ thresholds: { spike_sustain: 3, grad_spike: rank === 2 ? 8 : 6, loss_spike: 4 } }), [0, 1, 2]));
    const { main, text } = await page.open({ view: "run", run: "differ-three" });
    await page.until(() => text(".verdict").startsWith("No rank"), () => "the run view after the reports were read: " + text(".verdict"));
    const said = runViewSays(main);
    equal([said.verdict, said.thresholds, said.judged], [OTHER_LEAD,
      "The ranks' reports were not judged under the same thresholds: ranks 0, 1 list grad_spike 6; rank 2 lists grad_spike 8.",
      "not judged: no rank has a current report"]);
    saysNoneOf(main);
  }),

  "a run whose reports agree or are not all written yet reads on the run view as before": onOpenPage(async (page) => {
    const whole = {
      verdict: "Nothing fired in 2 kinds checked over steps 0 to 12.", caption: "Every stored step judged.", dashed: false, incidents: "None in the steps judged.", thresholds: "",
      legend: "0 fired | 2 checked and clear | 0 not checked", bar: "0 fired, 2 checked and clear, 0 not checked",
      headings: ["Fired", "Checked and clear", "Not checked"], kinds: ["grad_spike", "non_finite"], judged: "step 12, up to date",
    };
    for (const [run, report, wanted] of [
      ["thresholds-agree", () => ({ thresholds: { spike_sustain: 3, grad_spike: 6, loss_spike: 4 } }), whole],
      ["thresholds-agree-in-another-order", (rank) => ({ thresholds: rank ? { loss_spike: 4, grad_spike: 6.0, spike_sustain: 3 } : { spike_sustain: 3, grad_spike: 6, loss_spike: 4 } }), whole],
    ]) {
      page.serve(thresholdRun(run, report));
      const { main, text } = await page.open({ view: "run", run });
      await page.until(() => text(".checked-legend") && !main.querySelector(".reports-read"), () => run + ": the reports were not read: " + text("main"));
      equal(runViewSays(main), wanted, run);
    }
    // Rank 1 has no report yet: rank 0's is the only one read, and nothing is compared.
    const answers = thresholdRun("one-unwritten", (rank) => ({ thresholds: { spike_sustain: 3, grad_spike: rank === 1 ? 8 : 6 } }));
    page.serve((path) => {
      if (path.endsWith("/ranks/1/report")) return NONE;
      const body = answers(path);
      return Array.isArray(body.ranks) && !path.endsWith("/status") ? { ...body, ranks: body.ranks.map((rank) => (rank.rank === 1 ? { ...rank, report: null } : rank)) } : body;
    });
    const { main, text } = await page.open({ view: "run", run: "one-unwritten" });
    await page.until(() => text(".checked-legend") && !main.querySelector(".reports-read"), () => "one unwritten: the reports were not read: " + text("main"));
    equal(runViewSays(main), {
      verdict: "1 of 2 ranks has no current report from the judge (rank 1), so nothing here says whether the run is healthy.",
      caption: "No step is judged for every rank: rank 1 has no current report (the dashed outline).", dashed: true, incidents: "None in the steps judged.", thresholds: "",
      legend: "0 fired | 2 checked and clear on 1 of 2 ranks' reports; rank 1 has no current report | 0 not checked",
      bar: "0 fired, 2 checked and clear on 1 of 2 ranks' reports; rank 1 has no current report, 0 not checked",
      headings: ["Fired", "Checked and clear on 1 of 2 ranks' reports; rank 1 has no current report", "Not checked"], kinds: ["grad_spike", "non_finite"],
      judged: "no step for every rank: rank 1 has no current report",
    }, "one unwritten");
  }),

  "the run view compares the thresholds of the reports that reach their rank's stored step, and marks every rank then, as the SDK's readers do"() {
    const listing = (grad) => ({ spike_sustain: 3, grad_spike: grad, loss_spike: 4 });
    // Ranks as the run view joins them, each stored through step 12 of attempt 1; `judged` gives each rank's report's last step, or null for none.
    const ranksOf = (judged, entry = () => ({})) => L.joinRanks(judged.map((last, rank) => ({ rank, attempt: 1, state: "finished", last_step: 12,
      report: last === null ? null : { attempt: 1, last_step: last, threshold_group: 0 } })), { ranks: judged.map((_, rank) => ({ rank, attempt: 1, state: "finished", last_step: 12, ...entry(rank) })) });
    const read = (grads, lasts = []) => grads.map((grad, rank) => (grad === undefined ? null : { rank, attempt: 1, last_step: lasts[rank] ?? 12, thresholds: grad === null ? undefined : listing(grad) }))
      .filter(Boolean);
    const current = (ranks) => ranks.filter(L.hasCurrentReport).map((rank) => rank.rank);
    // Two that differ, and three of which two agree: no rank is current, a group that agrees with itself as well.
    for (const grads of [[6, 8], [6, 6, 8], [8, 6, 6]]) {
      const ranks = ranksOf(grads.map(() => 12));
      const judged = L.judgedRanks(ranks, read(grads));
      equal(current(judged), [], "differ " + grads);
      equal(current(ranks), grads.map((_, rank) => rank), "the ranks given are left as they were " + grads);
      equal(L.judgedThrough(judged, 12, 0), null, "judged through, " + grads);
    }
    // A rank with no report beside two that differ stays a rank with no report; the others lose theirs.
    const unwritten = L.judgedRanks(ranksOf([12, 12, null]), read([6, 8]));
    equal([current(unwritten), L.unreportedRanks(unwritten), L.earlierReports(unwritten)], [[], [0, 1, 2], [0, 1]], "one unwritten beside two that differ");
    // Reports the SDK does not compare either, and reports that agree: the very ranks given, so the view reads as before.
    const same = [
      ["agree", ranksOf([12, 12]), read([6, 6])],
      ["one report", ranksOf([12, null]), read([6])],
      ["rank 1's report is behind the stored step", ranksOf([12, 10]), read([6, 8], [12, 10])],
      ["rank 1's report read is an earlier one than the summary names", ranksOf([12, 12]), read([6, 8], [12, 10])],
      ["rank 1's capture stopped", ranksOf([12, 12], (rank) => (rank === 1 ? { capture_stopped: { step: 12 } } : {})), read([6, 8])],
      ["rank 1's report is of an earlier attempt", ranksOf([12, 12], (rank) => (rank === 1 ? { attempt: 2 } : {})), read([6, 8])],
      ["thresholds verified by the summary before the full reports arrive", ranksOf([12, 12]), []],
    ];
    const noProof = ranksOf([12, 12]);
    for (const rank of noProof) delete rank.report.threshold_group;
    equal(current(L.judgedRanks(noProof, [])), []);
    equal(current(L.judgedRanks(noProof, read([6, 6]))), [0, 1]);
    for (const [what, ranks, reports] of same) check(L.judgedRanks(ranks, reports) === ranks, what + ": the ranks were changed");
    equal(current(L.judgedRanks(ranksOf([12, 12]), read([null, null]))), [], "none listed");
    equal(current(L.judgedRanks(ranksOf([12, 12]), read([null, 6]))), [1], "none listed beside some");
  },

  "settings read at a first start, changed at a second and back at a third are said as first read at the first start"() {
    // The third start's block, as the SDK merges it: A read at its own start, and the earlier starts it keeps, A at the first and B at the second.
    const a = SERVED.numerical_settings.settings;
    const b = { ...a, "torch.backends.cudnn.benchmark": { value: true } };
    const block = (settings, read_at_utc, extra = {}) => ({ ...SERVED.numerical_settings, settings, read_at_utc, starts: 1, ...extra });
    const first = (numerical_settings) => L.setupView({ ...SERVED, numerical_settings }, null, 0).shown[0];
    const lead = (read) => "As the run's manifest gives it (the run started at 2026-12-25 10:26:28 UTC; the numerical settings shown were first read at " + read + "):";
    const earlier = [{ read_at_utc: "2026-12-25T08:00:00Z", starts: 1, settings: a }, { read_at_utc: "2026-12-25T09:00:00Z", starts: 1, settings: b }];
    equal(first(block(a, "2026-12-25T10:00:00Z", { earlier_starts: earlier })), lead("2026-12-25 08:00:00 UTC"), "A, B, A");
    equal(first(block(b, "2026-12-25T10:00:00Z", { earlier_starts: [earlier[0]] })), lead("2026-12-25 10:00:00 UTC"), "A, B: B first read at its own start");
    // A setting the SDK does not compare (its source) differs: the same settings. One not read at the first start: other settings.
    const sourced = Object.fromEntries(Object.entries(a).map(([name, entry]) => [name, { ...entry, source: "read again" }]));
    equal(first(block(sourced, "2026-12-25T10:00:00Z", { earlier_starts: earlier })), lead("2026-12-25 08:00:00 UTC"), "compared as the SDK compares");
    const unread = { ...a, "torch.backends.cudnn.benchmark": { not_read: "no cudnn" } };
    equal(first(block(a, "2026-12-25T10:00:00Z", { earlier_starts: [{ read_at_utc: "2026-12-25T08:00:00Z", starts: 1, settings: unread }] })),
      lead("2026-12-25 10:00:00 UTC"), "a setting not read is not the same");
    equal(first(block(a, "2026-12-25T10:00:00Z", { earlier_starts: [{ read_at_utc: "2026-12-25T08:00:00Z", starts: 1, settings: a, not_read: "no torch" }] })), lead("2026-12-25 10:00:00 UTC"), "a block not read is not the same");
    equal(L.setupView(SERVED, null, 0).shown[0], lead("2026-12-25 10:26:28 UTC"), "one start as before");
  },

  "a value of the run's manifest or of a report's thresholds is shown with its control and direction characters made visible"() {
    const setup = L.setupView({ ...SERVED, git: { branch: "main\u202Etxt.exe", commit: "abc\nNot recorded: everything." } }, null, 0);
    const all = [...setup.shown, ...setup.folded];
    check(all.includes("git.branch: main\\u202etxt.exe"), "a direction mark made visible: " + all.filter((line) => line.startsWith("git")));
    check(all.includes("git.commit: abc\\nNot recorded: everything."), "a line break made visible");
    check(!all.some((line) => /[\n\u202E]/.test(line)), "no raw control or direction character");
    const lines = L.thresholdLines({ reports: [{ rank: 0, thresholds: { "grad\u202Espike": 6 } }, { rank: 1, thresholds: { spike_sustain: 3, grad_spike: "6\n" } }], first: new Map(), stale: null, now: 0 });
    check(lines.length === 1 && lines[0].includes("grad\\u202espike 6") && !/[\n\u202E]/.test(lines[0]), "thresholds: " + JSON.stringify(lines));
    const css = readFileSync(new URL("../../ui/app.css", import.meta.url), "utf8");
    check(/\.setup-lines, \.thresholds \{ overflow-wrap: anywhere; \}/.test(css), "a long word of the run wraps in the setup and threshold lines");
    check(!/\.attempt\b[^{}]*\{[^}]*nowrap/.test(css), "an attempt's start in UTC wraps in its cell");
  },
};
