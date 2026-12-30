import { displayIncident, findingProof } from "../../ui/js/logic/register.js";
import assert from "node:assert/strict";
import { findIncident, incidentKey, mergeIncidents } from "../../ui/js/logic.js";
import { onOpenPage, runAnswers } from "./open-page.mjs";

function button(main, id) {
  return Array.from(main.querySelectorAll("button")).find(item => item.getAttribute("id") === id);
}

function spikes(page, run, kind = "grad_spike") {
  const incident = { rank: 0, kind, step: 190, attempt: 1, spike_steps: [190, 286], spike_count: 2 };
  if (kind === "grad_spike") incident.grad_norm = 14.7;
  const reply = runAnswers(run, { attempt: 2, last: 320, incidents: [incident], report: { run_id: run, judge_revision: 8 } });
  page.serve(path => {
    if (path.includes("/rows?") && path.includes("from_step=")) {
      const step = Number(new URL(path, "http://localhost").searchParams.get("from_step"));
      return { stored_through: { attempt: 2, step: 320 },
        rows: [{ run_id: run, rank: 0, attempt: step === 190 ? 1 : 2, step, grad_norm: 12 }] };
    }
    return reply(path);
  });
  return { incident, route: { view: "incident", run, key: incidentKey(incident) } };
}

function markedReport(run, listed, incidents) {
  const answer = runAnswers(run, { incidents: listed, report: { run_id: run, judge_revision: 9, training_parts: 1, incidents } });
  return path => {
    const body = answer(path);
    if (path.endsWith("/" + run)) body.ranks[0].report.training_parts = 1;
    if (path.endsWith("/status")) body.replica.training_parts = { 0: 1 };
    return body;
  };
}

export const tests = {
  "a retained parent cannot move a removed spike onto another step on refresh or Back": onOpenPage(async page => {
    for (const back of [false, true]) {
      const run = "spike-rejudge-" + back;
      const { incident, route } = spikes(page, run);
      const { main, shell } = await page.open(route, { polls: false });
      await button(main, "spike-286").listeners.click[0]();
      await new Promise(setImmediate);
      const read = shell.shown().ctx.inspect.current().pin;
      assert.deepEqual(read.sample, { attempt: "2", step: "286" });
      if (back) await shell.show({ view: "ranks", run });
      if (!back) button(main, "spike-286").focus();
      incident.spike_steps = [190, 300];
      if (back) await shell.show(route);
      else await shell.refresh();
      if (!back) assert.equal(document.activeElement === main.querySelector(".spike-steps"), true, "removed occurrence retains group focus");
      const kept = shell.shown().ctx.inspect.current().pin;
      assert.equal(kept.at, read.at);
      assert.equal(kept.sample.step, "286");
      assert.equal(kept.stale, true);
      assert.match(main.querySelector(".inspection-state").textContent, /unavailable.*286.*Read/i);
      assert.equal(main.querySelector(".inspection-state a").getAttribute("href"), "#/runs/" + run + "/incidents");
      assert.equal(button(main, "spike-300").getAttribute("aria-pressed"), "false");
    }
  }),

  "next and previous use listed updates and resolved attempts with both end states": onOpenPage(async page => {
    for (const kind of ["grad_spike", "update_spike"]) {
      const { route } = spikes(page, "jump-" + kind, kind);
      const { main, shell } = await page.open(route, { polls: false });
      const pin = () => shell.shown().ctx.inspect.current().pin;
      const prev = button(main, "previous-spike"), next = button(main, "next-spike");
      if (kind === "grad_spike") assert.match(main.querySelector(".finding-proof table").textContent, /Gradient norm14.7/);
      assert.equal(prev.disabled, true);
      await next.listeners.click[0]();
      assert.deepEqual(pin().sample, { attempt: "2", step: "286" });
      assert.match(main.querySelector(".incident-meta").textContent, /Judge revision 8/);
      assert.match(main.querySelector(".finding-proof caption").textContent, /190/);
      assert.equal(next.disabled, true);
      assert.equal(prev.disabled, false);
      prev.focus();
      shell.shown().ctx.inspect.choose("invalidate");
      assert.ok(document.activeElement === main.querySelector(".spike-steps"), "disabled Previous leaves focus in the group");
      await next.listeners.click[0]();
      await prev.listeners.click[0]();
      assert.deepEqual(pin().sample, { attempt: "1", step: "190" });
      assert.equal(prev.disabled, true);
      assert.equal(next.disabled, false);
      shell.shown().ctx.inspect.choose("pin", { run: route.run, rank: 0, occurrence: "other",
        sample: { attempt: "1", step: "190" }, at: 10 });
      assert.equal(button(main, "spike-190").getAttribute("aria-pressed"), "false");
    }
  }),

  "when a finding disappears the recovery link takes focus only from the retired detail": onOpenPage(async page => {
    for (const away of [false, true]) {
      const run = "removed-focus-" + away;
      const { route } = spikes(page, run);
      const { main, shell } = await page.open(route, { polls: false });
      const setup = button(main, "setup");
      (away ? setup : main.querySelector(".pin-step")).focus();
      page.serve(runAnswers(run, { attempt: 2, last: 320, incidents: [] }));
      await shell.refresh();
      const link = main.querySelector(".recovery-link");
      assert.ok(link);
      assert.ok(document.activeElement === (away ? setup : link));
    }
  }),

  "a matching rank proof is unique and covers the exact listed finding": onOpenPage(async page => {
    const run = "spike-alias";
    const { route, incident } = spikes(page, run);
    const { main, shell } = await page.open(route, { polls: false });
    const original = globalThis.fetch;
    globalThis.fetch = async path => {
      const answer = await original(path);
      if (!path.endsWith("/report")) return answer;
      const report = await answer.json();
      return { ...answer, json: async () => ({...report, incidents: [incident, { ...incident, grad_norm: 3 }]}) };
    };
    await button(main, "spike-286").listeners.click[0]();
    assert.ok(!shell.shown().ctx.inspect.current().pin);
  }),

  "legacy comparison marks cannot contradict the current reports while rank findings survive"() {
    const rank = { kind: "grad_spike", rank: 0, step: 190 }, drift = { kind: "replica_drift", step: 286 };
    const replica = { covers: { 0: [1, 319], 1: [1, 320] }, replica_drift: [drift] };
    const reports = [0, 1].map(rank => ({ rank, attempt: 1, last_step: 320 }));
    assert.deepEqual(mergeIncidents([rank], { replica }, reports), [rank]);
    replica.covers[0][1] = 320;
    assert.deepEqual(mergeIncidents([rank], { replica }, reports), [rank, drift]);
  },

  "rank links retain the requested rank through paging, refresh and disappearance": onOpenPage(async page => {
    const run = "rank-scope";
    const { openRoute } = await import("../../ui/js/dom.js");
    for (const bad of ["-1", "02", "2e0", "2/", "2147483648", "%32"]) {
      assert.equal(openRoute("#/runs/r/ranks/" + bad).view, "missing");
    }
    const incident = { rank: 2, attempt: 1, step: 5, kind: "hardware_errors", xid: [79] };
    const reply = runAnswers(run, { ranks: [0, 2], incidents: [incident] });
    let gone = false;
    page.serve(path => {
      const result = reply(path);
      if (!path.includes("/ranks?")) return result;
      return path.includes("page_token") ? { ranks: result.ranks.slice(1) } :
        { ranks: result.ranks.slice(0, 1), next_page_token: gone ? null : "page2" };
    });
    const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(incident) }, { polls: false });
    const origin = main.querySelector(".incident-meta a");
    const route = openRoute(origin.getAttribute("href"));
    assert.deepEqual(route, { view: "ranks", run, rank: 2 });
    origin.focus();
    await shell.show(route);
    assert.match(main.querySelector(".rank-destination").textContent, /Rank 2.*not loaded/);
    const more = main.querySelector(".more");
    more.focus();
    await more.listeners.click[0]();
    const selected = () => main.querySelector(".rank-row[aria-current]");
    assert.equal(selected().children[0].textContent, "rank 2");
    assert.ok(document.activeElement === selected());
    await shell.refresh();
    assert.equal(selected().children[0].textContent, "rank 2");
    gone = true;
    await shell.refresh();
    assert.equal(selected(), null);
    assert.match(main.querySelector(".rank-destination").textContent, /Rank 2.*unavailable/);
    await shell.show({ view: "incident", run, key: incidentKey(incident) });
    assert.ok(document.activeElement === main.querySelector(".incident-meta a"));
  }),

  "safe unknown and event-only proof opens as typed facts without a substitute curve": onOpenPage(async page => {
    const examples = [
      ["future_detector", { observed: 0, threshold: 8, sentence: "Bearer private-value", file: "/private/user", prompt: "private-value", details: ["private-value"] }, /Observed0/],
      ["hardware_errors", { xid: [79], ecc_uncorrected: 2, ecc_uncorrected_at_start: 2 }, /Xid79/],
      ["non_finite", { training_loss: { name: "objective", value: "nan" } }, /objective.*nan/i],
      ["update_spike", { threshold: 6 }, /Threshold6/],
    ];
    for (const [kind, fields, proof] of examples) {
      const run = "proof-" + kind;
      const incident = { kind, step: 5, attempt: 1, rank: 0, ...fields };
      const requests = page.serve(runAnswers(run, { incidents: [incident] }));
      const { main } = await page.open({ view: "incident", run, key: incidentKey(incident), local: true }, { polls: false });
      assert.doesNotMatch(main.textContent, /private-value|private\/user/);
      if (kind === "future_detector") {
        const safe = JSON.parse(main.querySelector(".raw-json").textContent);
        assert.deepEqual(safe, { kind, class: "unknown", rank: 0, step: 5, attempt: 1, observed: 0, threshold: 8 });
        assert.equal(main.querySelector(".guidance"), null);
      }
      assert.match(main.querySelector(".finding-proof table").textContent, proof);
      assert.ok(main.querySelector(".finding-proof .next-check"));
      assert.equal(requests.some(p => p.includes("/series?")), false);
      assert.equal(main.querySelectorAll(".no-series").length, 1);
    }
  }),

  "the detector search and its focused link survive Back racing a delayed status": onOpenPage(async page => {
    const run = "status-back";
    const { route } = spikes(page, run);
    const list = { view: "incidents", run };
    const { main, shell } = await page.open(list, { polls: false });
    const filter = main.querySelector(".detector-search");
    filter.value = "grad_spike";
    filter.listeners.input[0]();
    main.querySelector(".detector-event").focus();
    const original = globalThis.fetch;
    const hold = Promise.withResolvers();
    globalThis.fetch = path => path.endsWith("/status") ? hold.promise : original(path);
    const pending = shell.show(route);
    await new Promise(setImmediate);
    globalThis.fetch = original;
    const back = shell.show(list);
    hold.resolve(await original("./v1/runs/" + run + "/status"));
    await back;
    await pending;
    assert.equal(main.querySelector(".detector-search").value, "grad_spike");
    assert.ok(document.activeElement === main.querySelector(".detector-event"));
    assert.equal(main.querySelector(".spike-steps"), null);
  }),

  "a late report from a retired spike control cannot dispute the replacement snapshot": onOpenPage(async page => {
    const run = "retired-spike";
    const { incident, route } = spikes(page, run, "update_spike");
    const { shell, main } = await page.open(route, { polls: false });
    const original = globalThis.fetch;
    const started = Promise.withResolvers(), hold = Promise.withResolvers();
    globalThis.fetch = path => {
      if (!path.endsWith("/report")) return original(path);
      started.resolve();
      return hold.promise;
    };
    const pending = button(main, "spike-286").listeners.click[0]();
    await started.promise;
    globalThis.fetch = original;
    incident.spike_steps = [190, 300];
    await shell.refresh();
    hold.resolve(await original("./v1/runs/" + run + "/ranks/0/report"));
    await pending;
    assert.equal(shell.shown().place.disputed, undefined);
    assert.equal(button(main, "spike-300").disabled, false);
    assert.ok(!shell.shown().ctx.inspect.current().pin);
  }),

  "same-step findings retain the supporting microbatch, objective and source identity"() {
    const base = { rank: 0, attempt: 1, step: 7 };
    for (const [kind, a, b] of [
      ["packed_position_mismatch", { train_mb: 0 }, { train_mb: 1 }],
      ["non_finite", { training_loss: { name: "aux" } }, { training_loss: { name: "main" } }],
      ["replica_drift", { launch: 1 }, { launch: "1" }],
      ["loss_weighting_mismatch", { window_id: "first" }, { window_id: "last" }],
    ]) {
      const changed = { ...base, kind, ...b };
      const prior = incidentKey({ ...base, kind, ...a });
      assert.notEqual(prior, incidentKey(changed), kind);
      assert.equal(findIncident([changed], prior), -1, kind);
    }
  },

  "a paged rank receives focus when it arrives before the last page": onOpenPage(async page => {
    const run = "rank-middle";
    const reply = runAnswers(run, { ranks: [0, 100, 200] });
    page.serve(path => {
      const result = reply(path);
      if (!path.includes("/ranks?")) return result;
      const index = path.includes("page_token") ? 1 : 0;
      return { ranks: [result.ranks[index]], next_page_token: String(index + 1) };
    });
    const { main } = await page.open({ view: "ranks", run, rank: 100 }, { polls: false });
    const more = main.querySelector(".more");
    more.focus();
    await more.listeners.click[0]();
    assert.ok(document.activeElement === main.querySelector(".rank-row[aria-current]"));
    assert.ok(more.isConnected && !more.disabled);
  }),

  "a near-threshold mismatch shows the exact three numbers in its proof": onOpenPage(async page => {
    const run = "numeric-proof";
    const item = { rank: 0, step: 0, kind: "loss_weighting_mismatch", observed: 1.00001, expected: 1, tolerance: 0.000001192 };
    page.serve(runAnswers(run, { incidents: [item] }));
    const { main } = await page.open({ view: "incident", key: incidentKey(item), run }, { polls: false });
    const proof = main.querySelector(".finding-proof");
    for (const block of [proof, main.querySelector(".fields")]) {
      assert.match(block.textContent, /Observed1\.00001Expected1Tolerance0\.000001192/);
    }
  }),

  "a changed rule or event at the same step retires the old finding without splitting new values"() {
    for (const [kind, first, later] of [
      ["hardware_errors", { xid: [79] }, { xid: [31] }],
      ["hardware_errors", { xid: [79] }, { ecc_uncorrected: 2 }],
      ["gpu_throttled", { reasons: ["thermal"] }, { reasons: ["power"] }],
      ["input_starvation", { rule: "wait" }, { rule: "phase" }],
      ["loss_weighting_mismatch", { name: "main", rank_reduction: "sum" }, { name: "main", rank_reduction: "mean" }],
      ["loss_weighting_mismatch", { name: "main" }, { name: "aux" }],
      ["packed_position_mismatch", { position_policy: "a" }, { position_policy: "b" }],
      ["attention_collapse", { confirmed_step: 8 }, { confirmed_step: 9 }],
      ["reply_terminator_masked", { boundary: "a" }, { boundary: "b" }],
    ]) {
      const common = { kind, step: 7, attempt: 1, rank: 0 };
      const original = { ...common, ...first };
      const key = incidentKey(original);
      assert.equal(findIncident([{...common, ...later}], key, false), -1, kind);
      assert.equal(findIncident([{...original, observed: 4, last_step: 10}], key, false), 0, kind);
    }
  },

  "a rejudged device event cannot reuse the address of an earlier Xid on refresh or Back": onOpenPage(async page => {
    const run = "xid-change";
    const item = { kind: "hardware_errors", xid: [79], rank: 0, step: 5, attempt: 1 };
    page.serve(runAnswers(run, { incidents: [item] }));
    const route = { view: "incident", run, key: incidentKey(item), local: true };
    const { shell, main } = await page.open(route, { polls: false });
    item.xid = [31];
    await shell.refresh();
    assert.ok(main.querySelector(".recovery-link"));
    await shell.show({ view: "ranks", run });
    await shell.show(route);
    assert.ok(main.querySelector(".recovery-link"));
    assert.equal(main.querySelector(".finding-proof"), null);
  }),

  "foreign status, list and summary cannot supply findings or select reads for this run": onOpenPage(async page => {
    const { loadRun } = await import("../../ui/js/run-data.js");
    const hit = { kind: "grad_spike", rank: 0, step: 190, attempt: 1 };
    const foreign = { kind: "hardware_errors", rank: 2, step: 5 };
    for (const part of ["status", "incidents", "summary"]) {
      const run = "foreign-" + part;
      const drift = { kind: "replica_drift", group: [2], step: 286 };
      const reply = runAnswers(run, { ranks: [0, 2], last: 320, incidents: [part === "incidents" ? foreign : hit],
        status: { replica: { covers: { 0: [1,320], 2: [1,320] }, replica_drift: [drift] } } });
      const paths = page.serve(path => {
        const data = reply(path);
        if (path.endsWith(part === "summary" ? "/" + run : "/" + part)) data.run_id = "other";
        return data;
      });
      const result = await loadRun(run, { reports: false, incident: incidentKey(drift) });
      assert.ok(result.pending);
      assert.deepEqual(result.incidents, part === "incidents" ? [drift] : [hit]);
      if (part !== "incidents") {
        assert.ok(!paths.some(path => path.includes("/ranks/2/rows")), part);
        if (part === "status") assert.equal(result.status, null);
      }
    }
  }),

  "detail reads only its owner and reports a confirmed, absent or unavailable revision before interaction": onOpenPage(async page => {
    for (const mode of ["confirmed", "absent", "foreign", "changed"]) {
      const run = "proof-" + mode;
      const hit = { kind: "hardware_errors", xid: [79], step: 4, rank: 1, attempt: 1 };
      const paths = page.serve(runAnswers(run, { ranks: [0, 1], incidents: [hit], report: {
        run_id: mode === "foreign" ? "elsewhere" : run, judge_revision: mode === "absent" ? undefined : 8,
        incidents: mode === "changed" ? [{ ...hit, xid: [31] }] : [hit] } }));
      const { main } = await page.open({ view: "incident", run, key: incidentKey(hit) }, { polls: false });
      await new Promise(setImmediate);
      assert.deepEqual(paths.filter(p => p.endsWith("/report")), ["./v1/runs/" + run + "/ranks/1/report"]);
      assert.match(main.querySelector(".incident-meta").textContent,
        mode === "confirmed" ? /Judge revision 8/ : mode === "absent" ? /Revision not supplied/ : /Revision unavailable/);
    }
  }),

  "an unlisted parameter-only spike cannot pin its lead from the row after replacement": onOpenPage(async page => {
    const run = "parameter-only";
    const hit = { kind: "grad_spike", step: 190, rank: 0, attempt: 1, spike_count: 0, spike_steps: [] };
    const reply = runAnswers(run, { last: 320, incidents: [hit], report: { run_id: run } });
    let replaced = false;
    page.serve(path => {
      if (path.includes("/series?")) return { points: [[190, 10]], of: 1 };
      if (path.includes("/rows?columns=")) return { rows: [{ rank: 0, run_id: run, attempt: 1, step: 190, grad_norm: 10 }],
        stored_through: { attempt: 1, step: 320 } };
      const body = reply(path);
      if (replaced && path.endsWith("/report")) body.incidents = [];
      return body;
    });
    const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(hit) }, { polls: false });
    await new Promise(setImmediate);
    replaced = true;
    main.querySelector(".inspect-step").value = "190";
    main.querySelector(".pin-step").focus();
    await main.querySelector(".pin-step").listeners.click[0]();
    assert.ok(document.activeElement === main.querySelector(".chart-part"), "focus stays with disputed evidence");
    assert.ok(shell.shown().place.disputed);
    assert.ok(!shell.shown().ctx.inspect.current().pin || shell.shown().ctx.inspect.current().pin.stale);
  }),

  "an adjacent step follows the verified secondary owner and rejects an unverified attempt boundary": onOpenPage(async page => {
    const run = "secondary-adjacent";
    const hit = { kind: "grad_spike", step: 190, rank: 0, attempt: 1, spike_count: 2, spike_steps: [190, 286] };
    const reply = runAnswers(run, { last: 320, attempt: 2, incidents: [hit], report: { run_id: run } });
    page.serve(path => {
      if (path.includes("/series?")) return { points: [[190, 10], [286, 8], [287, 2], [288, 2]], of: 4 };
      if (path.includes("/rows?") && path.includes("from_step=")) {
        const step = Number(new URL(path, "http://localhost").searchParams.get("from_step"));
        return { rows: [{ rank: 0, run_id: run, attempt: step === 190 ? 1 : step === 288 ? 3 : 2, step, grad_norm: 2 }],
          stored_through: { attempt: 2, step: 320 } };
      }
      return reply(path);
    });
    const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(hit) }, { polls: false });
    await button(main, "spike-286").listeners.click[0]();
    const right = () => main.querySelector(".inspect-series").listeners.keydown[0]({ key: "ArrowRight", preventDefault() {} });
    await right();
    const inspect = shell.shown().ctx.inspect;
    assert.deepEqual(inspect.current().preview.sample, { step: "287", attempt: "2" });
    assert.equal(main.querySelector(".inspect-step").value, "287");
    await right();
    assert.equal(inspect.current().preview.sample.step, "287");
  }),

  "a registered event keeps its private identity out of summaries, detail, links and record JSON": onOpenPage(async page => {
    const run = "protected-objective";
    const hit = { kind: "non_finite", rank: 0, step: 4, attempt: 1, training_loss: { name: "/private/user/objective",
      value: "NaN", prompt: "never-show", ids: [9912345] }, sample_id: 9912345, config: { token: "never-show" },
      sentence: "Loss at /private/user/objective", scalars: { "/private/user/scalar": { value: 2 },
        loss: { value: { ids: [9912345] } }, perplexity: { value: "never-show" } } };
    const other = { ...hit, training_loss: { ...hit.training_loss, name: "/private/user/other" } };
    page.serve(runAnswers(run, { incidents: [hit, other], report: { run_id: run, judge_revision: 4 } }));
    const { main, shell } = await page.open({ view: "run", run }, { polls: false });
    const safe = () => {
      assert.doesNotMatch(main.textContent, /private\/user|never-show|9912345/);
      for (const link of main.querySelectorAll("a")) assert.doesNotMatch(decodeURIComponent(link.getAttribute("href") || ""), /private\/user/);
    };
    safe();
    assert.notEqual(incidentKey(hit), incidentKey(other));
    await shell.show({ view: "incident", run, key: incidentKey(hit), local: true });
    await new Promise(setImmediate);
    safe();
    assert.match(main.querySelector(".incident-meta").textContent, /Judge revision 4/);
    assert.match(main.querySelector(".raw-json").textContent, /withheld/);
    assert.match(main.querySelector(".finding-proof").textContent, /NaN/);
  }),

  "a pending opening revision cannot replace a later verified inspection": onOpenPage(async page => {
    const run = "opening-report";
    const { route } = spikes(page, run);
    const original = globalThis.fetch;
    const delayed = Promise.withResolvers();
    let owner;
    globalThis.fetch = (path, options) => {
      if (!path.endsWith("/report")) return original(path);
      owner = options.signal;
      return delayed.promise;
    };
    const { main } = await page.open(route, { polls: false });
    const source = () => main.querySelector(".incident-meta").textContent;
    assert.match(source(), /Revision pending/);
    globalThis.fetch = original;
    const pin = button(main, "spike-286").listeners.click[0]();
    await new Promise(setImmediate);
    const superseded = owner.aborted;
    delayed.resolve({ ok: true, status: 200, json: async () => ({ run_id: "elsewhere" }) });
    await pin;
    assert.equal(superseded, true);
    assert.match(source(), /Judge revision 8/);
  }),

  "a foreign rank page cannot supply a destination or consume its retry token": onOpenPage(async page => {
    const run = "foreign-ranks";
    const reply = runAnswers(run, { ranks: [0, 2] });
    let foreign = true;
    page.serve(path => {
      const result = reply(path);
      if (!path.includes("/ranks?")) return result;
      return path.includes("page_token") ? { run_id: foreign ? "another" : run, ranks: result.ranks.slice(1) }
        : { run_id: run, ranks: result.ranks.slice(0, 1), next_page_token: "next" };
    });
    const { main } = await page.open({ view: "ranks", run, rank: 2 }, { polls: false });
    const more = main.querySelector(".more");
    more.focus();
    await more.listeners.click[0]();
    assert.equal(!!main.querySelector(".rank-row[aria-current]"), false);
    assert.equal(more.isConnected, true);
    foreign = false;
    await more.listeners.click[0]();
    assert.ok(document.activeElement === main.querySelector(".rank-row[aria-current]"));
  }),

  "numeric proof and the record retain typed measurements without guidance or series": onOpenPage(async page => {
    for (const [kind, measures] of [
      ["memory_pressure", { reserved: 9900, allocated: 6500, total: 10000, fraction: 0.99 }],
      ["memory_growth", { first_step: 3, allocated_first: 2500, allocated: 3300, readings: 6, bytes_per_step: 160, steps_to_total: 18.75 }],
      ["input_starvation", { window: 20, median_share: 0.524, baseline_share: 0.126, median_data_wait: 0.108, median_step_time: 0.206 }],
      ["gpu_throttled", { temperature_c: 90, sm_clock_mhz: 1450, power_w: 180, power_limit_w: 200 }],
      ["update_spike", { update_rms: 1.44, previous: 1.22, change: 0.22, grad_norm_before: 0, grad_norm: 0.03, grad_rise: 0.03 }],
      ["loss_scale_trouble", { grad_scale: 512, consecutive_skips: 5 }],
    ]) {
      const run = "facts-" + kind;
      const hit = { kind, step: 7, attempt: 1, rank: 0, ...measures, ids: [9912345], unknown: 9912345 };
      page.serve(markedReport(run, [hit], [hit]));
      const { main } = await page.open({ view: "incident", run, key: incidentKey(hit) }, { polls: false });
      const fields = JSON.parse(main.querySelector(".raw-json").textContent);
      const facts = Array.from(main.querySelectorAll(".finding-proof td"), cell => cell.textContent);
      for (const [key, value] of Object.entries(measures)) {
        assert.equal(fields[key], value, key);
        assert.ok(facts.includes(String(value)), key);
      }
      assert.doesNotMatch(main.textContent, /9912345/);
    }
  }),

  "an unregistered rank owner is verified privately before showing its revision": onOpenPage(async page => {
    const run = "owner-unknown";
    const hit = { kind: "/private/user/detector", step: 7, attempt: 1, rank: 0, observed: 8, name: "/private/user", reserved: 9912345 };
    const paths = page.serve(markedReport(run, [hit], [hit]));
    const { main } = await page.open({ view: "incident", run, local: true, key: incidentKey(hit) }, { polls: false });
    await new Promise(setImmediate);
    assert.equal(paths.filter(p => p.endsWith("/report")).length, 1);
    assert.match(main.querySelector(".incident-meta").textContent, /Judge revision 9/);
    assert.doesNotMatch(main.textContent, /private\/user|9912345/);
  }),

  "a contradicted opening report dates the snapshot and settles a removed identity on the next read": onOpenPage(async page => {
    for (const listChanged of [false, true]) {
      const run = "report-advanced-" + listChanged;
      const hit = { kind: "hardware_errors", xid: [79], step: 4, rank: 0, attempt: 1 };
      const next = { ...hit, xid: [31] };
      const list = [hit];
      const paths = page.serve(markedReport(run, list, [next]));
      const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(hit), local: true }, { polls: false });
      await new Promise(setImmediate);
      assert.ok(shell.shown().place.disputed);
      assert.ok(shell.shown().ctx.revalidating);
      assert.match(main.textContent, /last known/i);
      if (listChanged) list[0] = next;
      await shell.refresh();
      assert.equal(shell.shown().place.disputed, undefined);
      const recovery = main.querySelector(".recovery-link");
      assert.equal(recovery.getAttribute("href"), "#/runs/" + run + "/incidents");
      if (listChanged) assert.match(recovery.textContent, /1 incident/);
      else assert.doesNotMatch(recovery.textContent, /\d/);
      assert.equal(main.querySelector(".finding-proof"), null);
      assert.equal(paths.filter(p => p.endsWith("/report")).length, 2);
      await shell.refresh();
      assert.equal(shell.shown().place.disputed, undefined);
      assert.ok(main.querySelector(".recovery-link"));
      assert.equal(paths.filter(p => p.endsWith("/report")).length, listChanged ? 2 : 3);
    }
  }),

  "an unconfirmed source revision leaves the listing intact without disputing it": onOpenPage(async page => {
    for (const mode of ["transport", "incompatible", "foreign"]) {
      const run = "revision-" + mode;
      const hit = { kind: "hardware_errors", xid: [79], rank: 0, step: 2, attempt: 1 };
      const reply = runAnswers(run, { incidents: [hit], report: { run_id: mode === "foreign" ? "other" : run, judge_revision: 9 } });
      page.serve(path => path.endsWith("/report") && mode === "transport" ? { status: 404, body: {} } : reply(path));
      const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(hit) }, { polls: false });
      await new Promise(setImmediate);
      assert.match(main.querySelector(".incident-meta").textContent, /Revision unavailable/);
      assert.equal(shell.shown().place.disputed, undefined);
      assert.match(main.querySelector(".finding-proof").textContent, /Xid79/);
    }
  }),

  "typed measurement fields reject damaged values and retain supported nested proof without promoting unknown facts"() {
    const update = { kind: "update_spike", step: 3, rank: 0, change: 0.03125, previous: 0,
      parameters: [{ name: "block1.weight", previous: 0, change: 0.03125, update_rms: 0.03125, sample_id: 9912345 }],
      grad_rise: "9912345", grad_norm_before: { id: 9912345 }, lr_before: [0.25], lr: [0.1] };
    const safe = displayIncident(update);
    assert.deepEqual(safe.parameters, [{ name: "block1.weight", previous: 0, change: 0.03125, update_rms: 0.03125 }]);
    assert.deepEqual(safe.lr_before, [0.25]);
    assert.doesNotMatch(JSON.stringify(safe), /9912345/);
    const peer = displayIncident({ kind: "memory_imbalance", ranks: [1], median_peak_allocated: 1234,
      peak_allocated: { 0: 1111, 1: 2222, sample_id: 9912345 } });
    assert.deepEqual(peer.peak_allocated, { 0: 1111, 1: 2222 });
    const future = displayIncident({ kind: "future", step: 1, value: 9912345, name: "sample_id", fraction: 9912345, threshold: 0.4 });
    assert.doesNotMatch(JSON.stringify(future), /9912345/);
    assert.equal(future.threshold, 0.4);
  },

  "private measurement labels suppress observations and derived values while rule thresholds remain independent": onOpenPage(async page => {
    for (const kind of ["future", "loss_weighting_mismatch"]) {
      const run = "private-" + kind;
      const hit = { kind, step: 7, attempt: 1, rank: 0, name: "sample_id", objective: "token_mean", precision: "float32",
        observed: 9912345, value: 9912346, median_before: 9912347, expected: 9912348, ratio: 9912349, baseline: 9912340,
        loss_sum: 9912341, change: 9912342, reserved: 9912343, threshold: 0.4, tolerance: 0.00001, sentence: "Read 9912345" };
      for (const field of ["name", "label", "source_field", "metric_name", "scalar_name"]) {
        const copy = { ...hit, name: undefined, [field]: "sample_id" };
        const safe = displayIncident(copy);
        assert.doesNotMatch(JSON.stringify(safe), /991234/, field);
        assert.doesNotMatch(JSON.stringify(findingProof(copy, false)), /991234/, field);
        assert.deepEqual([safe.threshold, safe.tolerance], [0.4, 0.00001]);
      }
      page.serve(markedReport(run, [hit], [hit]));
      const { main, shell } = await page.open({ view: "run", run }, { polls: false });
      assert.doesNotMatch(main.textContent.replaceAll(",", ""), /991234/);
      await shell.show({ view: "incident", run, key: incidentKey(hit), local: true });
      await new Promise(setImmediate);
      assert.doesNotMatch(main.textContent.replaceAll(",", ""), /991234|undefined/);
      assert.match(main.querySelector(".finding-proof").textContent, /Threshold0\.4/);
      assert.match(main.querySelector(".incident-meta").textContent, /Judge revision 9/);
    }
  }),

  "loss weighting retains the independent sum and denominator, contribution count, precision and scope without guidance": onOpenPage(async page => {
    for (const precision of ["float32", "float64"]) {
      const run = "weighted-" + precision;
      const hit = { kind: "loss_weighting_mismatch", class: "invariant", step: 1, attempt: 1, rank: 0, name: "train/loss",
        objective: "token_mean", rank_reduction: "local", precision, contributions: 2, loss_sum: 1850, target_count: 1000,
        observed: 1.25, expected: 1.85, tolerance: 12 * 2 ** (precision === "float32" ? -23 : -52) * 1.85 };
      page.serve(markedReport(run, [hit], [hit]));
      const { main } = await page.open({ view: "incident", run, key: incidentKey(hit), local: true }, { polls: false });
      const record = JSON.parse(main.querySelector(".raw-json").textContent);
      const cells = Array.from(main.querySelectorAll(".finding-proof td"), cell => cell.textContent);
      for (const key of ["observed", "expected", "tolerance", "target_count", "loss_sum", "contributions", "precision", "objective", "rank_reduction"]) {
        assert.equal(record[key], hit[key], key);
        assert.ok(cells.includes(String(hit[key])), key);
      }
      const global = { ...hit, rank_reduction: "ddp_mean", ranks: [0, 1], world_size: 2, attempts: { 0: 1, 1: 2 },
        step_skipped: { 0: false, 1: false }, window_id: "w-0", contributions: 4 };
      delete global.rank;
      delete global.attempt;
      assert.deepEqual(displayIncident(global), global);
    }
  }),

  "supported trigger facts survive projection while malformed or unrelated scalar keys stay out"() {
    for (const [kind, facts] of [
      ["duplicate_batches", { ranks: [0, 2], ranks_compared: [0, 1, 2], duplicated_steps: 4 }],
      ["data_stalled", { reason: "no_batch", through_step: 9, by_reason: { no_batch: 1, same_batch: 2 } }],
      ["rank_silent", { assessment: "suspected_hang", newest_step: 10, other_ranks: [{ rank: 1, last_step: 10, attempt: 2 }] }],
      ["collective_hang", { collective: "allreduce", collective_seq_id: 74, expected_ranks: [0, 1], missing_ranks: [1], problems: 2 }],
      ["traincheck_violation", { distinct_invariants_violated: 1, violations: [{ display_name: "Checks", occurrences: 2, first_step: 1, last_step: 2 }] }],
      ["activation_drift", { modules: [{ module: "block", stat: "abs_max", recent: 1.2, baseline: 0.35, ratio: 1.2 / 0.35 }] }],
      ["resume_incomplete", { changes: [{ attempt: 2, findings: [{ component: "scaler", expected_scale: 32768, scale: 65536, finding: "initial_scale" }] }] }],
      ["resume_config_mismatch", { changes: [{ attempt: 2, differences: [{ field: "grad_accum", current: 8, saved: 4 }] }] }],
      ["resume_data_mismatch", { changes: [{ attempt: 2, position: { from: "save", step: 1 } }] }],
      ["packed_position_mismatch", { train_mb: 0, position_policy: "reset", checked: 5, violations: 2, affected_microbatches: 1, total_violations: 2 }],
      ["loss_mask_empty", { step_input_tokens: 12, step_loss_tokens: 0, zero_loss_batches: 2, all_microbatches_empty: true, coverage_complete: true }],
      ["reply_terminator_masked", { boundary: "reply_start", masked: 1, eligible: 4, supervised: 3, total_masked: 2, total_eligible: 8 }],
      ["attention_uniform", { affected_probes: 3, probes: 13, modules: [{ module: "blk1", baseline: 0.35, value: 0.999, rise: 0.649, heads: 4 }] }],
      ["replica_drift", { parameters: { w1: { norm_spread: 0.000002, sum_spread: 0 } }, tolerance: 0.000001 }],
      ["epoch_order_repeated", { epoch: 2, previous_epoch: 1, sampler_epoch: 0, previous_sampler_epoch: 0, batches_compared: 3 }],
    ]) {
      const hit = { kind, rank: 0, step: 7, ...facts };
      assert.deepEqual(displayIncident(hit), hit, kind);
    }
    const source = { kind: "grad_spike", step: 1, parameters: [{ name: "layer", ratio: 2, extra_sensitive: 9912345 },
      { name: "sample_id", ratio: 9912345, observed: 9912345, threshold: 4 }] };
    const result = displayIncident(source);
    assert.doesNotMatch(JSON.stringify(result), /9912345/);
    assert.equal(result.parameters[1].threshold, 4);
    const damaged = displayIncident({ kind: "loss_weighting_mismatch", target_count: 2 ** 53, contributions: 0.5, loss_sum: 0 });
    assert.equal(damaged.target_count, undefined);
    assert.equal(damaged.contributions, undefined);
    assert.equal(damaged.loss_sum, 0);
    const config = { kind: "resume_config_mismatch", changes: [{ differences: [{ field: "secret_id", current: 9912345, saved: 9912346 }] }] };
    assert.doesNotMatch(JSON.stringify(displayIncident(config)), /991234|secret_id/);
  },

  async "a reloadable public event names the exact rank, detector and attempt after a late arrival"() {
    const { incidentHref } = await import("../../ui/js/dom.js");
    const fresh = await import("../../ui/js/dom.js?reloaded");
    const { unopenedAddress } = await import("../../ui/js/logic/incidents.js");
    const scope = { rank: 2, step: 40, attempt: 1766620000000 };
    const device = { ...scope, kind: "hardware_errors" };
    const rows = [
      { ...device, xid: [], ecc_uncorrected: 3, ecc_uncorrected_at_start: 1 },
      { ...device, xid: [79] }, { ...device, xid: [31] }, { ...device, xid: [79, 31, 79] },
      ...["objective", "loss", "train/loss", "nll"].map(name => ({
        ...scope, kind: "non_finite", training_loss: { name, value: "nan" }, layers: [], gradients: [],
      })),
    ];
    const events = ["ecc", "xid=79", "xid=31", "xid=31,79,79", "loss=1", "loss=2", "loss=3", "loss=4"];
    for (const [index, row] of rows.entries()) {
      const key = incidentKey(row);
      const href = incidentHref("run", key);
      assert.equal(decodeURIComponent(href), `#/runs/run/incidents/rank2:${row.kind}:40!${events[index]}~attempt=${row.attempt}`);
      assert.equal(fresh.incidentHref("run", key), href);
      const opened = fresh.openRoute(href);
      assert.deepEqual(opened, { view: "incident", run: "run", key });
      const others = [...rows.filter(candidate => candidate !== row), { ...row, rank: 1 }, { ...row, step: 30 }];
      assert.equal(findIncident(others, opened.key), -1);
      assert.equal(findIncident([...others, row], opened.key), others.length);
      assert.equal(findIncident([row, { ...row, changed: true }], opened.key), -1);
      const later = { ...row, attempt: row.attempt + 1 };
      assert.equal(findIncident([later], opened.key), -1);
      assert.equal(unopenedAddress([later], opened.key, []).reason, "replaced");
    }
    const batch = { ...scope, references: [{ indices: [1204] }] };
    assert.equal(incidentHref("run", incidentKey({ ...rows[4], batch, attempt: undefined })),
      incidentHref("run", incidentKey(rows[4])));
    assert.equal(incidentKey(rows[3]), incidentKey({ ...device, xid: [31, 79, 79] }));
    const legacy = fresh.openRoute("#/runs/run/incidents/rank2:hardware_errors:40~attempt=" + scope.attempt);
    assert.equal(findIncident([rows[1]], legacy.key), 0);
    assert.equal(findIncident([rows[1], rows[2]], legacy.key), -1);
  },

  async "only canonical numeric events and closed loss codes survive a new document"() {
    const { incidentHref, openRoute } = await import("../../ui/js/dom.js");
    const fresh = await import("../../ui/js/dom.js?new-document");
    const device = { kind: "hardware_errors", rank: 0, step: 0, attempt: 1, xid: [79] };
    const loss = { kind: "non_finite", rank: 0, step: 0, attempt: 1, training_loss: { name: "objective" } };
    for (const row of [
      ...["other", "Objective", "/private/objective", "sample_id", "objective\n", "<img src=x>"].map(name => ({
        ...loss, training_loss: { name },
      })),
      ...[undefined, "79", [-1], [0.5], [2 ** 32], ["79"], Array(17).fill(79)].map(xid => ({ ...device, xid })),
      { ...device, rank: 2 ** 31 }, { ...device, attempt: undefined }, { ...device, source: "private" },
      { ...loss, layers: ["private"] }, { ...loss, train_mb: 0 }, { ...loss, window_id: "private" },
    ]) {
      const key = incidentKey(row);
      const href = incidentHref("run", key);
      assert.match(href, /^#\/runs\/run\/local\/[a-f0-9-]+$/);
      assert.equal(openRoute(href).key, key);
      assert.equal(fresh.openRoute(href).view, "unavailable");
    }
    for (const invalid of ["hardware_errors:0!xid=079", "hardware_errors:0!xid=79,31", "hardware_errors:0!xid=4294967296",
      "non_finite:0!loss=5", "non_finite:0!loss=01", "non_finite:0!loss=objective", "non_finite:00!loss=1"]) {
      assert.equal(openRoute("#/runs/run/incidents/rank0:" + invalid + "~attempt=1").view, "unavailable");
    }
  },
};
