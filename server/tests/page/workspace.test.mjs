import assert from "node:assert/strict";
import { installFakeDom } from "./fake-dom.mjs";
import { BUSY, onOpenPage, runAnswers } from "./open-page.mjs";
import { read } from "../../ui/js/api.js";
import * as L from "../../ui/js/logic.js";
import * as dom from "../../ui/js/dom.js";

installFakeDom();

export const tests = {
  "the register and timeline retain the selected finding without highlighting a same-step replacement": onOpenPage(async page => {
    const run = "linked-findings";
    const event = { kind: "grad_spike", step: 4, rank: 0, attempt: 1, grad_norm: 23.691 };
    const other = { ...event, kind: "update_spike" };
    const incidents = [event, other];
    page.serve(runAnswers(run, { state: "finished", incidents, report: { run_id: run, gradient_trend: { series: "clip_grad_norm" } } }));
    const { main, shell } = await page.open({ view: "incident", run, key: L.incidentKey(event) }, { polls: false });
    const explanation = main.querySelector(".event-explanation");
    assert.ok(explanation?.querySelector("summary"));
    assert.ok(!explanation.open);
    await page.until(() => main.querySelector(".incident-magnitude"), () => "a verified pre-clip reading was not shown");
    assert.match(main.querySelector(".incident-magnitude").textContent, /23\.69\b/);
    await shell.show({ view: "incidents", run });
    assert.ok(main.querySelector(".incident-brief .incident-evidence"));
    const counts = main.querySelector(".detector-counts");
    counts.open = true;
    const filter = main.querySelector(".detector-search");
    filter.value = "no matches";
    filter.listeners.input[0]();
    filter.value = "";
    filter.listeners.input[0]();
    assert.deepEqual(Array.from(main.querySelectorAll(".detector-counts"), item => Boolean(item.open)), [true, false]);
    main.querySelector(".detector-counts summary").focus();
    incidents.reverse();
    await shell.refresh();
    assert.deepEqual(Array.from(main.querySelectorAll(".detector-counts"), item => Boolean(item.open)), [true, false]);
    assert.ok(document.activeElement === main.querySelector(".detector-counts summary"));
    incidents.reverse();
    const selected = main.querySelector(".detector-event[aria-current]");
    assert.ok(selected);
    assert.equal(main.querySelector(".ribbon .em").getAttribute("href"), selected.getAttribute("href"));
    incidents.shift();
    await shell.refresh();
    assert.equal(main.querySelector(".detector-event[aria-current]"), null);
    assert.equal(main.querySelector(".ribbon .em"), null);
  }),

  "active controls follow the current ranks and incident when a redraw replaces their targets": onOpenPage(async (page) => {
    for (const [view, selector] of [["ranks", ".more"], ["incident", "details.raw summary"], ["incident", "details.points summary"]]) {
      const run = "refresh-controls";
      const event = { rank: 0, kind: "grad_spike", class: "observation", step: 5, attempt: 1 };
      let last = 9;
      let refused = false;
      page.serve((path) => {
        if (refused) return BUSY;
        const result = runAnswers(run, { last, incidents: [event] })(path);
        return path.includes("/ranks?") ? { ...result, next_page_token: "more" } : result;
      });
      const { main, shell } = await page.open({ view, run, key: L.incidentKey(event) }, { polls: false });
      for (refused of [false, true, false]) {
        const control = main.querySelector(selector);
        control?.focus();
        last++;
        await shell.refresh();
        assert.ok(document.activeElement === (control && main.querySelector(selector) || main), selector + " step " + last);
      }
    }
  }),

  "the workspace distinguishes pending evidence and omissions from threshold failures": onOpenPage(async (page) => {
    const run = "pending-step";
    const answer = runAnswers(run, { last: 5, entry: { last_step: 6 } });
    page.serve(answer);
    const { loadRun } = await import("../../ui/js/run-data.js");
    const moved = await loadRun(run, { reports: false });
    assert.ok(moved.stepsChanged);
    const facts = (data) => L.workspaceFacts(data, { view: "incident", run });
    const rank = { rank: 0, last_step: 5, report: { last_step: 5, threshold_group: 0 } };
    const state = (extra) => facts({ summary: {}, incidents: [], ranks: [rank], ...extra }).coverage;
    const pending = state({ pending: true });
    assert.equal(facts(moved).coverage, pending);
    const omitted = state({ summary: { ranks_omitted: 1 }, ranks: L.summaryRanks([rank], true) });
    const invalid = state({ ranks: [{ ...rank, report: { last_step: 5, threshold_group: -1 } }] });
    const incomplete = state({ reading: { failed: [0] } });
    const missing = state({ status: { missing_ranks: [1] } });
    const stopped = state({ ranks: [{ ...rank, entry: { capture_stopped: {} } }] });
    assert.equal(new Set([pending, omitted, invalid, incomplete, missing, stopped]).size, 6);
  }),

  "withheld rows bound the scope of claimed coverage on every loaded page"() {
    const good = { run_id: "one" }, bad = { run_id: "ghp_fake" };
    const clear = [{ live: true }];
    assert.notEqual(L.runsSentence(clear, false, false, 1), L.runsSentence(clear, false));
    for (const rows of [[{ look: true }], [{ partial: true }], clear]) {
      assert.notEqual(L.runsSentence(rows, true, false, 1), L.runsSentence(rows, true));
    }
    const listing = L.admitRuns([], [bad, good, good]);
    assert.deepEqual(listing.runs, [good]);
    assert.equal(listing.withheld, 1);
    const next = L.admitRuns(listing.runs, [bad, good, { run_id: "two" }]);
    assert.deepEqual(next.runs.map((run) => run.run_id), ["one", "two"]);
    assert.equal(next.withheld, 1);
  },

  "an open setup keeps focus and disclosure while its source changes": onOpenPage(async (page) => {
    const run = "long-setup";
    const answer = runAnswers(run, { summary: { manifest: { run_id: run, sdk_version: "0.1.8" } } });
    let denied = false;
    let version = 1;
    const earlier_starts = Array.from({ length: 8 }, (_, i) => ({
      starts: 1, origin_start: i + 1, settings: { "torch.backends.cudnn.allow_tf32": { value: i % 2 === 0 },
        "torch.backends.cudnn.benchmark": { value: i % 3 === 0 }, "torch.backends.cudnn.deterministic": { value: i % 4 === 0 } },
    }));
    page.serve((path) => {
      if (denied) return BUSY;
      if (!path.includes("recovery=true")) return answer(path);
      return { run_id: run, generation: String(version).repeat(32), spans: [], spans_omitted: 0, setup_state: "available",
        setup: { run_id: run, sdk_version: "0.1." + version, numerical_settings: { earlier_starts, starts: 1, origin_start: 9 } },
        scan_complete: true, scan_in_progress: false, missing_ranges: [], missing_omitted: 0, items: [], next_page_token: null };
    });
    const { main, shell } = await page.open({ view: "run", run }, { polls: false });
    const dialog = main.querySelector("dialog");
    dialog.showModal = () => { dialog.open = true; };
    dialog.close = () => { dialog.open = false; };
    main.querySelector(".context button").listeners.click[0]();
    const fold = () => dialog.querySelector("details");
    await page.until(fold, () => dialog.textContent);
    const summary = fold().querySelector("summary");
    fold().open = true;
    summary.focus();
    await shell.refresh();
    assert.ok(summary === fold().querySelector("summary"));
    version++;
    for (denied of [false, true, false]) {
      await shell.refresh();
      await page.until(() => dialog.textContent.includes("0.1.2") &&
        dialog.textContent.includes("Earlier results from") === denied, () => dialog.textContent);
      assert.doesNotMatch(dialog.textContent, /0\.1\.[18]/);
      assert.equal(dialog.querySelector("[inert]"), null, "dated setup remains keyboard readable");
      assert.ok(fold().open);
      assert.ok(document.activeElement === fold().querySelector("summary"));
    }
  }),

  "workspace returns to the same event and points scroll after an unrelated run": onOpenPage(async (page) => {
    const run = "history-one";
    const event = { rank: 0, kind: "grad_spike", class: "observation", step: 5, attempt: 1 };
    const route = { run, view: "incident", key: L.incidentKey(event) };
    const model = { run, view: "model" };
    page.serve((path) => runAnswers(path.split("/")[3], { state: "finished", incidents: [event] })(path));
    const { main, shell } = await page.open(route, { polls: false });
    main.querySelector("details.points").open = true;
    main.querySelector(".points-table").scrollTop = 900;
    main.querySelector("details.points summary").focus();
    await shell.show(model);
    const href = main.querySelector(".selected-event").getAttribute("href");
    main.querySelector(".selected-event").focus();
    await shell.show({ run: "history-two", view: "model" });
    assert.ok(!main.querySelector(".selected-event"));
    await shell.show(model);
    assert.equal(main.querySelector(".selected-event")?.getAttribute("href"), href);
    assert.equal(document.activeElement.getAttribute("href"), href);
    await shell.show(route);
    assert.ok(main.querySelector("details.points").open);
    assert.equal(main.querySelector(".points-table").scrollTop, 900);
    assert.equal(document.activeElement, main.querySelector("details.points summary"));
  }),

  "workspace qualifies report coverage against current evidence and expiry"() {
    const report = { rank: 0, attempt: 11, last_step: 4, threshold_group: 0, thresholds: { spike_sustain: 3 } };
    const rank = { rank: 0, attempt: 11, last_step: 4, report };
    const summary = { state: "active" };
    const data = { ranks: [rank], incidents: [], summary, notRead: [], reports: [report] };
    const facts = (patch) => L.workspaceFacts({ ...data, ...patch }, { view: "run" });
    const current = facts({}).coverage;
    for (const patch of [
      { ranks: [{ ...rank, last_step: 5 }] }, { notRead: ["ranks"] }, { pending: true }, { reading: { pending: 1 } },
      { reading: { failed: [0] } }, { old: true }, { status: { missing_ranks: [1] } },
      { reports: [{ ...report, thresholds: {} }] }, { summary: { ...summary, ranks_omitted: 1 } },
      { ranks: [{ ...rank, entry: { attempt: 11, capture_stopped: {} } }] },
      { ranks: [rank, { ...rank, rank: 1, report: { ...report, threshold_group: 1 } }] },
    ]) assert.equal(facts(patch).complete, false);
    assert.ok(facts({}).complete && current);
    const expired = facts({ summary: undefined, old: true, status: { summary: "active" }, incidents: undefined });
    assert.equal(expired.capture, facts({ summary: { state: "unknown" } }).capture);
    assert.notEqual(facts({ ranks: [{ ...rank, entry: { attempt: 11, capture_stopped: {} } }] }).coverage,
      facts({ pending: true }).coverage);
  },
  "workspace owns the same attempt as the selected finding"() {
    const original = { kind: "grad_spike", attempt: 11, rank: 0, step: 5 };
    for (const batch of [{ rank: 1, step: 5 }, { rank: 0, step: 6 }]) {
      const item = { ...original, batch: { attempt: 77, ...batch } };
      const model = L.workspaceFacts({ ranks: [], incidents: [item] }, { view: "incident", key: L.incidentKey(item) });
      assert.equal(model.selection.attempt, 11);
    }
    for (const attempt of [Number.MAX_SAFE_INTEGER, 2 ** 53]) {
      const item = { ...original, attempt };
      const key = L.incidentKey(item);
      assert.doesNotThrow(() => L.workspaceFacts({ ranks: [], incidents: [item] }, { view: "incident", key }));
      if (!Number.isSafeInteger(attempt)) assert.equal(L.findIncident([item], key), -1);
    }
  },
  "workspace distinguishes a busy read from a store failure or unknown 503": onOpenPage(async (page) => {
    const messages = new Set();
    for (const code of ["busy", "store_unavailable", "unrecognized"]) {
      page.serve(() => ({ status: 503, body: { error: { code, message: "/private/store" } } }));
      await assert.rejects(read("./v1/runs/one"), (error) => {
        assert.ok(!error.message.includes("/private/store"));
        messages.add(error.message);
        return error.status === 503 && error.code === (code === "unrecognized" ? "" : code);
      });
    }
    assert.equal(messages.size, 3);
  }),
  "workspace denies cleaner-shaped IDs and labels before any detail request": onOpenPage(async (page) => {
    const hidden = ["ghp_test", "test.github_pat_fake", "hf_" + "a".repeat(17), "sk-" + "a".repeat(17),
      "AKIA" + "A".repeat(16), "ASIA" + "A".repeat(16), "AIza" + "x".repeat(35), "xoxb-fake", "glpat-test",
      "wandb_" + "a".repeat(20), "eyJabcdefghij.eyJabcdefghij.abcdefghij"];
    const runs = [...hidden, "permitted"].map((run_id) => ({ run_id, name: hidden[0], project: hidden[2], state: "finished", ranks: 1 }));
    const asked = page.serve((path) => path.startsWith("./v1/runs?") ? { runs } : runAnswers("permitted", { state: "finished" })(path));
    const { main } = await page.open({ view: "runs" }, { polls: false });
    for (const id of hidden) {
      assert.equal(dom.openRoute("#/runs/" + id).view, "missing");
      assert.ok(!L.routeHash({ view: "run", run: id }).includes(id));
      assert.deepEqual(L.matchingRuns([{ run: { run_id: id } }], id), []);
      assert.ok(!asked.some((url) => url.includes(id)) && !main.textContent.includes(id));
      assert.deepEqual(L.matchingRuns([{ run: { run_id: "permitted", name: id } }], id), []);
    }
    assert.ok(main.querySelector(".withheld"));
    assert.equal(main.querySelector(".run-cell a").getAttribute("href"), "#/runs/permitted");
  }),


  "a late ranks page cannot advance the next run or expose host labels": onOpenPage(async (page) => {
    const name = "private-host";
    const asked = page.serve((path) => path.includes("/ranks?") ?
      { ranks: [{ rank: 0, host: name }], next_page_token: "more" } : runAnswers(path.split("/")[3], { state: "finished" })(path));
    const { shell, main } = await page.open({ view: "ranks", run: "left" }, { polls: false });
    const request = globalThis.fetch;
    let release;
    const wait = new Promise((resolve) => { release = resolve; });
    globalThis.fetch = async (...args) => { await wait; return request(...args); };
    const previous = main.querySelector(".more").listeners.click[0]();
    globalThis.fetch = request;
    await shell.show({ view: "ranks", run: "next" });
    release();
    await previous;
    await shell.refresh();
    assert.ok(!asked.some((url) => url.includes("/next/") && url.includes("page_token")));
    assert.ok(!main.textContent.includes(name));
  }),
  "a displaced finding keeps its observation clock and an unavailable update on every area"() {
    const event = { rank: 0, attempt: 11, step: 0, kind: "hardware_errors", xid: [79] };
    const key = L.incidentKey(event);
    const route = { view: "incident", run: "r", key };
    const data = { summary: { state: "active" }, readAt: 100, ranks: [{ rank: 0, attempt: 11 }], incidents: [event] };
    const original = L.workspaceFacts(data, route, null);
    assert.equal(original.selection.at, 100);
    const changed = L.workspaceFacts({ ...data, readAt: 200, incidents: [{ ...event, attempt: 12 }] }, route, original.selection);
    assert.equal(changed.selection.at, 100);
    assert.equal(changed.selection.attempt, 11);
    assert.equal(changed.selection.lost, true);
    const ranks = L.workspaceFacts({ ranks: [] }, { view: "ranks", run: "r" }, changed.selection);
    assert.equal(ranks.selection.lost, true);
    assert.equal(ranks.selection.step, 0);
  },
  "returning to a finding restores its disclosed observations": onOpenPage(async (page) => {
    const run = "restore";
    const event = { rank: 0, attempt: 1, step: 4, kind: "grad_spike", class: "observation" };
    const route = { view: "incident", run, key: L.incidentKey(event) };
    page.serve(runAnswers(run, { state: "finished", incidents: [event] }));
    const { shell, main } = await page.open(route, { polls: false });
    const details = main.querySelector("details.points");
    details.open = true;
    details.querySelector("summary").focus();
    await shell.show({ view: "data", run });
    await shell.show(route);
    assert.equal(main.querySelector("details.points").open, true);
    assert.equal(document.activeElement, main.querySelector("details.points summary"));
  }),
  "a failed chart read reveals neither its series selector nor the server diagnostic": onOpenPage(async (page) => {
    const secret = "private-model";
    page.serve(() => ({ status: 503, body: { error: { message: "/home/" + secret, code: secret } } }));
    await assert.rejects(read("./v1/runs/one/ranks/0/series?name=" + secret), (failure) =>
      failure.status === 503 && ![failure.message, failure.path, failure.code].join("").includes(secret));
  }),
  "a private incident key and an unusable run token never become an external address"() {
    const key = "rank0:non_finite:0:private-description~attempt=1";
    const href = dom.incidentHref("abc", key);
    assert.ok(!decodeURIComponent(href).includes("private-description"));
    assert.equal(dom.openRoute(href).key, key);
    assert.equal(dom.openRoute("#/runs/abc/incidents/rank0%3Agrad_spike%3A250%3Aw").local, undefined);
    assert.equal(dom.openRoute("#/runs/abc/incidents/rank0%3Anon_finite%3A0%3Afile%2Fprivate").view, "unavailable");
    assert.equal(dom.openRoute("#/runs/%2e%2e").view, "missing");
    assert.equal(dom.openRoute("#/runs//abc").view, "missing");
  },
  "area evidence keeps applicable events, missing prerequisites and coverage separate"() {
    const device = { kind: "hardware_errors" };
    const model = { kind: "grad_spike" };
    const batch = { kind: "resume_data_mismatch" };
    const data = { incidents: [device, model, batch] };
    assert.deepEqual(L.areaEvidence("curves", data).incidents, [model]);
    assert.deepEqual(L.areaEvidence("data", data).incidents, [batch]);
    assert.deepEqual(L.areaEvidence("model", data).incidents, [model]);
    assert.deepEqual(L.areaEvidence("incidents", data).incidents, data.incidents);
    assert.deepEqual(L.areaEvidence("data", { incidents: [device] }).incidents, []);
  },
  "a late first visit cannot start rank reads in a second visit": onOpenPage(async (page) => {
    const run = "return";
    const asked = page.serve((path) => runAnswers(path.split("/")[3], { state: "finished" })(path));
    const { shell } = await page.open({ view: "run", run: "other" }, { polls: false });
    const answer = globalThis.fetch;
    for (const failed of [false, true]) {
      for (const again of [false, true]) {
        let release;
        const wait = new Promise((resolve) => { release = resolve; });
        globalThis.fetch = async (path, options) => {
          const response = await answer(path, options);
          if (path === "./v1/runs/return") {
            await wait;
            if (failed) throw Error("failed");
          }
          return response;
        };
        const late = shell.show({ view: "run", run });
        globalThis.fetch = answer;
        await shell.show({ view: "run", run: "other" });
        if (again) await shell.show({ view: "run", run });
        const before = asked.length;
        release();
        await late;
        assert.deepEqual(asked.slice(before), []);
        assert.equal(shell.shown().failures, 0);
      }
    }
  }),
  "detector coverage keeps its denominator through a filter and withdraws on a failed refresh": onOpenPage(async (page) => {
    const run = "detector-meter";
    let failed = false;
    const checks = Object.fromEntries(Object.keys(L.KIND_CLASS).map(kind => [kind, { value: "not_configured" }]));
    checks.grad_spike = { value: "checked", enough_history: true };
    const answer = runAnswers(run, { state: "finished", report: { kind_checks: checks } });
    page.serve(path => failed ? BUSY : answer(path));
    const { main, shell } = await page.open({ view: "incidents", run }, { polls: false });
    const meter = () => main.querySelector(".detector-total meter");
    await page.until(meter, () => main.querySelector(".detector-total").textContent);
    assert.equal(meter().getAttribute("max"), "44");
    const checked = Array.from(main.querySelectorAll(".detector-row")).filter(row => row.getAttribute("data-state") === "checked");
    assert.equal(meter().getAttribute("value"), String(checked.length));
    const search = main.querySelector(".detector-search");
    search.value = "grad_spike";
    search.listeners.input[0]();
    assert.equal(meter().getAttribute("value"), String(checked.length));
    failed = true;
    await shell.refresh();
    assert.equal(meter(), null);
    failed = false;
    await shell.refresh();
    assert.equal(meter().getAttribute("value"), String(checked.length));
  }),
  "run metadata retains disclosure and focus through refresh and read failure": onOpenPage(async (page) => {
    const run = "run-metadata";
    let fail = false;
    const answer = runAnswers(run, { state: "finished" });
    page.serve((path) => fail ? BUSY : answer(path));
    const { main, shell } = await page.open({ view: "run", run }, { polls: false });
    const details = main.querySelector(".run-details");
    assert.ok(details);
    details.open = true;
    const summary = details.querySelector("summary");
    summary.focus();
    for (fail of [true, false]) {
      await shell.refresh();
      assert.ok(main.querySelector(".run-details") === details && details.open);
      assert.ok(document.activeElement === summary);
    }
    await shell.show({ view: "model", run });
    assert.ok(main.querySelector(".run-details"));
  }),
  "compact navigation retains every destination, focus and layout through area changes": onOpenPage(async (page) => {
    const run = "navigation";
    const reads = page.serve(runAnswers(run, { state: "finished" }));
    const { main, shell } = await page.open({ view: "run", run }, { polls: false });
    const toggle = () => main.querySelector(".areas button");
    const button = toggle();
    assert.equal(button?.getAttribute("aria-expanded"), "true");
    button.focus();
    const count = reads.length;
    button.listeners.click[0]();
    assert.equal(reads.length, count);
    assert.ok(document.activeElement === button);
    for (const view of ["run", "curves", "incidents", "model", "data", "ranks"]) {
      if (view !== "run") await shell.show({ view, run });
      assert.equal(toggle().getAttribute("aria-expanded"), "false");
      const links = Array.from(main.querySelectorAll(".areas a"), (a) => a.getAttribute("href"));
      assert.deepEqual(links, Object.keys(L.AREAS).map((area) => L.routeHash({ view: area, run })));
      assert.equal(main.querySelector(".areas [aria-current]").getAttribute("href"), L.routeHash({ view, run }));
    }
    toggle().listeners.click[0]();
    assert.equal(toggle().getAttribute("aria-expanded"), "true");
    await shell.show({ view: "runs" });
    assert.equal(toggle(), null);
  }),
  "navigation retains selected occurrence and independent capture and judgment outcomes": onOpenPage(async (page) => {
    const run = "context";
    const event = { rank: 1, kind: "grad_spike", class: "observation", step: 0, attempt: 12, parameter: "proj" };
    page.serve(runAnswers(run, { state: "finished", ranks: [0, 1], attempt: 12, incidents: [event] }));
    const { main, shell } = await page.open({ view: "run", run }, { polls: false });
    const link = main.querySelector(".incident-row");
    const href = link.getAttribute("href");
    link.focus();
    await shell.show(dom.openRoute(href));
    assert.equal(main.querySelector(".areas [aria-current]").getAttribute("href"), L.routeHash({ view: "incidents", run }));
    assert.ok(main.querySelector(".areas button"));
    for (const view of ["model", "data", "curves", "ranks", "incidents"]) {
      await shell.show({ view, run });
      assert.equal(main.querySelector(".selected-event").getAttribute("href"), href);
      assert.equal(main.querySelector(".areas [aria-current]").getAttribute("href"), L.routeHash({ view, run }));
    }
    await shell.show({ view: "run", run });
    assert.equal(document.activeElement.getAttribute("href"), href);
    page.serve(runAnswers("other", { state: "finished", entry: { ended: { state: "closed", outcome: "raised" } } }));
    await shell.show({ view: "run", run: "other" });
    assert.equal(main.querySelector(".selected-event"), null);
    assert.deepEqual(L.captureOutcome("finished", { ranks: [{ ended: { state: "closed", outcome: "raised" } }] }),
      { ended: true, raised: true });
  }),
  "the loaded run filter is local and survives relisting and returning from a run": onOpenPage(async (page) => {
    const unsafe = "/home/hidden/file";
    const runs = ["alpha", "beta"].map((run_id) => ({ run_id, state: "finished", last_step: 9, ranks: 1, incidents: {}, name: unsafe,
      project: run_id === "alpha" ? "A\u202eB" : "Lab" }));
    const asked = page.serve((path) => path.startsWith("./v1/runs?") ? { runs } :
      runAnswers(path.split("/")[3], { state: "finished" })(path));
    const { main, shell } = await page.open({ view: "runs" }, { polls: false });
    assert.ok(!main.textContent.includes(unsafe));
    assert.ok(!main.textContent.includes("\u202e"));
    const search = main.querySelector("input[type]");
    const before = asked.length;
    search.value = "lab";
    search.listeners.input[0]();
    assert.equal(asked.length, before);
    const shown = () => Array.from(main.querySelectorAll(".run-cell a"), (link) => link.getAttribute("href"));
    assert.deepEqual(shown(), ["#/runs/beta"]);
    runs.push({ ...runs[1], run_id: "gamma" });
    await shell.refresh();
    assert.deepEqual(shown(), ["#/runs/beta", "#/runs/gamma"]);
    await shell.show({ view: "run", run: "beta" });
    await shell.show({ view: "runs" });
    assert.deepEqual(shown(), ["#/runs/beta", "#/runs/gamma"]);
    assert.ok(asked.every((url) => !url.includes("lab")));
  }),
  "area navigation admits valid run identifiers and rejects private or malformed addresses"() {
    for (const view of ["run", "curves", "incidents", "model", "data", "ranks"]) {
      const route = { view, run: "r.0_2" };
      assert.deepEqual(dom.openRoute(L.routeHash(route)), route);
    }
    for (const run of [".", "..", "a/b", "run 1", "a".repeat(256), "a\u202eb", "r\n"]) {
      assert.equal(dom.openRoute("#/runs/" + encodeURIComponent(run)).view, "missing");
    }
    assert.equal(dom.openRoute("#/runs/abc/local/unknown").view, "unavailable");
    assert.equal(dom.openRoute("#/runs/abc/incidents/rank0%3Agrad_spike%3A250%3Aw").key, "rank0:grad_spike:250:w");
  },
};
