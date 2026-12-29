import assert from "node:assert/strict";

import { atFixedClock } from "./fake-dom.mjs";
import { BUSY, NONE, onOpenPage, runAnswers } from "./open-page.mjs";
import * as L from "../../ui/js/logic.js";
import { listenReads, loadRun, readerFor, withReads } from "../../ui/js/run-data.js";

const run = { run_id: "evidence", state: "finished", last_step: 9, ranks: 2, status_written_ms: 1000, incidents: {} };
const status = { summary: "finished", run_state: { state: "healthy" }, ranks: [0, 1].map((rank) => ({ rank, attempt: 1, last_step: 9 })) };
const summary = (...groups) => ({ ...run, ranks: groups.map((threshold_group, rank) =>
  ({ ...status.ranks[rank], report: { attempt: 1, last_step: 9, threshold_group } })) });
const current = (ranks) => ranks.filter(L.hasCurrentReport).map((rank) => rank.rank);

export const tests = {
  "the overview and its projections need stored steps for a timeline and a judge action": onOpenPage(async (page) => {
    for (const view of ["run", "curves", "incidents", "model", "data"]) {
      const id = "before-steps-" + view;
      let last = null;
      let outcome = "raised";
      let failed = false;
      const route = { view, run: id };
      const entry = () => ({ ended: { state: "closed", outcome }, stream: "finished", attempt_without_steps: last === null });
      page.serve((path) => {
        if (failed) return BUSY;
        if (last === null && path.includes("/rows?")) return { rows: [], stored_through: null };
        return runAnswers(id, { state: "finished", entry: entry(), last, judged: null })(path);
      });
      const { main, shell } = await page.open(route, { polls: false });
      const verify = (steps) => {
        assert.equal(Boolean(main.querySelector(".ribbon")), steps, view);
        assert.equal(Boolean(main.querySelector(".commands button")), steps, view);
        assert.equal(Boolean(main.querySelector(".exception")), outcome === "raised", view);
      };
      verify(false);
      failed = true;
      await shell.refresh();
      verify(false);
      failed = false;
      outcome = "closed";
      await shell.refresh();
      verify(false);
      last = 0;
      await shell.refresh();
      verify(true);
      last = null;
      await shell.refresh();
      verify(false);
    }
  }),

  "the listing and the overview agree on an empty or unresolved step range"() {
    const empty = { last_step: null, ranks: [{ rank: 0, last_step: null }] };
    const listed = { ...run, last_step: null };
    const state = { summary: empty, status: empty, last: null };
    for (const [patch, last, noSteps, progress = null] of [
      [{ starts: [{ step: 0, through: 0 }] }, 0, true],
      [{}, null, true],
      [{ status: null }, null, false],
      [{ summary: { ...empty, last_step: undefined } }, null, false],
      [{ status: { ranks: [{ rank: 0, last_step: 1 }] } }, null, false],
      [{ starts: [{ step: 5, through: 19 }] }, 19, true],
      [{ status: null, starts: [{ step: 5, through: 19 }] }, 19, false, 19],
      [{ summary: { ...empty, last_step: 0 }, status: null }, 0, false, 0],
      [{ summary: { ...empty, state: "finished" }, status: null, starts: [{ step: 100 }] }, 100, false],
      [{ summary: { ...empty, ranks: [{ rank: 0, attempt: 2, last_step: null }] },
        status: null, starts: [{ step: 100, attempt: 1 }] }, 100, false],
    ]) {
      const read = { ...state, ...patch };
      const range = L.trainingRange(read);
      assert.deepEqual([range.last, range.noSteps], [last, noSteps]);
      assert.equal(L.listedEntry(listed, read).noSteps, noSteps);
      assert.equal(range.progress, progress);
    }
  },

  "a restart without steps keeps sampled storage separate from current progress": onOpenPage(async (page) => {
    for (const outcome of ["closed", "raised"]) for (const prior of ["reported", "unreported", "unsampled"]) {
      const id = "restart-" + outcome + "-" + prior;
      const base = "./v1/runs/" + id;
      const sampled = prior !== "unsampled";
      const report = prior === "reported" ? { attempt: 1, last_step: 100, threshold_group: 0 } : null;
      const entry = { attempt_without_steps: true, stream: "finished", ended: { state: "closed", outcome } };
      const summary = { ranks: [{ rank: 0, attempt: 2, last_step: null, report }], ranks_omitted: sampled ? 0 : 1 };
      const answer = runAnswers(id, { state: "finished", last: null, attempt: 2, entry, summary });
      const row = { ...run, run_id: id, last_step: null, ranks: sampled ? 1 : 2 };
      const reads = page.serve((path) => {
        if (path.startsWith("./v1/runs?")) return { runs: [row] };
        if (path.includes("/rows?")) return !sampled && path.includes("/ranks/0/") ? NONE :
          { rows: [{ attempt: 1, step: 100 }], stored_through: { attempt: 1, step: 100 } };
        return answer(path);
      });
      const list = await page.open({ view: "runs" }, { polls: false });
      assert.ok(!reads.some((path) => path.includes("/rows?")));
      assert.equal(Boolean(list.main.querySelector(".finding-note")), outcome === "raised");
      assert.ok(!list.main.querySelector(".mini-ribbon"));
      const overview = await page.open({ view: "run", run: id }, { polls: false });
      assert.ok(reads.includes(base + "/ranks/0/rows?page_size=1"));
      assert.ok(!reads.some((path) => path.includes("/ranks/1/rows?")));
      assert.ok(!overview.main.querySelector(".ribbon") && !overview.main.querySelector(".commands"));
      assert.equal(Boolean(overview.main.querySelector(".exception")), outcome === "raised");
      const data = await loadRun(id, { reports: false });
      assert.deepEqual([data.progress, data.noSteps, data.judged, data.hasJudge], [null, true, null, false]);
      assert.deepEqual([data.storedRank, data.first, data.last], sampled ? [0, 100, 100] : [null, null, null]);
      assert.deepEqual(L.earlierReports(data.ranks), report ? [0] : []);
      assert.equal(data.summary.ranks_omitted, summary.ranks_omitted);
    }
  }),

  "missing status does not fabricate coordinates before the first training row": onOpenPage(async (page) => {
    const id = "unresolved-first";
    let first = null;
    const answer = runAnswers(id, { state: null, judged: null });
    page.serve((path) => path.includes("/rows?") ?
      first === null ? NONE : { rows: [{ rank: 0, step: first, attempt: 1 }], stored_through: { attempt: 1, step: first } } : answer(path));
    const { main, shell } = await page.open({ view: "run", run: id }, { polls: false });
    assert.ok(!main.querySelector(".ribbon") && !main.querySelector(".commands"));
    first = 0;
    await shell.refresh();
    assert.ok(main.querySelector(".ribbon") && main.querySelector(".commands button"));
  }),

  "a close before training has its own evidence and clock without a plotted step": onOpenPage(async (page) => {
    for (const outcome of ["raised", "closed"]) for (const start of ["empty", "scalar", "busy"]) {
      const id = "before-training-" + outcome + "-" + start;
      const ended = { state: "closed", outcome, exception: outcome === "raised" ? "LoaderError" : undefined };
      const entry = { ended, stream: "finished", attempt_without_steps: start === "scalar" };
      let failed = false;
      let last = null;
      let written = 10000;
      const listed = () => ({ ...run, run_id: id, last_step: last, ranks: 1, status_written_ms: written });
      const answer = (path) => runAnswers(id, { state: "finished", entry, last,
        status: { written_at_ms: written } })(path);
      page.serve((path) => {
        if (path.startsWith("./v1/runs?")) return { runs: [listed()] };
        if (failed) return BUSY;
        if (last === null && path.includes("/rows?")) return start === "busy" ? BUSY : start === "scalar" ? { rows: [], stored_through: null } : NONE;
        return answer(path);
      });
      const status = answer("./v1/runs/" + id + "/status");
      const snapshot = L.listedEntry(listed(), { last, summary: answer("./v1/runs/" + id), status, at: written, incidents: [] });
      const row = L.listingModel({ entries: [snapshot] }, null, written).rows[0];
      assert.deepEqual(row.findings, L.raisedLines(status));
      assert.equal(L.runsCounts([row]).raised, outcome === "raised" ? 1 : 0);
      assert.equal(row.readAt, written);
      assert.deepEqual([row.view.first, row.view.last, row.view.judged], [null, null, null]);
      assert.ok(!row.live && !row.view.standing && row.state === "finished" && row.category === "partial");
      const { main, shell } = await atFixedClock(written, () => page.open({ view: "runs" }, { polls: false }));
      const verify = (at) => {
        assert.equal(main.querySelector(".details-age")?.getAttribute("data-age-ms"), String(at));
        assert.equal(Boolean(main.querySelector(".finding-note")), outcome === "raised");
        assert.ok(!main.querySelector(".stroke-clear") && !main.querySelector(".mini-ribbon") && !main.querySelector(".live-dot"));
      };
      verify(10000);
      written = 20000;
      failed = true;
      await atFixedClock(written, () => shell.refresh());
      assert.ok(main.querySelector(".failed-read"));
      verify(10000);
      if (outcome === "raised") assert.equal(main.querySelector(".finding-note").getAttribute("data-last-known"), "10000");
      written = 26000;
      failed = false;
      await atFixedClock(written, () => shell.refresh());
      verify(written);
      assert.ok(!main.querySelector(".failed-read"));
      last = 0;
      written = 32000;
      await atFixedClock(written, () => shell.refresh());
      assert.ok(main.querySelector(".mini-ribbon"));
    }
  }),

  "a live listing retries conflicting evidence without a new step and dates each read": onOpenPage(async (page) => {
    const id = "held-range";
    let conflict = true;
    const row = { ...run, run_id: id, state: "active", status_written_ms: 10000, ranks: 1, incidents: { invariant: 1 } };
    page.serve((path) => {
      if (path.startsWith("./v1/runs?")) return { runs: [row] };
      const last = conflict ? 14 : 9;
      return runAnswers(id, { last, status: { written_at_ms: 10000 }, entry: { seconds_since_progress: 3 },
        incidents: [{ kind: "hardware_errors", rank: 0, step: last, attempt: 1 }] })(path);
    });
    const { shell, main } = await atFixedClock(10000, () => page.open({ view: "runs" }, { polls: false }));
    assert.ok(!main.querySelector(".finding-note"));
    conflict = false;
    const read = globalThis.fetch;
    let now = 15000;
    globalThis.fetch = async (path, options) => {
      if (path === "./v1/runs/" + id) now = 19000;
      return read(path, options);
    };
    const clock = Date.now;
    try {
      Date.now = () => now;
      await shell.refresh();
    } finally {
      Date.now = clock;
      globalThis.fetch = read;
    }
    assert.ok(main.querySelector(".finding-note"));
    assert.equal(main.querySelector(".details-age").getAttribute("data-age-ms"), "19000");
    assert.equal(main.querySelector(".freshness").getAttribute("data-read-ms"), "15000");
    assert.equal(main.querySelector(".moved").getAttribute("data-age-ms"), "7000");
  }),

  "a listing qualifies its own details before showing an occurrence or a ribbon": onOpenPage(async (page) => {
    for (const [listed, detail, step] of [[100, 140, 140], [140, 100, 100], [null, 100, 100], [100, null, 100],
      [null, null, 100], [100, 100, 140], [100, undefined, 100]]) {
      const id = "range-" + [listed, detail, step].join("-");
      let phase = "first";
      page.serve((path) => {
        const last = phase === "recovered" ? step : listed;
        if (path.startsWith("./v1/runs?")) return { runs: [{ ...run, run_id: id, last_step: last,
          ranks: 1, status_written_ms: phase === "first" ? 1 : 2, incidents: { invariant: 1 } }] };
        if (phase === "failed") return BUSY;
        return runAnswers(id, { last: phase === "first" ? detail ?? step : step, state: "finished",
          summary: { last_step: phase === "first" ? detail : step },
          incidents: [{ rank: 0, kind: "hardware_errors", step, attempt: 1, xid: [79] }] })(path);
      });
      const { shell, main } = await atFixedClock(50000, () => page.open({ view: "runs" }, { polls: false }));
      const filter = main.querySelector("input[type]");
      filter.value = id;
      filter.listeners.input[0]();
      const exposed = () => Boolean(main.querySelector(".finding-note") || main.querySelector(".ribbon-cell svg"));
      assert.equal(exposed(), false, id);
      assert.ok(main.querySelector(".counts") && !main.querySelector(".details-age"), id);
      assert.ok(shell.shown().live, id);
      phase = "failed";
      await atFixedClock(55000, () => shell.refresh());
      assert.ok(main.querySelector(".failed-read") && !exposed(), id);
      phase = "recovered";
      await atFixedClock(61000, () => shell.refresh());
      assert.ok(main.querySelector(".finding-note") && !main.querySelector(".failed-read"), id);
    }
  }),

  "an attention count cannot suppress incomplete coverage on an incompatible read"() {
    const listing = { ...run, incidents: { invariant: 1 } };
    const hit = { kind: "hardware_errors", rank: 0, attempt: 1, step: 9 };
    const kept = { last: 9, counts: listing.incidents, summary: summary(0, 0), status, at: 1000, incidents: [hit] };
    for (const changed of [{ summary: { ...kept.summary, last_step: 10 } },
      { status: { ...status, ranks: [{ rank: 0, last_step: 12, attempt: 1 }] } },
      { incidents: [{ ...hit, through_step: 12 }] }, { first: 12 }, { first: 5, incidents: [{ ...hit, step: 3 }] },
      { starts: [{ step: 0, through: 12 }] }, { summary: { ...kept.summary, ranks: [
        { rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 12 } }] } }]) {
      const { rows } = L.listingModel({ entries: [L.listedEntry(listing, { ...kept, ...changed })] }, null, 1500);
      const counts = L.runsCounts(rows);
      assert.equal(counts.look, 1);
      assert.equal(counts.partial, 1);
      assert.equal(rows[0].readAt, null);
      assert.deepEqual(rows[0].findings, []);
    }
  },

  "a list redraw keeps the last focus chosen during an outstanding request": onOpenPage(async (page) => {
    for (const kind of ["changed", "initial", "failed", "removed", "search"]) {
      const ids = ["first", "second", "peer"].map((name) => "focus-" + kind + "-" + name);
      let changed = kind === "initial";
      page.serve((path) => {
        if (path.startsWith("./v1/runs?")) {
          if (changed && kind === "failed") return BUSY;
          return { runs: ids.filter((id) => !(changed && kind === "removed" && id === ids[1]))
            .map((run_id) => ({ ...run, run_id, ranks: 1, status_written_ms: changed ? 2 : 1 })) };
        }
        return runAnswers(path.split("/")[3], { state: "finished", incidents: changed ? [{ rank: 0, kind: "hardware_errors", step: 6 }] : [] })(path);
      });
      const { main, shell } = await page.open(kind === "initial" ? { view: "run", run: ids[0] } : { view: "runs" }, { polls: false });
      const link = (id) => Array.from(main.querySelectorAll(".run-cell a")).find((a) => a.getAttribute("href").endsWith(id));
      const input = () => main.querySelector("input[type]");
      if (!changed) link(ids[0]).focus();
      changed = true;
      const read = globalThis.fetch;
      let release;
      const waiting = new Promise((resolve) => { release = resolve; });
      let suspended = false;
      globalThis.fetch = async (path, options) => {
        if (kind === "failed" ? path.startsWith("./v1/runs?") : path === "./v1/runs/" + ids[2]) {
          suspended = true;
          await waiting;
        }
        return read(path, options);
      };
      const request = kind === "initial" ? shell.show({ view: "runs" }) : shell.refresh();
      try {
        await page.until(() => suspended, () => kind);
        (kind === "search" ? input() : link(ids[1])).focus();
      } finally {
        release();
        await request;
        globalThis.fetch = read;
      }
      assert.equal(document.activeElement === (kind === "search" ? input() : kind === "removed" ? main : link(ids[1])), true, kind);
    }
  }),

  "a failed reread of an incompatible listing keeps its failure and loses earlier evidence": onOpenPage(async (page) => {
    for (const [change, latest] of [["newer", 61], ["earlier", 40], ["same", 59]]) {
      const id = "incompatible-" + change;
      let state = "open";
      const event = { kind: "hardware_errors", rank: 0, attempt: 1, step: latest, xid: [79] };
      const listed = () => ({ ...run, run_id: id, last_step: state === "open" ? 59 : latest, ranks: 1,
        state: state === "open" ? "finished" : "unknown", status_written_ms: 30000,
        incidents: state !== "open" && latest === 59 ? { invariant: 1 } : {} });
      page.serve((path) => {
        if (path.startsWith("./v1/runs?")) return { runs: [listed()] };
        if (state === "failed") return BUSY;
        return runAnswers(id, { last: listed().last_step, state: "finished", incidents: state === "open" || latest !== 59 ? [] : [event],
          entry: { seconds_since_progress: 8, ended: { state: "closed", outcome: "raised" } }, status: { written_at_ms: 25000 } })(path);
      });
      const { main, shell } = await atFixedClock(30000, () => page.open({ view: "runs" }, { polls: false }));
      assert.ok(main.querySelector(".finding-note"));
      state = "failed";
      await atFixedClock(40000, () => shell.refresh());
      assert.ok(main.querySelector(".failed-read"), change);
      assert.ok(!main.querySelector(".finding-note") && !main.querySelector(".details-age"));
      assert.equal(main.querySelector(".moved").getAttribute("data-age-ms"), "30000");
      const model = L.listingModel({ entries: [L.listedEntry(listed(), { last: 59, at: 30000, summary: {}, incidents: [],
        status: { summary: "finished" }, failed: { error: BUSY } })] }, null, 40000);
      assert.equal(model.rows[0].state, "unknown");
      assert.ok(model.note && model.rows[0].view.note);
      state = "recovered";
      await atFixedClock(46000, () => shell.refresh());
      assert.ok(!main.querySelector(".failed-read"));
      assert.equal(main.querySelector(".details-age").getAttribute("data-age-ms"), "46000");
      assert.ok(main.querySelector(".finding-note"));
    }
  }),

  "a changed incident tally rejects superseded details even under a matching last step"() {
    const kept = { last: 9, at: 100, summary: summary(0, 0), status, counts: { invariant: 1 },
      incidents: [{ kind: "hardware_errors", rank: 0, step: 8 }], failed: { error: BUSY, at: 200 } };
    for (const incidents of [{}, { invariant: 2 }, { observation: 1 }, { invariant: 1, observation: 0 }]) {
      const entry = L.listedEntry({ ...run, incidents }, kept);
      const row = L.listingModel({ entries: [entry] }, null, 300).rows[0];
      assert.ok(row.view.failed);
      const compatible = incidents.invariant === 1;
      assert.equal(Boolean(row.findings.length), compatible);
      assert.equal(row.readAt, compatible ? 100 : null);
    }
  },

  "a rewound listing never publishes cached details beyond its last step"() {
    const newer = { ...run, run_id: "rolled", last_step: 140 };
    const kept = { summary: { ...newer, ranks: [] }, last: 140, incidents: [{ kind: "grad_spike", step: 140 }], first: 0, at: 1 };
    const older = { ...newer, last_step: 100 };
    const model = L.listingModel({ entries: [L.listedEntry(older, kept)] }, null, 1500);
    const row = model.rows[0];
    assert.equal(row.readAt, null);
    assert.deepEqual(row.findings, []);
    assert.deepEqual(row.view.incidents, []);
  },

  "search publishes the list and its details together across delayed or interrupted refresh": onOpenPage(async (page) => {
    const id = "publish-first", peer = "publish-peer";
    let step = 100;
    const runs = () => [id, peer].map((run_id) => ({ ...run, run_id, ranks: 1, status_written_ms: step, last_step: step }));
    const asked = page.serve((path) => {
      if (path.startsWith("./v1/runs?")) return { runs: runs() };
      const run = path.split("/")[3];
      return runAnswers(run, { last: step, state: "finished", incidents: [{ rank: 0, kind: "hardware_errors", step, xid: [79] }] })(path);
    });
    const { main, shell } = await page.open({ view: "runs" }, { polls: false });
    const observed = () => {
      const input = main.querySelector("input[type]");
      input.value = id;
      input.listeners.input[0]();
      const row = main.querySelector("tbody tr");
      return [row.querySelector(".num-cell").textContent, row.querySelector(".finding-note").textContent];
    };
    const original = observed();
    for (const interrupt of [false, true]) {
      const before = observed();
      step += 40;
      let release;
      const held = new Promise((resolve) => { release = resolve; });
      const fetch = globalThis.fetch;
      globalThis.fetch = async (path, options) => {
        if (path === "./v1/runs/" + peer) await held;
        return fetch(path, options);
      };
      asked.length = 0;
      const reading = shell.refresh();
      try {
        await page.until(() => asked.includes("./v1/runs/" + id + "/ranks/0/rows?page_size=1"), () => asked.join());
        await new Promise((resolve) => setImmediate(resolve));
        assert.deepEqual(observed(), before);
        if (interrupt) await shell.show({ view: "run", run: "elsewhere" });
      } finally {
        release();
        await reading;
        globalThis.fetch = fetch;
      }
      if (!interrupt) {
        assert.notDeepEqual(observed(), original);
        assert.equal(observed()[0], String(step));
      } else assert.equal(shell.shown().route.run, "elsewhere");
    }
  }),

  "detail failures advance their own finding and exception ages while the list answers": onOpenPage(async (page) => {
    const id = "retained-clocks";
    const entry = { ended: { state: "closed", outcome: "raised" } };
    let failed = false;
    const answer = runAnswers(id, { state: "finished", entry, incidents: [{ rank: 0, step: 5, kind: "grad_spike" }] });
    page.serve((path) => path.startsWith("./v1/runs?") ?
      { runs: [{ ...run, run_id: id, ranks: 1, status_written_ms: failed ? 2 : 1 }] } : failed ? BUSY : answer(path));
    const at = (seconds, fn) => atFixedClock(200000 + seconds * 1000, fn);
    const { main, shell } = await at(0, () => page.open({ view: "runs" }, { polls: false }));
    failed = true;
    await at(59, () => shell.refresh());
    assert.equal(shell.shown().failures, 0);
    const filter = main.querySelector("input[type]");
    await at(59, () => { filter.value = "retained"; filter.listeners.input[0](); });
    const states = () => Array.from(main.querySelectorAll(".finding-note"), (item) => item.textContent);
    const previous = states();
    assert.ok(previous.length > 1);
    await at(61, () => shell.tick());
    assert.deepEqual(states(), previous.map((text) => L.retimeLastKnown(text, 200000, 261000)));
    assert.notDeepEqual(states(), previous);
    failed = false;
    await at(65, () => shell.refresh());
    assert.ok(states().every((text) => !L.isLastKnownText(text)));
  }),

  "the list filter follows unchanged rows after a detail refresh": onOpenPage(async (page) => {
    const id = "detail-refreshed";
    const answers = runAnswers(id, { state: "active", status: { refresh_seconds: 120 } });
    page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [{ ...run, state: "active", run_id: id, ranks: 1 }] } : answers(path));
    const { main, shell } = await atFixedClock(100000, () => page.open({ view: "runs" }, { polls: false }));
    await atFixedClock(180000, () => shell.refresh());
    const filter = main.querySelector("input[type]");
    const age = () => main.querySelector(".details-age").getAttribute("data-age-ms");
    assert.equal(age(), "180000");
    filter.value = "detail";
    filter.listeners.input[0]();
    assert.equal(age(), "180000");
  }),

  "filtered details retain their own clock through relisting and failure": onOpenPage(async (page) => {
    const id = "age-chronology";
    const entry = { ended: { state: "closed", outcome: "raised" } };
    const answers = runAnswers(id, { state: "finished", entry });
    let failed = false;
    page.serve((path) => path.startsWith("./v1/runs?") ? failed ? BUSY : { runs: [{ ...run, run_id: id, ranks: 1 }] } : answers(path));
    const { main, shell } = await atFixedClock(100000, () => page.open({ view: "runs" }, { polls: false }));
    await atFixedClock(3700000, () => shell.refresh());
    failed = true;
    await atFixedClock(3710000, () => shell.refresh());
    for (const time of [3711000, 3712000]) {
      await atFixedClock(time, () => {
        const filter = main.querySelector("input[type]");
        filter.value = "age";
        filter.listeners.input[0]();
        shell.tick();
        assert.equal(main.querySelector(".finding-note").getAttribute("data-last-known"), "100000");
        assert.equal(main.querySelector(".details-age").getAttribute("data-age-ms"), "100000");
      });
    }
    failed = false;
    await atFixedClock(3720000, () => shell.refresh());
    assert.equal(main.querySelector(".finding-note").getAttribute("data-last-known"), null);
  }),

  "a changed part count preserves earlier attempts without attributing same-attempt replacements to them"() {
    const rank = (n, attempt, behind) => ({ rank: n, attempt: 2, last_step: 9,
      report: { attempt, last_step: 9, training_parts: 1, behind, threshold_group: 0 } });
    const verdict = (ranks, pending = true) => {
      const status = { run_state: { state: "unknown" }, ranks: ranks.map(({ rank, attempt, last_step }) => ({ rank, attempt, last_step })) };
      return L.verdictLines({ ranks: L.summaryRanks(L.joinRanks(ranks, status)), status, incidents: [], first: 0, last: 9, pending });
    };
    for (const pending of [false, true]) {
      const older = verdict([rank(0, 1, false), rank(1, 1, false)], pending);
      assert.deepEqual(verdict([rank(0, 1, true), rank(1, 1, true)], pending), older);
      const changed = verdict([rank(1, 2, true)], pending);
      assert.equal(changed.standing.reported, 0);
      assert.equal(changed.standing.judged, null);
      assert.equal(changed.lead, L.judgedFact({ ranks: [rank(1, 2, true)], judged: null, last: 9 }));
      assert.notEqual(changed.lead, verdict([rank(1, 1, false)], pending).lead);
      const mixed = verdict([rank(0, 1, true), rank(1, 2, true)], pending);
      assert.deepEqual(mixed.standing.unreported, [0, 1]);
      assert.equal(mixed.lead, [verdict([rank(0, 1, false)], pending).lead, changed.lead].join(" "));
      const invalid = rank(1, 2, false);
      invalid.report.threshold_group = null;
      const thresholds = verdict([invalid], pending).lead;
      assert.equal(verdict([rank(0, 2, true), invalid], pending).lead, [thresholds, changed.lead].join(" "));
      const partial = verdict([rank(0, 1, true), rank(1, 2, false)], pending);
      assert.equal(partial.standing.reported, 1);
      const missing = { ...rank(0, 1, false), report: null };
      assert.notEqual(partial.lead, verdict([missing, rank(1, 2, false)], pending).lead);
    }
  },

  "a mixed append revokes the judged prefix despite a known later stored step"() {
    const detail = { rank: 0, attempt: 2, last_step: 6, training_parts: 1, behind: true };
    const rank = { rank: 0, attempt: 2, last_step: 7, report: { ...detail, threshold_group: 0 } };
    const ranks = [rank];
    assert.equal(L.judgedThrough(ranks, 7, 5), 6);
    const before = L.judgeProgress(ranks);
    rank.report.history_changed = true;
    assert.equal(L.judgedThrough(ranks, 7, 5), null);
    assert.equal(L.runStanding({ ranks, last: 7, first: 5 }).behind, false);
    assert.equal(L.reportMatches(detail, rank.report, 0, 7), false);
    assert.notEqual(L.judgeProgress(ranks), before);
    rank.report = { ...rank.report, behind: false, history_changed: false, training_parts: 3, last_step: 7 };
    assert.equal(L.judgedThrough(ranks, 7, 4), 7);
  },

  "only the matching comparison contributes duplicate batches, drift and probe incidents"() {
    const detail = summary(0, 0);
    const reports = detail.ranks.map(({ rank, report }) => ({ rank, ...report }));
    const twice = { kind: "duplicate_batches", step: 5 };
    const drift = { kind: "replica_drift", step: 6, source: "replica" };
    const probe = { kind: "replica_activation_mismatch", step: 7 };
    const silent = { kind: "rank_silent", step: 8 };
    const local = { kind: "non_finite", rank: 1, step: 9 };
    const replica = { covers: { 0: [1, 9], 1: [1, 9] }, replica_drift: [drift], probe: { incidents: [probe] } };
    const answer = { ...status, incidents: [twice, silent], replica };
    const current = [twice, drift, probe, silent, local];
    const read = () => L.mergeIncidents([local], answer, reports);
    assert.deepEqual(read(), current);
    reports[1].behind = true;
    assert.deepEqual(read(), [silent, local]);
    delete reports[1].behind;
    for (const report of reports) report.training_parts = 1;
    assert.deepEqual(read(), [silent, local]);
    replica.training_parts = { 0: 1, 1: 1 };
    assert.deepEqual(read(), current);
    reports[1].training_parts = 2;
    assert.deepEqual(read(), [silent, local]);
    replica.training_parts[1] = 2;
    assert.deepEqual(read(), current);
    reports[1].history_changed = true;
    assert.deepEqual(read(), [silent, local]);
    delete reports[1].history_changed;
    replica.covers[0] = [1, 8];
    assert.deepEqual(read(), [silent, local]);
    replica.covers[0] = [1, 9];
    replica.remake_pending = true;
    assert.deepEqual(read(), [silent, local]);
    detail.ranks.forEach(({ rank, report }) => { report.training_parts = reports[rank].training_parts; });
    assert.equal(L.comparisonChanged(detail, answer), true);
    delete replica.remake_pending;
    assert.equal(L.comparisonChanged(detail, answer), false);
    assert.deepEqual(read(), current);
  },

  "the run status needs integer tokens for a marked comparison and keeps unrelated numbers": onOpenPage(async (page) => {
    const id = "marked-status";
    let token = "1";
    const answers = runAnswers(id, { state: "finished", ranks: [0, 1] });
    page.serve((path) => {
      const answer = answers(path);
      if (path.endsWith("/" + id)) answer.ranks.forEach(({ rank, report }) => { report.training_parts = rank + 1; });
      return answer;
    });
    const fetch = globalThis.fetch;
    globalThis.fetch = async (path, options) => {
      if (!path.endsWith("/status")) return fetch(path, options);
      const answer = answers(path);
      answer.replica.training_parts = { 0: "token", 1: 2 };
      answer.refresh_seconds = 2.5;
      return new Response(JSON.stringify(answer).replace('"token"', token));
    };
    const check = async (pending) => {
      const data = await loadRun(id, { reports: false });
      assert.equal(data.pending, pending, token);
      assert.equal(data.status.refresh_seconds, 2.5);
      assert.equal(L.runStanding(data).mark, pending ? "not_checked" : "clear");
    };
    await check(false);
    for (token of ["1.0", "1e0", "1.0000000000000001", "1.5"]) await check(true);
    token = "1";
    const parse = JSON.parse;
    try {
      JSON.parse = (source, reviver) => parse(source, reviver && function (key, value) { return reviver.call(this, key, value); });
      await check(true);
    } finally {
      JSON.parse = parse;
    }
    await check(false);
    const raw = globalThis.fetch;
    globalThis.fetch = async (path, options) => {
      const answer = await raw(path, options);
      return { ok: answer.ok, status: answer.status, json: () => answer.json() };
    };
    await check(true);
  }),

  "late training parts reopen a judged tip on the list, run and incident until judgment catches up": onOpenPage(async (page) => {
    const finding = { rank: 0, attempt: 1, kind: "grad_spike", class: "anomaly", step: 4 };
    for (const view of ["runs", "run", "incident"]) {
      const id = "late-part-" + view;
      let generation = 1;
      let behind = false;
      let written = Date.now();
      const asked = page.serve((path) => {
        if (path.startsWith("./v1/runs?")) return { runs: [{ ...run, run_id: id, ranks: 1, state: "active", status_written_ms: written }] };
        const report = { training_parts: generation, behind };
        const answer = runAnswers(id, { incidents: view === "incident" ? [finding] : [], report })(path);
        if (path.endsWith("/" + id)) Object.assign(answer.ranks[0].report, report);
        if (path.endsWith("/status")) answer.replica.training_parts = { 0: generation };
        return answer;
      });
      const { main, shell } = await page.open({ view, run: id, key: L.incidentKey(finding) }, { polls: false });
      const live = () => Boolean(main.querySelector(".live-dot"));
      assert.equal(live(), true, view);
      behind = true;
      written++;
      await shell.refresh();
      assert.equal(live(), false, view);
      assert.equal(main.querySelectorAll(".stroke-clear").length, 0, view);
      if (view !== "runs") assert.ok(main.querySelector(".ribbon .open"), view);
      behind = false;
      generation++;
      written++;
      await shell.refresh();
      assert.equal(live(), true, view);
      if (view === "incident") assert.equal(asked.filter((path) => path.endsWith("/report")).length, 0);
    }
  }),

  "a changed training history has no judged prefix, while ordinary forward lag keeps one"() {
    const detail = summary(0, 0);
    for (const { report } of detail.ranks) report.training_parts = 1;
    const covered = { ...status, replica: { covers: { 0: [1, 9], 1: [1, 9] }, training_parts: { 0: 1, 1: 1 } } };
    const ranks = L.joinRanks(detail.ranks, covered);
    const before = L.judgeProgress(ranks, covered);
    ranks[1].report.behind = true;
    assert.deepEqual(current(ranks), [0]);
    assert.equal(L.judgeOwes(ranks, covered), true);
    assert.notEqual(L.judgeProgress(ranks, covered), before);
    assert.equal(L.clearStanding({ ranks, last: 9 }).whole, false);
    assert.equal(L.runStanding({ ranks, status: covered, last: 9 }).mark, "not_checked");
    assert.ok(L.judgedThrough(ranks, 9, 0) < 0);
    assert.equal(L.judgedThrough([ranks[1]], 9, 0), null);
    ranks[1].report.last_step = 8;
    assert.equal(L.judgedThrough(ranks, 9, 0), 8);
    assert.equal(L.reportMatches(ranks[1].report, ranks[1].report, 1, 9), true);
  },

  "the report and summary must name the same training parts, including across a racing append"() {
    const legacy = { attempt: 1, last_step: 9 };
    const marked = { ...legacy, training_parts: 2 };
    assert.equal(L.reportMatches(legacy, legacy), true);
    assert.equal(L.reportMatches(marked, marked), true);
    assert.equal(L.reportMatches({ ...marked, behind: true }, marked), false);
    for (const report of [legacy, { ...marked, training_parts: 1 }]) {
      assert.equal(L.reportMatches(report, marked), false);
      assert.equal(L.reportMatches(marked, report), false);
    }
    for (const training_parts of [0, -1, true, null, "2", 2.1, 2 ** 53]) {
      const bad = { ...legacy, training_parts };
      assert.equal(L.reportMatches(bad, bad), false);
    }
    for (const judge_revision of [9, 10]) assert.equal(L.reportMatches({ ...legacy, judge_revision }, legacy), false);
  },

  "same-step rank and comparison replacements must agree on the training parts of every rank"() {
    const detail = summary(0, 0);
    const incident = { kind: "batch_plan_mismatch", step: 4, ranks: [0, 1] };
    const replica = { covers: { 0: [1, 9], 1: [1, 9] }, made_with: { batch_plan: 1 },
      batch_plan: { v: 1, categories: { units: {}, plan_inconsistent: {} }, incidents: [incident], not_checked: [], check: { value: "checked" } } };
    const check = (extra, pending) => {
      const answer = { ...status, replica: { ...replica, ...extra } };
      const reports = detail.ranks.map(({ rank, report }) => ({ ...report, rank }));
      assert.equal(L.comparisonChanged(detail, answer), pending);
      assert.equal(L.judgeOwes(L.joinRanks(detail.ranks, answer), answer), pending);
      assert.deepEqual(L.mergeIncidents([], answer, reports), pending ? [] : [incident]);
    };
    check({}, false);
    check({ training_parts: { 0: 1, 1: 2 } }, true);
    check({ made_with: { batch_plan: 1, judge_revision: 9 } }, true);
    detail.ranks[0].report.training_parts = 1;
    detail.ranks[1].report.training_parts = 2;
    check({}, true);
    for (const training_parts of [null, [1, 2], { 0: 1 }, { 0: 1, 1: 1 }, { 0: 1, 1: 2, 2: 1 }, { 0: 1, 1: "2" }]) {
      check({ training_parts }, true);
    }
    check({ training_parts: { 0: 1, 1: 2 } }, false);
    const asked = (training_parts) => L.reportsAsked(run, { last: run.last_step, summary: detail,
      status: { ...status, replica: { ...replica, made_with: { loss_weighting: 1 }, training_parts } } });
    assert.deepEqual(asked({ 0: 1, 1: 2 }), [0]);
    assert.deepEqual(asked({ 0: 1, 1: 1 }), [0, 1]);
    detail.ranks[1].report.behind = true;
    check({ training_parts: { 0: 1, 1: 2 } }, true);
  },

  "a cached report at the same step cannot fill in for a new training history": onOpenPage(async (page) => {
    const id = "new-training-parts";
    let listed = 1;
    let served = 1;
    const asked = page.serve((path) => {
      const answer = runAnswers(id, { report: { training_parts: served } })(path);
      if (path.endsWith("/" + id)) answer.ranks[0].report.training_parts = listed;
      if (path.endsWith("/status")) answer.replica.training_parts = { 0: listed };
      return answer;
    });
    const release = listenReads(id, () => {});
    const now = Date.now();
    try {
      assert.equal((await loadRun(id)).judged, 9);
      listed++;
      const raced = await loadRun(id);
      assert.deepEqual(raced.reports, []);
      assert.equal(raced.judged, null);
      assert.equal(raced.reading.pending, 1);
      served++;
      const fresh = await atFixedClock(now + 11000, () => loadRun(id));
      assert.equal(fresh.judged, 9);
      assert.equal(fresh.reports[0].training_parts, 2);
      asked.length = 0;
      assert.equal((await loadRun(id)).judged, 9);
      assert.equal(asked.filter((path) => path.endsWith("/report")).length, 0);
    } finally {
      release();
    }
  }),

  "a newer report response keeps a finished run polling for the matching summary": onOpenPage(async (page) => {
    const id = "newer-than-summary";
    let generation = 1;
    page.serve((path) => {
      const answer = runAnswers(id, { state: "finished", report: { training_parts: 2 } })(path);
      if (path.endsWith("/" + id)) answer.ranks[0].report.training_parts = generation;
      if (path.endsWith("/status")) answer.replica.training_parts = { 0: generation };
      return answer;
    });
    const release = listenReads(id, () => {});
    try {
      const raced = await loadRun(id);
      assert.equal(raced.judged, null);
      assert.equal(L.waitsForJudge(raced.ranks, raced.status, 0, raced.pending), true);
      generation++;
      const fresh = await loadRun(id);
      assert.equal(fresh.judged, 9);
      assert.equal(L.waitsForJudge(fresh.ranks, fresh.status, 0, fresh.pending), false);
    } finally {
      release();
    }
  }),

  "a matching report needs the judge's numeric threshold marker before any kind can clear"() {
    const ranks = L.joinRanks(summary(0, 0).ranks, status);
    const read = (...values) => L.judgedRanks(ranks, values.map((thresholds, rank) => ({ rank, attempt: 1, last_step: 9, thresholds })));
    const good = { spike_sustain: 3 };
    for (const thresholds of [undefined, null, {}, [], { spike_sustain: "3" }, { spike_sustain: 2 }, { spike_sustain: true }]) {
      const judged = read(thresholds, thresholds);
      assert.deepEqual(current(judged), []);
      assert.equal(L.judgedThrough(judged, 9, 0), null);
      assert.equal(L.clearStanding({ ranks: judged, last: 9 }).mark, "unknown");
      assert.deepEqual(current(read(good, thresholds)), [0]);
    }
    assert.deepEqual(current(read(good, good)), [0, 1]);
    assert.deepEqual(current(read(good, { ...good, starve_window: 20 })), []);
  },

  "missing thresholds in every served report keep the run ribbon and clear mark open": onOpenPage(async (page) => {
    page.serve(runAnswers("no-thresholds-listed", { state: "finished", ranks: [0, 1],
      report: (rank) => ({ thresholds: rank ? {} : undefined }) }));
    const { main } = await page.open({ view: "run", run: "no-thresholds-listed" }, { polls: false });
    assert.ok(main.querySelector(".ribbon .open"));
    assert.equal(main.querySelectorAll(".checked-bar .fill-clear").length, 0);
    assert.equal(main.querySelectorAll(".checked-legend .stroke-clear").length, 0);
  }),

  "a same-step change to either rank invalidates the old comparison and converges": onOpenPage(async (page) => {
    for (const changed of [0, 1]) {
      const id = "group-change-" + changed;
      let ratios = [1, 1];
      const asked = page.serve((path) => {
        const answer = runAnswers(id, { ranks: [0, 1],
          report: (rank) => ({ thresholds: { spike_sustain: 3, starve_ratio: ratios[rank] } }) })(path);
        if (path.endsWith("/" + id)) answer.ranks[1].report = { ...answer.ranks[1].report, threshold_group: ratios[0] === ratios[1] ? 0 : 1 };
        return answer;
      });
      const release = listenReads(id, () => {});
      try {
        const check = async (expected) => {
          const data = await loadRun(id);
          assert.equal(data.judged, expected);
          assert.deepEqual(data.reports.map((report) => report.thresholds.starve_ratio), ratios);
        };
        await check(9);
        ratios[changed] = 2;
        await check(null);
        ratios[1 - changed] = 2;
        await check(9);
        asked.length = 0;
        await check(9);
        assert.equal(asked.filter((path) => path.endsWith("/report")).length, 0);
      } finally {
        release();
      }
    }
  }),

  "a comparison disputed during the first read is fetched again even with the same summary": onOpenPage(async (page) => {
    const id = "stable-summary-race";
    let settled = false;
    page.serve((path) => runAnswers(id, { ranks: [0, 1],
      report: (rank) => ({ thresholds: { spike_sustain: 3, starve_ratio: settled ? 1 : rank } }) })(path));
    const release = listenReads(id, () => {});
    try {
      const raced = await loadRun(id);
      assert.equal(raced.judged, null);
      settled = true;
      assert.equal((await loadRun(id)).judged, 9);
    } finally {
      release();
    }
  }),

  "a proven summary cannot close the ribbon during a failed or timed-out full read": onOpenPage(async (page) => {
    const id = "confirmed-detail";
    const answer = runAnswers(id);
    let failed = true;
    const asked = page.serve((path) => path.endsWith("/report") && failed ? BUSY : answer(path));
    const brief = await loadRun(id, { reports: false });
    assert.equal(brief.judged, 9);
    assert.equal(asked.filter((path) => path.endsWith("/report")).length, 0);
    const now = Date.now();
    const { main, shell } = await atFixedClock(now, () => page.open({ view: "run", run: id }, { polls: false }));
    assert.ok(main.querySelector(".ribbon .open"));
    assert.equal(main.querySelectorAll(".live-dot").length, 0);
    assert.equal(main.querySelectorAll(".stroke-clear").length, 0);
    failed = false;
    await atFixedClock(now + 11000, () => shell.refresh());
    assert.equal(main.querySelectorAll(".ribbon .open").length, 0);
    assert.ok(main.querySelector(".live-dot"));

    const delayed = "delayed-detail";
    const answers = runAnswers(delayed);
    page.serve(answers);
    let resolve;
    const gate = new Promise((done) => { resolve = done; });
    const reader = readerFor(delayed, () => gate);
    const release = listenReads(delayed, () => {});
    try {
      const data = await loadRun(delayed, { wait: 1 });
      assert.equal(data.reading.pending, 1);
      assert.equal(data.judged, null);
      assert.equal(L.runStanding(data).judged, null);
      resolve(answers("./v1/runs/" + delayed + "/ranks/0/report"));
      await reader.pass;
      const done = withReads(data, reader);
      assert.equal(done.judged, 9);
      assert.equal(L.runStanding(done).judged, 9);
    } finally {
      resolve(null);
      await reader.pass;
      release();
    }
  }),

  "an isolated missing-rank change refreshes the live dot and recovers on run and incident views": onOpenPage(async (page) => {
    const finding = { rank: 0, attempt: 1, kind: "grad_spike", class: "anomaly", step: 4 };
    for (const view of ["run", "incident"]) {
      const id = "missing-only-" + view;
      const answers = runAnswers(id, { incidents: [finding] });
      let extra = {};
      page.serve((path) => path.endsWith("/status") ? { ...answers(path), ...extra } : answers(path));
      const { main, shell } = await page.open({ view, run: id, key: L.incidentKey(finding) }, { polls: false });
      const live = () => Boolean(main.querySelector(".live-dot"));
      assert.equal(live(), true, view);
      for (const missing of [{ missing_ranks: [2] }, { missing_ranks_omitted: 1 }]) {
        extra = missing;
        await shell.refresh();
        assert.equal(live(), false, view);
        extra = {};
        await shell.refresh();
        assert.equal(live(), true, view);
      }
    }
  }),

  "a missing or delayed rank read cannot clear a null threshold group": onOpenPage(async (page) => {
    for (const [mode, response] of [["absent", NONE], ["busy", BUSY], ["pending", null]]) {
      const id = "threshold-proof-" + mode;
      const answers = runAnswers(id);
      page.serve((path) => {
        if (path.endsWith("/report")) return response;
        const answer = answers(path);
        if (path.endsWith("/" + id)) answer.ranks[0].report.threshold_group = null;
        return answer;
      });
      let resolve;
      const gate = new Promise((done) => { resolve = done; });
      const reader = mode === "pending" ? readerFor(id, () => gate) : readerFor(id);
      const release = listenReads(id, () => {});
      try {
        const data = await loadRun(id, { wait: mode === "pending" ? 1 : 500 });
        assert.equal(data.judged, null, mode);
        assert.deepEqual(current(L.judgedRanks(data.ranks, data.reports)), [], mode);
        assert.equal(L.ribbonJudged(data), data.first - 1);
        assert.equal(data.reading.read, 0);
        assert.equal(data.reading.pending + data.reading.failed.length, 1);
        if (mode === "pending") {
          resolve(answers("./v1/runs/" + id + "/ranks/0/report"));
          await reader.pass;
          assert.equal(withReads(data, reader).reading.read, 1);
        }
      } finally {
        resolve(null);
        await reader.pass;
        release();
      }
    }
  }),

  "JavaScript number equality cannot override a disagreement in the served groups"() {
    const ranks = L.joinRanks(summary(0, 1).ranks, status);
    for (const extra of [{ starve_ratio: 1 }, { starve_window: 20 }]) {
      const reports = ranks.map(({ rank }) => ({ rank, attempt: 1, last_step: 9, thresholds: { spike_sustain: 3, ...extra } }));
      assert.deepEqual(current(L.judgedRanks(ranks, reports)), []);
    }
  },

  "out-of-range written and derived status dates cannot break incident coverage"() {
    const incident = { kind: "rank_silent", ranks: [0] };
    for (const [written_at_ms, seconds_since_progress] of [[1e16, 1], [1, 1e16], [1, 1e308]]) {
      const entry = { rank: 0, state: "silent", seconds_since_progress };
      const status = { summary: "active", server_running: true, refresh_seconds: 5, written_at_ms, ranks: [entry] };
      const ranks = L.joinRanks([{ rank: 0 }], status);
      assert.doesNotThrow(() => L.coverageNow({ incident, ranks, status }));
      assert.equal(L.heardAt(entry, status), null);
      if (written_at_ms === 1e16) assert.equal(L.statusLook(null, status, 0, "active").old, true);
    }
  },

  "live dots require current reports covering the stored step on each of the three views": onOpenPage(async (page) => {
    const finding = { rank: 0, attempt: 1, kind: "grad_spike", class: "anomaly", step: 4 };
    for (const view of ["runs", "run", "incident"]) {
      for (const mode of ["absent", "disagree", "behind", "missing", "current"]) {
        const id = "dot-" + view + "-" + mode;
        const incidents = view === "incident" ? [finding] : [];
        page.serve((path) => {
          if (path.startsWith("./v1/runs?")) return { runs: [{ ...run, run_id: id, state: "active", status_written_ms: Date.now() }] };
          const answer = runAnswers(id, { ranks: [0, 1], incidents, judged: mode === "behind" ? 8 : 9,
            report: (rank) => ({ thresholds: mode === "absent" ? undefined : { spike_sustain: 3, starve_ratio: mode === "disagree" ? rank : 1 } }) })(path);
          if (mode === "missing" && path.endsWith("/status")) answer.missing_ranks = [2];
          if (path.endsWith("/" + id)) {
            for (const { report, rank } of answer.ranks) report.threshold_group = mode === "absent" ? null : mode === "disagree" ? rank : 0;
          }
          return answer;
        });
        const { main } = await page.open({ view, run: id, key: L.incidentKey(finding) }, { polls: false });
        assert.equal(Boolean(main.querySelector(".live-dot")), mode === "current", id);
      }
    }
  }),

  "the runs list needs comparable threshold evidence for every eligible rank"() {
    const view = (detail) => L.rowView({ run, kept: { last: run.last_step, summary: detail, status } });
    for (const groups of [[null, null], [undefined, undefined], [0, 1], [0, null], ["0", "0"]]) {
      assert.equal(view(summary(...groups)).mark, "not_checked");
      assert.ok(view(summary(...groups)).judged < 0);
    }
    assert.equal(view(summary(0, 0)).mark, "clear");
    assert.equal(view({ ...summary(0, 0), ranks_omitted: 1 }).mark, "not_checked");
  },

  "a list cannot clear when the report changed after the summary was read": onOpenPage(async (page) => {
    const answers = runAnswers("summary-race", { state: "finished", ranks: [0, 1] });
    let revised = false;
    page.serve((path) => {
      if (path.startsWith("./v1/runs?")) return { runs: [{ ...run, run_id: "summary-race" }] };
      const answer = answers(path);
      if (path.endsWith("/1/report")) answer.thresholds = revised ? { spike_sustain: 3 } : {};
      return answer;
    });
    const { main, shell } = await page.open({ view: "runs" }, { polls: false });
    assert.equal(main.querySelectorAll(".mark-cell .stroke-clear").length, 0);
    revised = true;
    await shell.refresh();
    assert.equal(main.querySelectorAll(".mark-cell .stroke-clear").length, 1);
  }),

  "the incident view uses threshold groups without fetching reports and keeps the incident": onOpenPage(async (page) => {
    const incident = { rank: 0, attempt: 1, kind: "grad_spike", class: "anomaly", step: 4 };
    const answers = runAnswers(run.run_id, { state: "finished", ranks: [0, 1], incidents: [incident] });
    let detail;
    const asked = page.serve((path) => path.endsWith("/evidence") ? detail : answers(path));
    const read = async (value) => {
      detail = value;
      const data = await loadRun(run.run_id, { reports: false, incident: L.incidentKey(incident) });
      assert.deepEqual(data.incidents, [incident]);
      return current(data.ranks);
    };
    assert.deepEqual(await read(summary(0, 1)), []);
    assert.deepEqual(await read(summary(null, null)), []);
    assert.deepEqual(await read(summary(undefined, undefined)), []);
    assert.deepEqual(await read({ ...summary(0, 0), ranks_omitted: 1 }), []);
    assert.deepEqual(await read({ ...summary(0), world_size: 2 }), []);
    assert.deepEqual(await read(summary(0, 0)), [0, 1]);
    const behind = summary(0, 1);
    behind.ranks[1].report.last_step = 8;
    assert.deepEqual(await read(behind), [0, 1]);
    const earlier = summary(0, 1);
    earlier.ranks[1].report.attempt = 0;
    assert.deepEqual(await read(earlier), [0]);
    assert.equal(asked.filter((path) => path.endsWith("/report")).length, 0);
  }),

  "damaged liveness evidence removes only the unsupported status incidents": onOpenPage(async (page) => {
    const incidents = ["job_stalled", "rank_silent", "other"].map((kind) => ({ kind, step: 4 }));
    const answers = runAnswers(run.run_id, { state: "finished", ranks: [0, 1] });
    let damaged;
    page.serve((path) => path.endsWith("/status") ? { ...status, incidents, ...damaged } : answers(path));
    const kinds = async () => (await loadRun(run.run_id, { reports: false })).incidents.map(({ kind }) => kind).sort();
    for (damaged of [{ world_size: "2" }, { missing_ranks: null }, { ranks: [{ rank: 0, state: 42 }] }]) {
      assert.deepEqual(await kinds(), ["other"]);
    }
    damaged = { incidents: [...incidents, {}] };
    assert.deepEqual(await kinds(), ["job_stalled", "other", "rank_silent"]);
    damaged = { refresh_seconds: null };
    assert.deepEqual(await kinds(), ["job_stalled", "other", "rank_silent"]);
  }),

  "an unreadable status clock cannot establish live coverage and a later whole read recovers": onOpenPage(async (page) => {
    const answers = runAnswers(run.run_id);
    const active = { ...answers("./v1/runs/evidence/status"), schema_version: 1, server_running: true, refresh_seconds: 5 };
    let answer;
    page.serve((path) => path.endsWith("/status") ? answer : answers(path));
    for (const key of ["server_running", "written_at_ms", "refresh_seconds"]) {
      for (const value of [undefined, "bad"]) {
        answer = { ...active, [key]: value };
        const data = await loadRun(run.run_id, { reports: false });
        assert.equal(L.isLive(data.summary.state), false);
        assert.ok(data.old);
      }
    }
    answer = active;
    assert.equal((await loadRun(run.run_id, { reports: false })).old, false);
  }),

  "a slow relist updates listing time without advancing the detail clock": onOpenPage(async (page) => {
    const answers = runAnswers("ages-only", { state: "finished" });
    const asked = page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [{ ...run, run_id: "ages-only", ranks: 1 }] } : answers(path));
    const { main, shell } = await atFixedClock(100000, () => page.open({ view: "runs" }, { polls: false }));
    asked.length = 0;
    await atFixedClock(3700000, () => shell.refresh());
    assert.equal(asked.length, 1);
    assert.equal(main.querySelector(".freshness").getAttribute("data-read-ms"), "3700000");
    assert.equal(main.querySelector(".details-age").getAttribute("data-age-ms"), "100000");
    assert.equal(main.querySelector(".details-age").textContent, L.ago(100000, 3700000));
  }),

  "the aggregate setup omission count remains visible before folding without guessing a layer count"() {
    const capture = { layers: Array.from({ length: 64 }, (_, i) => "layer-" + i) };
    const view = (n) => L.setupView({ capture, omissions_and_redactions: { counts: { setup_fields_omitted: n } } });
    const whole = view(0);
    assert.equal(view(1).folded.length, 0);
    for (const n of [1, 256]) {
      const partial = view(n);
      assert.equal(partial.shown.length, whole.shown.length + 1);
      assert.deepEqual(partial.shown.slice(2), whole.shown.slice(1));
    }
    assert.deepEqual(view("bad"), whole);
  },

  "an incomplete full read preserves the known trailing gap without granting current credit": onOpenPage(async (page) => {
    for (const mode of ["busy", "delayed"]) {
      const id = "behind-read-" + mode;
      let through = 5;
      const answers = (path) => runAnswers(id, { judged: through, last: 9 })(path);
      page.serve(answers);
      const check = (data, judged) => {
        const parts = L.checkedParts(data.reports, data.incidents, data.status, data.pending);
        const { standing } = L.verdictLines({ ...data, ranks: L.judgedRanks(data.ranks, data.reports), parts });
        assert.equal(standing.behind, through < 9, mode);
        assert.equal(standing.reportedThrough, through, mode);
        assert.equal(data.judged, judged);
        assert.equal(standing.judged, judged);
        assert.equal(L.ribbonJudged(data), judged ?? data.first - 1);
        assert.equal(standing.mark, judged === 9 ? "clear" : "not_checked");
      };
      const brief = await loadRun(id, { reports: false });
      let resolve;
      const gate = new Promise((done) => { resolve = done; });
      let first = true;
      const reader = readerFor(id, (path) => {
        if (!first) return answers(path);
        first = false;
        if (mode === "busy") throw BUSY;
        return gate;
      });
      const release = listenReads(id, () => {});
      try {
        const now = Date.now();
        const data = await atFixedClock(now, () => loadRun(id, { wait: mode === "busy" ? 500 : 1 }));
        assert.equal(data.reading.failed.length, mode === "busy" ? 1 : 0);
        assert.equal(data.reading.pending, mode === "delayed" ? 1 : 0);
        check(data, null);
        check(brief, 5);
        resolve(answers("./v1/runs/" + id + "/ranks/0/report"));
        await reader.pass;
        check(await atFixedClock(now + 11000, () => loadRun(id)), 5);
        through = 9;
        check(await atFixedClock(now + 12000, () => loadRun(id)), 9);
      } finally {
        resolve(null);
        await reader.pass;
        release();
      }
    }
  }),
};
