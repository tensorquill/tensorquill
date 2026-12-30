import assert from "node:assert/strict";

import { atFixedClock } from "./fake-dom.mjs";
import { BUSY, NONE, onOpenPage, runAnswers } from "./open-page.mjs";
import * as L from "../../ui/js/logic.js";
import { listenReads, loadRun, readerFor, retainReads, withReads } from "../../ui/js/run-data.js";

const run = { run_id: "evidence", state: "finished", last_step: 9, ranks: 2, status_written_ms: 1000, incidents: {} };
const status = { summary: "finished", run_state: { state: "healthy" }, ranks: [0, 1].map((rank) => ({ rank, attempt: 1, last_step: 9 })) };
const summary = (...groups) => ({ ...run, ranks: groups.map((threshold_group, rank) =>
  ({ ...status.ranks[rank], report: { attempt: 1, last_step: 9, threshold_group } })) });
const current = (ranks) => ranks.filter(L.hasCurrentReport).map((rank) => rank.rank);

function peerRun(id) {
  const item = { kind: "duplicate_batches", step: 6, ranks: [0, 1], ranks_compared: [0, 1], duplicated_steps: 4 };
  const made_with = { judge_revision: 9, activation_compare: 1, columns_not_read: 8, duplicate_window: 4096,
    numerical_settings: 2, batch_plan: 1, loss_weighting: 1, whole_norms: 1, drift_tolerance: 1e-6 };
  const replica = { v: 1, tolerance: 1e-6, made_with, covers: { 0: [1, 9], 1: [1, 9] }, training_parts: { 0: 1, 1: 1 } };
  const thresholds = { spike_sustain: 3, drift_tolerance: 1e-6 };
  const answers = runAnswers(id, { ranks: [0, 1], status: { replica, incidents: [item], duplicate_batches: item, ranks_compared: [0, 1] },
    report: { judge_revision: 9, training_parts: 1, thresholds } });
  return { item, thresholds, tolerance(value) { thresholds.drift_tolerance = replica.tolerance = made_with.drift_tolerance = value; },
    answer(path) {
      const answer = answers(path);
      if (path.endsWith("/" + id)) for (const rank of answer.ranks) rank.report.training_parts = 1;
      return answer;
    } };
}

export const tests = {
  "either expired run read withholds a live row until the status advances": onOpenPage(async (page) => {
    const start = Date.UTC(2026, 11, 26);
    for (const [state, detail] of [["active", "unknown"], ["unknown", "active"], ["unknown", "unknown"]]) {
      const id = "expiry-" + state + "-" + detail;
      let written = start;
      const reads = page.serve((path) => {
        if (path.startsWith("./v1/runs?")) return { runs: [{ ...run, run_id: id, state, ranks: 1, status_written_ms: written }] };
        return runAnswers(id, { state: detail, summary: { status_written_ms: written },
          status: { summary: "active", written_at_ms: written, refresh_seconds: 30 } })(path);
      });
      const { main, shell } = await atFixedClock(start + 1000, () => page.open({ view: "runs" }, { polls: false }));
      const live = () => Boolean(main.querySelector("td .live-dot"));
      assert.ok(!live() && shell.shown().live, id);
      reads.length = 0;
      await atFixedClock(start + 6000, () => shell.refresh());
      assert.ok(!live() && !reads.some((path) => path.endsWith("/" + id)), id);
      written += 5000;
      await atFixedClock(start + 11000, () => shell.refresh());
      assert.ok(live(), id);
      await atFixedClock(start + 71001, () => shell.refresh());
      assert.ok(!live(), id);
    }
  }),

  "a clock correction is not proof that the active status advanced"() {
    const clock = { summary: "active", server_running: true, refresh_seconds: 30, written_at_ms: 31000 };
    const first = L.statusLook(null, clock, 35000, "active");
    const earlier = { ...clock, written_at_ms: 1000 };
    const reset = L.statusLook(first, earlier, 36000, "active");
    assert.ok(L.statusLook(reset, earlier, 37000, "unknown").old);
    assert.ok(!L.statusLook(reset, clock, 37000, "unknown").old);
  },

  "a new live rank outside the last world needs matching status before it can be shown live": onOpenPage(async (page) => {
    for (const more of [true, false]) {
      const id = "growing-world-" + more;
      const first = { rank: 0, state: "finished", attempt: 1, last_step: 2 };
      const running = { rank: 1, state: "active", attempt: 2, last_step: 3 };
      const historical = { rank: 1, state: null, attempt: null, last_step: null };
      let phase = "growing";
      page.serve((path) => {
        const second = phase === "contracted" ? historical : running;
        const aligned = phase === "aligned";
        const state = aligned ? "active" : "finished";
        if (path.includes("page_token=")) return { ranks: [second] };
        if (path.includes("/ranks?")) return more ? { ranks: [first], next_page_token: "next" } : { ranks: [first, second] };
        if (path.endsWith("/status")) return { summary: state, ranks: aligned ? [running, first] : [first],
          world_size: aligned ? 2 : 1, server_running: true, written_at_ms: Date.now(), refresh_seconds: 30 };
        return { state };
      });
      const { main, shell } = await page.open({ view: "ranks", run: id }, { polls: false });
      if (more) {
        assert.ok(!shell.shown().live);
        await main.querySelector(".more").listeners.click[0]();
      }
      const live = () => Boolean(main.querySelector(".live-dot"));
      assert.ok(!live() && shell.shown().live, id);
      const old = { summary: "finished", ranks: [first], world_size: 1 };
      const mixed = L.rankReading({ status: old, ranks: [first, running] });
      assert.ok(mixed.retry && !L.isLive(mixed.ranks[1].state));
      assert.ok(!L.leftOut(1, false, mixed.status));
      for (const other of [{ attempt: 2, state: "active" }, { rank: 1, attempt: 2 }, { rank: "1", state: "active" }]) {
        const read = L.readStatus({ ...old, ranks: [first, other] });
        const partial = L.rankReading({ ...read, ranks: [first, running] });
        assert.ok(partial.retry && !L.isLive(partial.ranks[1].state));
      }
      phase = "aligned";
      await shell.refresh();
      assert.ok(live() && shell.shown().live);
      phase = "contracted";
      await shell.refresh();
      assert.ok(!live() && !shell.shown().live);
      const settled = L.rankReading({ status: old, ranks: [first, historical] });
      assert.ok(!settled.retry && L.leftOut(1, false, settled.status));
    }
  }),

  "a crossed terminal read keeps the mounted view polling until agreement without a judge wait": onOpenPage(async (page) => {
    for (const view of ["run", "incident"]) for (const end of ["finished", "capture_stopped"]) {
      const id = "cross-" + view + "-" + end;
      const item = { kind: "grad_spike", step: 2, rank: 0, attempt: 1, class: "observation" };
      const last = view === "incident" ? 2 : null;
      const now = Date.now();
      const serve = (state, summary, at, written) => {
        const answer = runAnswers(id, { state, last, incidents: last === null ? [] : [item],
          entry: { state: summary, ...(summary === "capture_stopped" && { capture_stopped: { reason: "sink_error" } }) },
          summary: { status_written_ms: at }, status: { summary, written_at_ms: written } });
        page.serve((path) => last === null && path.includes("/rows?") ? NONE : answer(path));
      };
      serve("active", end, now - 400, now);
      const snapshot = await loadRun(id, { reports: view === "run" });
      assert.ok(!snapshot.pending && !L.judgeOwes(snapshot.ranks, snapshot.status));
      assert.deepEqual(snapshot.source, { state: "active", status_written_ms: now - 400 });
      assert.deepEqual(snapshot.capture, { state: end, retry: true });
      const { shell } = await page.open({ view, run: id, key: L.incidentKey(item) }, { polls: false });
      assert.ok(shell.shown().live, id);
      for (const [source, observed, retry] of [[end, "active", true], ["active", "active", true], [end, end, false]]) {
        serve(source, observed, now + 100, now);
        await shell.refresh();
        assert.equal(shell.shown().live, retry, id);
      }
    }
  }),

  "rank observations need the same rank and attempt before borrowing a heartbeat": onOpenPage(async (page) => {
    const id = "rank-scope";
    const now = Date.now();
    const stable = { rank: 5, attempt: 7, state: "finished", heartbeat_age_seconds: 2, last_step: 4 };
    const active = { rank: 2, attempt: 2, state: "active", last_step: 2 };
    const stopped = { ...active, attempt: 1, state: "capture_stopped", capture_stopped: { reason: "sink_error" } };
    const serve = (listed, observed, extra) => page.serve((path) => {
      if (path.includes("/ranks?")) return { ranks: [listed, stable] };
      const state = observed.state;
      if (path.endsWith("/status")) return { summary: state, written_at_ms: now, refresh_seconds: 30, server_running: true,
        ranks: [stable, { ...observed, heartbeat_age_seconds: 1 }], ...extra };
      return { state, status_written_ms: now };
    });
    const sample = (entry) => L.rankReading({ ranks: [active, stable], status: {
      summary: "degraded", ranks: [stable, entry], written_at_ms: now, server_running: true, refresh_seconds: 30 } });
    const mixed = sample(stopped);
    assert.ok(mixed.retry);
    assert.equal(mixed.ranks[0].state, null);
    assert.equal(mixed.ranks[1].state, "finished");
    assert.deepEqual(mixed.status.ranks, [stable]);
    const ambiguous = sample({ ...stable, heartbeat_age_seconds: 8 });
    assert.ok(ambiguous.retry && !ambiguous.status.ranks.some((rank) => rank.rank === stable.rank));
    const aligned = sample(active);
    assert.deepEqual(aligned.ranks, [active, stable]);
    assert.ok(!aligned.retry);
    const legacy = sample({ ...active, state: "lost", attempt: undefined, heartbeat_age_seconds: 7 });
    assert.deepEqual(legacy.status.ranks.find((rank) => rank.rank === 2), { rank: 2, state: "lost" });
    serve(active, stopped);
    const { shell, main } = await page.open({ view: "ranks", run: id }, { polls: false });
    const age = (i) => main.querySelectorAll("[data-age-of]")[i].getAttribute("data-age-ms");
    const crossed = () => {
      assert.equal(age(0), null);
      assert.equal(age(1), String(now - 2000));
      assert.ok(shell.shown().live && !main.querySelector(".live-dot"));
    };
    crossed();
    serve(stopped, active);
    await shell.refresh();
    crossed();
    serve(stopped, stopped);
    await shell.refresh();
    assert.equal(age(0), String(now - 1000));
    assert.ok(!shell.shown().live && !main.querySelector(".live-dot"));
    serve(active, active);
    await shell.refresh();
    assert.ok(main.querySelector(".live-dot"));
  }),

  "expanding an ended rank page reopens reads when the next rank has restarted": onOpenPage(async (page) => {
    const id = "expand-restart", now = Date.now();
    const closed = (rank) => ({ rank, state: "finished", attempt: 1, last_step: 4, heartbeat_age_seconds: 1 });
    let attempt = 2;
    page.serve((path) => {
      if (path.endsWith("/status")) return { summary: "finished", ranks: [closed(1), closed(0)], written_at_ms: now };
      if (path.includes("page_token=")) return { ranks: [{ ...closed(1), attempt, state: attempt === 2 ? "active" : "finished" }] };
      return { ranks: [closed(0)], next_page_token: "r" };
    });
    const { main, shell } = await page.open({ view: "ranks", run: id }, { polls: false });
    const age = () => main.querySelectorAll("[data-age-of]")[1].getAttribute("data-age-ms");
    assert.ok(!shell.shown().live);
    await main.querySelector(".more").listeners.click[0]();
    assert.ok(shell.shown().live && !main.querySelector(".live-dot"));
    assert.equal(age(), null);
    attempt = 1;
    await shell.refresh();
    assert.ok(!shell.shown().live);
    assert.equal(age(), String(now - 1000));
  }),

  "rejected rank status suppresses live until the next compatible read": onOpenPage(async (page) => {
    for (const fault of [{ schema_version: 2 }, { ranks: [{ rank: "bad", state: "active" }] }]) {
      const id = "status-fault-" + (fault.schema_version || "id");
      page.serve(runAnswers(id, { status: fault }));
      const { shell, main } = await page.open({ view: "ranks", run: id }, { polls: false });
      assert.ok(shell.shown().live && !main.querySelector(".live-dot"));
      page.serve(runAnswers(id));
      await shell.refresh();
      assert.ok(main.querySelector(".live-dot"));
    }
  }),

  "a listing and its detail recover together on advancing writes and expire again when frozen"() {
    let previous;
    for (const [written, seen, live] of [[1000, 100000, false], [31000, 105000, true], [31000, 165001, false]]) {
      const listed = { ...run, state: "unknown", status_written_ms: written, ranks: 1 };
      const observed = { ...status, summary: "active", written_at_ms: written, server_running: true, refresh_seconds: 30 };
      const kept = { last: run.last_step, written, summary: { ...summary(0), state: "unknown", status_written_ms: written }, status: observed };
      previous = L.statusLook(previous, L.listedStatus(listed, observed), seen, listed.state);
      const row = L.rowView({ run: listed, kept, old: previous.old, now: seen });
      assert.equal(row.live, live);
      assert.equal(L.isLive(row.state), live);
    }
  },

  "a later shutdown remains visible while a conflicting live claim stays unconfirmed"() {
    const stopped = { summary: "server_stopped", server_running: false, written_at_ms: 300, ranks: [] };
    const seen = (state, at, source = stopped) => L.workspaceFacts({
      status: source, ranks: [], summary: { state, status_written_ms: at }, old: false,
    }, { view: "run", run: "closed" }).capture;
    const shutdown = seen("server_stopped", 300);
    const unknown = seen("unknown", 300);
    assert.notEqual(shutdown, unknown);
    assert.equal(seen("active", 200), shutdown);
    assert.deepEqual(L.captureReading({ state: "active", status_written_ms: 200 }, stopped, true),
      { state: "server_stopped", retry: true });
    assert.equal(seen("active", 300), unknown);
    assert.equal(seen("active", 400), unknown);
    assert.equal(seen("server_stopped", 400, { ...stopped, server_running: true, summary: "active", refresh_seconds: 30 }), shutdown);
  },

  "the latest capture observation and its coverage stay distinct across intersecting reads": onOpenPage(async (page) => {
    const id = "crossing-state";
    const now = Date.now();
    const active = "active";
    const stop = "capture_stopped";
    const source = (state, at) => ({ state, status_written_ms: at });
    const clock = (state, at) => ({ summary: state, server_running: true, refresh_seconds: 30, written_at_ms: at,
      ranks: [{ rank: 0, state, attempt: 1, last_step: 2, ...(state === stop && { capture_stopped: { reason: "sink_error" } }) }] });
    const raw = (summary, status, old = false) => ({ summary, status, old, ranks: L.joinRanks(status.ranks, status), incidents: [] });
    const facts = (data) => L.workspaceFacts(data, { view: "run", run: id });
    const stable = (state) => facts(raw(source(state, now), clock(state, now))).capture;
    assert.notEqual(stable(active), stable(stop));
    assert.notEqual(stable("stalled"), stable("unknown"));
    assert.notEqual(stable("degraded"), stable(stop));
    assert.notEqual(stable("degraded"), stable("unknown"));
    assert.notEqual(stable("unknown"), stable(stop));
    for (const [summary, status, expected] of [
      [source(active, now - 400), clock(stop, now), stop],
      [source(stop, now), clock(active, now - 400), stop],
      [source(stop, now - 400), clock(active, now), "unknown"],
      [source(active, now), clock(stop, now - 400), "unknown"],
      [source(active, now), clock(stop, now), "unknown"],
      [source(active, now), clock(stop, NaN), "unknown"],
      [source(active, now), clock("damaged", now + 1), "unknown"],
      [source(active, now), clock(active, 1e16), "unknown"],
      [source(active, now), { ...clock(active, now), server_running: false }, "unknown"],
      [source(active, now), { ...clock(active, now), ranks: [{ rank: 0, state: stop }] }, "unknown"],
      [source(active, now), { ...clock(stop, now), summary: active }, "unknown"],
      [source(active, now), clock("unknown", now), "unknown"],
      [source(active, now), clock(active, now), active],
      [source("finished", now), clock("finished", now), "finished"],
    ]) {
      const pair = JSON.stringify({ summary, status });
      assert.equal(facts(raw(summary, status)).capture, stable(expected), pair);
      const answer = runAnswers(id, { state: summary.state, last: 2, summary, status, judged: null });
      page.serve(answer);
      const data = await loadRun(id, { reports: false });
      const listed = { ...run, ...summary, run_id: id, last_step: 2, ranks: 1 };
      const row = L.rowView({ run: listed, kept: { last: 2, summary: answer("./v1/runs/" + id), status, incidents: [] }, old: data.old });
      assert.deepEqual([row.state, data.summary.state], [expected, expected], pair);
      assert.equal(facts(data).capture, stable(expected), pair);
      if (expected !== active) assert.ok(!row.live && !L.liveCoverage(data));
    }
    assert.equal(facts(raw(source(active, now), clock(active, now), true)).capture, stable("unknown"));
    assert.ok(L.readsAgain(stop, clock(active, now - 400)));
    const sample = { source: source(stop, now), status: clock(active, now - 400) };
    assert.ok(L.rankReadConflict(sample));
    assert.ok(!L.rankReadConflict({ ...sample, old: true }));
    assert.ok(!L.rankReadConflict({ ...sample, status: clock(stop, now) }));
    const mixed = clock("degraded", now);
    mixed.ranks.push({ ...clock(stop, now).ranks[0], rank: 1 });
    assert.notEqual(facts(raw(source(active, now - 400), mixed)).capture, stable(active));
    assert.notEqual(facts(raw(source(active, now - 400), mixed)).capture, stable(stop));
  }),

  "a relist cannot bury a stop from the detail read or leave it cached after recovery"() {
    const listed = { ...run, state: "active", ranks: 1 };
    const kept = { last: run.last_step, written: run.status_written_ms, incidents: [],
      summary: { ...summary(0), state: "capture_stopped", status_written_ms: 1400 },
      status: { ...status, summary: "active", written_at_ms: 1000, server_running: true, refresh_seconds: 30 } };
    const row = () => L.rowView({ run: listed, kept, old: false, now: 1500 });
    assert.deepEqual([row().state, row().live], ["capture_stopped", false]);
    assert.ok(L.rowChanged(listed, kept));
    kept.summary.state = "active";
    assert.deepEqual([row().state, row().live], ["active", true]);
    assert.ok(!L.rowChanged(listed, kept));
    kept.status.summary = "capture_stopped";
    assert.ok(!row().live && L.rowChanged(listed, kept));
  },

  "the ranks view rechecks a live sample contradicted by the run and recovers on agreement": onOpenPage(async (page) => {
    const run = "crossed-ranks";
    const now = Date.now();
    const serve = (state) => page.serve(runAnswers(run, { summary: { state, status_written_ms: now }, status: { written_at_ms: now - 400 } }));
    serve("capture_stopped");
    const { main, shell } = await page.open({ view: "ranks", run }, { polls: false });
    assert.ok(!main.querySelector(".live-dot"));
    assert.ok(shell.shown().live);
    page.serve(runAnswers(run, { status: { summary: "unknown" } }));
    await shell.refresh();
    assert.ok(!main.querySelector(".live-dot"));
    serve("active");
    await shell.refresh();
    assert.ok(main.querySelector(".live-dot"));
  }),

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
      if (view === "incident") {
        const owner = "./v1/runs/" + id + "/ranks/0/report";
        assert.deepEqual(asked.filter((path) => path.endsWith("/report")), [owner, owner]);
      }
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

  "run refresh joins a slow verification until both reports arrive even across multiple polls": onOpenPage(async page => {
    for (const mixed of [false, true]) {
      const id = "slow-peers-" + mixed;
      const trial = peerRun(id);
      const delay = Promise.withResolvers();
      const reads = [0, 0];
      globalThis.fetch = async path => {
        const answer = trial.answer(path);
        if (path.endsWith("/report")) {
          reads[answer.rank]++;
          if (answer.rank || !mixed) await delay.promise;
        }
        return new Response(JSON.stringify(answer));
      };
      const start = Date.now();
      const { main, shell } = await page.open({ view: "run", run: id }, { polls: false });
      try {
        for (const elapsed of [6500, 13000]) {
          await atFixedClock(start + elapsed, () => shell.refresh());
          assert.equal(main.querySelector(".incident-row"), null);
          assert.deepEqual(reads, [1, 1]);
        }
        delay.resolve();
        await readerFor(id).pass;
        assert.deepEqual(reads, [1, 1]);
        assert.match(main.querySelector(".incident-row").textContent, /Duplicate batches/);
        trial.thresholds.drift_tolerance = 0.01;
        await shell.refresh();
        assert.deepEqual(reads, [2, 2]);
        assert.equal(main.querySelector(".incident-row"), null);
      } finally {
        delay.resolve();
        shell.leave();
      }
    }
  }),

  "a delayed busy reply keeps its endpoint deadline through matching and replaced comparison inputs": onOpenPage(async page => {
    for (const changed of [false, true]) {
      const id = "delayed-busy-" + changed;
      page.hold();
      const trial = peerRun(id);
      const delay = Promise.withResolvers();
      const reads = [0, 0];
      globalThis.fetch = async path => {
        const answer = trial.answer(path);
        if (path.endsWith("/report") && ++reads[answer.rank] === 1 && answer.rank === 1) {
          await delay.promise;
          return new Response(JSON.stringify(BUSY.body), { status: 503, headers: { "Retry-After": "25" } });
        }
        return new Response(JSON.stringify(answer));
      };
      const off = listenReads(id, () => {});
      const reader = readerFor(id);
      const refresh = at => atFixedClock(at, () => loadRun(id, { wait: 1 }));
      try {
        await refresh(1000000);
        if (changed) trial.tolerance(0.01);
        const current = await refresh(1006500);
        assert.deepEqual(current.incidents, []);
        await atFixedClock(1008000, async () => { delay.resolve(); await reader.pass; });
        assert.equal(reads[1], 1);
        assert.deepEqual(withReads(current).incidents, []);
        assert.deepEqual((await refresh(1032999)).incidents, []);
        assert.equal(reads[1], 1);
        const settled = await refresh(1033000);
        assert.deepEqual(settled.incidents, [trial.item]);
        assert.equal(reads[1], 2);
        assert.deepEqual(settled.reports.map(r => r.thresholds.drift_tolerance), Array(2).fill(changed ? 0.01 : 1e-6));
      } finally {
        delay.resolve();
        off();
      }
    }
  }),

  "a hidden run abandons delayed reports and can verify unchanged inputs when visible again": onOpenPage(async page => {
    const id = "hidden-peers";
    const trial = peerRun(id);
    const delay = Promise.withResolvers();
    const reads = [0, 0];
    let visible = true;
    globalThis.fetch = async path => {
      const answer = trial.answer(path);
      if (path.endsWith("/report") && ++reads[answer.rank] === 1 && answer.rank === 1) {
        await delay.promise;
        return new Response(JSON.stringify(BUSY.body), { status: 503, headers: { "Retry-After": "25" } });
      }
      return new Response(JSON.stringify(answer));
    };
    const { main, shell } = await page.open({ view: "run", run: id }, { shows: () => visible });
    try {
      assert.deepEqual(reads, [1, 1]);
      visible = false;
      shell.seen();
      visible = true;
      await shell.seen();
      delay.resolve();
      await readerFor(id).pass;
      assert.deepEqual(reads, [2, 2]);
      assert.match(main.querySelector(".incident-row").textContent, /Duplicate batches/);
    } finally {
      delay.resolve();
      shell.leave();
    }
  }),

  "one mounted detail can revalidate after exhausting automatic retries": onOpenPage(async page => {
    const id = "retry-detail";
    const trial = peerRun(id);
    const timers = page.hold();
    let reads = 0;
    globalThis.fetch = async path => {
      if (path.endsWith("/1/report") && ++reads > 1 && reads < 6)
        return new Response(JSON.stringify(BUSY.body), { status: 503, headers: { "Retry-After": "25" } });
      return new Response(JSON.stringify(trial.answer(path)));
    };
    let now = 1000000;
    const { main, shell } = await atFixedClock(now, () => page.open({ view: "incident", run: id, key: L.incidentKey(trial.item) }));
    assert.match(main.querySelector(".family-values").textContent, /Step 6/);
    for (const wait of [5000, 25000, 25000, 25000]) {
      assert.equal(timers.waits(), String(wait));
      await atFixedClock(now += wait, () => timers.fire());
      assert.match(main.querySelector(".coverage-now").textContent, /last known/i);
    }
    assert.equal(reads, 5);
    assert.equal(timers.waits(), "40000");
    await atFixedClock(now + 40000, () => timers.fire());
    assert.equal(reads, 6);
    assert.doesNotMatch(main.querySelector(".coverage-now").textContent, /last known/i);
    assert.equal(timers.waits(), "5000");
    shell.leave();
    assert.equal(timers.waits(), "");
  }),

  "peer verification refreshes unchanged report groups without retrying failed reads early": onOpenPage(async page => {
    const id = "same-groups";
    const item = { kind: "duplicate_batches", step: 7, ranks: [0, 1] };
    const made_with = { judge_revision: 9, activation_compare: 1, columns_not_read: 8, duplicate_window: 4096,
      numerical_settings: 2, batch_plan: 1, loss_weighting: 1, whole_norms: 1, drift_tolerance: 1e-6 };
    const replica = { v: 1, tolerance: 1e-6, made_with, covers: { 0: [1, 9], 1: [1, 9] }, training_parts: { 0: 1, 1: 1 } };
    const thresholds = { spike_sustain: 3, drift_tolerance: 1e-6 };
    const answers = runAnswers(id, { ranks: [0, 1], status: { replica, incidents: [item] },
      report: { judge_revision: 9, training_parts: 1, thresholds } });
    let busy = false;
    const reads = page.serve(path => {
      if (busy && path.endsWith("/1/report")) return BUSY;
      const answer = answers(path);
      if (path.endsWith("/" + id)) for (const rank of answer.ranks) rank.report.training_parts = 1;
      return answer;
    });
    const release = listenReads(id, () => {});
    const check = async expected => {
      const data = await loadRun(id);
      assert.deepEqual(data.incidents, expected);
      assert.equal(data.pending, !expected.length);
    };
    try {
      await check([item]);
      thresholds.drift_tolerance = 0.01;
      await check([]);
      replica.tolerance = made_with.drift_tolerance = 0.01;
      await check([item]);
      busy = true;
      await check([]);
      reads.length = 0;
      busy = false;
      await check([]);
      assert.ok(!reads.some(path => path.endsWith("/1/report")));
      await atFixedClock(Date.now() + 11000, () => check([item]));
    } finally {
      release();
    }
  }),

  "a comparison refresh retires the old generation during a delayed attempt pass and after a clean repair": onOpenPage(async page => {
    const id = "peer-repair";
    const item = { kind: "duplicate_batches", step: 7, ranks: [0, 1] };
    const made_with = { judge_revision: 9, activation_compare: 1, columns_not_read: 8, duplicate_window: 4096,
      numerical_settings: 2, batch_plan: 1, loss_weighting: 1, whole_norms: 1, drift_tolerance: 1e-6 };
    const replica = { v: 1, tolerance: 1e-6, made_with, covers: { 0: [1, 9], 1: [1, 9] }, training_parts: { 0: 1, 1: 1 } };
    const incidents = [item];
    let tolerance = 1e-6;
    const answers = runAnswers(id, { ranks: [0, 1], status: { replica, incidents },
      report: () => ({ judge_revision: 9, training_parts: 1, thresholds: { spike_sustain: 3, drift_tolerance: tolerance } }) });
    page.serve(path => {
      const answer = answers(path);
      if (path.endsWith("/" + id)) for (const rank of answer.ranks) rank.report.training_parts = 1;
      return answer;
    });
    let delay = Promise.withResolvers();
    let started = Promise.withResolvers();
    let block = "/rows";
    const reader = readerFor(id, async path => {
      const answer = answers(path);
      if (path.includes(block)) { started.resolve(); await delay.promise; }
      return answer;
    });
    const release = listenReads(id, () => {});
    try {
      const first = await loadRun(id, { attempts: true, wait: 1 });
      await started.promise;
      assert.deepEqual(withReads(first).incidents, [item]);
      tolerance = 0.01;
      const changed = await loadRun(id, { attempts: true, wait: 1 });
      assert.deepEqual(changed.incidents, []);
      delay.resolve();
      await reader.pass;
      assert.deepEqual(withReads(changed).incidents, []);
      tolerance = 1e-6;
      assert.deepEqual((await loadRun(id)).incidents, [item]);
      incidents.length = 0;
      tolerance = replica.tolerance = made_with.drift_tolerance = 0.01;
      const cleared = await loadRun(id);
      assert.deepEqual(cleared.reports.map(r => r.thresholds.drift_tolerance), [0.01, 0.01]);
      assert.deepEqual(cleared.incidents, []);
      tolerance = replica.tolerance = made_with.drift_tolerance = 1e-6;
      incidents.push(item);
      delay = Promise.withResolvers();
      started = Promise.withResolvers();
      block = "/report";
      const late = await loadRun(id, { wait: 1 });
      await started.promise;
      assert.equal(late.reading.pending, 2);
      incidents.length = 0;
      tolerance = replica.tolerance = made_with.drift_tolerance = 0.01;
      const clean = await loadRun(id, { wait: 1 });
      const observed = [];
      const stop = reader.listen(() => observed.push(...withReads(clean).reports.map(r => r.thresholds.drift_tolerance)));
      delay.resolve();
      await reader.pass;
      stop();
      assert.deepEqual(observed, [0.01, 0.01]);
      const repaired = withReads(clean);
      assert.deepEqual(repaired.reports.map(r => r.thresholds.drift_tolerance), [0.01, 0.01]);
      assert.deepEqual(repaired.incidents, []);
      assert.equal(repaired.pending, false);
    } finally {
      delay.resolve();
      await reader.pass;
      release();
    }
  }),

  "a changed report generation retires the evidence but still honors the endpoint retry time": onOpenPage(async page => {
    const id = "report-advice";
    const release = retainReads(id);
    const timers = page.hold();
    let reads = 0;
    let attempt = 1;
    globalThis.fetch = async path => {
      if (path.endsWith("/report") && ++reads === 1)
        return new Response(JSON.stringify(BUSY.body), { status: 503, headers: { "Retry-After": "25" } });
      const answer = runAnswers(id, { attempt })(path);
      return new Response(JSON.stringify(answer));
    };
    try {
      const refresh = time => atFixedClock(time, () => loadRun(id));
      const first = await refresh(1000000);
      assert.deepEqual(first.reading.failed, [0]);
      attempt = 2;
      assert.deepEqual((await refresh(1005000)).reports, []);
      assert.equal(reads, 1);
      assert.equal(timers.waits(), "");
      assert.equal((await refresh(1025000)).reports[0].attempt, 2);
      assert.equal(reads, 2);
    } finally {
      release();
    }
  }),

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
