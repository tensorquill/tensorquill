// What the incident page says now, beside the guidance a report stored, of the ranks and reports the incident rests on: the
// server's status and the run's summary as last read, dated by the server's own clock, said as last known when the latest
// read failed, and never fresher than a successful refresh of the whole view.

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

const NOW = Date.UTC(2026, 11, 25, 9, 0, 30);
const WRITTEN = Date.UTC(2026, 11, 25, 9, 0, 0);
const DATED = "As the server's status written at 2026-12-25 09:00:00 UTC gives it:";
const SPIKE = { rank: 1, attempt: 2, kind: "grad_spike", class: "anomaly", step: 40, sentence: "Gradient spike at step 40." };

// Rank 1 as the summary lists it and the status names it, with `over` laid on the summary's rank and `entry` on its status entry.
function ranksWith(over = {}, entry = {}, status = { server_running: true, refresh_seconds: 30, written_at_ms: WRITTEN }) {
  const statusEntry = { rank: 1, attempt: 2, state: "active", last_step: 50, ...entry };
  const full = { ...status, ranks: [{ rank: 0, attempt: 2, state: "active", last_step: 50 }, statusEntry] };
  const summary = [{ rank: 0, attempt: 2, last_step: 50, report: { attempt: 2, last_step: 50 } },
    { rank: 1, attempt: 2, last_step: 50, report: { attempt: 2, last_step: 50 }, ...over }];
  return { ranks: L.joinRanks(summary, full), status: full };
}

function now(incident, read, extra = {}) {
  return L.coverageNow({ incident, ranks: read.ranks, status: read.status, omitted: 0, old: false, ...extra }).lines;
}

export const tests = {
  "beside the stored guidance the incident view says what the status and the rank's report give now, dated by the server's clock"() {
    // Every expected line is worked out from what each case plants: the report's attempt and step, the rank's stored step and
    // the attempt the status names.
    const current = (read, extra = {}) => L.coverageNow({ incident: SPIKE, ...read, omitted: 0, old: false, ...extra }).current;
    equal(current(ranksWith()), { rank: 1, through: 50 }, "current rank and step");
    equal(current(ranksWith({ report: { attempt: 2, last_step: 44 } })), undefined, "behind");
    equal(current(ranksWith(), { old: true }), undefined, "past");
    equal(current(ranksWith(), { omitted: 1 }), undefined, "omitted");
    equal(current(ranksWith(), { stale: { lastGood: WRITTEN } }), undefined, "last known");
    equal(current(ranksWith({}, {}, {})), undefined, "undated");
    equal(current(ranksWith(), { incident: { ...SPIKE, attempt: 1 } }), undefined, "different attempt");
    equal(now(SPIKE, ranksWith()), [DATED, "Rank 1's report is current: judged through step 50 of attempt 2."], "current");
    equal(now(SPIKE, ranksWith({ report: { attempt: 2, last_step: 44 } })),
      [DATED, "Rank 1's report is behind what is stored: judged through step 44 of attempt 2, stored through step 50."], "behind stored");
    equal(now(SPIKE, ranksWith({ attempt: 3, last_step: 12 }, { attempt: 3, last_step: 12 })),
      [DATED, "Rank 1's report is of an earlier attempt: attempt 2, judged through step 50; the rank is now in attempt 3.",
        "This incident was found in attempt 2. It stays as it was found."], "earlier attempt at a lower step");
    // An earlier attempt at the very step the report reached is still an earlier attempt: the same step number is not current.
    equal(now(SPIKE, ranksWith({ attempt: 3 }, { attempt: 3 })),
      [DATED, "Rank 1's report is of an earlier attempt: attempt 2, judged through step 50; the rank is now in attempt 3.",
        "This incident was found in attempt 2. It stays as it was found."], "earlier attempt at the same step");
    equal(now(SPIKE, ranksWith({}, { capture_stopped: { step: 47 } })),
      [DATED, "Rank 1's capture stopped: its report covers its stored steps, and the rank is unknown from the stop on.", "Capture stopped on rank 1."],
      "stopped");
    equal(now(SPIKE, ranksWith({ report: null })), [DATED, "Rank 1's report is unavailable: the judge has stored none."], "no report");
    const unnamed = ranksWith();
    unnamed.status.ranks = unnamed.status.ranks.filter((entry) => entry.rank !== 1);
    unnamed.ranks = L.joinRanks(unnamed.ranks.map(({ entry, ...rank }) => rank), unnamed.status);
    equal(now(SPIKE, unnamed), [DATED, "Rank 1's report is unavailable: the server's status does not name the rank now."], "not in the status");
    equal(now(SPIKE, { ranks: [], status: null }),
      ["No status of the run is written, so no report can be called current.", "Rank 1's report is unavailable: the run's summary does not list the rank now."],
      "no status, rank not listed");
    equal(now(SPIKE, ranksWith({}, {}, { written_at_ms: WRITTEN, missing_ranks: [3] }), { omitted: 2 }),
      [DATED, "Rank 1's report is current: judged through step 50 of attempt 2.", "Rank 3 never connected.", "2 ranks of the run are not read here."],
      "missing ranks now");
    equal(now(SPIKE, ranksWith(), { old: true }),
      ["The server's status stopped coming: it was last written at 2026-12-25 09:00:00 UTC, and what follows is as of then.",
        "Rank 1's report was current at the server's last status: judged through step 50 of attempt 2."], "status old");
  },

  "with no status a listed rank's report is not called current, and a stall or a silence is explained by the status now or said not known"() {
    const listed = [{ rank: 1, attempt: 2, last_step: 50, report: { attempt: 2, last_step: 50 } }];
    equal(now(SPIKE, { ranks: L.joinRanks(listed, null), status: null }),
      ["No status of the run is written, so no report can be called current.", "Rank 1's report cannot be called current: no status of the run is written."],
      "no status, rank listed");
    // The status's rank 1 was last heard 30 s before the status was written: 2026-12-25 08:59:30 UTC by the server's clock.
    const silent = { rank: 1, attempt: 2, kind: "rank_silent", class: "observation", step: 40, sentence: "Rank 1 is silent." };
    equal(now(silent, ranksWith({}, { state: "silent", seconds_since_progress: 30 })),
      [DATED, "Rank 1: Silent, last heard at 2026-12-25 08:59:30 UTC."], "silent now");
    // The page's words of the server's states (STATE_WORDS): "active" is said "live".
    equal(now(silent, ranksWith({}, { state: "active" })), [DATED, "Rank 1: Live."], "heard again");
    equal(now(silent, { ranks: L.joinRanks(listed, null), status: null }),
      ["No status of the run is written, so no report can be called current.", "What rank 1 is doing is not known: no status of the run is written."],
      "no status");
  },

  "attempts that are start times are said in UTC as the ranks view says them, and a stall's ranks are read as the status lists them"() {
    const FIRST = 1766620000000;
    const SECOND = 1766620600000;
    // The ranks view's words for an attempt that is a start time: "started" and its date and time in UTC, as the status's time is said.
    const started = (ms) => "the attempt started " + { [FIRST]: "2025-12-24 23:46:40 UTC", [SECOND]: "2025-12-24 23:56:40 UTC" }[ms];
    const resumed = { ...SPIKE, attempt: FIRST };
    const read = ranksWith({ attempt: SECOND, report: { attempt: FIRST, last_step: 50 } }, { attempt: SECOND });
    equal(now(resumed, read), [DATED, "Rank 1's report is of an earlier attempt: " + started(FIRST) + ", judged through step 50; the rank is now in " + started(SECOND) + ".",
      "This incident was found in " + started(FIRST) + ". It stays as it was found."], "start times");
    equal(L.attemptText(SECOND), started(SECOND).replace("the attempt ", ""), "the ranks view's cell");
    equal([L.attemptText(3), L.attemptText(null)], ["3", "unknown"], "a small number and none");
    // A stall or a silence as the status serves it names its ranks as objects, each with its rank.
    const silent = { kind: "rank_silent", class: "observation", step: 9, ranks: [{ rank: 1, last_step: 9, state: "silent" }] };
    equal(now(silent, ranksWith({}, { state: "silent", seconds_since_progress: 30 })),
      [DATED, "Rank 1: Silent, last heard at 2026-12-25 08:59:30 UTC."], "ranks listed as objects");
  },

  "a silence as the server serves it is said from the status's state of the rank now"() {
    // Copied from what the server served for a two-rank run whose rank 1 stopped sending: GET /v1/runs/{id}/status and GET
    // /v1/runs/{id} (the summary's ranks), with the server started by the suite's real-server harness.
    const status = {
      written_at_ms: 1798194269402,
      ranks: [
        { attempt: 5, heartbeat_age_seconds: null, last_step: 24, phase: "train", phase_seconds: 4.4, rank: 0, seconds_since_progress: 0.3, severity: null, state: "active", stream: "open", work: null },
        { attempt: 5, heartbeat_age_seconds: null, last_step: 9, phase: "train", phase_seconds: 2.5, rank: 1, seconds_since_progress: 2.1, severity: "warning", state: "silent", stream: "open", work: null },
      ],
      incidents: [{
        assessment: "suspected_hang", class: "observation", critical_seconds: 5.0, kind: "rank_silent", missing_ranks: [], newest_step: 24,
        other_ranks: [{ attempt: 5, last_step: 24, rank: 0, state: "active" }],
        ranks: [{ attempt: 5, heartbeat_age_seconds: null, last_step: 9, phase: "train", phase_seconds: 2.5, rank: 1, seconds_since_progress: 2.1, severity: "warning", state: "silent", stream: "open", work: null }],
        severity: "warning", silent_floor_seconds: 2.0, step: 9, world_size: 2, written_at_ms: 1798194269402,
      }],
    };
    const summary = [
      { attempt: 5, end_state: null, host: null, last_step: 24, rank: 0, report: null, severity: null, state: "active" },
      { attempt: 5, end_state: null, host: null, last_step: 9, rank: 1, report: null, severity: "warning", state: "silent" },
    ];
    // Written at 10:24:29.402 UTC; rank 1 progressed 2.1 s before that, at 10:24:27.302. Rank 0, in other_ranks, is not the incident's.
    equal(now(status.incidents[0], { ranks: L.joinRanks(summary, status), status }),
      ["As the server's status written at 2026-12-25 10:24:29 UTC gives it:", "Rank 1: Silent, last heard at 2026-12-25 10:24:27 UTC."]);
  },

  "a silence over a status that stopped coming says the rank's state at the server's last status, in the ranks view's words"() {
    // Rank 0 is silent by the incident; the server's last status, which stopped coming, has it active.
    const silent = { kind: "rank_silent", class: "observation", step: 9, ranks: [{ rank: 0, last_step: 9, state: "silent" }] };
    const status = { server_running: true, refresh_seconds: 30, written_at_ms: WRITTEN, ranks: [{ rank: 0, attempt: 2, state: "active", last_step: 50, seconds_since_progress: 30 }] };
    const ranks = L.joinRanks([{ rank: 0, attempt: 2, last_step: 50, report: { attempt: 2, last_step: 50 } }], status);
    const said = L.coverageNow({ incident: silent, ranks, status, omitted: 0, old: true });
    equal(said.heading, "Coverage at the server's last status");
    // The ranks view's cell for the same status: rankStateText("active", [], true).
    equal(L.rankStateText("active", [], true), "Live at the last status");
    equal(said.lines, ["The server's status stopped coming: it was last written at 2026-12-25 09:00:00 UTC, and what follows is as of then.",
      "Rank 0: Live at the last status, last heard at 2026-12-25 08:59:30 UTC."]);
    check(!said.lines.some((line) => /\bnow\b/i.test(line)), "a line says now: " + said.lines.join(" | "));
  },

  "a stall over a status that stopped coming says each rank's state at the server's last status, never now"() {
    const stall = { kind: "job_stalled", class: "observation", step: 9, ranks: [{ rank: 0, last_step: 9, state: "silent" }, { rank: 1, last_step: 9, state: "silent" }] };
    const status = { server_running: true, refresh_seconds: 30, written_at_ms: WRITTEN, ranks: [{ rank: 0, attempt: 2, state: "silent", last_step: 9, seconds_since_progress: 30 }, { rank: 1, attempt: 2, state: "active", last_step: 50 }] };
    const ranks = L.joinRanks([{ rank: 0, attempt: 2, last_step: 9, report: null }, { rank: 1, attempt: 2, last_step: 50, report: null }], status);
    const said = L.coverageNow({ incident: stall, ranks, status, omitted: 0, old: true });
    equal(said.lines.slice(1), ["Rank 0: Silent at the last status, last heard at 2026-12-25 08:59:30 UTC.", "Rank 1: Live at the last status."]);
    check(!said.lines.some((line) => /\bnow\b/i.test(line) || /\blive\b(?! at the last status)/i.test(line)), "a line speaks of now: " + said.lines.join(" | "));
  },

  "with a status that stopped coming, no report, attempt or connection of a rank is said in the present"() {
    const STOPPED = "The server's status stopped coming: it was last written at 2026-12-25 09:00:00 UTC, and what follows is as of then.";
    const old = (read, extra = {}) => now(SPIKE, read, { old: true, ...extra });
    equal(old(ranksWith()), [STOPPED, "Rank 1's report was current at the server's last status: judged through step 50 of attempt 2."], "current");
    equal(old(ranksWith({ attempt: 3 }, { attempt: 3 })), [STOPPED,
      "Rank 1's report was of an earlier attempt at the server's last status: attempt 2, judged through step 50; the rank was in attempt 3.",
      "This incident was found in attempt 2. It stays as it was found."], "earlier attempt");
    const unnamed = ranksWith();
    unnamed.status.ranks = unnamed.status.ranks.filter((entry) => entry.rank !== 1);
    unnamed.ranks = L.joinRanks(unnamed.ranks.map(({ entry, ...rank }) => rank), unnamed.status);
    equal(old(unnamed), [STOPPED, "Rank 1's report is unavailable: the server's last status did not name the rank."], "not named");
    equal(old(ranksWith({}, { capture_stopped: { step: 47 } })), [STOPPED,
      "Rank 1's capture stopped: its report covers its stored steps, and the rank is unknown from the stop on.",
      "At the server's last status: Capture stopped on rank 1."], "stopped");
    equal(old(ranksWith({}, {}, { written_at_ms: WRITTEN, missing_ranks: [3] })).slice(2), ["At the server's last status: Rank 3 never connected."], "never connected");
    equal(old({ ranks: [], status: { server_running: true, refresh_seconds: 30, written_at_ms: WRITTEN, ranks: [] } }), [STOPPED, "Rank 1's report is unavailable: the run's summary does not list the rank."], "not listed");
    // A server that stopped writes its status no more either: said the same way, also when the status is not yet old.
    const stopped = ranksWith({}, {}, { written_at_ms: WRITTEN, summary: "server_stopped" });
    equal(now(SPIKE, stopped).slice(1), ["Rank 1's report was current at the server's last status: judged through step 50 of attempt 2."], "server stopped");
  },

  "after a failed read nothing in the part says now"() {
    const stale = { stale: { lastGood: NOW - 30000 }, now: NOW };
    const LEAD = "Last known, read 30 s ago: ";
    equal(L.coverageNow({ incident: SPIKE, ...ranksWith(), omitted: 0, old: false, ...stale }).heading, "Coverage as last read");
    equal(now(SPIKE, ranksWith({ attempt: 3 }, { attempt: 3 }), stale)[1],
      LEAD + "Rank 1's report is of an earlier attempt: attempt 2, judged through step 50; the rank is in attempt 3.", "earlier attempt");
    equal(now(SPIKE, { ranks: [], status: { written_at_ms: WRITTEN, ranks: [] } }, stale)[1],
      LEAD + "Rank 1's report is unavailable: the run's summary does not list the rank.", "not listed");
    const silent = { rank: 1, attempt: 2, kind: "rank_silent", class: "observation", step: 40, sentence: "Rank 1 is silent." };
    equal(now(silent, ranksWith({}, { state: "silent", seconds_since_progress: 30 }), stale)[1], LEAD + "Rank 1: Silent, last heard at 2026-12-25 08:59:30 UTC.", "silent");
    for (const read of [ranksWith(), ranksWith({ attempt: 3 }, { attempt: 3 }), ranksWith({}, { capture_stopped: { step: 47 } }), { ranks: [], status: null }]) {
      for (const incident of [SPIKE, silent]) {
        const lines = now(incident, read, stale);
        check(!lines.some((line) => /\bnow\b/i.test(line)), "a line says now after a failed read: " + lines.join(" | "));
      }
    }
  },

  "a series drawn again while the incident view is last known says so, with the age of the last good read": onOpenPage(async (page) => {
    const incident = { rank: 0, kind: "grad_spike", class: "anomaly", step: 5, grad_norm: 9, median: 1, threshold: 6, sentence: "Gradient spike at step 5." };
    const answers = runAnswers("theme-stale", { state: "active", incidents: [incident] });
    let refuse = false;
    let series = 0;
    page.serve((path) => {
      if (path.includes("/series")) series += 1;
      return refuse && path === "./v1/runs/theme-stale" ? BUSY : answers(path);
    });
    // The view's theme listener, called by hand: a change of theme repaints the retained series.
    const themed = [];
    const add = window.addEventListener;
    window.addEventListener = (type, listener) => { if (type === "tensorquill-theme") themed.push(listener); };
    try {
      const clock = page.hold();
      let opened = null;
      await atFixedClock(NOW, async () => { opened = await page.open({ view: "incident", run: "theme-stale", key: L.incidentKey(incident) }); });
      const { main, text } = opened;
      check(themed.length === 1 && text(".chart-note").startsWith("The shaded band"), "the view is drawn fresh first: " + text(".chart-note"));
      refuse = true;
      await atFixedClock(NOW + 30000, async () => {
        await clock.fire();
        check(!main.querySelector(".read-trouble").hidden, "the refresh did not fail");
        equal(text(".chart-note").slice(0, 27), "Last known, read 30 s ago: ", "the note after the failed refresh");
        const before = series;
        const said = main.querySelector(".chart-note").childNodes[0];
        themed[0]();
        equal(series, before, "a palette change must not read new evidence");
        check(main.querySelector(".chart-note").childNodes[0] === said, "the note and its original clock survive");
        equal(text(".chart-note").slice(0, 27), "Last known, read 30 s ago: ", "the note drawn again while last known");
        check(main.querySelector(".chart-note").hasAttribute("data-last-known"), "the note drawn again is not marked for its age to move on");
      });
    } finally {
      window.addEventListener = add;
    }
  }),

  "a rank missing now is never given the stored guidance's own coverage, however current that read when it was stored"() {
    const stored = { ...SPIKE, guidance: { coverage_limits: { report_freshness: "current", missing_ranks: [], stopped_ranks: [] } } };
    const lines = now(stored, { ranks: [], status: null });
    check(!lines.some((line) => /current:|is current/.test(line)), "a rank the summary does not list was called current: " + JSON.stringify(lines));
    check(lines.some((line) => /unavailable/.test(line)), "a rank the summary does not list was not said unavailable: " + JSON.stringify(lines));
  },

  async "drawn after a failed read every fact of now is said as last known with its age, and no report is called current"() {
    await atFixedClock(NOW, () => {
      const lines = now(SPIKE, ranksWith(), { stale: { lastGood: NOW - 30000 }, now: NOW });
      equal(lines, ["Last known, read 30 s ago: " + DATED, "Last known, read 30 s ago: Rank 1's report is current: judged through step 50 of attempt 2."]);
      check(lines.every((line) => L.isLastKnownText(line)), "a line of now drawn from a failed read is not said as last known");
    });
  },

  "a refresh that gets no answer at all leaves every fact of now last known, with its reason and age"() {
    return onOpenPage(async (page) => {
      const incident = { rank: 0, kind: "grad_spike", class: "anomaly", step: 5, grad_norm: 9, median: 1, threshold: 6, sentence: "Gradient spike at step 5." };
      const answers = runAnswers("dropped", { state: "active", incidents: [incident] });
      let dropped = false;
      page.serve((path) => {
        // A dropped connection: the read rejects, with no status at all.
        if (dropped && path === "./v1/runs/dropped") throw new TypeError("Failed to fetch");
        return answers(path);
      });
      const clock = page.hold();
      let opened = null;
      await atFixedClock(NOW, async () => { opened = await page.open({ view: "incident", run: "dropped", key: L.incidentKey(incident) }); });
      const { main, text } = opened;
      check(text(".coverage-now li").includes("Rank 0's report is current"), "drawn fresh first: " + text(".coverage-now"));
      dropped = true;
      await atFixedClock(NOW + 30000, async () => {
        await clock.fire();
        await page.until(() => !main.querySelector(".read-trouble").hidden, () => "the dropped read did not show: " + text(".read-trouble"));
        const lines = [...main.querySelectorAll(".coverage-now li")].map((item) => item.textContent);
        check(lines.length > 0 && lines.every((line) => line.startsWith("Last known, read 30 s ago: ")), "a fact of now not said as last known: " + lines.join(" | "));
        check(/did not answer/.test(text(".read-trouble")), "the reason is not said: " + text(".read-trouble"));
      });
    })();
  },

  "a part read answered after a failed refresh leaves the incident view last known until a refresh succeeds": onOpenPage(async (page) => {
    const incident = { rank: 0, kind: "grad_spike", class: "anomaly", step: 5, grad_norm: 9, median: 1, threshold: 6, sentence: "Gradient spike at step 5." };
    const answers = runAnswers("late-part", { state: "active", incidents: [incident] });
    let refuse = false;
    let series = 0;
    page.serve((path) => {
      if (refuse && path === "./v1/runs/late-part") return BUSY;
      if (path.includes("/series")) {
        series += 1;
        if (series === 1) return BUSY;
      }
      return answers(path);
    });
    // The second read of the series is held back until the test lets it go, after the next refresh of the view has failed.
    let release = null;
    const held = new Promise((resolve) => { release = resolve; });
    const served = globalThis.fetch;
    globalThis.fetch = async (path) => {
      if (String(path).includes("/series") && series >= 1) await held;
      return served(path);
    };
    const clock = page.hold();
    let firing = null;
    try {
    const { main, text } = await page.open({ view: "incident", run: "late-part", key: L.incidentKey(incident) });
    check(/answered 503/.test(text(".chart")), "the first read of the series was not refused: " + text(".chart"));
    refuse = true;
    firing = clock.fire();
    await page.until(() => !main.querySelector(".read-trouble").hidden, () => "the refresh did not fail: " + text(".read-trouble"));
    // The series was never drawn, so its note is empty, and stays so: the last-known words lead a text, never nothing.
    check(text(".chart-note") === "", "the empty note was said as last known after the failed refresh: " + text(".chart-note"));
    release();
    await firing;
    await page.until(() => series >= 2, () => "the held read of the series was never made");
    await new Promise((resolve) => setImmediate(resolve));
    check(text(".chart-note") === "", "a late answer drew the note while the view's latest read failed: " + text(".chart-note"));
    check(/answered 503/.test(text(".chart")), "a late answer drew the series while the view's latest read failed: " + text(".chart"));
    check(!main.querySelector(".read-trouble").hidden, "a late answer cleared the trouble line");
    check(/Refresh failed/.test(text(".freshness")), "a late answer drew the read line as answering: " + text(".freshness"));
    } finally {
      // A failed check leaves no read held back for the tests after it.
      release();
      await firing;
    }
  }),

  "a report of a later attempt than the status gives the rank is said as later, and one beside no stored step of the rank is not called current"() {
    // The status was written before the rank's new attempt reached it: it names attempt 2, the report is of attempt 3.
    equal(now(SPIKE, ranksWith({ report: { attempt: 3, last_step: 12 } })), [DATED, "Rank 1's report is of a later attempt than the server's status " +
      "gives the rank: attempt 3, judged through step 12; the server's status has the rank in attempt 2."], "later");
    equal(now(SPIKE, ranksWith({ report: { attempt: 3, last_step: 12 } }), { old: true })[1], "Rank 1's report is of a later attempt than the server's " +
      "last status gives the rank: attempt 3, judged through step 12; the server's last status has the rank in attempt 2.", "later, at the last status");
    const [first, second] = [1766620000000, 1766620600000];
    equal(now({ ...SPIKE, attempt: first }, ranksWith({ attempt: first, report: { attempt: second, last_step: 50 } }, { attempt: first }))[1],
      "Rank 1's report is of a later attempt than the server's status gives the rank: the attempt started 2025-12-24 23:56:40 UTC, judged through " +
      "step 50; the server's status has the rank in the attempt started 2025-12-24 23:46:40 UTC.", "start times");
    // The summary gives the rank no stored step: the report is of the attempt the status names, and still not called current.
    for (const last_step of [null, undefined, Infinity]) {
      equal(now(SPIKE, ranksWith({ last_step })), [DATED, "Rank 1's report cannot be called current: the run's summary gives no stored step for the " +
        "rank. It is judged through step 50 of attempt 2."], "no stored step: " + last_step);
    }
    equal(now(SPIKE, ranksWith()), [DATED, "Rank 1's report is current: judged through step 50 of attempt 2."], "current as before");
  },

  "the ranks view's attempt cell takes its title from the logic, the attempt's start in UTC or its number, never a raw start time": onOpenPage(async (page) => {
    equal([L.attemptTitle(1766620000000), L.attemptTitle(3), L.attemptTitle(null)], ["The attempt started 2025-12-24 23:46:40 UTC", "Attempt 3", null]);
    equal(L.attemptText(1766620000000), "started 2025-12-24 23:46:40 UTC", "the cell");
    const run = "rank-attempts";
    const ranks = [1766620000000, 3, null, 4].map((attempt, rank) => ({ rank, attempt, state: "finished" }));
    page.serve(path => path.endsWith("/status")
      ? { run_id: run, summary: "finished", ranks, restart: [{ rank: 3, previous_job: true }] }
      : path.includes("/ranks?") ? { run_id: run, ranks } : NONE);
    const { main } = await page.open({ view: "ranks", run }, { polls: false });
    equal(Array.from(main.querySelectorAll(".rank-row .attempt"), cell => [cell.textContent, cell.getAttribute("title")]), [
      ["started 2025-12-24 23:46:40 UTC", "The attempt started 2025-12-24 23:46:40 UTC"],
      ["3", "Attempt 3"],
      ["unknown", null],
      ["unknown", null],
    ]);
  }),
};
