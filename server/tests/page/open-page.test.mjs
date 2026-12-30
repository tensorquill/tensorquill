// What the open page says, in its own shell and against a stand-in read API (open-page.mjs), of runs and ranks past the
// first page of a listing, and as the server's answers change while it stays open.

import { atFixedClock } from "./fake-dom.mjs";
import { BUSY, NONE, onOpenPage, runAnswers } from "./open-page.mjs";
import { detectorRegister } from "../../ui/js/logic/register.js";
import { listenReads, loadRun } from "../../ui/js/run-data.js";
import * as L from "../../ui/js/logic.js";

function check(ok, what) {
  if (!ok) throw new Error(what);
}

function equal(actual, expected, what) {
  if (actual !== expected) throw new Error((what ? what + ": " : "") + "got " + JSON.stringify(actual) + ", wanted " + JSON.stringify(expected));
}

const NOW = Date.UTC(2026, 11, 22, 6, 0, 0);
const NAN = { rank: 0, kind: "non_finite", class: "invariant", step: 3, sentence: "NaN at step 3 in the total gradient norm." };

// GET /v1/runs as the server answers it from `rows()`: 1 to 1,000 runs, those after the token, and the token of the next.
function listingOf(rows, path) {
  const query = new URLSearchParams(path.split("?")[1]);
  const from = Number(query.get("page_token") || 0);
  const to = from + Number(query.get("limit"));
  if (!(to - from >= 1 && to - from <= 1000)) return { status: 400, body: { error: { code: "bad_parameter", message: "limit is out of range: give 1 to 1000" } } };
  return { runs: rows().slice(from, to).map((run) => ({ ...run })), next_page_token: to < rows().length ? String(to) : null };
}

// GET /v1/runs as the server pages it: `rows()` newest status first, and after a token the runs whose status is older
// than that of the last run the page before gave. The status times are distinct.
function pagedByStatus(rows, path) {
  const query = new URLSearchParams(path.split("?")[1]);
  const before = Number(query.get("page_token"));
  const limit = Number(query.get("limit"));
  const after = rows().filter((run) => !before || run.status_written_ms < before);
  return { runs: after.slice(0, limit).map((run) => ({ ...run })), next_page_token: after.length > limit ? String(after[limit - 1].status_written_ms) : null };
}

// A row of GET /v1/runs.
function slowRow(run_id, state, written) {
  return { run_id, state, last_step: 9, ranks: 1, status_written_ms: written, incidents: {} };
}

// The runs that the open runs page lists, by name.
function listedRuns(main) {
  return Array.from(main.querySelectorAll(".run-cell"), (cell) => cell.querySelector("a").textContent).sort().join();
}

// What was asked of the server since the last look: how often the listing, and of which runs anything else.
function readsOf(asked) {
  const paths = asked.splice(0);
  const listings = paths.filter((path) => path.startsWith("./v1/runs?"));
  const runs = paths.filter((path) => !path.startsWith("./v1/runs?")).map((path) => path.split("/")[3].split("?")[0]);
  return listings.length + " listing, details of " + [...new Set(runs)].sort().join();
}

export const tests = {
  "late reports restore focus on the current finding or scoped list link": onOpenPage(async (page) => {
    for (const selector of [".incident-row", ".all-incidents", "#setup"]) {
      const run = "focus-" + selector.slice(1);
      const item = { kind: "grad_spike", step: 5, rank: 0, attempt: 1 };
      page.serve(runAnswers(run, { state: "finished", incidents: [item] }));
      const fetch = globalThis.fetch;
      let release;
      const waiting = new Promise((resolve) => { release = resolve; });
      globalThis.fetch = async (path, options) => {
        if (path.endsWith("/report")) await waiting;
        return fetch(path, options);
      };
      const { main } = await page.open({ view: "model", run }, { polls: false });
      const before = main.querySelector(".incident-row");
      const focused = () => selector === "#setup" ? main.querySelector(".context button") : main.querySelector(selector);
      focused().focus();
      release();
      await page.until(() => !main.contains(before), () => "the late report did not redraw the view");
      check(focused() === document.activeElement, selector + " lost focus");
      globalThis.fetch = fetch;
    }
  }),

  async "a test of the open page leaves the process its own fetch and timers, also when it throws"() {
    const real = [globalThis.fetch, globalThis.setTimeout];
    let shell;
    let said = "";
    try {
      await onOpenPage(async (page) => {
        page.serve(runAnswers("left"));
        const opened = await page.open({ view: "run", run: "left" });
        shell = opened.shell;
        check(shell.shown().alive && globalThis.fetch !== real[0] && globalThis.setTimeout !== real[1], "nothing was stood in for");
        throw new Error("the test's own failure");
      })();
    } catch (error) {
      said = error.message;
    }
    equal(said, "the test's own failure");
    check(globalThis.fetch === real[0] && globalThis.setTimeout === real[1], "the stand-ins stayed after the test");
    check(!shell.shown().alive, "a view stayed open after the test");
  },

  "the runs list's headline speaks for the runs it lists, not for those the store holds more of": onOpenPage(async (page) => {
    const listed = (from, count) => Array.from({ length: count }, (_, at) => ({ run_id: "many-" + (from + at), state: "finished", last_step: 9,
      ranks: 1, status_written_ms: 1000 - from - at, incidents: from + at === 100 ? { invariant: 1 } : {} }));
    page.serve((path) => {
      if (path.startsWith("./v1/runs?")) return path.includes("page_token=") ? { runs: listed(100, 1) } : { runs: listed(0, 100), next_page_token: "more" };
      const run = path.split("/")[3];
      return runAnswers(run, { state: "finished", ...(run === "many-100" ? { incidents: [NAN], runState: "unhealthy" } : {}) })(path);
    });
    const { main, text } = await page.open({ view: "runs" }, { polls: false });
    equal(main.querySelectorAll(".run-cell").length, 100, "rows");
    equal(text(".headline"), "None of the 100 runs listed needs a look, 0 live; the store holds more runs.");
    await main.querySelector(".more").listeners.click[0]();
    equal(text(".headline"), "1 of 101 runs needs a look.");
  }),

  "the ranks' headline names a stopped rank past the listed ones, and counts the ranks as more are listed": onOpenPage(async (page) => {
    const rank = (n) => ({ rank: n, attempt: 1, state: n === 1130 ? "capture_stopped" : "finished", last_step: 19, report: null });
    const all = Array.from({ length: 1150 }, (_, n) => rank(n));
    let status = { summary: "capture_stopped", server_running: false, refresh_seconds: 30, run_state: { state: "unknown", reasons: [] }, incidents: [], ranks: all, written_at_ms: 1 };
    page.serve((path) => {
      if (path.includes("/ranks?")) return path.includes("page_token=") ? { ranks: all.slice(1000) } : { ranks: all.slice(0, 1000), next_page_token: "more" };
      return status;
    });
    const whole = "1,149 of 1,150 ranks finished; rank 1130's capture stopped.";
    let opened = await page.open({ view: "ranks", run: "wide" }, { polls: false });
    equal(opened.main.querySelectorAll(".rank-row").length, 1001, "rows, the head among them");
    equal(opened.text(".headline"), whole, "with a status that names every rank");
    // With no status the page knows only the ranks listed, and says so until the others are.
    status = NONE;
    opened = await page.open({ view: "ranks", run: "wide" }, { polls: false });
    equal(opened.text(".headline"), "All of the 1,000 ranks listed finished; the run holds more ranks.", "with no status");
    await opened.main.querySelector(".more").listeners.click[0]();
    equal(opened.main.querySelectorAll(".rank-row").length, 1151, "rows, once more are shown");
    equal(opened.text(".headline"), whole, "once more ranks are shown");
  }),

  "the run view counts the ranks its summary leaves out": onOpenPage(async (page) => {
    page.serve(runAnswers("counted", { state: "finished", ranks: [0, 1], summary: { ranks_omitted: 1148 } }));
    const { text } = await page.open({ view: "run", run: "counted" }, { polls: false });
    check(text(".facts").startsWith("Ranks1,150, each rank's state"), text(".facts"));
  }),

  "a job started again with fewer ranks is shown by its own ranks, and what was found on the others stays": onOpenPage(async (page) => {
    // Three ranks were killed and rank 0 was started again alone. The status leaves ranks 1 and 2 out, and the store still lists them:
    // rank 1 with its report of the killed job, rank 2, which no judge reported on, with none.
    const older = (rank, report) => ({ rank, attempt: null, state: null, last_step: null, report });
    const left = [older(1, { attempt: 1, last_step: 4 }), older(2, null)];
    const serve = (run, options, more) => {
      const answers = runAnswers(run, { state: "finished", attempt: 2, ...options, status: { world_size: 1 }, summary: { world_size: 1, ...more } });
      page.serve((path) => {
        if (path.startsWith("./v1/runs?")) return { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 3, status_written_ms: 1, incidents: {} }] };
        if (path.endsWith("/ranks/2/report")) return NONE;
        const body = answers(path);
        return path.endsWith("/" + run) || path.includes("/ranks?") ? { ...body, ranks: [...body.ranks, ...left] } : body;
      });
    };
    const said = {};
    for (const view of ["run", "runs"]) {
      // The killed job had 500 ranks more than the summary lists.
      serve("resized-wide", {}, { ranks_omitted: 500 });
      const { text } = await page.open({ view, run: "resized-wide" }, { polls: false });
      equal(text(view === "run" ? ".verdict" : ".headline"), view === "run" ? "Nothing fired in 2 kinds checked over steps 0 to 9." : "No run needs a look. 1 run, 0 live.",
        view + " view, with ranks left out of the summary");
    }
    for (const view of ["run", "runs", "ranks"]) {
      serve("resized", {});
      const { shell, text } = await page.open({ view, run: "resized" }, { polls: false });
      said[view] = text(view === "run" ? ".verdict" : ".headline");
      if (view === "ranks") said.states = text(".rank-state");
      if (view === "run") said.facts = text(".facts").split("World size")[0];
      check(!shell.shown().live, view + " view: the run is read on");
    }
    equal(JSON.stringify(said), JSON.stringify({ run: "Nothing fired in 2 kinds checked over steps 0 to 9.", facts: "Ranks1, each rank's state",
      runs: "No run needs a look. 1 run, 0 live.", ranks: "1 of 1 ranks finished.", states: "Finished | Unknown, not of the run's newest job | Unknown, not of the run's newest job" }));
    // An incident of the killed job, and one that the judge found by comparing every report that the store holds.
    const weighting = { kind: "loss_weighting_mismatch", class: "invariant", step: 4, sentence: "The ranks weight their losses differently at step 4." };
    serve("resized-nan", { incidents: [{ ...NAN, rank: 1 }], runState: "unhealthy" });
    const compared = globalThis.fetch;
    globalThis.fetch = async (path) => {
      const response = await compared(path);
      if (!String(path).endsWith("/status")) return response;
      const status = await response.json();
      status.replica = { covers: { 0: [2, 9], 1: [1, 4], 2: [1, 4] }, made_with: { loss_weighting: 1 }, loss_weighting: { check: { value: "checked", records: 1 },
        compared: 1, missing: 0, last: { ranks: [0, 1, 2] }, incidents: [weighting], not_checked: [] } };
      return { ...response, text: async () => JSON.stringify(status), json: async () => status };
    };
    left[1] = older(2, { attempt: 1, last_step: 4 });
    const { text } = await page.open({ view: "run", run: "resized-nan" }, { polls: false });
    equal(text(".verdict"), "Previous findings · Unhealthy: 2 invariants broken, the first at step 3.");
  }),

  "an open page reads a run again while one of its ranks is live or can still come back, and before its first status, so that later news reaches it": onOpenPage(async (page) => {
    const early = [
      ["degraded", { state: "degraded", ranks: [0, 1], runState: "unknown" }],
      ["stalled", { state: "stalled", runState: "unknown", entry: { state: "silent" } }],
      ["lost", { state: "stalled", runState: "unknown", entry: { state: "lost" }, status: { abandoned: false } }],
      ["no status yet", { state: null, judged: null }],
    ];
    const news = { run: [".verdict", /^Unhealthy: /], runs: [".headline", /^1 of 1 run needs a look/], ranks: [".rank-row", /12/], incident: [".ribbon", /NaN/] };
    for (const [what, before] of early) {
      for (const view of Object.keys(news)) {
        const run = "again-" + what.replace(/ /g, "-") + "-" + view;
        const seen = view === "incident" ? [{ rank: 0, kind: "grad_spike", class: "observation", step: 4 }] : [];
        const listing = (state, incidents) => ({ runs: [{ run_id: run, state, last_step: 9, ranks: 1, status_written_ms: state && 1, incidents }] });
        let list = listing(before.state, {});
        let answers = runAnswers(run, { ...before, incidents: seen });
        page.serve((path) => path.startsWith("./v1/runs?") ? list : answers(path));
        const { text } = await page.open({ view, run, key: L.incidentKeys(seen)[0] });
        const line = text(".freshness");
        const row = text(".run-cell");
        // The run trains on, and the judge reports a NaN.
        list = listing("active", { invariant: 1 });
        answers = runAnswers(run, { last: 12, incidents: [...seen, NAN], runState: "unhealthy" });
        const [place, said] = news[view];
        await page.until(() => said.test(text(place)), () => what + ": the server says that the run is active, unhealthy and at step 12; the open " +
          view + " view still shows " + JSON.stringify(text(place)));
        check(line.includes("read again every 5 s while this tab shows"), what + ", " + view + " view: " + line);
        check(!/\blive\b/.test(row + line), what + ", " + view + " view calls the run live: " + row + line);
      }
    }
  }),

  "a run that is over is not read again": onOpenPage(async (page) => {
    // No timer is let fire: each view is looked at as it was opened, and a runs view opened before lists nothing among the next one's reads.
    page.hold();
    // Of the run whose one rank is lost the server says that it has given it up.
    for (const [state, entry, status] of [["finished", "finished"], ["degraded", "finished"], ["stalled", "lost", { abandoned: true }],
      ["capture_stopped", "capture_stopped"], ["server_stopped", "finished"]]) {
      const run = "over-" + state;
      const asked = page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [{ run_id: run, state, last_step: 9, ranks: 1, status_written_ms: 1, incidents: {} }] }
        : runAnswers(run, { state, entry: { state: entry }, status })(path));
      for (const view of ["run", "runs"]) {
        const { shell, text } = await page.open({ view, run });
        check(asked.length > 0 && !shell.shown().live, state + ", " + view + " view is read again");
        check(!text(".freshness").includes("read again"), state + ", " + view + " view: " + text(".freshness"));
        // The runs view lists the runs again every 30 s, and reads nothing of a run whose row is as it was; the run's own view reads nothing by itself.
        equal(shell.shown().idle, view === "runs" ? 30000 : undefined, state + ", " + view + " view, the wait before the next read");
        equal(text(".freshness").includes("listed again every 30 s while this tab shows"), view === "runs", state + ", " + view + " view: " + text(".freshness"));
      }
    }
  }),

  "an open page stops reading a run that the server gives up, and no longer says that it reads it again": onOpenPage(async (page) => {
    const seen = [{ rank: 0, kind: "grad_spike", class: "observation", step: 4 }];
    for (const view of ["run", "runs", "ranks", "incident"]) {
      const run = "given-up-" + view;
      let abandoned = false;
      page.serve((path) => path.startsWith("./v1/runs?")
        ? { runs: [{ run_id: run, state: "stalled", last_step: 9, ranks: 1, status_written_ms: abandoned ? 2 : 1, incidents: {} }] }
        : runAnswers(run, { state: "stalled", runState: "unknown", incidents: seen, entry: { state: "lost" }, status: { abandoned } })(path));
      const { shell, text } = await page.open({ view, run, key: L.incidentKeys(seen)[0] });
      check(text(".freshness").includes("read again every 5 s"), view + " view, before: " + text(".freshness"));
      abandoned = true;
      await page.until(() => !shell.shown().live, () => view + " view still reads the run");
      check(!text(".freshness").includes("read again"), view + " view no longer reads the run and says: " + text(".freshness"));
      equal(shell.shown().idle, view === "runs" ? 30000 : undefined, view + " view, the wait before the next read");
      equal(text(".freshness").includes("listed again every 30 s while this tab shows"), view === "runs", view + " view: " + text(".freshness"));
      // The view is left before the next is opened, so that no later listing of its own lands among the next view's reads.
      shell.leave();
    }
  }),

  "the open runs list is drawn again when only a run's status or its reports changed": onOpenPage(async (page) => {
    let written = 1000;
    let answers = runAnswers("redrawn", { judged: 5 });
    page.serve((path) => path.startsWith("./v1/runs?")
      ? { runs: [{ run_id: "redrawn", state: "active", last_step: 9, ranks: 1, status_written_ms: written, incidents: {} }] } : answers(path));
    const { text } = await page.open({ view: "runs" });
    const headline = (wanted, what) => page.until(() => text(".headline") === wanted, () => what + ", the list still says " + JSON.stringify(text(".headline") + " / " + text(".counts")));
    equal(text(".counts"), "steps 6 to 9 not judged yet");
    // The judge catches up with a run that stores no further step.
    answers = runAnswers("redrawn");
    written += 1000;
    await headline("No run needs a look. 1 run, 1 live.", "the judge has judged every step");
    // The rank's process is started again: a new attempt with nothing stored, so no current report.
    answers = runAnswers("redrawn", { runState: "unknown", reasons: [{ code: "ranks_unknown", state: "unknown", detail: "1 rank without a current report", ranks: [0] }],
      entry: { attempt: 2, last_step: null, attempt_without_steps: true, state: "starting" } });
    written += 1000;
    await headline("No run is known to need a look, but of 1 run 1 is not judged whole.", "the rank has no current report");
    equal(text(".counts"), "no current report");
  }),

  "the ages of the runs list and the ranks view keep up with the clock while a live rank takes no step": onOpenPage(async (page) => {
    const cells = { runs: (main) => main.querySelector(".moved"), ranks: (main) => Array.from(main.querySelectorAll(".rank-row")[1].children).pop() };
    for (const route of [{ view: "runs" }, { view: "ranks", run: "hangs" }]) {
      // A read `seconds` after the rank's last step.
      const serve = (seconds) => page.serve((path) => path.startsWith("./v1/runs?")
        ? { runs: [{ run_id: "hangs", state: "active", last_step: 9, ranks: 1, status_written_ms: Date.now(), incidents: {} }] }
        : runAnswers("hangs", { entry: { seconds_since_progress: seconds } })(path));
      let opened;
      let cell;
      const cellOf = () => cells[route.view](opened.main);
      const at = (seconds, body) => atFixedClock(NOW + seconds * 1000, body);
      await at(2, async () => {
        serve(2);
        opened = await page.open(route, { polls: false });
        cell = cellOf();
        equal(cell.textContent, "2 s ago", route.view);
      });
      await at(3, () => {
        opened.shell.tick();
        equal(cell.textContent, "3 s ago", route.view + " at the next tick");
      });
      await at(125, async () => {
        serve(125);
        await opened.shell.refresh();
        equal(cell.textContent, "2 min ago", route.view + " at a read that found the same");
        check(cellOf() === cell, route.view + ": the view was built again");
      });
      // Progress that shows in nothing else, as of a rank behind the furthest.
      await at(130, async () => {
        serve(1);
        await opened.shell.refresh();
        equal(cell.textContent, "1 s ago", route.view + " after progress");
      });
    }
  }),

  "Last heard follows heartbeats during evaluation while Last moved still shows progress": onOpenPage(async (page) => {
    await atFixedClock(NOW, async () => {
      const run = "paused";
      const serve = (seconds) => page.serve((path) => path.startsWith("./v1/runs?")
        ? { runs: [{ run_id: run, state: "active", last_step: 9, ranks: 1, status_written_ms: NOW }] }
        : runAnswers(run, { entry: { state: "paused", phase: "evaluation", seconds_since_progress: 121, heartbeat_age_seconds: seconds } })(path));
      serve(1);
      const opened = await page.open({ view: "ranks", run }, { polls: false });
      const cell = () => Array.from(opened.main.querySelectorAll(".rank-row")[1].children).pop();
      equal(cell().textContent, "1 s ago");
      serve(5);
      await opened.shell.refresh();
      equal(cell().textContent, "5 s ago");
      const list = await page.open({ view: "runs" }, { polls: false });
      equal(list.text(".moved"), "2 min ago");
    });
  }),

  "the ages of the ranks view do not jump back when it is drawn again from the last read": onOpenPage(async (page) => {
    const all = Array.from({ length: 1001 }, (_, rank) => ({ rank, attempt: 1, state: "active", last_step: 9 }));
    // A read `seconds` after the page was opened, of ranks that each took a step a second before.
    const serve = () => page.serve((path) => path.includes("/ranks?")
      ? (path.includes("page_token=") ? { ranks: all.slice(1000) } : { ranks: all.slice(0, 1000), next_page_token: "more" })
      : { summary: "active", run_state: { state: "healthy", reasons: [] }, incidents: [], written_at_ms: Date.now(),
        ranks: all.map((rank) => ({ ...rank, seconds_since_progress: 1 })) });
    for (const what of ["more ranks are shown", "the server stops answering"]) {
      let opened;
      const age = () => Array.from(opened.main.querySelectorAll(".rank-row")[1].children).pop().textContent;
      const at = (seconds, body) => atFixedClock(NOW + seconds * 1000, body);
      serve();
      await at(0, async () => { opened = await page.open({ view: "ranks", run: "ages" }, { polls: false }); });
      await at(600, () => opened.shell.refresh());
      equal(age(), "1 s ago", "at a read that found the same");
      await at(605, async () => {
        if (what === "more ranks are shown") await opened.main.querySelector(".more").listeners.click[0]();
        else {
          page.serve(() => { throw new TypeError("no answer"); });
          await opened.shell.refresh();
        }
      });
      equal(age(), "6 s ago", what);
    }
  }),

  "the open ranks view is drawn again when only what it notes of a rank changed": onOpenPage(async (page) => {
    const state = () => opened.text(".rank-state");
    page.serve(runAnswers("noted"));
    const opened = await page.open({ view: "ranks", run: "noted" }, { polls: false });
    equal(state(), "Live");
    // The rank's beat file cannot be read any more: its state and its last step stay.
    page.serve(runAnswers("noted", { entry: { liveness: "not_checked", liveness_reason: "no beat file" } }));
    await opened.shell.refresh();
    equal(state(), "Live, liveness not checked");
    // Rank 1 is listed and has no status yet: whether it is one of the run is told by the world size alone.
    const sized = (world_size) => page.serve((path) => {
      const body = runAnswers("noted", { status: { world_size } })(path);
      return path.includes("/ranks?") ? { ranks: [...body.ranks, { rank: 1, attempt: null, state: null, last_step: null, report: null }] } : body;
    });
    const all = () => opened.text(".headline") + " " + state();
    sized(1);
    await opened.shell.refresh();
    equal(all(), "1 of 1 ranks is live. Live | Unknown, not of the run's newest job");
    sized(2);
    await opened.shell.refresh();
    equal(all(), "1 of 2 ranks observed · 1 unobserved. Live | Not observed yet");
  }),

  "the open run view says how many lines and rows the server did not store, of which ranks and why": onOpenPage(async (page) => {
    const wrong = [];
    for (const [entry, wanted] of [
      [{ lines_skipped: 50 }, "The server skipped and did not store 100 lines of the records of ranks 0, 1: not a JSON object, or of another run."],
      [{ lines_left_out: 600 }, "The server left out and did not store 1,200 lines of the records of ranks 0, 1: a rank, attempt or step it cannot store, " +
        "another rank than the file's, a line too long, or content that ingest refused."],
      [{ rows_not_newer: 25 }, "The server received and did not store 50 rows of ranks 0, 1: the step was not above one already kept for the attempt. " +
        "A row sent again is counted again, so 50 is not a number of steps lost."],
      [{ dropped_rows: 5, dropped_row_keys: { step: 5 } }, "The server received and did not store at most 10 rows of ranks 0, 1: a null step. A row sent again is counted again."],
      [{ refused_batches: 1, refused_batch_keys: { step: 1 } }, "The server refused and did not store 2 batches of rows of ranks 0, 1: a key column is missing or of another type (step)."],
      [{ scalars_not_newer: 6 }, "The server received and did not store 12 scalar-only records of ranks 0, 1: the seq was not above one already kept for the attempt. " +
        "A record sent again is counted again, so 12 is not a number of records lost."],
    ]) {
      const run = "not-stored-" + Object.keys(entry)[0];
      page.serve(runAnswers(run, { ranks: [0, 1] }));
      const { shell, text } = await page.open({ view: "run", run }, { polls: false });
      const lead = text(".verdict");
      equal(text(".under-verdict"), "", "with nothing left out");
      // The count alone changes.
      page.serve(runAnswers(run, { ranks: [0, 1], entry }));
      await shell.refresh();
      if (text(".under-verdict") !== wanted) wrong.push(JSON.stringify(entry) + " in each rank's entry: the page says " + JSON.stringify(text(".verdict") + " " + text(".under-verdict")));
      equal(text(".verdict"), lead, "a count is no verdict");
    }
    check(!wrong.length, wrong.join("; "));
  }),

  "the incident view shows a scalar that was NaN or infinite at the incident's step": onOpenPage(async (page) => {
    const incident = { rank: 0, kind: "non_finite", class: "invariant", step: 4, gradients: ["<total>"], sentence: "NaN or Inf at step 4 in <total>",
      scalars: { loss: { value: null, median_before: 1 }, reward: { value: null, median_before: 2 } } };
    const table = async (run, scalars) => {
      const answers = runAnswers(run, { state: "finished", incidents: [incident], runState: "unhealthy" });
      page.serve((path) => path.includes("/rows?columns=") ? { rows: [{ rank: 0, attempt: 1, step: 4, scalars }] } : answers(path));
      const { main } = await page.open({ view: "incident", run, key: L.incidentKey(incident) }, { polls: false });
      return Array.from(main.querySelectorAll(".at-step tr"), (row) => Array.from(row.children, (cell) => cell.textContent).join(" | ")).slice(1).join("; ");
    };
    equal(await table("not-finite", { loss: "nan", reward: "-inf", lr: 0.5 }), "loss | NaN | 1; lr | 0.5 | ; reward | -inf | 2", "from the training row");
    // With no scalar in the row the report's context is all there is, and it carries a value that is not finite as null.
    equal(await table("not-finite-reported", {}), "loss | not finite | 1; reward | not finite | 2", "from the report");
  }),

  "the incident view does not deny a scalar when only the step's training record holds none": onOpenPage(async (page) => {
    const incident = { rank: 0, kind: "non_finite", class: "invariant", step: 40, gradients: ["<total>"], sentence: "NaN or Inf at step 40 in <total>" };
    // The store also holds eval/loss at step 40, in a record of its own, which the training rows do not show.
    const answers = runAnswers("own-record", { state: "finished", last: 59, incidents: [incident], runState: "unhealthy" });
    page.serve((path) => path.includes("/rows?columns=") ? { rows: [{ rank: 0, attempt: 1, step: 40, scalars: null }] } : answers(path));
    const { text } = await page.open({ view: "incident", run: "own-record", key: L.incidentKey(incident) }, { polls: false });
    equal(text(".at-step"), "The training record of step 40 on rank 0 holds no scalar. One logged at that step as a record of its own is not shown here.");
  }),

  "the ranks that never connected are named on the run page and counted in the ranks' headline": onOpenPage(async (page) => {
    const answers = (run, missing) => runAnswers(run, { state: "finished", ranks: [0, 2], runState: "unknown",
      reasons: [{ code: "status_summary", state: "unknown", detail: "the server's status says \"degraded\"" }],
      status: { summary: "degraded", world_size: 4, missing_ranks: missing, incidents: missing.length ? [{ kind: "rank_silent", class: "observation", severity: "warning",
        step: 9, ranks: [], missing_ranks: missing, world_size: 4, assessment: "ranks_never_connected" }] : [] },
      summary: { state: "degraded", world_size: 4 } });
    page.serve(answers("missing", [1, 3]));
    const { text } = await page.open({ view: "run", run: "missing" }, { polls: false });
    equal(text(".incident-row .sentence"), "Ranks 1, 3 never connected. Job step 9.");
    // The open ranks view says it too, though nothing of the ranks it lists changes.
    page.serve(answers("missing", []));
    const ranks = await page.open({ view: "ranks", run: "missing" }, { polls: false });
    equal(ranks.text(".headline"), "2 of 4 ranks observed · 2 unobserved.");
    page.serve(answers("missing", [1, 3]));
    await ranks.shell.refresh();
    equal(ranks.text(".headline"), "2 of 4 ranks finished; ranks 1, 3 never connected.");
  }),

  "an end by an exception is said on the run page and beside the rank's state": onOpenPage(async (page) => {
    page.serve(runAnswers("raised", { state: "finished" }));
    const { shell, text } = await page.open({ view: "run", run: "raised" }, { polls: false });
    const lead = text(".verdict");
    equal(text(".under-verdict"), "", "with no end to say");
    // The status that names the end can follow the one that says finished.
    page.serve(runAnswers("raised", { state: "finished", entry: { ended: { state: "closed", outcome: "raised", exception: "RuntimeError" } } }));
    await shell.refresh();
    equal(text(".under-verdict"), "The session of rank 0 was closed by an exception (RuntimeError).");
    equal(text(".verdict"), lead, "such an end is no verdict");
    const ranks = await page.open({ view: "ranks", run: "raised" }, { polls: false });
    equal(ranks.text(".rank-state"), "Finished, closed by an exception (RuntimeError)");
  }),

  "an open page reads a run that has finished on until the judge's reports reach its last stored step": onOpenPage(async (page) => {
    const late = { ...NAN, step: 7, sentence: "NaN at step 7 in the total gradient norm." };
    const news = { run: [".verdict", /^Unhealthy: /], runs: [".headline", /^1 of 1 run needs a look/], incident: [".ribbon", /NaN/] };
    for (const view of Object.keys(news)) {
      const run = "judged-late-" + view;
      const seen = view === "incident" ? [{ rank: 0, kind: "grad_spike", class: "observation", step: 4 }] : [];
      // The judge is five steps behind when the run ends, as every judge is a little.
      let judge = { judged: 4, incidents: seen };
      const listed = () => ({ run_id: run, state: "finished", last_step: 9, ranks: 1, status_written_ms: judge.judged, incidents: {} });
      page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [listed()] } : runAnswers(run, { state: "finished", ...judge })(path));
      const { shell, text } = await page.open({ view, run, key: L.incidentKeys(seen)[0] });
      const line = text(".freshness");
      judge = { judged: 9, incidents: [...seen, late], runState: "unhealthy" };
      const [place, said] = news[view];
      await page.until(() => said.test(text(place)), () => "the judge has reported a NaN at step 7 since the run finished; the open " + view + " view still shows " +
        JSON.stringify(text(place)));
      check(line.includes("read again every 5 s while this tab shows"), view + " view, before: " + line);
      await page.until(() => !shell.shown().live, () => view + " view still reads a run that is judged whole");
      check(!text(".freshness").includes("read again"), view + " view, after: " + text(".freshness"));
      // The view is left before the next is opened, so that no later listing of its own lands among the next view's reads.
      shell.leave();
    }
  }),

  "a fired report is never clear while the incidents endpoint catches up": onOpenPage(async (page) => {
    for (const [at, before] of [[], [{ ...NAN, kind: "grad_spike" }], [{ ...NAN, rank: 1 }]].entries()) {
      const run = "incident-moved-" + at;
      let current = false;
      const answer = runAnswers(run, { state: "finished", incidents: [NAN], runState: "unhealthy" });
      page.serve((path) => {
        if (path.endsWith("/incidents") && !current) return { incidents: before };
        const body = answer(path);
        if (path.endsWith("/" + run)) body.ranks[0].report.incidents = 1;
        return body;
      });
      const { shell, main } = await page.open({ view: "run", run }, { polls: false });
      const lists = () => main.querySelector(".checked-lists").children;
      check(!lists()[1].textContent.includes("non_finite"), "reported non_finite was clear");
      equal(shell.shown().live, true, "read again even when counts match");
      current = true;
      await shell.refresh();
      equal(shell.shown().live, false);
      check(lists()[0].textContent.includes("non_finite"), "missing fired kind");
      equal(main.querySelectorAll(".incident-row").length, 1, "one incident after reconciliation");
    }
  }),

  "the cached report dates only its retained finding during failed reads of a new list": onOpenPage(async (page) => {
    for (const step of [190, 350]) {
      const run = "new-list-" + step;
      const prior = { ...NAN, step:190, attempt:1, layers:["first"] };
      const next = { ...prior, step, layers:["second"] };
      let advanced = false;
      const asked = page.serve(path => {
        if (advanced && path.endsWith("/report")) return BUSY;
        return runAnswers(run, { last: advanced ? 359 : 320, incidents:[advanced ? next : prior] })(path);
      });
      const release = listenReads(run, () => {});
      try {
        const first = await loadRun(run);
        equal(first.reading.read,1);
        advanced = true;
        const update = await loadRun(run);
        equal(asked.filter(path => path.endsWith("/report")).length,2);
        equal(update.reading.earlier[0].step,320);
        equal(update.reports[0].last_step,320);
        equal(update.incidents[0].step,step);
        const {members,reasons} = detectorRegister(update).rows.find(row => row.kind === prior.kind);
        equal(members[0].age,"Pending");
        check(reasons.some(line => line.includes(L.utcText(update.reading.earlier[0].at))),"report date available separately");
      } finally {
        release();
      }
    }
  }),

  "same-step replacement invalidates a cached report and a foreign replacement stays outside the reader": onOpenPage(async (page) => {
    const run = "same-step";
    const item = { rank: 0, attempt: 1, kind: "grad_spike", step: 0, parameters: [{name: "a"}], spike_steps: [0, 2] };
    const listed = [item];
    let report = item;
    let run_id = run;
    const answer = runAnswers(run, { incidents: listed, report: () => ({ run_id, incidents: [report] }) });
    const asked = page.serve(answer);
    const reads = () => asked.filter(p => p.endsWith("/report")).length;
    const release = listenReads(run, () => {});
    try {
      equal((await loadRun(run)).pending, false);
      listed[0] = { ...item, parameters: [{name: "b"}], spike_steps: [0, 4] };
      equal((await loadRun(run)).pending, true);
      equal(reads(), 2);
      report = listed[0];
      equal((await loadRun(run)).pending, false);
      equal(reads(), 3);
      equal((await loadRun(run)).pending, false);
      equal(reads(), 3);
      run_id = "foreign";
      report = listed[0] = { ...item, spike_steps: [0, 5] };
      const result = await loadRun(run);
      equal(result.pending, true);
      equal(result.reading.read, 0);
      equal(result.reading.earlier.length, 1);
      equal(result.reports[0].run_id, run);
    } finally {
      release();
    }
  }),

  "a report naming an incident the list does not give is read again once at each poll until the two agree": onOpenPage(async (page) => {
    const facts = { attempt: 1, last_step: 9, steps: 10, rebuilds: 0 };
    const spike = { ...NAN, kind: "grad_spike" };
    for (const [mode, listed] of [["withdrawn", []], ["replaced", [spike]], ["refused", []]]) {
      const run = "report-older-" + mode;
      let older = true;
      let busy = false;
      const answer = runAnswers(run, { state: "finished", incidents: listed, report: facts, runState: listed.length ? "unhealthy" : "healthy",
        summary: { incidents: listed.length ? { invariant: 1 } : {} } });
      const asked = page.serve((path) => {
        if (busy && path.endsWith("/report")) return BUSY;
        const body = answer(path);
        if (path.endsWith("/" + run)) body.ranks[0].report = { ...facts, threshold_group: 0, incidents: listed.length };
        if (older && path.endsWith("/report")) body.incidents = [NAN];
        return body;
      });
      const reads = () => asked.filter((path) => path.endsWith("/report")).length;
      const { shell, main, text } = await page.open({ view: "run", run }, { polls: false });
      const lists = () => main.querySelector(".checked-lists").children;
      check(lists()[0].textContent.includes("non_finite"), mode + ": the report's incident is not shown");
      equal(shell.shown().live, true, mode + " before the reads agree");
      equal(reads(), 1, mode + " reports read at first");
      // The report still disagrees, or cannot be read: what it gave before stays, and it is asked for once.
      busy = mode === "refused";
      await shell.refresh();
      equal(reads(), 2, mode + " reports read by the second poll");
      check(lists()[0].textContent.includes("non_finite"), mode + ": the earlier evidence went before a report that agrees came");
      check(!lists()[1].textContent.includes("non_finite"), mode + ": " + lists()[1].textContent);
      equal(shell.shown().live, true, mode + " while the reads disagree");
      if (busy) check(text(".reports-read").includes("could not be read"), text(".reports-read"));
      busy = false;
      older = false;
      if (mode === "refused") {
        await page.until(() => !lists()[0].textContent.includes("non_finite"), () => "the refused report was not read again: " + lists()[0].textContent);
      }
      await shell.refresh();
      equal(reads(), 3, mode + " reports read until the reads agree");
      check(!lists()[0].textContent.includes("non_finite"), mode + ": " + lists()[0].textContent);
      check(lists()[1].textContent.includes("non_finite"), mode + ": " + lists()[1].textContent);
      equal(lists()[0].textContent.includes("grad_spike"), listed.length === 1, mode);
      equal(main.querySelectorAll(".incident-row").length, listed.length, mode);
      equal(shell.shown().live, false, mode + " once the reads agree");
      await shell.refresh();
      equal(reads(), 3, mode + ": a report that agrees was read again");
    }
  }),

  "an incident counted only in the summary keeps checks uncertain until the reads agree": onOpenPage(async (page) => {
    for (const [at, first] of [NAN, null].entries()) {
      const run = "summary-ahead-" + at;
      let current = false;
      const facts = { attempt: 1, last_step: 9, steps: 10, rebuilds: 0 };
      page.serve((path) => {
        if (path.startsWith("./v1/runs?")) return { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 1, status_written_ms: 1 }] };
        const body = runAnswers(run, { state: "finished", runState: "unhealthy", incidents: current ? [NAN] : [],
          summary: { incidents: { invariant: 1 }, first_incident: current ? NAN : first }, report: facts })(path);
        if (path.endsWith("/" + run)) body.ranks[0].report = { ...facts, threshold_group: 0, incidents: 1 };
        return body;
      });
      const list = await page.open({ view: "runs" }, { polls: false });
      const { shell, main, text } = await page.open({ view: "run", run }, { polls: false });
      const lists = () => main.querySelector(".checked-lists").children;
      check(!lists()[1].textContent.includes("non_finite"), lists()[1].textContent);
      check(lists()[2].textContent.includes("non_finite"), lists()[2].textContent);
      equal(main.querySelectorAll(".stroke-clear").length, 0);
      check(!text(".facts").includes("up to date"), text(".facts"));
      check(!list.text(".headline").startsWith("No run needs a look"), list.text(".headline"));
      equal(shell.shown().live && list.shell.shown().live, true);
      current = true;
      await shell.refresh();
      await list.shell.refresh();
      equal(shell.shown().live || list.shell.shown().live, false);
      check(lists()[0].textContent.includes("non_finite"), lists()[0].textContent);
      check(lists()[1].textContent.includes("grad_spike"), lists()[1].textContent);
      equal(list.text(".headline"), "1 of 1 run needs a look.");
    }
  }),

  "a kind named in the status stays unresolved until its incident arrives": onOpenPage(async (page) => {
    const incident = { state: "unhealthy", code: "incidents", kinds: ["non_finite"], detail: "1 incident listed: non_finite" };
    const unavailable = { state: "unhealthy", code: "reports_unavailable", kinds: ["non_finite"],
      detail: "Some stored reports from the judge could not be read. The last status listed incidents: non_finite" };
    const observation = { state: "healthy", code: "observations", kinds: ["grad_spike"],
      detail: "1 observation listed, not counted as failures: grad_spike" };
    const spike = { rank: 0, kind: "grad_spike", class: "observation", step: 4 };
    for (const reason of [incident, unavailable, observation]) {
      const run = "status-ahead-" + reason.code;
      const hit = reason === observation ? spike : NAN;
      let current = false;
      page.serve((path) => {
        const counts = current ? { [hit.class]: 1 } : {};
        if (path.startsWith("./v1/runs?")) return { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 1,
          status_written_ms: 1, incidents: counts }] };
        return runAnswers(run, { state: "finished", runState: reason.state, reasons: [current && reason === unavailable ? incident : reason],
          summary: { incidents: counts }, incidents: current ? [hit] : [] })(path);
      });
      const list = await page.open({ view: "runs" }, { polls: false });
      const { shell, main, text } = await page.open({ view: "run", run }, { polls: false });
      const lists = () => main.querySelector(".checked-lists").children;
      check(!lists()[1].textContent.includes(hit.kind), lists()[1].textContent);
      check(lists()[2].textContent.includes(hit.kind), lists()[2].textContent);
      check(!lists()[0].textContent.includes(hit.kind), "no confirmed incident yet");
      equal(main.querySelectorAll(".incident-row").length, 0);
      check(!text(".facts").includes("up to date"), text(".facts"));
      equal(list.text(".headline"), reason === observation ? "No run is known to need a look, but of 1 run 1 is not judged whole." : "1 of 1 run needs a look.");
      equal(shell.shown().live && list.shell.shown().live, true);
      current = true;
      await shell.refresh();
      await list.shell.refresh();
      equal(shell.shown().live || list.shell.shown().live, false);
      equal(main.querySelectorAll(".incident-row").length, 1);
      check(lists()[0].textContent.includes(hit.kind), lists()[0].textContent);
      check(lists()[1].textContent.includes(hit === NAN ? "grad_spike" : "non_finite"), lists()[1].textContent);
    }
  }),

  "a report arriving after the first draw can restart the incident read": onOpenPage(async (page) => {
    const run = "late-incident-report";
    const answer = runAnswers(run, { state: "finished", incidents: [NAN] });
    let current = false;
    page.serve((path) => !current && path.endsWith("/incidents") ? { incidents: [] } : answer(path));
    const fetch = globalThis.fetch;
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    globalThis.fetch = async (path, options) => {
      if (path.endsWith("/report")) await held;
      return fetch(path, options);
    };
    const { shell, main } = await page.open({ view: "run", run }, { polls: false });
    release();
    await page.until(() => main.querySelector(".incident-row"), () => "the late report did not redraw the incident");
    equal(shell.shown().live, true);
    current = true;
    await shell.refresh();
    equal(shell.shown().live, false);
    equal(main.querySelectorAll(".incident-row").length, 1);
  }),

  "an incident missing from the listing keeps both the runs list and incident route reading": onOpenPage(async (page) => {
    for (const view of ["runs", "incident"]) {
      const run = "incident-missing-" + view;
      let current = false;
      const answer = runAnswers(run, { state: "finished", incidents: [NAN], summary: { incidents: { invariant: 1 }, first_incident: NAN } });
      page.serve((path) => {
        if (path.startsWith("./v1/runs?")) return { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 1, status_written_ms: 1 }] };
        return path.endsWith("/incidents") && !current ? { incidents: [] } : answer(path);
      });
      const { shell, text } = await page.open({ view, run, key: L.incidentKey(NAN) }, { polls: false });
      check(!text(".headline").startsWith("No run needs a look"), text(".headline"));
      equal(shell.shown().live, true, view);
      current = true;
      await shell.refresh();
      equal(shell.shown().live, false, view + " after convergence");
      check((view === "runs" ? text(".headline").includes("needs a look") : text(".ribbon").includes("NaN")), view);
    }
  }),

  "an open page reads a run that has finished on until the judge's first comparison of its ranks is in": onOpenPage(async (page) => {
    const twice = { kind: "duplicate_batches", class: "invariant", step: 7, ranks: [0, 1], sentence: "Ranks 0 and 1 drew the same batch at step 7." };
    const news = { run: [".verdict", /^Unhealthy: /], runs: [".headline", /^1 of 1 run needs a look/], incident: [".ribbon", /same batch/] };
    for (const view of Object.keys(news)) {
      const run = "compared-late-" + view;
      const seen = view === "incident" ? [{ rank: 0, kind: "grad_spike", class: "observation", step: 4 }] : [];
      // Every report is in, and the server wrote its status before the judge gave the comparison, which follows them.
      let judge = { incidents: seen, status: { replica: undefined } };
      const listed = () => ({ run_id: run, state: "finished", last_step: 9, ranks: 2, status_written_ms: judge.status ? 1 : 2, incidents: {} });
      page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [listed()] } : runAnswers(run, { state: "finished", ranks: [0, 1], ...judge })(path));
      const { shell, text } = await page.open({ view, run, key: L.incidentKeys(seen)[0] });
      if (view === "run") check(text(".verdict").includes("comparison"), text(".verdict"));
      if (view === "runs") equal(text(".headline"), "No run is known to need a look, but of 1 run 1 is not judged whole.");
      judge = { incidents: [...seen, twice], runState: "unhealthy" };
      const [place, said] = news[view];
      await page.until(() => said.test(text(place)), () => "the judge has compared the ranks since the run finished, and they drew one batch twice; the open " + view +
        " view still shows " + JSON.stringify(text(place)));
      await page.until(() => !shell.shown().live, () => view + " view still reads a run that is judged whole");
      // The view is left before the next is opened, so that no later listing of its own lands among the next view's reads.
      shell.leave();
    }
  }),

  "an omitted rank's progress renews the wait for judging until its comparison arrives": onOpenPage(async (page) => {
    for (const view of ["run", "runs", "incident"]) {
      const run = "omitted-" + view;
      const seen = view === "incident" ? [{ rank: 0, kind: "grad_spike", class: "observation", step: 4 }] : [];
      let through = 4;
      const asked = page.serve((path) => {
        const done = through === 9;
        if (path.startsWith("./v1/runs?")) return { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 2,
          status_written_ms: through, incidents: done ? { invariant: 1 } : {} }] };
        const incidents = done ? [...seen, { ...NAN, rank: 1000 }] : seen;
        const answer = runAnswers(run, { state: "finished", ranks: [0, 1000], incidents, runState: done ? "unhealthy" : "unknown",
          status: { replica: { covers: { 0: [1, 9], 1000: [1, through] } } } })(path);
        if (path.endsWith("/" + run)) return { ...answer, ranks: answer.ranks.slice(0, 1), ranks_omitted: 1 };
        return answer;
      });
      const at = (minutes, body) => atFixedClock(NOW + minutes * 60000, body);
      const { shell, main } = await at(0, () => page.open({ view, run, key: L.incidentKeys(seen)[0] }, { polls: false }));
      equal(shell.shown().live, true, view);
      through = 8;
      await at(9, () => shell.refresh());
      await at(11, () => shell.refresh());
      equal(shell.shown().live, true, view + " two minutes since progress");
      through = 9;
      await at(12, () => shell.refresh());
      equal(shell.shown().live, false, view + " finished");
      check(/Unhealthy|needs a look|NaN/.test(main.textContent), view + " missed the late incident");
      check(!asked.some((path) => path.endsWith("/1000/report")), "read an omitted report");
    }
  }),

  "a new comparison mark extends the wait only until ten minutes without progress": onOpenPage(async (page) => {
    for (const view of ["runs", "run"]) {
      const run = "comparison-wait-" + view;
      const covers = { 0: [1, 9] };
      page.serve((path) => path.startsWith("./v1/runs?")
        ? { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 2, status_written_ms: 1 }] }
        : runAnswers(run, { state: "finished", ranks: [0, 1], status: { replica: { covers } } })(path));
      const at = (minutes, body) => atFixedClock(NOW + minutes * 60000, body);
      const { shell, main } = await at(0, () => page.open({ view, run }, { polls: false }));
      covers[1] = [1, 4];
      await at(9, () => shell.refresh());
      await at(11, () => shell.refresh());
      equal(shell.shown().live, true, view + " two minutes after a comparison");
      await at(19, () => shell.refresh());
      equal(shell.shown().live, false, view + " ten minutes without further progress");
      equal(main.querySelectorAll(".stroke-clear").length, 0, view);
    }
  }),

  "a live neighbor cannot keep a finished run's unresolved details on every poll": onOpenPage(async (page) => {
    const run = "comparison-overdue";
    let through = 8;
    const listed = (run_id, state) => ({ run_id, state, last_step: 9, ranks: 1, status_written_ms: 1 });
    const asked = page.serve((path) => {
      if (path.startsWith("./v1/runs?")) return { runs: [listed(run, "finished"), { ...listed("still-live", "active"), status_written_ms: Date.now() }] };
      if (path.startsWith("./v1/runs/still-live")) return runAnswers("still-live")(path);
      return runAnswers(run, { state: "finished", status: { replica: { covers: { 0: [1, through] } } } })(path);
    });
    const at = (seconds, body) => atFixedClock(NOW + seconds * 1000, body);
    const { shell, text } = await at(0, () => page.open({ view: "runs" }, { polls: false }));
    await at(595, () => shell.refresh());
    await at(600, () => shell.refresh());
    asked.length = 0;
    for (let seconds = 605; seconds <= 650; seconds += 5) await at(seconds, () => shell.refresh());
    equal(shell.shown().live, true);
    equal(text(".headline"), "No run is known to need a look, but of 2 runs 1 is not judged whole.");
    equal(asked.filter((path) => path.startsWith("./v1/runs/" + run)).length, 0, "detail reads after the wait");
    through = 9;
    await at(665, () => shell.refresh());
    equal(text(".headline"), "No run needs a look. 2 runs, 1 live.");
  }),

  "an open page gives a finished run up when nothing more of the judge has come for ten minutes": onOpenPage(async (page) => {
    const seen = [{ rank: 0, kind: "grad_spike", class: "observation", step: 4 }];
    for (const view of ["run", "runs", "incident"]) {
      const run = "judged-never-" + view;
      const route = { view, run, key: L.incidentKeys(seen)[0] };
      let judged = null;
      page.serve((path) => path.startsWith("./v1/runs?")
        ? { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 1, status_written_ms: judged, incidents: {} }] }
        : runAnswers(run, { state: "finished", judged, incidents: seen })(path));
      let opened;
      const at = (minutes, body) => atFixedClock(NOW + minutes * 60000, body);
      const wanted = (goesOn, what) => {
        equal(Boolean(opened.shell.shown().live), goesOn, view + " view, " + what);
        equal(opened.text(".freshness").includes("read again"), goesOn, view + " view, " + what + ", says that it is read again");
        equal(opened.text(".freshness").includes("listed again every 30 s while this tab shows"), view === "runs" && !goesOn, view + " view, " + what + ": " + opened.text(".freshness"));
      };
      await at(0, async () => { opened = await page.open(route, { polls: false }); });
      wanted(true, "opened");
      await at(9, () => opened.shell.refresh());
      wanted(true, "9 min after");
      judged = 6;
      await at(9.5, () => opened.shell.refresh());
      await at(19, () => opened.shell.refresh());
      wanted(true, "9.5 min after a report");
      await at(20, () => opened.shell.refresh());
      wanted(false, "10.5 min after a report");
      await at(21, async () => { opened = await page.open(route, { polls: false }); });
      wanted(true, "opened anew");
    }
  }),

  "a run that starts appears on the runs page that says a run appears here": onOpenPage(async (page) => {
    let runs = [];
    page.serve((path) => path.startsWith("./v1/runs?") ? { runs } : runAnswers("first")(path));
    const { main, text } = await page.open({ view: "runs" });
    check(main.textContent.includes("A run appears here once its records reach the server."), main.textContent);
    const line = text(".freshness");
    runs = [{ run_id: "first", state: "active", last_step: 9, ranks: 1, status_written_ms: 1, incidents: {} }];
    await page.until(() => text(".run-cell").includes("first"), () => "the server lists a run; the open page still says " + JSON.stringify(text(".headline")));
    check(line.includes("read again every 5 s while this tab shows"), "before: " + line);
  }),

  "a run that starts after every listed run has finished appears on the open runs page without a reload": onOpenPage(async (page) => {
    let runs = [slowRow("slow-done", "finished", 1)];
    const asked = page.serve((path) => path.startsWith("./v1/runs?") ? { runs }
      : runAnswers(path.split("/")[3], { state: runs.find((run) => run.run_id === path.split("/")[3]).state })(path));
    const timers = page.hold();
    const { main, shell, text } = await page.open({ view: "runs" });
    const said = () => [listedRuns(main), timers.waits(), shell.shown().live, text(".freshness"), readsOf(asked)].join(" | ");
    equal(said(), "slow-done | 30000 | false | Read 0 s ago, listed again every 30 s while this tab shows | 1 listing, details of slow-done", "opened");
    runs = [slowRow("slow-late", "active", 2), ...runs];
    equal(said(), "slow-done | 30000 | false | Read 0 s ago, listed again every 30 s while this tab shows | 0 listing, details of ", "a run started, no timer fired");
    await timers.fire();
    equal(said(), "slow-done,slow-late | 5000 | true | Read 0 s ago, read again every 5 s while this tab shows | 1 listing, details of slow-late", "at the slow read");
    runs = [slowRow("slow-late", "finished", 3), runs[1]];
    await timers.fire();
    equal(said(), "slow-done,slow-late | 30000 | false | Read 0 s ago, listed again every 30 s while this tab shows | 1 listing, details of slow-late", "the run finished");
  }),

  "a run that a relist longer than one answer never showed appears on the runs page at the next slow read": onOpenPage(async (page) => {
    const runs = Array.from({ length: 1001 }, (_, n) => slowRow("relist-" + n, "finished", 2000 - n));
    let pressed = false;
    const asked = page.serve((path) => {
      if (!path.startsWith("./v1/runs?")) return runAnswers(path.split("/")[3], { state: path.split("/")[3] === "relist-late" ? "active" : "finished" })(path);
      const answer = pagedByStatus(() => runs, path);
      // The run starts between the two answers of the relist: it is newer than the first and so in neither.
      if (pressed && path.endsWith("limit=1000")) {
        pressed = false;
        runs.unshift(slowRow("relist-late", "active", 5000));
      }
      return answer;
    });
    const timers = page.hold();
    const { main, shell, text } = await page.open({ view: "runs" });
    const press = () => main.querySelector(".more").listeners.click[0]();
    const said = () => [main.querySelectorAll(".run-cell").length + " rows", listedRuns(main).includes("relist-late") ? "the new run listed" : "the new run not listed",
      text(".headline"), timers.waits(), shell.shown().live, readsOf(asked).replace(/(relist-\d+,?)+/, "others")].join(" | ");
    for (let n = 0; n < 9; n++) await press();
    asked.length = 0;
    equal(said(), "1000 rows | the new run not listed | None of the 1,000 runs listed needs a look, 0 live; the store holds more runs. | 30000 | false | 0 listing, details of ", "nine presses");
    pressed = true;
    await press();
    equal(said(), "1001 rows | the new run not listed | No run needs a look. 1,001 runs, 0 live. | 30000 | false | 3 listing, details of others", "the tenth press");
    await timers.fire();
    equal(said(), "1002 rows | the new run listed | No run needs a look. 1,002 runs, 1 live. | 5000 | true | 2 listing, details of relist-late", "at the slow read");
  }),

  "a hidden tab reads nothing of the runs page, and the runs are listed once when it shows again": onOpenPage(async (page) => {
    let runs = [slowRow("hidden-quiet", "finished", 1)];
    let shows = true;
    const asked = page.serve((path) => path.startsWith("./v1/runs?") ? { runs }
      : runAnswers(path.split("/")[3], { state: runs.find((run) => run.run_id === path.split("/")[3]).state })(path));
    const timers = page.hold();
    const { main, shell } = await page.open({ view: "runs" }, { shows: () => shows });
    const said = () => [listedRuns(main), timers.waits(), readsOf(asked)].join(" | ");
    equal(said(), "hidden-quiet | 30000 | 1 listing, details of hidden-quiet", "opened");
    shows = false;
    await shell.seen();
    runs = [slowRow("hidden-new", "finished", 2), ...runs];
    await timers.fire();
    equal(said(), "hidden-quiet |  | 0 listing, details of ", "hidden");
    shows = true;
    const read = shell.seen();
    equal(asked.join(), "./v1/runs?limit=100", "asked for at once when the tab shows");
    await read;
    equal(said(), "hidden-new,hidden-quiet | 30000 | 1 listing, details of hidden-new", "shown again");
    // A read that is answered while the tab is hidden sets no timer: the page opened anew reads once and no more.
    shows = false;
    await shell.seen();
    await shell.show({ view: "runs" });
    equal(said(), "hidden-new,hidden-quiet |  | 1 listing, details of ", "opened anew while hidden");
  }),

  "return revalidates both settled and active runs but only the active run keeps polling": onOpenPage(async (page) => {
    const timers = page.hold();
    for (const [state, reads] of [["finished", false], ["active", true]]) {
      const run = "shown-again-" + state;
      let shows = true;
      const asked = page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [slowRow(run, state, 1)] } : runAnswers(run, { state })(path));
      const { shell } = await page.open({ view: "run", run }, { shows: () => shows });
      equal([Boolean(shell.shown().live), shell.shown().idle, timers.waits() !== ""].join(), [reads, undefined, reads].join(), state + ", opened");
      shows = false;
      await shell.seen();
      asked.length = 0;
      shows = true;
      await shell.seen();
      equal(asked.length > 0, true, state + ": asked when the tab showed again: " + asked.join(" "));
      equal(timers.waits() !== "", reads, state + ": a timer after the tab showed again");
      shell.leave();
    }
  }),

  "on the slow timer the runs page reads the listing alone, and a run's details when its row changed": onOpenPage(async (page) => {
    let runs = [slowRow("still-a", "finished", 1), slowRow("still-b", "finished", 1)];
    const asked = page.serve((path) => path.startsWith("./v1/runs?") ? { runs } : runAnswers(path.split("/")[3], { state: "finished" })(path));
    const at = (seconds, body) => atFixedClock(NOW + seconds * 1000, body);
    const { shell, text } = await at(0, () => page.open({ view: "runs" }, { polls: false }));
    const said = () => [shell.shown().live, shell.shown().idle, text(".freshness"), readsOf(asked)].join(" | ");
    equal(said(), "false | 30000 | Read 0 s ago, listed again every 30 s while this tab shows | 1 listing, details of still-a,still-b", "opened");
    for (const seconds of [30, 60, 90, 120]) {
      await at(seconds, () => shell.refresh());
      equal(said(), "false | 30000 | Read 0 s ago, listed again every 30 s while this tab shows | 1 listing, details of ", "the slow read after " + seconds + " s");
    }
    runs = [slowRow("still-b", "finished", 2), runs[0]];
    await at(150, () => shell.refresh());
    equal(said(), "false | 30000 | Read 0 s ago, listed again every 30 s while this tab shows | 1 listing, details of still-b", "a row changed");
  }),

  "a run whose listed incident counts changed under the same status is read once at the next slow listing, and a run whose counts stayed is not": onOpenPage(async (page) => {
    const later = { ...NAN, step: 5, sentence: "NaN at step 5 in the total gradient norm." };
    const found = { "counted-none": [], "counted-one": [NAN], "counted-same": [NAN] };
    const row = (run) => ({ ...slowRow(run, "finished", 1), incidents: found[run].length ? { invariant: found[run].length } : {} });
    const asked = page.serve((path) => path.startsWith("./v1/runs?") ? { runs: Object.keys(found).map(row) }
      : runAnswers(path.split("/")[3], { state: "finished", incidents: found[path.split("/")[3]], runState: found[path.split("/")[3]].length ? "unhealthy" : "healthy" })(path));
    const timers = page.hold();
    const { main, text } = await page.open({ view: "runs" });
    const counts = () => Array.from(main.querySelectorAll("tbody tr"), (tr) => tr.querySelector(".run-cell a").textContent + ": " + tr.querySelector(".counts").textContent).sort().join(", ");
    const said = () => [text(".headline"), counts(), timers.waits(), text(".freshness"), readsOf(asked)].join(" | ");
    const slowly = "30000 | Read 0 s ago, listed again every 30 s while this tab shows";
    equal(said(), "2 of 3 runs need a look. | counted-none: none, counted-one: 1, counted-same: 1 | " + slowly + " | 1 listing, details of counted-none,counted-one,counted-same", "opened");
    // A report of the judge names an incident more of two runs, and no status is written again.
    found["counted-none"] = [NAN];
    found["counted-one"] = [NAN, later];
    await timers.fire();
    equal(said(), "3 of 3 runs need a look. | counted-none: 1, counted-one: 2, counted-same: 1 | " + slowly + " | 1 listing, details of counted-none,counted-one", "the slow listing with other counts");
    for (const read of ["the next slow listing", "the one after"]) {
      await timers.fire();
      equal(said(), "3 of 3 runs need a look. | counted-none: 1, counted-one: 2, counted-same: 1 | " + slowly + " | 1 listing, details of ", read);
    }
  }),

  "a run whose listed incident counts changed under the same status is read once at the next 5 s read too": onOpenPage(async (page) => {
    let found = [];
    const asked = page.serve((path) => path.startsWith("./v1/runs?")
      ? { runs: [slowRow("counted-live", "active", 1), { ...slowRow("counted-over", "finished", 1), incidents: found.length ? { invariant: found.length } : {} }] }
      : path.startsWith("./v1/runs/counted-live") ? runAnswers("counted-live")(path)
        : runAnswers("counted-over", { state: "finished", incidents: found, runState: found.length ? "unhealthy" : "healthy" })(path));
    const timers = page.hold();
    const { text } = await page.open({ view: "runs" });
    const said = () => [text(".headline"), timers.waits(), readsOf(asked)].join(" | ");
    equal(said(), "No run needs a look. 2 runs, 1 live. | 5000 | 1 listing, details of counted-live,counted-over", "opened");
    found = [NAN];
    await timers.fire();
    equal(said(), "1 of 2 runs needs a look. | 5000 | 1 listing, details of counted-over", "the 5 s read with other counts");
    await timers.fire();
    equal(said(), "1 of 2 runs needs a look. | 5000 | 1 listing, details of ", "the next 5 s read");
  }),

  "an empty store and a live run keep the 5 s reads of the runs page": onOpenPage(async (page) => {
    let runs = [];
    page.serve((path) => path.startsWith("./v1/runs?") ? { runs } : runAnswers("kept-fast", { state: runs[0].state })(path));
    const timers = page.hold();
    const { shell, text } = await page.open({ view: "runs" });
    const said = () => [text(".headline"), timers.waits(), shell.shown().live, text(".freshness")].join(" | ");
    equal(said(), "No runs in this store yet. | 5000 | true | Read 0 s ago, read again every 5 s while this tab shows", "an empty store");
    runs = [slowRow("kept-fast", "active", 1)];
    await timers.fire();
    equal(said(), "No run needs a look. 1 run, 1 live. | 5000 | true | Read 0 s ago, read again every 5 s while this tab shows", "a live run");
    await timers.fire();
    equal(said(), "No run needs a look. 1 run, 1 live. | 5000 | true | Read 0 s ago, read again every 5 s while this tab shows", "a live run, read again");
    runs = [slowRow("kept-fast", "finished", 2)];
    await timers.fire();
    equal(said(), "No run needs a look. 1 run, 0 live. | 30000 | false | Read 0 s ago, listed again every 30 s while this tab shows", "the run finished");
  }),

  "a slow listing that fails shows its trouble and is tried again as any failed read": onOpenPage(async (page) => {
    let busy = false;
    const asked = page.serve((path) => path.startsWith("./v1/runs?") ? (busy ? BUSY : { runs: [slowRow("slow-busy", "finished", 1)] })
      : runAnswers("slow-busy", { state: "finished" })(path));
    const timers = page.hold();
    const { shell, text } = await page.open({ view: "runs" });
    const trouble = () => shell.shown().trouble.hidden ? "" : shell.shown().trouble.textContent.split(". Last successful read")[0];
    const said = () => [timers.waits(), trouble(), text(".freshness").split(". ")[0], readsOf(asked)].join(" | ");
    equal(said(), "30000 |  | Read 0 s ago, listed again every 30 s while this tab shows | 1 listing, details of slow-busy", "opened");
    busy = true;
    await timers.fire();
    equal(said(), "5000 | Read failed (./v1/runs?limit=100 answered 503), trying again in 5 s | Refresh failed | 1 listing, details of ", "the slow listing refused");
    await timers.fire();
    equal(said(), "10000 | Read failed (./v1/runs?limit=100 answered 503), trying again in 10 s | Refresh failed | 1 listing, details of ", "refused again");
    busy = false;
    await timers.fire();
    equal(said(), "30000 |  | Read 0 s ago, listed again every 30 s while this tab shows | 1 listing, details of ", "answered");
  }),

  "a missing incidents response fails the read on both pages until the server returns an empty list": onOpenPage(async (page) => {
    for (const view of ["runs", "run"]) {
      const run = "missing-incidents-" + view;
      const answer = runAnswers(run, { state: "finished" });
      let missing = true;
      const asked = page.serve((path) => {
        if (path.startsWith("./v1/runs?")) return { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 1, status_written_ms: 1 }] };
        return missing && path.endsWith("/incidents") ? NONE : answer(path);
      });
      const { shell, main, text } = await atFixedClock(NOW, () => page.open({ view, run }));
      equal(main.querySelectorAll(".stroke-clear").length, 0, view);
      if (view === "runs") {
        equal(text(".headline"), "No run is known to need a look, but of 1 run 1 could not be read now.");
        check(text(".failed-read").includes("/incidents answered 404"), text(".failed-read"));
      } else equal(shell.shown().failures, 1);
      missing = false;
      await atFixedClock(NOW + 5000, () => page.until(() => main.querySelector(".stroke-clear"), () => main.textContent));
      equal(asked.filter((path) => path.endsWith("/incidents")).length, 2);
      equal(shell.shown().failures, 0);
      equal(shell.shown().live, false);
      equal(shell.shown().idle, view === "runs" ? 30000 : undefined, view + " view, the wait before the next read");
      // The view is left before the next is opened, so that no later listing of its own lands among the next view's reads.
      shell.leave();
    }
  }),

  "a run whose reads failed is read again on the runs page, though every run is over": onOpenPage(async (page) => {
    let busy = true;
    page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [{ run_id: "unread", state: "finished", last_step: 9, ranks: 1, status_written_ms: 1, incidents: {} }] }
      : busy ? BUSY : runAnswers("unread", { state: "finished" })(path));
    const { shell, text } = await page.open({ view: "runs" });
    equal(text(".headline"), "No run is known to need a look, but of 1 run 1 could not be read now.");
    busy = false;
    // The page's timers are fast and its clock is not: the 5 s that it waits after a failed read are given.
    await atFixedClock(Date.now() + 5000, () => page.until(() => text(".headline") === "No run needs a look. 1 run, 0 live.",
      () => "the server answers again; the open page still says " + JSON.stringify(text(".headline"))));
    check(!shell.shown().live, "a run that is over and read is read again");
    equal(shell.shown().idle, 30000, "the wait before the runs are listed again");
  }),

  "a run whose first stored step cannot be read is a run that could not be read on the runs page, never one drawn from step 0": onOpenPage(async (page) => {
    // Every read of the run answers but the one of its first stored row, which the run's own page needs too.
    let refused = true;
    page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [{ run_id: "first-refused", state: "finished", last_step: 9, ranks: 1, status_written_ms: 1, incidents: {} }] }
      : refused && path.startsWith("./v1/runs/first-refused/ranks/0/rows") ? BUSY : runAnswers("first-refused", { state: "finished" })(path));
    const { main, text } = await page.open({ view: "runs" });
    equal(text(".headline"), "No run is known to need a look, but of 1 run 1 could not be read now.");
    check(main.textContent.includes("rows?page_size=1 answered 503"), "the row does not say which read failed: " + main.textContent);
    refused = false;
    await atFixedClock(Date.now() + 5000, () => page.until(() => text(".headline") === "No run needs a look. 1 run, 0 live.",
      () => "the row is read again once its first row answers; the open page still says " + JSON.stringify(text(".headline"))));
  }),

  "a run whose reads keep failing backs off to one minute and retries when the list reopens": onOpenPage(async (page) => {
    let busy = true;
    const asked = page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [{ run_id: "busy-long", state: "finished", last_step: 9, ranks: 1, status_written_ms: 1, incidents: {} }] }
      : busy ? BUSY : runAnswers("busy-long", { state: "finished" })(path));
    let opened;
    const read = [];
    const at = async (seconds, body) => {
      asked.length = 0;
      await atFixedClock(NOW + seconds * 1000, body);
      if (asked.includes("./v1/runs/busy-long")) read.push(seconds);
    };
    const open = async () => { opened = await page.open({ view: "runs" }, { polls: false }); };
    await at(0, open);
    for (let seconds = 5; seconds <= 135; seconds += 5) {
      await at(seconds, () => opened.shell.refresh());
      check(opened.shell.shown().live, "the list is not read again after " + seconds + " s, with a run that could not be read");
    }
    equal(read.join(), "0,5,15,35,75,135", "the seconds at which the run was read");
    read.length = 0;
    await at(101, open);
    for (const seconds of [106, 111]) await at(seconds, () => opened.shell.refresh());
    equal(opened.text(".headline"), "No run is known to need a look, but of 1 run 1 could not be read now.");
    busy = false;
    await at(116, () => opened.shell.refresh());
    equal(read.join(), "101,106,116", "the seconds at which the run was read, opened anew");
    equal(opened.text(".headline"), "No run needs a look. 1 run, 0 live.");
  }),

  "a run last read before the others keeps its own age when the server stops answering": onOpenPage(async (page) => {
    let broken = [];
    let down = false;
    const row = (run) => ({ run_id: run, state: "active", last_step: 9, ranks: 1, status_written_ms: 1, incidents: {} });
    page.serve((path) => {
      if (down) throw new TypeError("no answer");
      const run = path.split("/")[3];
      if (path.startsWith("./v1/runs?")) return { runs: [row("aged-clear"), row("aged-look")] };
      return broken.includes(run) ? BUSY : runAnswers(run, { status: { refresh_seconds: 300 }, ...(run === "aged-look" ? { incidents: [NAN], runState: "unhealthy" } : {}) })(path);
    });
    let opened;
    const at = (seconds, body) => atFixedClock(NOW + seconds * 1000, body);
    const notes = () => opened.text(".failed-read");
    const marks = () => Array.from(opened.main.querySelectorAll(".mark-cell"), (cell) => cell.querySelector("svg").getAttribute("aria-label")).sort().join(" | ");
    const note = (age) => "The latest read failed (./v1/runs/aged-look answered 503); shown as last known, read " + age + ". | " +
      "The latest read failed (./v1/runs/aged-clear answered 503); shown as last known, read " + age + ".";
    await at(0, async () => { opened = await page.open({ view: "runs" }, { polls: false }); });
    broken = ["aged-clear", "aged-look"];
    await at(300, () => opened.shell.refresh());
    equal(notes(), note("5 min ago"), "while the listing answers");
    down = true;
    await at(305, () => opened.shell.refresh());
    await at(306, () => opened.shell.tick());
    equal(notes(), note("5 min ago"), "a second after the server stopped answering");
    check(opened.text(".headline").startsWith("Last known, read 6 s ago: "), opened.text(".headline"));
    await at(361, () => opened.shell.tick());
    equal(notes(), note("6 min ago"), "a minute after");
    equal(marks(), "Last known, read 5 min ago: Judged, nothing fired; the latest read failed | Last known, read 5 min ago: Needs a look", "the marks");
  }),

  "more runs and more ranks can be asked for again after a read of them failed": onOpenPage(async (page) => {
    const wrong = [];
    for (const [route, key, row, size, label] of [
      [{ view: "runs" }, "runs", (n) => ({ run_id: "asked-" + n, state: "finished", last_step: 9, ranks: 1, status_written_ms: 1, incidents: {} }), 100, "Show 100 more"],
      [{ view: "ranks", run: "asked" }, "ranks", (n) => ({ rank: n, attempt: 1, state: "finished", last_step: 9 }), 1000, "Show more ranks"]]) {
      const listed = (from, count, token) => ({ [key]: Array.from({ length: count }, (_, n) => row(from + n)), next_page_token: token });
      let busy = true;
      page.serve((path) => {
        const token = (path.split("page_token=")[1] || "").split("&")[0];
        if (token) return busy ? BUSY : token === "second" ? listed(size, 1, "third") : listed(size + 1, 1, null);
        if (path.startsWith("./v1/runs?") || path.includes("/ranks?")) return listed(0, size, "second");
        return runAnswers(path.split("/")[3], { state: "finished" })(path);
      });
      const { main, text } = await page.open(route, { polls: false });
      const rows = () => main.querySelectorAll(route.view === "runs" ? ".run-cell" : ".rank-state").length;
      const press = async () => {
        const button = main.querySelector(".more");
        if (!button.disabled) await button.listeners.click[0]();
      };
      await press();
      const said = text(".more");
      busy = false;
      await press();
      if (rows() !== size + 1) {
        wrong.push(route.view + " page: the button says " + JSON.stringify(said) + ", disabled " + main.querySelector(".more").disabled);
        continue;
      }
      equal(said, "Reading more " + key + " failed (./v1/" + (key === "runs" ? "runs?limit=100" : "runs/asked/ranks?limit=100") + "&page_token=second answered 503). Try again");
      equal(text(".more"), label, "once the read was answered");
      await press();
      equal(rows() + text(".more"), String(size + 2), "the last rows, and no more to ask for");
    }
    check(!wrong.length, "the server answers again and the rows cannot be asked for: " + wrong.join("; "));
  }),

  "the runs that \"Show 100 more\" added are listed again with the others, so that none of them stays live once its server was killed": onOpenPage(async (page) => {
    let written = NOW;
    const row = (name) => ({ run_id: "relisted-" + name, state: "active", last_step: 9, ranks: 1, status_written_ms: written, incidents: {} });
    let runs = Array.from({ length: 150 }, (_, n) => row(n));
    const asked = page.serve((path) => path.startsWith("./v1/runs?") ? listingOf(() => runs, path)
      : runAnswers(path.split("/")[3], { status: { server_running: true, refresh_seconds: 30, written_at_ms: written } })(path));
    let opened;
    const at = (seconds, body) => atFixedClock(NOW + seconds * 1000, body);
    const names = () => Array.from(opened.main.querySelectorAll(".run-cell"), (cell) => cell.querySelector("a").textContent);
    await at(1, async () => {
      opened = await page.open({ view: "runs" }, { polls: false });
      await opened.main.querySelector(".more").listeners.click[0]();
    });
    equal(opened.text(".headline") + opened.text(".more"), "No run needs a look. 150 runs, 150 live.", "150 runs that go on");
    runs = runs.map((run) => ({ ...run, state: "unknown" }));
    asked.length = 0;
    await at(3600, () => opened.shell.refresh());
    equal(opened.text(".headline"), "No run is known to need a look, but of 150 runs 150 are not judged whole.", "an hour after their server was killed");
    equal(opened.main.querySelectorAll(".live-dot").length, 0, "live dots");
    equal(asked.filter((path) => path.startsWith("./v1/runs?")).join(" "), "./v1/runs?limit=200", "the listing is one answer, which misses no run that moves up meanwhile");
    // Runs that start later: what is shown stays the newest 200, each run once.
    written = NOW + 3600 * 1000;
    runs = [row("new"), ...runs];
    await at(3605, () => opened.shell.refresh());
    equal(new Set(names()).size + " of " + names().length + opened.text(".more"), "151 of 151", "with a run that started");
    runs = [...Array.from({ length: 60 }, (_, n) => row("new-" + n)), ...runs];
    await at(3610, () => opened.shell.refresh());
    equal(new Set(names()).size + " of " + names().length + ", " + opened.text(".more"), "200 of 200, Show 100 more", "with 60 more");
    check(names().includes("relisted-new-59") && !names().includes("relisted-149"), "the runs shown are not the newest");
    // Opened anew, the page lists the first runs again.
    await at(3615, async () => { opened = await page.open({ view: "runs" }, { polls: false }); });
    equal(names().length, 100, "runs listed as opened anew");
  }),

  "runs that \"Show 100 more\" asked for stay when they come while the list is read again, and are not added to a page opened anew": onOpenPage(async (page) => {
    const runs = Array.from({ length: 1150 }, (_, n) => ({ run_id: "asked-late-" + n, state: "finished", last_step: 9, ranks: 1, status_written_ms: 2000 - n, incidents: {} }));
    const asked = page.serve((path) => path.startsWith("./v1/runs?") ? listingOf(() => runs, path) : runAnswers(path.split("/")[3], { state: "finished" })(path));
    const answer = globalThis.fetch;
    let held = null;
    // The listings asked for from here on are answered by `held`'s calls, in any order.
    globalThis.fetch = async (path, options) => {
      if (held && path.startsWith("./v1/runs?")) await new Promise((resolve) => held.push(resolve));
      return answer(path, options);
    };
    const opened = await page.open({ view: "runs" }, { polls: false });
    const rows = () => opened.main.querySelectorAll(".run-cell").length;
    const press = () => opened.main.querySelector(".more").listeners.click[0]();
    held = [];
    const refreshed = opened.shell.refresh();
    const pressed = press();
    const [poll, more] = held;
    held = null;
    more();
    await pressed;
    equal(rows(), 200, "rows once the press was answered");
    poll();
    await refreshed;
    equal(rows(), 200, "rows once the list that was asked for before it was answered");
    held = [];
    const left = press();
    const [late] = held;
    held = null;
    await opened.shell.show({ view: "runs" });
    late();
    await left;
    await opened.shell.refresh();
    equal(rows(), 100, "rows of a page opened anew before the press was answered");
    // One answer lists 1,000 runs at most.
    for (let n = 0; n < 10; n += 1) await press();
    equal(rows(), 1100, "rows after ten presses");
    asked.length = 0;
    await opened.shell.refresh();
    equal(rows() + ", " + asked.filter((path) => path.startsWith("./v1/runs?")).join(" "), "1100, ./v1/runs?limit=1000 ./v1/runs?limit=100&page_token=1000", "listed again");
  }),

  "\"Show 100 more\" pressed again, on the list drawn anew before the first press was answered, lists each run once": onOpenPage(async (page) => {
    let step = 9;
    const runs = Array.from({ length: 250 }, (_, n) => ({ run_id: "twice-" + n, state: "active", ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
    const asked = page.serve((path) => path.startsWith("./v1/runs?") ? listingOf(() => runs.map((run) => ({ ...run, last_step: step })), path)
      : runAnswers(path.split("/")[3], { last: step })(path));
    const answer = globalThis.fetch;
    const held = [];
    globalThis.fetch = async (path, options) => {
      if (path.includes("page_token=")) await new Promise((resolve) => held.push(resolve));
      return answer(path, options);
    };
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    const button = () => main.querySelector(".more");
    const names = () => Array.from(main.querySelectorAll(".run-cell"), (cell) => cell.querySelector("a").textContent);
    const first = button();
    const presses = [first.listeners.click[0]()];
    step = 10;
    await shell.refresh();
    check(button() !== first && !button().disabled, "the list was not drawn anew");
    presses.push(button().listeners.click[0]());
    equal(held.length, 2, "reads of the next runs");
    for (const release of held) release();
    await Promise.all(presses);
    equal(names().length + " rows, " + new Set(names()).size + " runs, " + text(".more"), "200 rows, 200 runs, Show 100 more");
    asked.length = 0;
    await shell.refresh();
    equal(asked[0] + ", " + names().length + " rows", "./v1/runs?limit=200, 200 rows", "listed again");
  }),

  "runs that \"Show 100 more\" asked for are listed at the next poll when they had moved to the front of the list before the press": onOpenPage(async (page) => {
    const runs = Array.from({ length: 250 }, (_, n) => ({ run_id: "moved-up-" + n, state: "active", last_step: 9, ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
    // Every status was written again after the listing, so the token names no run any more.
    page.serve((path) => path.includes("page_token=") ? { runs: [] } : path.startsWith("./v1/runs?") ? listingOf(() => runs, path) : runAnswers(path.split("/")[3])(path));
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    const rows = () => main.querySelectorAll(".run-cell").length;
    await main.querySelector(".more").listeners.click[0]();
    equal(rows(), 200, "rows after a press that was answered with no run");
    for (const poll of ["the next poll", "the one after"]) {
      await shell.refresh();
      equal(rows() + " rows, " + text(".more"), "200 rows, Show 100 more", poll);
    }
  }),

  "runs that \"Show 100 more\" added while a poll reads the runs it listed stay when that poll is drawn, and none is live whose server was killed": onOpenPage(async (page) => {
    for (const [prefix, state, said] of [["goes-on-", "active", "No run needs a look. 150 runs, 150 live."],
      ["killed-", "unknown", "No run is known to need a look, but of 150 runs 150 are not judged whole."]]) for (const total of [150, 201]) {
      const name = prefix + total + "-";
      const written = state === "active" ? NOW + 3600 * 1000 : NOW;
      const runs = Array.from({ length: total }, (_, n) => ({ run_id: name + n, state, last_step: 9, ranks: 1, status_written_ms: written, incidents: {} }));
      const asked = page.serve((path) => path.startsWith("./v1/runs?") ? listingOf(() => runs, path)
        : runAnswers(path.split("/")[3], { status: { server_running: true, refresh_seconds: 60, written_at_ms: written } })(path));
      const answer = globalThis.fetch;
      let held = null;
      globalThis.fetch = async (path, options) => {
        if (held && path === "./v1/runs/" + name + "0") await new Promise((resolve) => held.push(resolve));
        return answer(path, options);
      };
      let opened;
      const drawn = (rows, what, read = rows) => {
        const cells = Array.from(opened.main.querySelectorAll(".run-cell"));
        equal(cells.length + " rows, " + cells.filter((cell) => cell.querySelector(".live-dot")).length + " live", rows + " rows, " + (state === "active" ? read : 0) + " live", name + " " + what);
      };
      await atFixedClock(NOW + 3600 * 1000, async () => { opened = await page.open({ view: "runs" }, { polls: false }); });
      drawn(100, "as opened");
      // A minute later the poll reads each run again, and so does the press.
      await atFixedClock(NOW + 3661 * 1000, async () => {
        held = [];
        const polled = opened.shell.refresh();
        await page.until(() => held.length === 1, () => "the poll does not read the runs again");
        const pressed = opened.main.querySelector(".more").listeners.click[0]();
        await page.until(() => asked.includes("./v1/runs/" + name + "149/ranks/0/report"), () => "the added runs are not read");
        drawn(Math.min(200, total), "once the press was answered", 100);
        held[0]();
        await polled;
        drawn(Math.min(200, total), "once the poll is drawn", 100);
        held[1]();
        await pressed;
        drawn(Math.min(200, total), "once the added runs are read");
        if (total === 150) equal(opened.text(".headline") + opened.text(".more"), said);
        else {
          await opened.main.querySelector(".more").listeners.click[0]();
          drawn(201, "after the end of the listing");
        }
      });
    }
  }),

  "a partial last page cannot hide a finished run that moved ahead of the cursor": onOpenPage(async (page) => {
    const runs = Array.from({ length: 102 }, (_, n) => ({ run_id: "partial-" + n, state: "finished", last_step: 9,
      ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
    page.serve((path) => {
      if (path.startsWith("./v1/runs?")) {
        if (path.includes("page_token=")) return { runs: [runs.at(-1)] };
        return listingOf(() => runs, path);
      }
      const run = path.split("/")[3];
      return runAnswers(run, { state: "finished", incidents: run === "partial-101" ? [NAN] : [] })(path);
    });
    const { main, text, shell } = await page.open({ view: "runs" }, { polls: false });
    runs.unshift({ ...runs.pop(), status_written_ms: 1001, incidents: { invariant: 1 } });
    await main.querySelector(".more").listeners.click[0]();
    equal(text(".headline"), "1 of 102 runs needs a look.");
    equal(main.querySelectorAll(".run-cell").length, 102);
    equal(shell.shown().live, false);
    equal(shell.shown().idle, 30000, "the wait before the runs are listed again");
  }),

  "when a run moves during a relist longer than one answer the page stays qualified until a fresh read": onOpenPage(async (page) => {
    const runs = Array.from({ length: 1002 }, (_, n) => ({ run_id: "long-" + n, state: "finished", last_step: 9,
      ranks: 1, status_written_ms: 2000 - n, incidents: {} }));
    let moved = false;
    const reads = page.serve((path) => {
      if (path.startsWith("./v1/runs?")) {
        const answer = listingOf(() => runs, path);
        if (!moved && path.endsWith("limit=1000")) {
          moved = true;
          runs.unshift({ ...runs.pop(), status_written_ms: 2001, incidents: { invariant: 1 } });
          answer.next_page_token = "1001";
        }
        return answer;
      }
      const run = path.split("/")[3];
      return runAnswers(run, { state: "finished", incidents: run === "long-1001" ? [NAN] : [] })(path);
    });
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    for (let n = 0; n < 10; n++) await main.querySelector(".more").listeners.click[0]();
    check(!text(".headline").startsWith("No run needs a look"), text(".headline"));
    equal(shell.shown().live, true);
    reads.length = 0;
    await shell.refresh();
    equal(text(".headline"), "1 of 1,002 runs needs a look.");
    equal(main.querySelectorAll(".run-cell").length, 1002);
    equal(reads.filter((path) => path.startsWith("./v1/runs?")).length, 2);
    equal(shell.shown().live, false);
    equal(shell.shown().idle, 30000, "the wait before the runs are listed again");
  }),

  "a relist that replaces a run without changing the count stays partial until a fresh read": onOpenPage(async (page) => {
    const runs = Array.from({ length: 1002 }, (_, n) => ({ run_id: "swapped-" + n, state: "finished", last_step: 9,
      ranks: 1, status_written_ms: 2000 - n, incidents: {} }));
    let moves = 0;
    const reads = page.serve((path) => {
      if (!path.startsWith("./v1/runs?")) {
        const run = path.split("/")[3];
        return runAnswers(run, { state: "finished", incidents: run === "swapped-1000" && moves === 2 ? [NAN] : [] })(path);
      }
      // The timestamps are distinct, so each one identifies a position in the server's ordering.
      const query = new URLSearchParams(path.split("?")[1]);
      const before = Number(query.get("page_token"));
      const limit = Number(query.get("limit"));
      if (moves === 0 && before === 1001) {
        runs.unshift({ ...runs.pop(), status_written_ms: 2001 });
        moves++;
      } else if (moves === 1 && before === 1002) {
        runs.unshift({ ...runs.pop(), status_written_ms: 2002, incidents: { invariant: 1 } });
        moves++;
      }
      const after = runs.filter((row) => !before || row.status_written_ms < before);
      return { runs: after.slice(0, limit), next_page_token: after.length > limit ? String(after[limit - 1].status_written_ms) : null };
    });
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    for (let n = 0; n < 10; n++) await main.querySelector(".more").listeners.click[0]();
    equal(moves, 2);
    check(text(".headline").includes("the listing changed"), text(".headline"));
    equal(shell.shown().live, true);
    reads.length = 0;
    await shell.refresh();
    equal(text(".headline"), "1 of 1,002 runs needs a look.");
    equal(new Set(Array.from(main.querySelectorAll(".run-cell"), (cell) => cell.querySelector("a").textContent)).size, 1002);
    equal(reads.filter((path) => path.startsWith("./v1/runs?")).length, 2);
    equal(shell.shown().live, false);
    equal(shell.shown().idle, 30000, "the wait before the runs are listed again");
  }),

  "a failed relist keeps its warning and retry even when the opening details arrive later": onOpenPage(async (page) => {
    for (const opening of [false, true]) {
      page.serve(() => ({ runs: [] }));
      const { main, shell, text } = await page.open({ view: "runs" });
      const runs = Array.from({ length: 102 }, (_, n) => ({ run_id: "refused-" + opening + "-" + n, state: "finished", last_step: 9,
        ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
      let busy = true;
      page.serve((path) => {
        if (path.includes("page_token=")) return { runs: [] };
        if (path.startsWith("./v1/runs?")) return busy && path.endsWith("limit=200") ? BUSY : listingOf(() => runs, path);
        const run = path.split("/")[3];
        return runAnswers(run, { state: "finished", incidents: run.endsWith("-101") ? [NAN] : [] })(path);
      });
      const fetch = globalThis.fetch;
      let release;
      const held = new Promise((resolve) => { release = resolve; });
      globalThis.fetch = async (path, options) => {
        if (opening && path.endsWith("-0/status")) await held;
        return fetch(path, options);
      };
      const filling = shell.show({ view: "runs" });
      if (opening) await page.until(() => main.querySelector(".more"), () => "no opening rows");
      else await filling;
      runs.unshift({ ...runs.pop(), status_written_ms: 1001, incidents: { invariant: 1 } });
      runs.unshift({ ...runs.pop(), status_written_ms: 1002 });
      await main.querySelector(".more").listeners.click[0]();
      release();
      await filling;
      check(text(".read-trouble").includes("503"), "the older success erased the failure");
      check(text(".headline").includes("the store holds more runs"), text(".headline"));
      busy = false;
      await page.until(() => text(".headline") === "1 of 102 runs needs a look.", () => "no retry: " + text(".headline"));
      equal(shell.shown().failures, 0);
      // The view is left before the next is opened, so that no later listing of its own lands among the next view's reads.
      shell.leave();
    }
  }),

  "a page requested before a failed poll cannot clear its warning": onOpenPage(async (page) => {
    const runs = Array.from({ length: 230 }, (_, n) => ({ run_id: "late-more-" + n, state: "finished",
      last_step: 9, ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
    let busy = false;
    page.serve((path) => path.startsWith("./v1/runs?") ? busy ? BUSY : listingOf(() => runs, path)
      : runAnswers(path.split("/")[3], { state: "finished" })(path));
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    const fetch = globalThis.fetch;
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    globalThis.fetch = async (path, options) => {
      const answer = fetch(path, options);
      if (path.includes("page_token=")) await held;
      return answer;
    };
    const pressed = main.querySelector(".more").listeners.click[0]();
    busy = true;
    await shell.refresh();
    busy = false;
    release();
    await pressed;
    equal(shell.shown().failures, 1);
    check(text(".read-trouble").includes("503"), "a late page erased the newer failure");
    check(text(".headline").includes("the store holds more runs"), text(".headline"));
    await shell.refresh();
    equal(shell.shown().failures, 0);
    equal(main.querySelectorAll(".run-cell").length, 200);
  }),

  "\"Show 100 more\" lists a hidden run that failed and moved ahead of the cursor, and at no point calls the other 129 of 130 clear": onOpenPage(async (page) => {
    const runs = Array.from({ length: 130 }, (_, n) => ({ run_id: "ahead-" + n, state: "finished", last_step: 9,
      ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
    let opened = null;
    const drawn = [];
    page.serve((path) => {
      if (opened) drawn.push(opened.text(".headline"));
      if (path.startsWith("./v1/runs?")) return pagedByStatus(() => runs, path);
      const run = path.split("/")[3];
      return runAnswers(run, { state: "finished", ...(runs.find((row) => row.run_id === run).incidents.invariant ? { incidents: [NAN], runState: "unhealthy" } : {}) })(path);
    });
    opened = await page.open({ view: "runs" }, { polls: false });
    const { main, shell, text } = opened;
    const said = () => main.querySelectorAll(".run-cell").length + " rows, " + text(".headline") + " [" + text(".more") + "], polled: " + shell.shown().live +
      ", listed again after " + shell.shown().idle + " ms";
    equal(said(), "100 rows, None of the 100 runs listed needs a look, 0 live; the store holds more runs. [Show 100 more], polled: false, listed again after 30000 ms", "opened");
    // The oldest run fails and its status is written again: the token's page holds the other 29 and names no further page.
    runs.unshift({ ...runs.pop(), status_written_ms: 1001, incidents: { invariant: 1 } });
    drawn.length = 0;
    await main.querySelector(".more").listeners.click[0]();
    equal(said(), "130 rows, 1 of 130 runs needs a look. [], polled: false, listed again after 30000 ms", "after the press");
    const clear = drawn.filter((headline) => headline.startsWith("No run needs a look"));
    check(!clear.length, "a clear list was drawn on the way: " + clear.join(" | "));
    equal(new Set(Array.from(main.querySelectorAll(".run-cell"), (cell) => cell.querySelector("a").textContent)).size, 130, "runs listed once");
  }),

  "a last page that brings runs, followed by a listing the server refuses, keeps the more-runs warning and reads again": onOpenPage(async (page) => {
    const runs = Array.from({ length: 130 }, (_, n) => ({ run_id: "brings-" + n, state: "finished", last_step: 9,
      ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
    let busy = false;
    page.serve((path) => {
      if (path.startsWith("./v1/runs?")) return busy && !path.includes("page_token=") ? BUSY : pagedByStatus(() => runs, path);
      const run = path.split("/")[3];
      return runAnswers(run, { state: "finished", ...(runs.find((row) => row.run_id === run).incidents.invariant ? { incidents: [NAN], runState: "unhealthy" } : {}) })(path);
    });
    const { main, shell, text } = await page.open({ view: "runs" });
    equal(main.querySelectorAll(".run-cell").length + " rows, " + text(".headline"), "100 rows, None of the 100 runs listed needs a look, 0 live; the store holds more runs.", "opened");
    runs.unshift({ ...runs.pop(), status_written_ms: 1001, incidents: { invariant: 1 } });
    busy = true;
    await main.querySelector(".more").listeners.click[0]();
    equal(main.querySelectorAll(".run-cell").length + " rows, [" + text(".more") + "]", "100 rows, []", "while the listing is refused");
    check(/^Last known, read \d+ s ago: None of the 100 runs listed needs a look, 0 live; the store holds more runs\.$/.test(text(".headline")), text(".headline"));
    check(text(".read-trouble").includes("./v1/runs?limit=200 answered 503"), text(".read-trouble"));
    equal(shell.shown().failures, 1);
    busy = false;
    await page.until(() => text(".headline") === "1 of 130 runs needs a look.", () => "no retry: " + text(".headline"));
    equal(main.querySelectorAll(".run-cell").length + " rows, " + shell.shown().failures + " failures" + text(".read-trouble") + text(".more"), "130 rows, 0 failures");
  }),

  "a run that failed and moved ahead of the cursor between two pages is listed once the last page is read, and the store is said to hold more until then": onOpenPage(async (page) => {
    const runs = Array.from({ length: 230 }, (_, n) => ({ run_id: "between-pages-" + n, state: "finished", last_step: 9,
      ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
    page.serve((path) => {
      if (path.startsWith("./v1/runs?")) return pagedByStatus(() => runs, path);
      const run = path.split("/")[3];
      return runAnswers(run, { state: "finished", ...(runs.find((row) => row.run_id === run).incidents.invariant ? { incidents: [NAN], runState: "unhealthy" } : {}) })(path);
    });
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    const said = () => main.querySelectorAll(".run-cell").length + " rows, " + text(".headline") + " [" + text(".more") + "]";
    const press = () => main.querySelector(".more").listeners.click[0]();
    // Run 150 is on neither the first page nor, once its status is written again, the second.
    runs.unshift({ ...runs.splice(150, 1)[0], status_written_ms: 1001, incidents: { invariant: 1 } });
    await press();
    equal(said(), "200 rows, None of the 200 runs listed needs a look, 0 live; the store holds more runs. [Show 100 more]", "after the first press");
    await press();
    equal(said(), "230 rows, 1 of 230 runs needs a look. []", "after the second press");
    equal(shell.shown().live, false);
    equal(shell.shown().idle, 30000, "the wait before the runs are listed again");
  }),

  "the details of runs that \"Show 100 more\" added, when they arrive after a listing was refused, leave its trouble line and its count of failures": onOpenPage(async (page) => {
    const runs = Array.from({ length: 250 }, (_, n) => ({ run_id: "details-late-" + n, state: "active", last_step: 9,
      ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
    let busy = false;
    page.serve((path) => path.startsWith("./v1/runs?") ? busy ? BUSY : listingOf(() => runs, path) : runAnswers(path.split("/")[3])(path));
    const answer = globalThis.fetch;
    let held = null;
    globalThis.fetch = async (path, options) => {
      if (held && !held.length && !path.startsWith("./v1/runs?")) await new Promise((resolve) => held.push(resolve));
      return answer(path, options);
    };
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    const said = () => main.querySelectorAll(".run-cell").length + " rows, failed reads: " + shell.shown().failures + ", [" + text(".more") + "]";
    equal(said() + ", " + text(".headline"), "100 rows, failed reads: 0, [Show 100 more], None of the 100 runs listed needs a look, 100 live; the store holds more runs.", "opened");
    held = [];
    const pressed = main.querySelector(".more").listeners.click[0]();
    await page.until(() => held.length && main.querySelectorAll(".run-cell").length === 200, () => "the added runs are not drawn while their details are read");
    check(text(".headline").endsWith("; the store holds more runs.") && !text(".read-trouble") && !shell.shown().failures, "after the press: " + text(".headline"));
    busy = true;
    await shell.refresh();
    const refused = () => /^Last known, read \d+ s ago: .*; the store holds more runs\.$/.test(text(".headline")) && text(".read-trouble").includes("./v1/runs?limit=200 answered 503");
    equal(said(), "200 rows, failed reads: 1, []", "once the listing is refused");
    check(refused(), "once the listing is refused: " + text(".headline") + " / " + text(".read-trouble"));
    // The details that the press asked for arrive, the listing still refused.
    for (const release of held.splice(0)) release();
    held = null;
    await pressed;
    equal(said(), "200 rows, failed reads: 1, []", "once the earlier details are read");
    check(refused(), "the earlier details erased the refusal: " + text(".headline") + " / " + text(".read-trouble"));
    busy = false;
    await shell.refresh();
    equal(said() + ", " + text(".headline") + text(".read-trouble"), "200 rows, failed reads: 0, [Show 100 more], None of the 200 runs listed needs a look, 200 live; the store holds more runs.", "once a listing is answered");
  }),

  "a press on \"Show 100 more\" that the server refuses keeps its sentence on the button when the details of an earlier press arrive and when the list is drawn anew, until it is pressed again": onOpenPage(async (page) => {
    const runs = Array.from({ length: 350 }, (_, n) => ({ run_id: "press-late-" + n, state: "active", last_step: 9,
      ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
    let busy = false;
    let nothing = false;
    page.serve((path) => !path.startsWith("./v1/runs?") ? runAnswers(path.split("/")[3])(path) : !path.includes("page_token=") ? listingOf(() => runs, path)
      : busy ? BUSY : nothing ? { runs: [], next_page_token: "200" } : listingOf(() => runs, path));
    const answer = globalThis.fetch;
    let held = null;
    globalThis.fetch = async (path, options) => {
      if (held && !held.length && !path.startsWith("./v1/runs?")) await new Promise((resolve) => held.push(resolve));
      return answer(path, options);
    };
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    const press = () => main.querySelector(".more").listeners.click[0]();
    const said = () => main.querySelectorAll(".run-cell").length + " rows, [" + text(".more") + "]" + (main.querySelector(".more").disabled ? " disabled" : "");
    const refused = "Reading more runs failed (./v1/runs?limit=100&page_token=200 answered 503). Try again";
    equal(said(), "100 rows, [Show 100 more]", "opened");
    held = [];
    const first = press();
    await page.until(() => held.length && main.querySelectorAll(".run-cell").length === 200, () => "the added runs are not drawn while their details are read");
    busy = true;
    await press();
    equal(said(), "200 rows, [" + refused + "]", "once the second press is refused");
    for (const release of held.splice(0)) release();
    held = null;
    await first;
    equal(said() + ", " + text(".headline"), "200 rows, [" + refused + "], None of the 200 runs listed needs a look, 200 live; the store holds more runs.", "once the details of the first press are read");
    runs[0].last_step = 10;
    await shell.refresh();
    equal(said(), "200 rows, [" + refused + "]", "once the list is drawn anew");
    // The press made again is answered with no run, so the list is asked for again from its start: 300 runs and a token.
    busy = false;
    nothing = true;
    await press();
    equal(said(), "300 rows, [Show 100 more]", "once it is pressed again and answered");
  }),

  "a press on \"Show 100 more\" that is answered after a later press, made on the list drawn anew, was refused adds its runs and leaves what the button says of the refusal": onOpenPage(async (page) => {
    const runs = Array.from({ length: 350 }, (_, n) => ({ run_id: "press-older-" + n, state: "active", last_step: 9,
      ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
    let busy = false;
    page.serve((path) => !path.startsWith("./v1/runs?") ? runAnswers(path.split("/")[3])(path)
      : busy && path.includes("page_token=") ? BUSY : listingOf(() => runs, path));
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    const press = () => main.querySelector(".more").listeners.click[0]();
    const said = () => main.querySelectorAll(".run-cell").length + " rows, [" + text(".more") + "]" + (main.querySelector(".more").disabled ? " disabled" : "");
    const refused = "Reading more runs failed (./v1/runs?limit=100&page_token=100 answered 503). Try again";
    const answer = globalThis.fetch;
    let hold = true;
    let release = null;
    globalThis.fetch = async (path, options) => {
      if (hold && path.includes("page_token=")) {
        hold = false;
        await new Promise((resolve) => { release = resolve; });
      }
      return answer(path, options);
    };
    const older = press();
    await page.until(() => release, () => "the page of the older press is not asked for");
    equal(said(), "100 rows, [Reading more runs ...] disabled", "while the older press is read");
    runs[0].last_step = 10;
    await shell.refresh();
    equal(said(), "100 rows, [Show 100 more]", "once the list is drawn anew");
    busy = true;
    await press();
    equal(said(), "100 rows, [" + refused + "]", "once the newer press is refused");
    busy = false;
    release();
    await older;
    equal(said(), "200 rows, [" + refused + "]", "once the older press is answered");
    await press();
    equal(said(), "300 rows, [Show 100 more]", "once it is pressed again and answered");
  }),

  "a press on \"Show 100 more\" that is refused after a later press, made on the list drawn anew, was answered writes nothing on the button drawn since": onOpenPage(async (page) => {
    const runs = Array.from({ length: 350 }, (_, n) => ({ run_id: "press-newer-" + n, state: "active", last_step: 9,
      ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
    let busy = false;
    page.serve((path) => !path.startsWith("./v1/runs?") ? runAnswers(path.split("/")[3])(path)
      : busy && path.includes("page_token=") ? BUSY : listingOf(() => runs, path));
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    const press = () => main.querySelector(".more").listeners.click[0]();
    const said = () => main.querySelectorAll(".run-cell").length + " rows, [" + text(".more") + "]";
    const answer = globalThis.fetch;
    let hold = true;
    let release = null;
    globalThis.fetch = async (path, options) => {
      if (hold && path.includes("page_token=")) {
        hold = false;
        await new Promise((resolve) => { release = resolve; });
      }
      return answer(path, options);
    };
    const older = press();
    await page.until(() => release, () => "the page of the older press is not asked for");
    runs[0].last_step = 10;
    await shell.refresh();
    await press();
    equal(said(), "200 rows, [Show 100 more]", "once the newer press is answered");
    busy = true;
    release();
    await older;
    equal(said(), "200 rows, [Show 100 more]", "once the older press is refused");
    busy = false;
    runs[1].last_step = 10;
    await shell.refresh();
    equal(said(), "200 rows, [Show 100 more]", "once the list is drawn anew");
  }),

  "a list asked for again by a press on the last page, when it is answered after a later listing was refused, leaves that listing's trouble line and its count of failures": onOpenPage(async (page) => {
    const runs = Array.from({ length: 150 }, (_, n) => ({ run_id: "relist-late-" + n, state: "active", last_step: 9,
      ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
    let busy = false;
    page.serve((path) => path.startsWith("./v1/runs?") ? busy ? BUSY : listingOf(() => runs, path) : runAnswers(path.split("/")[3])(path));
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    const said = () => main.querySelectorAll(".run-cell").length + " rows, failed reads: " + shell.shown().failures + ", [" + text(".more") + "]";
    equal(said() + ", " + text(".headline"), "100 rows, failed reads: 0, [Show 100 more], None of the 100 runs listed needs a look, 100 live; the store holds more runs.", "opened");
    const answer = globalThis.fetch;
    let hold = true;
    let release = null;
    globalThis.fetch = async (path, options) => {
      if (hold && path.startsWith("./v1/runs?") && !path.includes("page_token=")) {
        hold = false;
        await new Promise((resolve) => { release = resolve; });
      }
      return answer(path, options);
    };
    const pressed = main.querySelector(".more").listeners.click[0]();
    await page.until(() => release, () => "the list is not asked for again after its last page");
    busy = true;
    await shell.refresh();
    const refused = () => /^Last known, read \d+ s ago: .*; the store holds more runs\.$/.test(text(".headline")) && text(".read-trouble").includes("./v1/runs?limit=200 answered 503");
    equal(said(), "100 rows, failed reads: 1, []", "once the later listing is refused");
    check(refused(), "once the later listing is refused: " + text(".headline") + " / " + text(".read-trouble"));
    busy = false;
    release();
    await pressed;
    equal(said(), "100 rows, failed reads: 1, []", "once the earlier listing is answered");
    check(refused(), "the earlier listing erased the refusal: " + text(".headline") + " / " + text(".read-trouble"));
    await shell.refresh();
    equal(said() + ", " + text(".headline") + text(".read-trouble"), "150 rows, failed reads: 0, [], No run needs a look. 150 runs, 150 live.", "once a listing asked for after the refusal is answered");
  }),

  "a press on \"Show 100 more\" that is answered with no run lists the runs again, also where none is live and only the slow listing follows": onOpenPage(async (page) => {
    const runs = Array.from({ length: 130 }, (_, n) => ({ run_id: "over-" + n, state: "finished", last_step: 9, ranks: 1, status_written_ms: 1000 - n, incidents: n < 100 ? {} : { invariant: 1 } }));
    // The status of each run that is not shown was written again after the listing, so the token names no run any more.
    page.serve((path) => {
      if (path.includes("page_token=")) return { runs: [] };
      if (path.startsWith("./v1/runs?")) return listingOf(() => runs, path);
      const run = path.split("/")[3];
      return runAnswers(run, { state: "finished", ...(Number(run.slice(5)) < 100 ? {} : { incidents: [NAN], runState: "unhealthy" }) })(path);
    });
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    equal(main.querySelectorAll(".run-cell").length + " rows, " + text(".more") + ", polled: " + shell.shown().live + ", listed again after " + shell.shown().idle + " ms",
      "100 rows, Show 100 more, polled: false, listed again after 30000 ms", "opened");
    await main.querySelector(".more").listeners.click[0]();
    equal(main.querySelectorAll(".run-cell").length + " rows, " + text(".headline") + text(".more"), "130 rows, 30 of 130 runs need a look.", "after the press");
  }),

  "\"Show 100 more\" pressed on two drawings of the list, between which a run started, leaves a list that is still read at each poll": onOpenPage(async (page) => {
    const row = (name, written) => ({ run_id: "between-" + name, state: "active", last_step: 9, ranks: 1, status_written_ms: written, incidents: {} });
    let runs = Array.from({ length: 250 }, (_, n) => row(n, 1000 - n));
    page.serve((path) => path.startsWith("./v1/runs?") ? listingOf(() => runs, path) : runAnswers(path.split("/")[3])(path));
    const answer = globalThis.fetch;
    let held = [];
    // The runs after a token are those of when they were asked for, and come once `held` is released.
    globalThis.fetch = async (path, options) => {
      const got = answer(path, options);
      if (held && path.includes("page_token=")) await new Promise((resolve) => held.push(resolve));
      return got;
    };
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    const press = () => main.querySelector(".more").listeners.click[0]();
    const said = () => main.querySelectorAll(".run-cell").length + " rows, " + text(".more") + text(".read-trouble");
    const presses = [press()];
    runs = [row("new", 2000), ...runs];
    await shell.refresh();
    presses.push(press());
    equal(held.length, 2, "reads of the next runs");
    for (const release of held.splice(0)) release();
    held = null;
    await Promise.all(presses);
    equal(said(), "201 rows, Show 100 more", "both presses answered");
    for (const poll of ["the next poll", "the one after"]) {
      await shell.refresh();
      equal(said(), "200 rows, Show 100 more", poll);
    }
  }),

  "a press on \"Show 100 more\" that is answered with no run counts also where the runs shown fill whole answers of the listing": onOpenPage(async (page) => {
    const runs = Array.from({ length: 2150 }, (_, n) => ({ run_id: "whole-" + n, state: "active", last_step: 9, ranks: 1, status_written_ms: 3000 - n, incidents: {} }));
    let moved = false;
    page.serve((path) => {
      if (!path.startsWith("./v1/runs?")) return runAnswers(path.split("/")[3])(path);
      if (!moved) return listingOf(() => runs, path);
      // Every status was written again after the listing, so its token names no run any more.
      moved = false;
      return { runs: [] };
    });
    const { main, shell } = await page.open({ view: "runs" }, { polls: false });
    const rows = () => main.querySelectorAll(".run-cell").length;
    const press = () => main.querySelector(".more").listeners.click[0]();
    for (const shown of [1000, 2000]) {
      while (rows() < shown) await press();
      moved = true;
      await press();
      await shell.refresh();
      equal(rows(), shown + 100, "rows at the poll after the press with " + shown + " shown");
    }
  }),

  "a listing that answers with fewer runs than it is asked for is read as far as the runs page shows it, and no further": onOpenPage(async (page) => {
    const runs = Array.from({ length: 4 }, (_, n) => ({ run_id: "few-" + n, state: "active", last_step: 9, ranks: 1, status_written_ms: 1000 - n, incidents: {} }));
    const asked = page.serve((path) => path.startsWith("./v1/runs?") ? listingOf(() => runs, path.replace(/limit=\d+/, "limit=1")) : runAnswers(path.split("/")[3])(path));
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    const said = () => main.querySelectorAll(".run-cell").length + " rows, " + asked.splice(0).filter((path) => path.startsWith("./v1/runs?")).length + " read, " + text(".more");
    equal(said(), "1 rows, 1 read, Show 100 more", "opened");
    await shell.refresh();
    equal(said(), "1 rows, 1 read, Show 100 more", "read again");
    await main.querySelector(".more").listeners.click[0]();
    equal(said(), "2 rows, 1 read, Show 100 more", "after the press");
    await shell.refresh();
    equal(said(), "2 rows, 2 read, Show 100 more", "read again after the press");
  }),

  "the plotted norm and its focused table change together across a step retry": onOpenPage(async (page) => {
    const timers = page.hold();
    const original = window.uPlot;
    try {
      for (const result of ["busy", "refused", "matched", "empty", "changed"]) {
        const run = "retry-norm-" + result;
        const incident = { rank: 0, kind: "grad_spike", step: 4, grad_norm: result === "matched" ? 1 : 100 };
        const answer = runAnswers(run, { state: "finished", incidents: [incident] });
        let closed = false;
        let reread = false;
        let recovering = false;
        window.uPlot = function () { this.destroy = () => { closed = true; }; };
        const asked = page.serve((path) => {
          if (path.includes("/rows?columns=")) return reread ? { rows: [{ step: 4, grad_norm: 1, clip_grad_norm: 100 }] } : BUSY;
          if (!path.includes("/series?")) return answer(path);
          if (path.includes("kind=grad_norm&")) return { points: [[4, 1]], of: 1 };
          if (!recovering && result === "busy") return BUSY;
          if (result === "refused") return NONE;
          return { points: result === "empty" ? [] : [[4, 100]], of: 1 };
        });
        const { main, shell } = await page.open({ view: "incident", run, key: L.incidentKey(incident) }, { polls: false });
        const table = main.querySelector("details.points");
        const summary = table.querySelector("summary");
        const values = () => Array.from(main.querySelectorAll(".points-table tbody td"), (cell) => cell.textContent).join();
        equal(values(), "4,1");
        table.open = true;
        summary.focus();
        reread = true;
        const read = globalThis.fetch;
        let release;
        globalThis.fetch = async (path, options) => {
          if (path.includes("kind=clip_grad_norm&")) await new Promise((resolve) => { release = resolve; });
          return read(path, options);
        };
        const retry = timers.fire();
        try {
          if (result !== "matched") {
            await page.until(() => release, () => asked.join());
            equal(values(), "", "pending " + result);
            check(table.querySelector('p[role]'), "the open disclosure explains its missing values");
            check(closed && !main.querySelector(".chart-note").textContent, "released the earlier plot and note");
          }
        } finally {
          release?.();
          await retry;
          globalThis.fetch = read;
        }
        if (result === "busy" || result === "refused") {
          equal(values(), "", result);
          check(main.querySelector(".chart .error"), result);
          recovering = true;
          await timers.fire();
        }
        const shown = result === "empty" || result === "refused" ? "" : result === "matched" ? "4,1" : "4,100";
        equal(values(), shown, result);
        check(Boolean(table.querySelector('p[role]')) === !shown, "the status follows availability");
        check(document.activeElement === summary && main.contains(summary) && table.open && !table.hidden, "focused disclosure " + result);
        if (result === "refused") equal(asked.filter((path) => path.includes("kind=clip_grad_norm&")).length, 1);
        if (result === "matched") check(!closed, "retained the matching plot");
        shell.leave();
      }
    } finally {
      window.uPlot = original;
    }
  }),

  "a reset from a displaced series cannot reopen a prior range": onOpenPage(async (page) => {
    const original = window.uPlot;
    const run = "clip-zoom-change";
    const incident = { rank: 0, kind: "grad_spike", step: 4, grad_norm: 100 };
    let last = 9;
    const asked = page.serve((path) => {
      if (path.includes("/series?")) return { points: [[4, 100]], of: 1 };
      return runAnswers(run, { state: "finished", last, incidents: [incident] })(path);
    });
    let zoom;
    window.uPlot = function (opts) {
      this.destroy = () => {};
      zoom = () => opts.hooks.setSelect[0]({ select: { left: 3, width: 4 }, posToVal: (v) => v, setSelect() {} });
    };
    try {
      const { shell, main } = await page.open({ view: "incident", run, key: L.incidentKey(incident) }, { polls: false });
      zoom();
      await page.until(() => main.querySelector(".points-table"), () => asked.join());
      const old = main.querySelector(".step-controls .quiet-button");
      check(old && !old.hidden, "reset available after zoom");
      last++;
      await shell.refresh();
      check(!main.contains(old), "previous reset button removed");
      const settled = asked.length;
      old.listeners.click[0]();
      equal(asked.length, settled);
      check(main.querySelector(".points-table"), "the newer table survived");
    } finally {
      window.uPlot = original;
    }
  }),

  "a late first series cannot publish or retry after the step chooses a different norm": onOpenPage(async (page) => {
    const timers = page.hold();
    for (const response of ["delayed", "busy"]) {
      const run = "slow-norm-" + response;
      const incident = { rank: 0, kind: "grad_spike", step: 4, grad_norm: 100 };
      let pre = false;
      const asked = page.serve((path) => {
        if (path.includes("/rows?columns=")) return pre ? { rows: [{ step: 4, grad_norm: 1, clip_grad_norm: 100 }] } : BUSY;
        if (path.includes("kind=clip_grad_norm&")) return { points: [[4, 100]], of: 1 };
        if (path.includes("kind=grad_norm&")) return response === "busy" ? BUSY : { points: [[4, 1]], of: 1 };
        return runAnswers(run, { state: "finished", incidents: [incident] })(path);
      });
      const read = globalThis.fetch;
      let release;
      globalThis.fetch = async (path, options) => {
        if (path.includes("kind=grad_norm&")) await new Promise((resolve) => { release = resolve; });
        return read(path, options);
      };
      const opening = page.open({ view: "incident", run, key: L.incidentKey(incident) }, { polls: false });
      try {
        await page.until(() => release, () => asked.join());
        pre = true;
        await timers.fire();
      } finally {
        release?.();
        globalThis.fetch = read;
      }
      const { main, shell } = await opening;
      equal(timers.waits(), "");
      check(!main.querySelector(".chart .error"), "late response was dropped");
      equal(Array.from(main.querySelectorAll(".points-table td"), (cell) => cell.textContent).join(), "4,100");
      shell.leave();
    }
  }),

  "a superseded plot cannot change the range or publish a late series": onOpenPage(async (page) => {
    const timers = page.hold();
    const original = window.uPlot;
    const incident = { rank: 0, kind: "grad_spike", step: 4, parameters: [{ name: "w" }] };
    const plots = [];
    window.uPlot = function (opts, data) {
      this.destroy = () => {};
      this.zoom = () => opts.hooks.setSelect[0]({ select: { left: 3, width: 4 }, posToVal: (v) => v, setSelect() {} });
      plots.push(this);
    };
    try {
      for (const response of ["ok", "busy", "leave"]) {
        const run = "zoom-race-" + response;
        const answer = runAnswers(run, { state: "finished", incidents: [incident] });
        const asked = page.serve((path) => {
          if (!path.includes("/series?")) return answer(path);
          if (path.includes("from_step=3")) return response === "busy" ? BUSY : { points: [[4, 2]], of: 1 };
          return { points: [[0, 1], [4, 2]], of: 2 };
        });
        const route = { view: "incident", run, key: L.incidentKey(incident) };
        const { main, shell } = await page.open(route, { polls: false });
        const before = plots.at(-1);
        const read = globalThis.fetch;
        let release;
        globalThis.fetch = async (path, options) => {
          if (path.includes("from_step=3")) await new Promise((resolve) => { release = resolve; });
          return read(path, options);
        };
        try {
          before.zoom();
          check(release, "zoom read started");
          check(!main.querySelector(".points-table"), "a new domain clears earlier points");
          if (response === "leave") await shell.show({ view: "run", run });
          else {
            const reset = main.querySelector(".chart-head button");
            check(reset && !reset.hidden, "reset while zoom loads");
            reset.listeners.click[0]();
            await page.until(() => main.querySelector(".points-table"), () => asked.join());
          }
        } finally {
          release?.();
          await new Promise((resolve) => setImmediate(resolve));
          globalThis.fetch = read;
        }
        const loaded = asked.length;
        before.zoom();
        await timers.fire();
        equal(asked.length, loaded, "a released callback cannot start another read");
        check(!main.querySelector(".chart .error"), "late series refusal");
        equal(main.querySelectorAll(".points-table tbody tr").length, response === "leave" ? 0 : 2);
        shell.leave();
      }
    } finally {
      window.uPlot = original;
    }
  }),

  "a part of the incident view whose read failed is read again until the server answers it": onOpenPage(async (page) => {
    const spike = { rank: 0, kind: "grad_spike", class: "observation", step: 4, sentence: "Gradient norm spike at step 4." };
    const routed = { rank: 0, kind: "routing_entropy_collapse", class: "anomaly", step: 4, router: "g", n_experts: 2, baseline: 0.9, share: 0.3 };
    const matrix = { router: "g", experts: 2, from_step: 0, to_step: 10, width: 10, downsampled: false, of: 10, left_out: 0, first_left_out: null,
      columns: [{ first: 0, last: 9, steps: 10, no_tokens: 0, tokens: [5, 5], low: [0.5, 0.5], high: [0.5, 0.5] }] };
    for (const [run, incident, parts] of [
      // The norm before clipping is what spiked, which only the step's record says: the chart follows it once it is read.
      ["parts-spike", spike, [["/series", ".chart", /points are in the table/], ["/rows?columns=", ".at-step", /^Scalar.*loss2$/], ["/rows?columns=", ".label", /before clipping/]]],
      ["parts-router", routed, [["/router", ".heatmap-summary", /^Router g: 2 experts/], ["/series", ".chart", /points are in the table/], ["/rows?columns=", ".at-step", /^Scalar.*loss2$/]]],
    ]) {
      const answers = runAnswers(run, { state: "finished", incidents: [incident] });
      let busy = true;
      const asked = page.serve((path) => {
        const part = path.includes("/router") || path.includes("/series") || path.includes("/rows?columns=");
        if (part && busy) return BUSY;
        if (path.includes("/router")) return matrix;
        return path.includes("/rows?columns=") ? { rows: [{ rank: 0, attempt: 1, step: 4, scalars: { loss: 2 }, clip_grad_norm: 9 }] } : answers(path);
      });
      const { shell, main, text } = await page.open({ view: "incident", run, key: L.incidentKey(incident) });
      const view = main.querySelector(".headline");
      check(/answered 503/.test(text(".error") + text(".at-step")), "the refused reads were not said");
      check(!shell.shown().live, "the run is over");
      busy = false;
      for (const [read, place, said] of parts) {
        await page.until(() => said.test(text(place)), () => "the server answers again; after " + asked.filter((path) => path.includes(read)).length + " reads of " + read +
          " the page still says " + JSON.stringify(text(place) + text(".error")));
      }
      check(!/503/.test(main.textContent), "a failed read is still said: " + main.textContent);
      check(main.querySelector(".headline") === view, "the view was built again");
    }
  }),

  "a part of the incident view is not read again once the view is left, while the tab is hidden, or when the server refuses the read itself": onOpenPage(async (page) => {
    const incident = { rank: 0, kind: "grad_spike", class: "observation", step: 4, parameters: [{ name: "w" }], sentence: "Gradient norm spike at step 4." };
    const refused = { status: 400, body: { error: { code: "unknown_column", message: "no part of this rank has a column \"scalars\"" } } };
    const asked = page.serve((path) => path.includes("/series") ? BUSY : path.includes("/rows?columns=") ? refused
      : runAnswers(path.split("/")[3], { state: "finished", incidents: [incident] })(path));
    const reads = (run, read) => asked.filter((path) => path.includes("/" + run + "/") && path.includes(read)).length;
    const again = (run, count) => page.until(() => reads(run, "/series") >= count, () => reads(run, "/series") + " reads of the series of " + run);
    const { shell } = await page.open({ view: "incident", run: "parts-left", key: L.incidentKey(incident) });
    await again("parts-left", 4);
    equal(reads("parts-left", "/rows?columns="), 1, "reads of a column that no part has");
    await shell.show({ view: "incident", run: "parts-next", key: L.incidentKey(incident) });
    const before = reads("parts-left", "/series");
    await again("parts-next", 4);
    equal(reads("parts-left", "/series"), before, "reads for a view that was left");
    document.visibilityState = "hidden";
    let background;
    try {
      const hidden = reads("parts-next", "/series");
      background = await page.open({ view: "incident", run: "parts-hidden", key: L.incidentKey(incident) });
      await new Promise((resolve) => setTimeout(resolve, 60000));
      check(reads("parts-next", "/series") <= hidden + 1 && reads("parts-hidden", "/series") === 0, "read while hidden");
    } finally {
      document.visibilityState = "visible";
    }
    await background.shell.seen();
    await again("parts-hidden", 2);
  }),

  "the ranks that \"Show more ranks\" added stay, and are read again with the others": onOpenPage(async (page) => {
    let last = 100;
    let busy = false;
    const some = (from, to) => Array.from({ length: to - from }, (_, n) => ({ rank: from + n, attempt: 1, state: "active", last_step: last, report: null }));
    page.serve((path) => {
      if (path.endsWith("/status")) return runAnswers("added", { last, status: { ranks: some(0, 1005) } })(path);
      if (!path.includes("/ranks?")) return runAnswers("added", { last })(path);
      if (path.includes("page_token=")) return busy ? BUSY : { ranks: some(1000, 1005) };
      return { ranks: some(0, 1000), next_page_token: "more" };
    });
    const { main, shell, text } = await page.open({ view: "ranks", run: "added" }, { polls: false });
    const rows = () => main.querySelectorAll(".rank-state").length;
    const steps = () => [...new Set(Array.from(main.querySelectorAll(".rank-observed"), (cell) => cell.textContent))].join(", ");
    equal(rows(), 1000, "ranks listed as opened");
    await main.querySelector(".more").listeners.click[0]();
    equal(rows(), 1005, "ranks listed after the press");
    last += 1;
    await shell.refresh();
    equal(rows(), 1005, "ranks listed after the next read");
    equal(steps(), "101", "the observed steps of all of them");
    check(Array.from(main.querySelectorAll(".step-num")).every(cell => cell.textContent === "—"), "no storage claim before confirmation");
    equal(text(".more"), "", "the button for ranks that are shown");
    busy = true;
    last += 1;
    await shell.refresh();
    check(text(".read-trouble").includes("page_token=more answered 503") && rows() === 1005, "a read of the added ranks that failed: " + text(".read-trouble"));
    // Opened anew, the page lists the first ranks again.
    const anew = await page.open({ view: "ranks", run: "added" }, { polls: false });
    equal(anew.main.querySelectorAll(".rank-state").length, 1000, "ranks listed as opened anew");
  }),

  "the runs list and the run's own page give one standing to a run that an older judge reported on": onOpenPage(async (page) => {
    const wrong = [];
    for (const [run, ranks, report, why] of [
      ["older-loss", [0], { training_loss: { count: 10 } }, "The report predates the training loss verdict."],
      ["older-packed", [0], { checked: ["non_finite", "grad_spike"] }, "Packed checks have incomplete evidence."],
      ["older-rank", [0, 1, 2], (rank) => (rank === 2 ? { training_loss: { count: 10 } } : {}), "The report predates the training loss verdict."],
    ]) {
      const answers = runAnswers(run, { state: "finished", ranks, report });
      page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: ranks.length, status_written_ms: 1, incidents: {} }] } : answers(path));
      const own = await page.open({ view: "run", run }, { polls: false });
      equal(own.text(".verdict"), why, "the run's own page");
      const { main, text } = await page.open({ view: "runs" }, { polls: false });
      const mark = main.querySelector(".mark-cell").querySelector("svg").getAttribute("aria-label");
      if (mark !== "Not judged whole: " + why) wrong.push(run + ": the run's page says " + JSON.stringify(own.text(".verdict")) + "; the list says " + JSON.stringify(text(".headline")) + " with the mark " + JSON.stringify(mark));
      else equal(text(".headline") + " " + text(".counts"), "No run is known to need a look, but of 1 run 1 is not judged whole. " + why, run);
    }
    check(!wrong.length, wrong.join("; "));
  }),

  "the runs list reads the reports of a run that would read clear, and one of them where one judge compared all of its ranks": onOpenPage(async (page) => {
    const covers = { 0: [1, 9], 1: [1, 9], 2: [1, 9] };
    for (const [run, options, reads, headline] of [
      ["asked-each", {}, 3, "No run needs a look. 1 run, 0 live."],
      ["asked-one", { status: { replica: { covers, made_with: { loss_weighting: 1 } } } }, 1, "No run needs a look. 1 run, 0 live."],
      ["asked-uncovered", { status: { replica: { covers: { 0: [1, 9] }, made_with: { loss_weighting: 1 } } } }, 3, "No run is known to need a look, but of 1 run 1 is not judged whole."],
      ["asked-older", { report: { checked: [] } }, 1, "No run is known to need a look, but of 1 run 1 is not judged whole."],
      ["asked-look", { incidents: [NAN], runState: "unhealthy" }, 0, "1 of 1 run needs a look."],
      ["asked-behind", { judged: 5 }, 0, "No run is known to need a look, but of 1 run 1 is not judged whole."],
    ]) {
      const answers = runAnswers(run, { state: "finished", ranks: [0, 1, 2], ...options });
      const asked = page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 3, status_written_ms: 1, incidents: {} }] } : answers(path));
      const { text } = await page.open({ view: "runs" }, { polls: false });
      equal([asked.filter((path) => path.endsWith("/report")).length, text(".headline")].join(" | "), reads + " | " + headline, run);
    }
    // A report that cannot be read is no clear check, and the run is read again.
    let busy = true;
    const answers = runAnswers("asked-busy", { state: "finished" });
    page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [{ run_id: "asked-busy", state: "finished", last_step: 9, ranks: 1, status_written_ms: 1, incidents: {} }] }
      : busy && path.endsWith("/report") ? BUSY : answers(path));
    const { text } = await page.open({ view: "runs" });
    equal(text(".headline"), "No run is known to need a look, but of 1 run 1 could not be read now.");
    busy = false;
    await page.until(() => text(".headline") === "No run needs a look. 1 run, 0 live.", () => "the report can be read again; the open page still says " + JSON.stringify(text(".headline")));
  }),

  "stored steps missing from the summary keep both pages waiting even with a comparison mark": onOpenPage(async (page) => {
    for (const view of ["runs", "run", "incident"]) {
      // The incident's own page shows one incident of rank 0, which every read gives, and has no clear mark or judged steps of its own.
      const shown = view === "incident" ? [NAN] : [];
      for (const mode of ["missing", "covered", "omitted", "heartbeat", "active"]) {
        const run = "unlisted-" + mode + "-" + view;
        const state = mode === "active" ? "active" : "finished";
        const stored = mode !== "heartbeat";
        const omitted = mode === "omitted";
        let current = false;
        const asked = page.serve((path) => {
          if (path.startsWith("./v1/runs?")) return { runs: [{ run_id: run, state, last_step: 9,
            ranks: current || omitted ? 2 : 1, status_written_ms: current && state === "active" ? 2 : 1 }] };
          const answer = runAnswers(run, { state, ranks: [0, 1], incidents: shown })(path);
          if (current) return answer;
          if (path.endsWith("/" + run)) return { ...answer, ranks: answer.ranks.slice(0, 1), ranks_omitted: omitted ? 1 : 0 };
          if (path.endsWith("/status")) {
            if (!stored) answer.ranks[1].last_step = null;
            if (!stored || mode === "missing") delete answer.replica.covers[1];
          }
          return answer;
        });
        const { shell, main, text } = await page.open({ view, run, key: L.incidentKey(NAN) }, { polls: false });
        if (view !== "incident") equal(Boolean(main.querySelector(".stroke-clear")), !stored, run);
        equal(shell.shown().live, stored && !omitted, run);
        check(!asked.some((path) => path.endsWith("/1/report")), run);
        if (!stored || omitted) continue;
        if (view === "runs") equal(text(".headline"), "No run is known to need a look, but of 1 run 1 is not judged whole.");
        else if (view === "run") check(!text(".facts").includes("up to date"), text(".facts"));
        else check(text(".headline").includes("NaN at step 3"), text(".headline"));
        equal(main.querySelectorAll(".live-dot").length, 0, run);
        if (view !== "incident") check(main.querySelector(".open"), "uncertain steps drawn as judged on " + run);
        if (view === "run") check(!text(".ribbon-caption").includes("Every stored step judged"), text(".ribbon-caption"));
        current = true;
        await shell.refresh();
        equal(shell.shown().live, state === "active", run);
        equal(Boolean(main.querySelector(".live-dot")), state === "active", run);
        if (view === "runs") equal(text(".headline"), "No run needs a look. 1 run, " + (state === "active" ? 1 : 0) + " live.");
        else if (view === "run") equal(text(".verdict"), "Nothing fired in 2 kinds checked over steps 0 to 9.");
        else check(text(".headline").includes("NaN at step 3"), text(".headline"));
      }
    }
  }),

  "a comparison missing a rank cannot clear the run or its listing": onOpenPage(async (page) => {
    for (const view of ["runs", "run"]) {
      const run = "comparison-partial-" + view;
      const covers = { 0: [1, 9] };
      const asked = page.serve((path) => path.startsWith("./v1/runs?")
        ? { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 2, status_written_ms: 1 }] }
        : runAnswers(run, { state: "finished", ranks: [0, 1], status: { replica: { covers, made_with: { loss_weighting: 1 } } } })(path));
      const { shell, main, text } = await page.open({ view, run }, { polls: false });
      if (view === "runs") equal(text(".headline"), "No run is known to need a look, but of 1 run 1 is not judged whole.");
      else {
        check(text(".verdict").includes("comparison"), text(".verdict"));
        check(!text(".facts").includes("up to date"), text(".facts"));
      }
      equal(main.querySelectorAll(".stroke-clear").length, 0, view);
      equal(shell.shown().live, true);
      covers[1] = [1, 9];
      asked.length = 0;
      await shell.refresh();
      if (view === "runs") {
        equal(text(".headline"), "No run needs a look. 1 run, 0 live.");
        equal(asked.filter((path) => path.endsWith("/report")).length, 1);
      } else equal(text(".verdict"), "Nothing fired in 2 kinds checked over steps 0 to 9.");
      equal(shell.shown().live, false);
    }
  }),

  "matching run totals cannot hide a rank whose stored step or attempt changed between reads": onOpenPage(async (page) => {
    for (const view of ["runs", "run"]) {
      for (const change of ["status", "summary", "attempt"]) {
        const run = "changed-rank-" + change + "-" + view;
        let current = false;
        page.serve((path) => {
          if (path.startsWith("./v1/runs?")) return { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 2, status_written_ms: 1 }] };
          const answer = runAnswers(run, { state: "finished", ranks: [0, 1] })(path);
          if (current) return answer;
          // Rank 0 still sets the run's last step. Both reports match the comparison.
          if (path.endsWith("/status")) {
            answer.ranks[1].last_step = change === "status" ? 8 : 7;
            answer.replica.covers[1] = [1, 7];
          } else if (path.endsWith("/" + run)) {
            answer.ranks[1].last_step = change === "summary" ? 8 : 7;
            if (change === "attempt") answer.ranks[1].attempt = 2;
            answer.ranks[1].report = { attempt: 1, last_step: 7 };
          } else if (path.endsWith("/1/report")) answer.last_step = 7;
          return answer;
        });
        const { shell, main, text } = await page.open({ view, run }, { polls: false });
        equal(main.querySelectorAll(".stroke-clear").length, 0, run);
        equal(shell.shown().live, true, run);
        if (view === "run") {
          check(!text(".facts").includes("up to date"), text(".facts"));
          if (change === "summary") check(text(".verdict").includes("steps 8 to 9 not judged yet"), text(".verdict"));
        }
        current = true;
        await shell.refresh();
        equal(shell.shown().live, false, run);
        check(main.querySelector(".stroke-clear"), text(".headline") + text(".verdict"));
      }
    }
  }),

  "the runs list waits for matching last steps whether the listing or the summary is newer": onOpenPage(async (page) => {
    for (const listing of [8, 9]) {
      const run = "different-steps-" + listing;
      let current = false;
      page.serve((path) => {
        if (path.startsWith("./v1/runs?")) return { runs: [{ run_id: run, state: "finished", last_step: current ? 9 : listing,
          ranks: 1, status_written_ms: 1 }] };
        const last = current ? 9 : listing === 8 && path.endsWith("/" + run) ? 9 : 8;
        return runAnswers(run, { state: "finished", last, judged: current ? 9 : 8 })(path);
      });
      const { shell, main, text } = await page.open({ view: "runs" }, { polls: false });
      equal(text(".headline"), "No run is known to need a look, but of 1 run 1 is not judged whole.", run);
      equal(main.querySelectorAll(".stroke-clear").length, 0, run);
      equal(shell.shown().live, true, run);
      current = true;
      await shell.refresh();
      equal(text(".headline"), "No run needs a look. 1 run, 0 live.", run);
      equal(shell.shown().live, false, run);
    }
  }),

  "a comparison of other steps or attempts cannot stand in for unread reports": onOpenPage(async (page) => {
    for (const [at, mark] of [[1, 8], [0, 9], [1, 10]].entries()) {
      const run = "comparison-moved-" + at;
      let current = false;
      const asked = page.serve((path) => path.startsWith("./v1/runs?")
        ? { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 2, status_written_ms: 1 }] }
        : runAnswers(run, { state: "finished", ranks: [0, 1],
          report: (rank) => !current && rank && at === 0 ? { training_loss: { count: 10 } } : {},
          status: { replica: { covers: { 0: [1, 9], 1: current ? [1, 9] : mark }, made_with: { loss_weighting: 1 } } } })(path));
      const { shell, text } = await page.open({ view: "runs" }, { polls: false });
      equal(text(".headline"), "No run is known to need a look, but of 1 run 1 is not judged whole.");
      equal(asked.filter((path) => path.endsWith("/report")).length, 2);
      equal(shell.shown().live, true);
      current = true;
      await shell.refresh();
      equal(text(".headline"), "No run needs a look. 1 run, 0 live.");
      equal(asked.filter((path) => path.endsWith("/report")).length, 3);
      equal(shell.shown().live, false);
    }
  }),

  "a report that changed between reads cannot clear the list until it matches the summary": onOpenPage(async (page) => {
    const changes = [{ attempt: 2 }, { last_step: 8 }, { last_step: 10 }, { steps: 9 }, { rebuilds: 1 }, { rank: 1 }];
    for (const [at, change] of changes.entries()) {
      const run = "report-moved-" + at;
      let current = false;
      const facts = { attempt: 1, last_step: 9, steps: 10, rebuilds: 0 };
      page.serve((path) => {
        if (path.startsWith("./v1/runs?")) return { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 1, status_written_ms: 1 }] };
        const answer = runAnswers(run, { state: "finished", report: current ? facts : { ...facts, ...change } })(path);
        if (path.endsWith("/" + run)) answer.ranks[0].report = { ...facts, threshold_group: 0 };
        return answer;
      });
      const { shell, text } = await page.open({ view: "runs" }, { polls: false });
      equal(text(".headline"), "No run is known to need a look, but of 1 run 1 is not judged whole.", run);
      equal(shell.shown().live, true);
      current = true;
      await shell.refresh();
      equal(text(".headline"), "No run needs a look. 1 run, 0 live.");
      equal(shell.shown().live, false);
    }
  }),

  "the page of a run with no status yet does not call its first stored step its last": onOpenPage(async (page) => {
    // With no watchdog.json the read API gives no last step of the run, and only a rank's rows tell how far the store goes.
    const answers = runAnswers("young", { state: null, judged: null });
    let rows = NONE;
    page.serve((path) => path.includes("/rows") ? rows : answers(path));
    const { main, shell } = await page.open({ view: "run", run: "young" }, { polls: false });
    const stored = () => {
      const facts = Array.from(main.querySelector(".facts").children, (node) => node.textContent);
      return facts[facts.indexOf("Steps stored") + 1];
    };
    equal(stored(), "none known", "the store gives no row");
    rows = { rows: [{ step: 0, attempt: 1 }], stored_through: { attempt: 1, step: 0 } };
    await shell.refresh();
    equal(stored(), "step 0 on rank 0; the run's last step is not known", "the store holds step 0");
    rows = { rows: [{ step: 7, attempt: 1 }], stored_through: { attempt: 1, step: 599 } };
    await shell.refresh();
    equal(stored(), "steps 7 to 599 on rank 0; the run's last step is not known", "the store holds steps 7 to 599");
    check(main.querySelector(".ribbon").getAttribute("aria-label").startsWith("The run's steps 7 to 599, "), main.querySelector(".ribbon").getAttribute("aria-label"));
  }),

  "a rank that was stopped when its stream dropped is still named on the run page while it reconnects": onOpenPage(async (page) => {
    const answers = (state, more) => runAnswers("held", { state: "degraded", ranks: [0, 1], runState: "unknown",
      reasons: [{ code: "status_summary", state: "unknown", detail: "the server's status says \"degraded\"" }],
      status: { incidents: [{ kind: "rank_silent", class: "observation", severity: "warning", step: 9, ranks: [{ rank: 1, state, last_step: 3 }] }],
        ranks: [{ rank: 0, attempt: 1, state: "active", last_step: 9, severity: null }, { rank: 1, attempt: 1, state, last_step: 3, severity: "warning", ...more }] } });
    page.serve(answers("silent"));
    const { shell, text } = await page.open({ view: "run", run: "held" }, { polls: false });
    equal(text(".verdict"), "Rank 1 is silent at step 3; 1 of 2 ranks is live.");
    page.serve(answers("reconnecting", { stopped_as: "silent" }));
    await shell.refresh();
    equal(text(".verdict"), "Rank 1 was silent at step 3 and is reconnecting; 1 of 2 ranks is live.");
  }),

  "a run is shown from the first step that any of its ranks stores": onOpenPage(async (page) => {
    // Rank 0's records begin at step 60, rank 1's at step 0 and rank 2's at step 40; rank 1 has the run's first incident.
    const begins = { 0: 60, 1: 0, 2: 40 };
    const nan = { ...NAN, rank: 1, step: 10, sentence: "NaN at step 10 in the total gradient norm." };
    const late = { ...NAN, rank: 2, step: 50, sentence: "NaN at step 50 in the total gradient norm." };
    const store = (run, options) => {
      const answers = runAnswers(run, { state: "finished", ranks: [0, 1, 2], last: 99, ...options });
      return page.serve((path) => {
        const rank = path.match(/\/ranks\/(\d)\/rows/);
        return rank ? { rows: [{ step: begins[rank[1]], attempt: 1 }], stored_through: { attempt: 1, step: 99 } } : answers(path);
      });
    };
    const stored = (main) => {
      const facts = Array.from(main.querySelector(".facts").children, (node) => node.textContent);
      return facts[facts.indexOf("Steps stored") + 1];
    };
    const ribbon = (main) => main.querySelector(".ribbon").getAttribute("aria-label").split(",")[0];
    store("begins-clear");
    const clear = await page.open({ view: "run", run: "begins-clear" }, { polls: false });
    equal(clear.text(".verdict"), "Nothing fired in 2 kinds checked over steps 0 to 99.");
    equal(stored(clear.main), "steps 0 to 99");
    store("begins-nan", { incidents: [nan, late], runState: "unhealthy" });
    const run = await page.open({ view: "run", run: "begins-nan" }, { polls: false });
    equal(run.text(".verdict"), "Unhealthy: 2 invariants broken, the first at step 10.");
    equal([stored(run.main), ribbon(run.main)].join(" | "), "steps 0 to 99 | The run's steps 0 to 99");
    // The incident page reads the first rows of the lowest rank, of the first incident's and of its own incident's.
    const last = { ...nan, step: 70 };
    for (const [incident, incidents] of [[nan, [nan, late]], [late, [nan, late]], [last, [late, last]]]) {
      const asked = store("begins-nan", { incidents, runState: "unhealthy" });
      const { main } = await page.open({ view: "incident", run: "begins-nan", key: L.incidentKey(incident) }, { polls: false });
      equal(ribbon(main), "The run's steps 0 to 99", "the incident of step " + incident.step);
      check(asked.some((path) => path.includes("/ranks/" + incident.rank + "/series?") && path.includes("from_step=0&")), "the chart's read: " + asked.join(" "));
    }
    // A rank whose first row cannot be read leaves the run where the others begin.
    const answers = runAnswers("begins-busy", { state: "finished", ranks: [0, 1, 2], last: 99, incidents: [nan], runState: "unhealthy" });
    page.serve((path) => (path.includes("/ranks/1/rows") ? BUSY : path.includes("/rows") ? { rows: [{ step: 60, attempt: 1 }], stored_through: { attempt: 1, step: 99 } } : answers(path)));
    equal(stored((await page.open({ view: "run", run: "begins-busy" }, { polls: false })).main), "steps 60 to 99", "rank 1 cannot be read");
    // The small ribbon of the runs list draws the incident at its step too, a tenth of 160 in. This run begins at step 1000, on rank 1.
    const far = { ...nan, step: 1010, sentence: "NaN at step 1010 in the total gradient norm." };
    const listed = runAnswers("begins-list", { state: "finished", ranks: [0, 1, 2], last: 1099, incidents: [far], runState: "unhealthy" });
    page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [{ run_id: "begins-list", state: "finished", last_step: 1099, ranks: 3, status_written_ms: 1, incidents: { invariant: 1 } }] }
      : path.includes("/rows") ? { rows: [{ step: 1000 + begins[path.match(/ranks\/(\d)/)[1]], attempt: 1 }], stored_through: { attempt: 1, step: 1099 } } : listed(path));
    const { main } = await page.open({ view: "runs" }, { polls: false });
    equal(Number(main.querySelector(".mini-ribbon").querySelector(".span-invariant").getAttribute("x")), 16, "the runs list");
  }),

  "the incident page says that a rank's first row was refused, and reads it again until it is answered": onOpenPage(async (page) => {
    // Rank 0's records begin at step 60 and rank 1's, with the incident at step 10, at step 0.
    const nan = { ...NAN, rank: 1, step: 10, sentence: "NaN at step 10 in the total gradient norm." };
    let busy = true;
    const open = async (run, state) => {
      const answers = runAnswers(run, { state, ranks: [0, 1], last: 99, incidents: [nan], runState: "unhealthy" });
      const asked = page.serve((path) => {
        const rank = path.match(/\/ranks\/(\d)\/rows\?page_size=1$/);
        return !rank ? answers(path) : rank[1] === "0" ? { rows: [{ step: 60, attempt: 1 }], stored_through: { attempt: 1, step: 99 } } : busy ? BUSY : answers(path);
      });
      const { main, text } = await page.open({ view: "incident", run, key: L.incidentKey(nan) });
      const trouble = main.querySelector(".read-trouble");
      return { asked, text, steps: () => main.querySelector(".ribbon").getAttribute("aria-label").split(",")[0], said: () => (trouble.hidden ? "" : trouble.textContent) };
    };
    const refused = "ranks/1/rows?page_size=1 answered 503";
    // Refused as the page of a run that is over opens: what is known is drawn, and the row is asked for until it comes.
    const over = await open("refused-first", "finished");
    equal(over.text(".headline") + " " + over.steps(), nan.sentence + " The run's steps 60 to 99");
    check(over.said().includes(refused), "the refused row is not said: " + JSON.stringify(over.said()));
    const reads = () => over.asked.filter((path) => path.endsWith("/ranks/1/rows?page_size=1")).length;
    await page.until(() => reads() > 2, () => "the refused row was read " + reads() + " times");
    check(over.said().includes(refused), "no longer said: " + JSON.stringify(over.said()));
    busy = false;
    await page.until(() => !over.said(), () => "still said: " + over.said());
    equal(over.steps(), "The run's steps 0 to 99");
    check(over.asked.some((path) => path.includes("/ranks/1/series?") && path.includes("from_step=0&")), "the chart's read: " + over.asked.join(" "));
    // Refused at a later read of a run that goes on: the range read before stays.
    const live = await open("refused-later", "active");
    equal(live.said() + live.steps(), "The run's steps 0 to 99");
    busy = true;
    await page.until(() => live.said(), () => "the refused row is not said");
    check(live.said().includes(refused), "said: " + live.said());
    equal(live.steps(), "The run's steps 0 to 99", "after the refusal");
  }),

  "a kind that one rank's report does not cover is not checked and clear for the run": onOpenPage(async (page) => {
    const answers = runAnswers("uncovered", { state: "finished", ranks: [0, 1, 2],
      report: (rank) => (rank === 1 ? { kind_checks: { grad_spike: { value: "checked", enough_history: true } } } : {}) });
    page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [{ run_id: "uncovered", state: "finished", last_step: 9, ranks: 3, status_written_ms: 1, incidents: {} }] } : answers(path));
    const why = "The report of rank 1 does not cover every kind that the others do: an older judge wrote it.";
    const { main, text } = await page.open({ view: "run", run: "uncovered" }, { polls: false });
    const lists = Array.from(main.querySelector(".checked-lists").children, (list) => Array.from(list.querySelectorAll("li"), (item) => item.textContent).join(" | "));
    equal(lists.join(" / "), " / grad_spike / The report does not cover this kind.non_finite (rank 1)", "fired, clear and not checked");
    equal(text(".verdict"), why);
    const list = await page.open({ view: "runs" }, { polls: false });
    equal(list.text(".headline") + " " + list.text(".counts"), "No run is known to need a look, but of 1 run 1 is not judged whole. " + why);
  }),

  "a run whose server was killed or stopped is not shown as live or judged whole, and is read on until a server is back": onOpenPage(async (page) => {
    const spike = [{ rank: 0, kind: "grad_spike", class: "observation", step: 4 }];
    const gone = {
      // Killed: the last status it wrote says that it runs, and the read API gives the run's state as not known.
      killed: { summary: "active", server_running: true, state: "unknown", runState: "healthy", said: "The server no longer writes this run's status" },
      stopped: { summary: "server_stopped", server_running: false, state: "server_stopped", runState: "unknown", said: "The server that watched this run has stopped" },
    };
    for (const [how, left] of Object.entries(gone)) {
      for (const view of ["runs", "run", "ranks", "incident"]) {
        const run = how + "-server-" + view;
        const before = Date.now() - 3 * 3600 * 1000;
        const at = new Date(before).toISOString().slice(0, 19).replace("T", " ") + " UTC";
        let back = false;
        page.serve((path) => {
          const state = back ? "active" : left.state;
          const written = back ? Date.now() : before;
          if (path.startsWith("./v1/runs?")) return { runs: [{ run_id: run, state, last_step: 9, ranks: 1, status_written_ms: written, incidents: {} }] };
          return runAnswers(run, { state, incidents: view === "runs" ? [] : spike, runState: back ? "healthy" : left.runState,
            reasons: back || how === "killed" ? [] : [{ state: "unknown", code: "server_stopped", detail: "the server has stopped" }],
            status: { summary: back ? "active" : left.summary, server_running: back || left.server_running, refresh_seconds: 30, written_at_ms: written } })(path);
        });
        const { main, shell, text } = await page.open({ view, run, key: L.incidentKeys(spike)[0] });
        const dots = () => main.querySelectorAll(".live-dot").length;
        const what = how + ", " + view + " view: ";
        equal(dots(), 0, what + "a live dot");
        check(shell.shown().live, what + "the run is not read again");
        if (view === "runs") {
          equal(text(".headline"), "No run is known to need a look, but of 1 run 1 is not judged whole.", what);
          check(!/\blive\b/.test(text(".run-cell")), what + text(".run-cell"));
        }
        if (view === "run") check(!text(".freshness").startsWith("Live"), what + text(".freshness"));
        if (view === "run" && how === "killed") check(main.textContent.includes(left.said + ", last written " + at), what + main.textContent);
        if (view === "ranks") {
          equal(text(".headline"), "At the server's last status: 1 of 1 ranks is live.", what);
          equal(text(".rank-state"), "Live at the last status", what);
          check(main.textContent.includes(left.said) && main.textContent.includes(at), what + main.textContent);
        }
        back = true;
        await page.until(() => dots() > 0, () => what + "a server is back and writes the run's status, and the open page still shows " + JSON.stringify(main.textContent));
        check(!main.textContent.includes(left.said), what + "still says that the server is gone: " + main.textContent);
      }
    }
  }),

  "the first look at ranks agrees with the run's active expiry even when the clocks disagree": onOpenPage(async (page) => {
    await atFixedClock(NOW, async () => {
      for (const view of ["ranks", "run"]) {
        for (const [state, skew] of [["unknown", 10000], ["active", -90000]]) {
          const run = "clock-" + view + state;
          const answer = runAnswers(run, { state, status: { summary: "active", server_running: true, refresh_seconds: 30, written_at_ms: NOW + skew } });
          page.serve(answer);
          const { shell, main } = await page.open({ view, run }, { polls: false });
          const live = () => main.querySelectorAll(".live-dot").length > 0;
          equal(live(), state === "active", run);
          page.serve((path) => path.endsWith("/" + run) ? BUSY : answer(path));
          await shell.refresh();
          equal(live(), false, "no live dot when expiry could not be read");
          equal(shell.shown().failures, 1);
          page.serve(answer);
          await shell.refresh();
          equal(live(), state === "active", "after retry");
        }
      }
    });
  }),

  "a viewer whose clock is ahead is not left with word that the server of a run with no live rank is gone": onOpenPage(async (page) => {
    // The page's clock is 90 s ahead of the server's, which writes the status every 30 s. One rank finished and the other never connected.
    const gone = /server no longer writes this run's status/;
    for (const killed of [false, true]) {
      for (const view of ["run", "runs", "ranks"]) {
        const run = (killed ? "gone-" : "ahead-") + view;
        const what = view + " view, the server " + (killed ? "killed: " : "running: ");
        let seconds = 0;
        const at = (s, body) => {
          seconds = s;
          return atFixedClock(NOW + 90000 + s * 1000, body);
        };
        page.serve((path) => {
          const written = NOW + (killed ? 0 : Math.floor(seconds / 30) * 30000);
          if (path.startsWith("./v1/runs?")) return { runs: [{ run_id: run, state: "degraded", last_step: 9, ranks: 1, status_written_ms: written, incidents: {} }] };
          return runAnswers(run, { state: "degraded", runState: "unknown", entry: { state: "finished" },
            reasons: [{ code: "status_summary", state: "unknown", detail: "the server's status says \"degraded\"" }],
            status: { server_running: true, refresh_seconds: 30, written_at_ms: written, world_size: 2, missing_ranks: [1] } })(path);
        });
        let opened;
        await at(10, async () => { opened = await page.open({ view, run }, { polls: false }); });
        const { main, shell } = opened;
        // As the shell's poll does, for as long as the view asks to be read again.
        while (shell.shown().live && seconds < 200) await at(seconds + 5, () => shell.refresh());
        equal(gone.test(main.textContent), killed, what + "at " + seconds + " s it says " + JSON.stringify(main.textContent.slice(0, 400)) + "; that the server is gone");
        // Until the next status, or until none has come for twice the time it is written in.
        equal(seconds, killed ? 75 : 30, what + "the last read, in seconds");
      }
    }
  }),

  "an open page no longer calls a run live once its status has stopped coming": onOpenPage(async (page) => {
    // The page's clock is an hour behind the server's, so that only the page's own wait can tell.
    const written = Date.now() + 3600 * 1000;
    for (const view of ["runs", "run", "ranks"]) {
      const run = "dies-while-open-" + view;
      page.serve((path) => path.startsWith("./v1/runs?") ? { runs: [{ run_id: run, state: "active", last_step: 9, ranks: 1, status_written_ms: written, incidents: {} }] }
        : runAnswers(run, { status: { server_running: true, refresh_seconds: 0.2, written_at_ms: written } })(path));
      const { main, shell } = await page.open({ view, run });
      const dots = () => main.querySelectorAll(".live-dot").length;
      check(dots() > 0, view + " view: the run is not live at first: " + main.textContent);
      await page.until(() => !dots(), () => view + " view: no status has come for more than twice its period, and the page still shows " + JSON.stringify(main.textContent));
      check(shell.shown().live, view + " view: the run is not read again");
    }
  }),

  "while the opening's details load the runs line names no period, since no timer reads the list again until they are in": onOpenPage(async (page) => {
    let rows = [];
    let release = null;
    const held = new Promise((resolve) => { release = resolve; });
    let asked = false;
    page.serve((path) => (path.startsWith("./v1/runs?") ? { runs: rows, next_page_token: null } : runAnswers(path.split("/")[3], { state: "finished" })(path)));
    const serve = globalThis.fetch;
    globalThis.fetch = (path) => {
      if (!String(path).startsWith("./v1/runs/")) return serve(path);
      asked = true;
      return held.then(() => serve(path));
    };
    const timers = page.hold();
    const { shell } = await page.open({ view: "runs" });
    rows = [slowRow("loading-0", "finished", 1)];
    const opening = shell.show({ view: "runs" });
    await page.until(() => asked, () => "no detail was asked");
    const line = () => shell.shown().target.querySelector(".freshness").textContent;
    check(!/again every/.test(line()), "while the details load, with timers [" + timers.waits() + "]: " + line());
    release();
    await opening;
    check(/listed again every 30 s/.test(line()), "once they are in: " + line());
    equal(timers.waits(), "30000", "once they are in");
  }),

  "a refused press's words leave the button once a listing showed the store's end, and a later page reads \"Show 100 more\"": onOpenPage(async (page) => {
    const runs = Array.from({ length: 101 }, (_, n) => slowRow("ended-" + n, "finished", 1000 - n));
    let refuse = false;
    page.serve((path) => {
      if (!path.startsWith("./v1/runs?")) return runAnswers(path.split("/")[3], { state: "finished" })(path);
      return refuse && path.includes("page_token=") ? BUSY : listingOf(() => runs, path);
    });
    const serve = globalThis.fetch;
    let hold = false;
    let release = null;
    globalThis.fetch = (path) => {
      if (!hold || !String(path).includes("page_token=")) return serve(path);
      hold = false;
      return new Promise((resolve) => { release = () => resolve(serve(path)); });
    };
    const { main, shell, text } = await page.open({ view: "runs" }, { polls: false });
    const press = () => main.querySelector(".more").listeners.click[0]();
    hold = true;
    const older = press();
    // The list is drawn anew under the older press, and a press on its button is refused.
    runs[0] = { ...runs[0], status_written_ms: 1001 };
    await shell.refresh();
    refuse = true;
    await press();
    check(/^Reading more runs failed/.test(text(".more")), "the newer press: " + text(".more"));
    refuse = false;
    release();
    await older;
    equal(main.querySelectorAll(".run-cell").length + " rows, [" + text(".more") + "]", "101 rows, []", "the older press's last page and the relist that showed the store's end");
    for (let n = 0; n < 150; n++) runs.unshift(slowRow("ended-new-" + n, "finished", 2000 + n));
    await shell.refresh();
    equal(main.querySelectorAll(".run-cell").length + " rows, [" + text(".more") + "]", "200 rows, [Show 100 more]", "more runs started");
  }),

  "the retry of a pressed relist that the server refused reads again the details older than a minute, as the press would have": onOpenPage(async (page) => {
    const runs = Array.from({ length: 150 }, (_, n) => slowRow("retried-" + n, "finished", 1000 - n));
    let refuse = false;
    const asked = page.serve((path) => {
      if (!path.startsWith("./v1/runs?")) return runAnswers(path.split("/")[3], { state: "finished" })(path);
      return refuse && path.endsWith("limit=200") ? BUSY : listingOf(() => runs, path);
    });
    const timers = page.hold();
    const { main, text } = await atFixedClock(NOW, () => page.open({ view: "runs" }));
    equal(main.querySelectorAll(".run-cell").length + " rows, " + timers.waits(), "100 rows, 30000", "opened, no run live");
    refuse = true;
    await atFixedClock(NOW + 61000, () => main.querySelector(".more").listeners.click[0]());
    check(text(".read-trouble").includes("limit=200 answered 503"), "the relist is refused: " + text(".read-trouble"));
    refuse = false;
    asked.length = 0;
    await atFixedClock(NOW + 62000, () => timers.fire());
    const details = new Set(asked.filter((path) => !path.startsWith("./v1/runs?")).map((path) => path.split("/")[3].split("?")[0]));
    equal(main.querySelectorAll(".run-cell").length + " rows, details of " + details.size + " runs", "150 rows, details of 150 runs", "the retry");
  }),

  "a poll that a press abandons leaves a timer when the press's drawing throws": onOpenPage(async (page) => {
    const runs = Array.from({ length: 150 }, (_, n) => slowRow("thrown-" + n, "finished", 1000 - n));
    page.serve((path) => (path.startsWith("./v1/runs?") ? listingOf(() => runs, path) : runAnswers(path.split("/")[3], { state: "finished" })(path)));
    const serve = globalThis.fetch;
    let hold = false;
    let release = null;
    globalThis.fetch = (path) => {
      if (!hold || String(path) !== "./v1/runs?limit=100") return serve(path);
      hold = false;
      return new Promise((resolve) => { release = () => resolve(serve(path)); });
    };
    const timers = page.hold();
    const { main, text } = await page.open({ view: "runs" });
    equal(timers.waits(), "30000", "opened");
    hold = true;
    const poll = timers.fire();
    await page.until(() => release, () => "the poll did not list");
    const create = globalThis.document.createElement;
    let armed = true;
    globalThis.document.createElement = (tag) => {
      if (armed && tag === "table") {
        armed = false;
        throw new Error("the drawing failed");
      }
      return create(tag);
    };
    try {
      await main.querySelector(".more").listeners.click[0]();
    } finally {
      globalThis.document.createElement = create;
    }
    release();
    await poll;
    check(timers.waits() !== "", "no timer is left; the button says [" + text(".more") + "], the trouble line [" + text(".read-trouble") + "]");
    check(!/^Reading more runs failed/.test(text(".more")), "a drawing that threw is told as a refused read: " + text(".more"));
  }),
  "the run view says its latest attempt that is a start time in UTC": onOpenPage(async (page) => {
    page.serve(runAnswers("started", { state: "finished", attempt: 1766620000000 }));
    const { text } = await page.open({ view: "run", run: "started" }, { polls: false });
    check(text(".facts").includes("Latest attemptstarted 2025-12-24 23:46:40 UTC"), text(".facts"));
  }),
};
