// The page opened in its own shell on a route, against a stand-in read API, for tests of what an open page does as the
// server's answers change. `onOpenPage(body)` makes a test of `body(page)`. While it runs, fetch answers from the test
// and the page's timers go 200 times as fast (its 5 s poll takes 25 ms); after it, also when it throws, every view it
// opened is left and both are what they were, since the suites share one process and one document. The views keep what
// they read of a run for the life of the process, so a test gives its runs IDs of its own.

import { element, installFakeDom } from "./fake-dom.mjs";

installFakeDom();
const { makeShell } = await import("../../ui/js/shell.js");
const views = await import("../../ui/js/views/index.js");

const FASTER = 200;

export const BUSY = { status: 503, body: { error: { code: "busy", message: "every read permit is taken" } } };
export const NONE = { status: 404, body: { error: { code: "not_found", message: "none" } } };

// `page.serve(answer)`: `answer(path)` gives the body of a GET, or { status, body } for a refusal; every path asked is
// added to the list returned. `page.open(route, { polls: false })` opens a route, here with no timer of its own.
// `page.until(test, what)` waits for `test()`, and fails with `what()` when it has not come true in 10 s of real time,
// 2,000 s of the page's. `page.open(route, { shows })` opens a route in a tab that shows while `shows()` says so.
// `page.hold()` holds every timer of 1 s or more that the page sets from then on: `waits()` gives what each pending one
// waits, and `fire()` runs the pending ones and waits for what they started.
export function onOpenPage(body) {
  return async () => {
    const real = { fetch: globalThis.fetch, setTimeout: globalThis.setTimeout, clearTimeout: globalThis.clearTimeout };
    const opened = [];
    const page = {
      serve(answer) {
        const asked = [];
        globalThis.fetch = async (path) => {
          asked.push(String(path));
          const got = answer(String(path));
          const refused = typeof got.status === "number" && got.body !== undefined;
          const text = JSON.stringify(refused ? got.body : got);
          return { ok: !refused, status: refused ? got.status : 200, text: async () => text, json: async () => JSON.parse(text) };
        };
        return asked;
      },
      async open(route, options) {
        const main = element("main");
        const polls = !options || options.polls !== false;
        const shell = makeShell({ main, crumbs: element("ol"), forRoute: views.forRoute, random: options?.random || (() => 0), visible: (options && options.shows) || (() => polls) });
        opened.push(shell);
        await shell.show(route);
        return { main, shell, text: (selector) => Array.from(main.querySelectorAll(selector), (node) => node.textContent).join(" | ") };
      },
      hold() {
        const pending = new Map();
        const fast = { setTimeout: globalThis.setTimeout, clearTimeout: globalThis.clearTimeout };
        globalThis.setTimeout = (call, ms, ...rest) => {
          if (!(ms >= 1000)) return fast.setTimeout(call, ms, ...rest);
          const id = { ms };
          pending.set(id, () => call(...rest));
          return id;
        };
        globalThis.clearTimeout = (id) => {
          if (!pending.delete(id)) fast.clearTimeout(id);
        };
        return {
          waits: () => Array.from(pending.keys(), (id) => id.ms).join(),
          async fire() {
            const due = [...pending.values()];
            pending.clear();
            await Promise.all(due.map((call) => call()));
          },
        };
      },
      async until(test, what) {
        for (let at = 0; at < 2000; at += 1) {
          if (test()) return;
          await new Promise((resolve) => real.setTimeout(resolve, 5));
        }
        throw new Error(what());
      },
    };
    globalThis.setTimeout = (call, ms, ...rest) => real.setTimeout(call, (ms || 0) / FASTER, ...rest);
    try {
      await body(page);
    } finally {
      for (const shell of opened) shell.leave();
      Object.assign(globalThis, real);
    }
  };
}

// The answers of one judged run, as the read API gives them; with `state: null`, of a run whose status is not written yet.
// `entry`, `status`, `summary` and `report` lay keys over each rank's entry of the status, the status, the run's summary and
// each rank's report; `report` can be a function of the rank.
export function runAnswers(run, options = {}) {
  const { state = "active", last = 9, ranks = [0], attempt = 1, judged = last, incidents = [], runState = "healthy", reasons = [] } = options;
  const known = state !== null;
  const rankState = state === "finished" ? "finished" : "active";
  const report = judged === null ? null : { attempt, last_step: judged };
  const entries = ranks.map((rank) => ({ rank, attempt, state: rankState, last_step: last, ...options.entry }));
  const listed = entries.map((entry) => ({ rank: entry.rank, attempt: known ? attempt : null, state: known ? entry.state : null,
    last_step: known ? last : null, report: report && { ...report, threshold_group: ranks[0] } }));
  const compared = report && { replica: { covers: Object.fromEntries(ranks.map((rank) => [rank, [attempt, judged]])) } };
  const status = { summary: state, run_state: { state: runState, reasons }, incidents: [], ranks: entries, server_running: true, refresh_seconds: 30, written_at_ms: Date.now(), ...compared, ...options.status };
  const checks = { non_finite: { value: "checked", enough_history: true }, grad_spike: { value: "checked", enough_history: true } };
  return (path) => {
    const at = path.replace("./v1/runs/" + run, "");
    if (at === "") return { run_id: run, state, last_step: known ? last : null, world_size: null, ranks: listed, ...options.summary };
    if (at === "/status") return known ? status : NONE;
    if (at === "/incidents") return { incidents };
    if (at.startsWith("/ranks?")) return { ranks: listed };
    if (at.endsWith("/report")) {
      const rank = Number(at.split("/")[2]);
      return { rank, ...report, thresholds: { spike_sustain: 3 }, incidents, not_checked: [], kind_checks: checks, ...(typeof options.report === "function" ? options.report(rank) : options.report) };
    }
    if (at.includes("/rows")) return { rows: [{ step: 0, attempt, scalars: {} }], stored_through: { attempt, step: last } };
    if (at.includes("/series")) return { points: [[0, 1], [last, 1]], downsampled: false, of: 2 };
    return NONE;
  };
}
