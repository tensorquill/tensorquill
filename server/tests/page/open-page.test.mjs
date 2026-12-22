// What the open page says, in its own shell and against a stand-in read API (open-page.mjs), of runs and ranks past the
// first page of a listing, and as the server's answers change while it stays open.

import { NONE, onOpenPage, runAnswers } from "./open-page.mjs";

function check(ok, what) {
  if (!ok) throw new Error(what);
}

function equal(actual, expected, what) {
  if (actual !== expected) throw new Error((what ? what + ": " : "") + "got " + JSON.stringify(actual) + ", wanted " + JSON.stringify(expected));
}

const NAN = { rank: 0, kind: "non_finite", class: "invariant", step: 3, sentence: "NaN at step 3 in the total gradient norm." };

export const tests = {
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
    let status = { summary: "capture_stopped", run_state: { state: "unknown", reasons: [] }, incidents: [], ranks: all, written_at_ms: 1 };
    page.serve((path) => {
      if (path.includes("/ranks?")) return path.includes("page_token=") ? { ranks: all.slice(1000) } : { ranks: all.slice(0, 1000), next_page_token: "more" };
      return status;
    });
    const whole = "1,149 of 1,150 ranks finished; rank 1130's capture stopped at step 19.";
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
};
