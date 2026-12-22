// The page open in its own shell against a stand-in read API (open-page.mjs).

import { onOpenPage, runAnswers } from "./open-page.mjs";

function check(ok, what) {
  if (!ok) throw new Error(what);
}

function equal(actual, expected, what) {
  if (actual !== expected) throw new Error((what ? what + ": " : "") + "got " + JSON.stringify(actual) + ", wanted " + JSON.stringify(expected));
}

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
};
