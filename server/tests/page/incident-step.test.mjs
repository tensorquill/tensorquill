import assert from "node:assert/strict";
import { incidentKey } from "../../ui/js/logic.js";
import { onOpenPage, runAnswers } from "./open-page.mjs";

async function detail(page, step) {
  const run = "step-identity-" + step;
  const incident = { rank: 0, kind: "grad_spike", step, attempt: 1, spike_steps: [3] };
  const paths = page.serve(runAnswers(run, { incidents: [incident] }));
  const { main } = await page.open({ view: "incident", run, key: incidentKey(incident) }, { polls: false });
  const rowReads = paths.filter((path) => path.includes("/rows?columns="));
  return { main, rowReads, series: paths.some((path) => path.includes("/series?")) };
}

export const tests = {
  "a finding without a step keeps its record without selecting a training update": onOpenPage(async (page) => {
    const { main, rowReads, series } = await detail(page, null);
    assert.ok(main.querySelector(".fields"));
    assert.match(main.querySelector(".incident-meta").textContent, /Step unknown/);
    assert.ok(main.querySelector(".coverage-now"));
    assert.deepEqual(rowReads, []);
    assert.equal(series, false);
    assert.equal(main.querySelector(".at-step"), null);
    assert.equal(main.querySelector(".spike-steps"), null);
    assert.equal(main.querySelector(".ribbon-holder"), null);
  }),

  "a finding at step zero reads and plots its actual update": onOpenPage(async (page) => {
    const { main, rowReads, series } = await detail(page, 0);
    assert.match(main.querySelector(".incident-meta").textContent, /Steps 0 to 3/);
    assert.equal(rowReads.length, 1);
    assert.match(rowReads[0], /from_step=0&to_step=1$/);
    assert.equal(series, true);
    assert.ok(main.querySelector(".at-step"));
    assert.ok(main.querySelector("#spike-0"));
    assert.ok(main.querySelector(".ribbon-holder"));
  }),
};
