import { deepStrictEqual, strictEqual } from "node:assert";
import { findingLead, incidentEvidence, incidentKey, incidentSentence, incidentSpan, mergeIncidents, ribbonLayout, verdictSentence, workspaceFacts } from "../../ui/js/logic.js";
import { listedEntry, listingModel } from "../../ui/js/logic/runs.js";

export const tests = {
  "a missing step leaves the first affected step unknown without losing the finding"() {
    strictEqual(verdictSentence({ incidents: [{ kind: "grad_spike", step: null }] }),
      "Observations only: 1 observation, first affected step unknown.");
  },

  "a known finding cannot date the first of several when another step is missing or imprecise"() {
    for (const step of [null, undefined, "2", -1, 1.5, Number.MAX_SAFE_INTEGER + 1]) {
      const incidents = [{ kind: "non_finite", step: 4 }, { kind: "grad_spike", step }];
      strictEqual(verdictSentence({ incidents }), "Unhealthy: 1 invariant broken and 1 observation, first affected step unknown.");
    }
  },

  "a recorded step zero is the first affected step"() {
    const incidents = [{ kind: "non_finite", step: 4 }, { kind: "grad_spike", step: 0 }];
    strictEqual(verdictSentence({ incidents }), "Unhealthy: 1 invariant broken and 1 observation, the first at step 0.");
  },

  "a ribbon locates only dated findings and keeps their original indices"() {
    const incidents = [{ kind: "non_finite", step: null }, { kind: "grad_spike", step: 0 }];
    const { rows, spans } = ribbonLayout({ incidents, first: 0, last: 4, judged: 4, x0: 3, x1: 103 });
    deepStrictEqual(rows, ["observation"]);
    deepStrictEqual(spans.map(({ index, x, first, last }) => [index, x, first, last]), [[1, 3, 0, 0]]);
  },

  "a retained listing keeps an undated finding distinct from a finding at zero"() {
    const run = { run_id: "sparse", last_step: 9, incidents: { observation: 1 } };
    const entry = (step) => listedEntry(run, { summary: { last_step: 9, ranks: [] }, last: 9, counts: run.incidents,
      incidents: [{ kind: "grad_spike", class: "observation", step }], first: 0, at: 1000 });
    for (const step of [null, 0]) {
      const read = entry(step);
      strictEqual(read.conflict, false);
      const [item] = listingModel({ entries: [read] }, null, 1100).rows[0].view.incidents;
      deepStrictEqual([item.kind, item.class, item.step, item.last_step], ["grad_spike", "observation", step, step ?? undefined]);
    }
    strictEqual(entry(-1).conflict, true);
  },

  "an unknown incident step has no span even when a later reading is dated"() {
    for (const step of [null, undefined, -1, 1.5, "3", Number.MAX_SAFE_INTEGER + 1]) {
      const incident = { kind: "grad_spike", step, spike_steps: [9] };
      strictEqual(incidentSpan(incident), null);
      strictEqual(incidentSentence(incident), "Gradient spike at step unknown.");
    }
    deepStrictEqual(incidentSpan({ step: 0, spike_steps: [0, 9] }), { first: 0, last: 9 });
  },

  "a dated finding cannot acquire an imprecise end step"() {
    deepStrictEqual(incidentSpan({ step: 0, last_step: 3.5, spike_steps: [null, 2, Number.MAX_SAFE_INTEGER + 1] }),
      { first: 0, last: 2 });
  },

  "an undated rank finding stays identifiable after dated findings and a watchdog event"() {
    const unknown = { kind: "non_finite", step: null, rank: 1 };
    const zero = { ...unknown, step: 0 };
    const stall = { kind: "job_stalled", step: 9, ranks: [{ rank: 1, attempt: 4 }] };
    const merged = mergeIncidents([unknown, zero], { incidents: [stall] });
    deepStrictEqual(merged, [zero, stall, unknown]);
    strictEqual(merged[2], unknown);
    strictEqual(merged[1], stall);
    strictEqual(incidentKey(unknown) === incidentKey(zero), false);
    strictEqual(incidentSentence(unknown), "Non-finite values at step unknown.");
    strictEqual(incidentSentence(zero), "Non-finite values at step 0.");
  },

  "a non-finite loss keeps its value without rounding an invalid step into an update"() {
    const event = { kind: "non_finite", step: 0.25, training_loss: { name: "objective", value: "nan" } };
    strictEqual(incidentSentence(event), "Non-finite training loss objective = nan at step unknown");
    strictEqual(incidentSentence({ ...event, sentence: "Observation from the judge." }), "Observation from the judge.");
  },

  "run and selection headings do not place an undated finding on a negative update"() {
    for (const step of [0, null, -1]) {
      const item = { kind: "grad_spike", step, rank: 0, attempt: 1 };
      const { update } = workspaceFacts({ ranks: [], incidents: [item] }, { view: "incident", key: incidentKey(item) });
      deepStrictEqual([findingLead(item), update], step === 0
        ? ["Gradient spike · Step 0 · rank 0", "Step 0"]
        : ["Gradient spike · rank 0", "Selected finding"]);
    }
  },

  "a missing incident step agrees with the summary’s null step without changing the listed record"() {
    const item = { kind: "loss_spike", class: "observation", rank: 0 };
    const empty = { ...item, step: null };
    const summary = { first_incident: empty, incidents: { observation: 1 } };
    for (const [listed, report] of [[item, item], [item, empty], [empty, item]]) {
      const result = incidentEvidence({ incidents: [listed] }, summary, null, [{ rank: 0, incidents: [report] }]);
      strictEqual(result.pending, false);
      deepStrictEqual(result.disputed, []);
      strictEqual(result.incidents[0], listed);
    }
    strictEqual(Object.hasOwn(item, "step"), false);
  },

  "an undated finding cannot confirm a missing row or an update at zero"() {
    const item = { kind: "loss_spike", rank: 0 };
    const zero = { ...item, step: 0 };
    const empty = { ...item, step: null };
    const read = (first, listed, reports = []) => incidentEvidence({ incidents: [listed] },
      { first_incident: first, incidents: { observation: 1 } }, null, reports);
    for (const other of [{ ...item, rank: 1 }, { ...item, kind: "grad_spike" }]) {
      strictEqual(read(empty, other).pending, true);
      const missing = read({ ...other, step: null }, other, [{ rank: 0, incidents: [item] }]);
      strictEqual(missing.pending, true);
      deepStrictEqual(missing.disputed, [0]);
    }
    for (const [first, listed, moved] of [[empty, item, zero], [zero, zero, item]]) {
      strictEqual(read(first, moved).pending, true);
      const result = read(first, listed, [{ rank: 0, incidents: [moved] }]);
      strictEqual(result.pending, true);
      deepStrictEqual(result.disputed, [0]);
    }
  },
};
