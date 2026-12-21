// The batch of a numerical incident's update: logic.batchFacts decides the words, the summary's own, and the incident
// view draws them as text. Run by run.mjs.

import { installFakeDom } from "./fake-dom.mjs";
import * as L from "../../ui/js/logic.js";

installFakeDom();
const incidentView = await import("../../ui/js/views/incident.js");

function equal(actual, expected, what) {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  if (a !== e) throw new Error((what ? what + ": " : "") + "got " + a + ", wanted " + e);
}

const HOSTILE = "<img src=x onerror=alert(1)>\n";
const BATCH = { rank: 0, attempt: 1, step: 18, hash: "v2:15979c4e082f66a9", microbatches: 4, noted: 4, with_references: 2,
  references: [{ mb: 0, ids: [HOSTILE, "1152921504606846976", 5] }, { mb: 2, indices: [1, 2, 3, 4, 5, 6, 7, 8, 9], indices_truncated: 200 }],
  incomplete: ["2 of 4 microbatches have references"] };
const SENTENCE = "Batch drawn for this update (rank 0, attempt 1, step 18): v2:15979c4e082f66a9, 4 microbatches. " +
  "Incomplete: 2 of 4 microbatches have references.";

export const tests = {
  "a numerical incident's batch is said in the summary's words, with its rank, attempt and step"() {
    const facts = L.batchFacts({ kind: "grad_spike", step: 18, batch: BATCH });
    equal(facts.sentence, SENTENCE);
    equal(facts.samples, [{ microbatch: 0, text: '"<img src=x onerror=alert(1)>\\n", "1152921504606846976", 5' },
      { microbatch: 2, text: "1, 2, 3, 4, 5, 6, 7, 8 and 192 more" }]);
    const whole = Object.assign({}, BATCH, { microbatches: 1, references: [{ mb: 0, shard: "s-3", offset: 40 }], incomplete: [] });
    equal(L.batchFacts({ kind: "non_finite", batch: whole }), {
      sentence: "Batch drawn for this update (rank 0, attempt 1, step 18): v2:15979c4e082f66a9, 1 microbatch.",
      samples: [{ microbatch: 0, text: 'shard "s-3", offset 40' }] });
  },

  "a batch that is not known is said with its reason, an older report's too, and no other kind has one"() {
    const none = { rank: 1, attempt: 2, step: 7, hash: null, microbatches: null, noted: null, with_references: null, references: [],
      incomplete: ["no batch was recorded for this update"] };
    equal(L.batchFacts({ kind: "update_spike", batch: none }), {
      sentence: "Batch drawn for this update (rank 1, attempt 2, step 7): not identified. Incomplete: no batch was recorded for this update.",
      samples: [] });
    for (const batch of [undefined, null, "v2:00", ["v2:00"]]) {
      equal(L.batchFacts({ kind: "activation_spike", batch }), {
        sentence: "Batch drawn for this update: not identified. Incomplete: the report predates batch identity.", samples: [] });
    }
    equal(L.batchFacts({ kind: "activation_drift", batch: BATCH }), null);
    equal(incidentView.batchPart({ kind: "activation_drift", batch: BATCH }), null);
  },

  "the incident view draws the batch as text and leaves it out of the record's fields"() {
    const incident = { kind: "grad_spike", rank: 0, step: 18, batch: BATCH };
    const part = incidentView.batchPart(incident);
    equal(part.querySelector("p").textContent, SENTENCE);
    equal(Array.from(part.querySelectorAll("dt")).map((name) => name.textContent), ["Microbatch 0", "Microbatch 2"]);
    equal(part.querySelectorAll("img").length, 0, "no element is made of a run's text");
    equal(part.querySelector("dd").textContent, '"<img src=x onerror=alert(1)>\\n", "1152921504606846976", 5');
    const fields = incidentView.fieldsPart(incident);
    equal(Array.from(fields.querySelectorAll("dt")).map((name) => name.textContent), ["Rank", "Step"]);
  },
};
