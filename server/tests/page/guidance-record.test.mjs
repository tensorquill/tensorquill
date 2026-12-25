// The guidance a judge's report carries on an incident is not a field of its record: neither the fields of the record
// nor the raw record under them show it.

import { installFakeDom } from "./fake-dom.mjs";

installFakeDom();
const { fieldsPart } = await import("../../ui/js/views/incident.js");

function equal(actual, expected, what) {
  const [a, b] = [JSON.stringify(actual), JSON.stringify(expected)];
  if (a !== b) throw new Error((what ? what + ": " : "") + "got " + a + ", wanted " + b);
}

export const tests = {
  "the guidance a report carries is neither a field of the incident's record nor in its raw record"() {
    const incident = { kind: "loss_spike", class: "anomaly", rank: 0, step: 5, value: 9.5,
      guidance: { guidance_version: 1, next_check: { action: "Inspect the planted step." } } };
    const part = fieldsPart(incident, []);
    const labels = Array.from(part.querySelector(".fields").querySelectorAll("dt"), (node) => node.textContent);
    equal(labels.some((label) => /guidance/i.test(label)), false, "a field named for the guidance");
    const raw = part.querySelector("details.raw pre.raw-json").textContent;
    equal([raw.includes("guidance"), raw.includes("planted step"), raw.includes("9.5")], [false, false, true], "the raw record");
  },
};
