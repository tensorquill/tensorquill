// The incident's record as the incident view draws it: nothing of it is left out without a word. The raw record under it holds the
// same as JSON.

import { installFakeDom } from "./fake-dom.mjs";

installFakeDom();
const { fieldsPart } = await import("../../ui/js/views/incident.js");

function equal(actual, expected, what) {
  const [a, b] = [JSON.stringify(actual), JSON.stringify(expected)];
  if (a !== b) throw new Error((what ? what + ": " : "") + "got " + a + ", wanted " + b);
}

const record = (incident) => fieldsPart({ class: "invariant", rank: 0, step: 5, ...incident }, []).querySelector(".fields");

// The value drawn for a field of the record, by its label.
const field = (incident, label) => {
  const drawn = Array.from(record(incident).children);
  return drawn[drawn.findIndex((node) => node.textContent === label) + 1];
};

const texts = (node, selector) => Array.from(node.querySelectorAll(selector), (each) => each.textContent);

export const tests = {
  "a table of the incident's record shows every field of its rows, and says how many it leaves out"() {
    // An entry of `changes` as the judge writes it for a resume.
    const change = { step: 10, rank: 0, attempt: 2, basis: "same_step", finding: "differs", resumed_hash: "276d1aaf6474f8f8",
      expected_hash: "837bc0b9fbb3d7b1", matched_step: null, batches_apart: 3, previous_attempt: 1 };
    const changes = field({ kind: "resume_data_mismatch", changes: [change] }, "Changes");
    equal(texts(changes, "th").slice(7), ["Matched step", "Batches apart", "Previous attempt"], "the columns from the eighth on");
    equal(texts(changes, ".list-more"), []);
    const wide = Object.fromEntries(Array.from({ length: 23 }, (_, n) => ["field_" + n, n]));
    const cut = field({ kind: "resume_data_mismatch", changes: Array(22).fill(wide) }, "Changes");
    equal([texts(cut, "th").length, texts(cut, "tr").length - 1], [20, 20], "columns and rows drawn");
    equal(texts(cut, ".list-more"), ["and 2 more rows", "and 3 more columns"]);
  },

  "an object in the incident's record says how many of its entries it leaves out"() {
    const evidence = (count) => Object.fromEntries(Array.from({ length: count }, (_, n) => ["weight" + n, { max_abs_diff: 0.5 }]));
    const drawn = (count) => {
      const value = field({ kind: "frozen_weights_changed", evidence: evidence(count) }, "Evidence");
      return [(value.textContent.match(/weight\d+/gi) || []).length, texts(value, ".list-more")];
    };
    equal(drawn(20), [20, []]);
    equal(drawn(25), [20, ["and 5 more"]]);
  },
};
