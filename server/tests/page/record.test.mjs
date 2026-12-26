// The incident's record as the incident view draws it: nothing of it is left out without a word, an attempt is not rounded and a
// parameter keeps the name the model gives it. The raw record under it holds the same as JSON.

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

  "an attempt in the incident's record is its own number and the time it began, wherever it stands"() {
    const [one, two] = [1766383200123, 1766386800123];
    const words = (attempt) => attempt + ", started " + { [one]: "2025-12-22 06:00:00 UTC", [two]: "2025-12-22 07:00:00 UTC" }[attempt];
    equal(field({ kind: "frozen_weights_changed", attempt: one }, "Attempt").textContent, words(one));
    equal(field({ kind: "frozen_weights_changed", attempt: 7 }, "Attempt").textContent, "7", "an attempt that is no time");
    const changes = [{ step: 10, attempt: two, previous_attempt: one, matched_step: 1200 }];
    equal(texts(field({ kind: "resume_data_mismatch", changes }, "Changes"), "td"), ["10", words(two), words(one), "1,200"]);
    const attempts = field({ kind: "loss_weighting_mismatch", attempts: { 0: one, 1: two } }, "Attempts");
    equal(Array.from(attempts.children[0].children, (node) => node.textContent), ["0", words(one), "1", words(two)]);
  },

  "the record of a rank that stopped says when the server wrote it"() {
    const drawn = Array.from(record({ kind: "rank_silent", written_at_ms: 1766383200123 }).children, (node) => node.textContent);
    equal(drawn.slice(-2), ["Written at", "2025-12-22 06:00:00 UTC"]);
  },

  "a parameter, a module and a number type that are keys of the incident's record keep their names"() {
    const name = "model.layers.0.self_attn.q_proj.weight";
    for (const [key, label] of [["evidence", "Evidence"], ["parameters", "Parameters"], ["classed_at", "Classed at"]]) {
      for (const own of [name, "lm_head"]) {
        const inner = field({ kind: "frozen_weights_changed", [key]: { [own]: { max_abs_diff: 0.5 } } }, label).children[0];
        equal(inner.children[0].textContent, own, key);
        equal(inner.children[1].textContent, "Max abs diff0.5", "the fields of " + key);
      }
    }
    equal(field({ kind: "stalled_weights", weight_dtypes: { bfloat16: 2 } }, "Weight dtypes").textContent, "bfloat162");
    equal(field({ kind: "replica_activation_mismatch", numbers: { "blocks.mlp_out": { 0: { abs_max: 2 } } } }, "Numbers").children[0].children[0].textContent, "blocks.mlp_out");
    equal(field({ kind: "stalled_weights", optimizer: { held_count: 3 } }, "Optimizer").textContent, "Held count3", "an object of fields");
  },
};
