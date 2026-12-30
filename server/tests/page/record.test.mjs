// The incident's record as the incident view draws it: nothing of it is left out without a word, an attempt is not rounded and a
// parameter keeps the name the model gives it. The raw record under it holds the same as JSON.

import { findingProof } from "../../ui/js/logic/register.js";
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

function reportedCounts(item) {
  const entries = Array.from(fieldsPart(item, []).querySelector(".fields").children, node => node.textContent);
  const fields = {};
  for (let i = 0; i < entries.length; i += 2) fields[entries[i]] = entries[i + 1];
  return [Object.fromEntries(findingProof(item, false).facts), fields];
}

export const tests = {
  "reported counts and the record reserve step totals for complete target coverage"() {
    for (const [complete, counted] of [[false, 1], [true, 1], [undefined, 2], [true, 2]]) {
      const item = { kind: "loss_mask_empty", scope: "microbatch", batches: 2, batches_counted: counted, coverage_complete: complete,
        step_input_tokens: 32, step_pad_tokens: 8, step_non_pad_tokens: 24, step_loss_tokens: 0, zero_loss_batches: 1 };
      for (const fields of reportedCounts(item)) {
        const whole = complete && counted === 2;
        for (const [label, value] of [["input tokens", "32"], ["padding tokens", "8"], ["non-padding tokens", "24"], ["loss tokens", "0"]]) {
          equal(fields[(whole ? "Step " : "Counted ") + label], value, label);
          equal(fields[(whole ? "Counted " : "Step ") + label], undefined);
        }
        equal(fields["Empty batches"], "1");
      }
    }
  },

  "reported plan counts and the record distinguish launches from rank updates"() {
    for (const [category, ranks, launch] of [["plan_inconsistent", [0, 1], true], ["plan_inconsistent", undefined, false],
      ["grouping", [0, 1], false]]) {
      const item = { kind: "batch_plan_mismatch", category, ranks, affected_updates: 1 };
      for (const fields of reportedCounts(item)) {
        equal(fields["Affected launches"], launch ? "1" : undefined);
        equal(fields["Affected updates"], launch ? undefined : "1");
      }
    }
  },

  "a table of the incident's record shows every field of its rows, and says how many it leaves out"() {
    // An entry of `changes` as the judge writes it for a resume.
    const change = { step: 10, rank: 0, attempt: 2, basis: "same_step", finding: "differs", resumed_hash: "276d1aaf6474f8f8",
      expected_hash: "837bc0b9fbb3d7b1", matched_step: null, batches_apart: 3, previous_attempt: 1 };
    const changes = field({ kind: "resume_data_mismatch", changes: [change] }, "Changes");
    equal(texts(changes, "th").slice(7), ["Matched step", "Batches apart", "Previous attempt"], "the columns from the eighth on");
    equal(texts(changes, ".list-more"), []);
    const measurements = ["step", "rank", "attempt", "previous_attempt", "matched_step", "batches_apart", "after_step",
      "loss_sum", "target_count", "contributions", "observed", "expected", "tolerance", "baseline", "threshold", "change",
      "grad_norm", "update_rms", "previous", "grad_rise", "previous_epoch", "fields_compared", "differences_count"];
    const wide = Object.fromEntries(measurements.map((key, n) => [key, n]));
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
    for (const [key, label] of [["evidence", "Evidence"], ["parameters", "Parameters"]]) {
      for (const own of [name, "lm_head"]) {
        const inner = field({ kind: "frozen_weights_changed", [key]: { [own]: { max_abs_diff: 0.5 } } }, label).children[0];
        equal(inner.children[0].textContent, own, key);
        equal(inner.children[1].textContent, "Max abs diff0.5", "the fields of " + key);
      }
    }
    for (const own of [name, "lm_head"]) {
      const classified = field({ kind: "stalled_weights", step: 12, classed_at: { [own]: 13 } }, "Classed at").children[0];
      equal(texts(classified, "dt"), [own]);
      equal(texts(classified, "dd"), ["13"]);
    }
    equal(field({ kind: "stalled_weights", weight_dtypes: { bfloat16: 2 } }, "Weight dtypes").textContent, "bfloat162");
    equal(field({ kind: "replica_activation_mismatch", numbers: { "blocks.mlp_out": { 0: { abs_max: 2 } } } }, "Numbers").children[0].children[0].textContent, "blocks.mlp_out");
    equal(field({ kind: "stalled_weights", optimizer: { held_count: 3 } }, "Optimizer").textContent, "Held count3", "an object of fields");
  },

  "late parameter classification keeps its own step beside the original stall and each onset"() {
    const first = { step: 12, parameters: ["a", "lm_head"], stalled: 2, trained_before: 0, classed_at: { a: 13, lm_head: 14 } };
    const next = { step: 18, parameters: ["model.blocks.0.weight"], stalled: 1, trained_before: 1,
      classed_at: { "model.blocks.0.weight": 19 } };
    const incident = { kind: "stalled_weights", step: first.step, parameters: first.parameters, classed_at: first.classed_at,
      weight_dtypes: { float32: 2 }, onsets: [first, next], onsets_omitted: 0 };
    const section = fieldsPart(incident, []);
    const parsed = JSON.parse(section.querySelector(".raw-json").textContent);
    equal(parsed, incident);
    equal(field(incident, "Step").textContent, "12");
    equal(field(incident, "Classed at").textContent, "a13lm_head14");
    const onsets = field(incident, "Onsets");
    equal(texts(onsets, "th").includes("Classed at"), true);
    equal(Array.from(onsets.querySelectorAll("tbody tr"), row => texts(row, "td").at(-1)), ["a 13, lm_head 14", "model.blocks.0.weight 19"]);
    const unresolved = { kind: "stalled_weights", step: 12, parameters: ["a"], dtype_not_read: ["a"] };
    equal(JSON.parse(fieldsPart(unresolved, []).querySelector(".raw-json").textContent), unresolved);
  },

  "named steps and counts reject invalid values, private keys and record-shaped substitutes"() {
    const damaged = { early: 11, negative: -1, rounded: 2 ** 53, fractional: 12.5, text: "13", blank: null,
      flag: true, array: [13], record: { max_abs_diff: 1 }, "/private/name": 13, "<redacted:credential>": 14, sample_id: 9912345 };
    const incident = { kind: "stalled_weights", step: 12, classed_at: { attempt: 1234567890123, ...damaged },
      onsets: [{ step: 12, classed_at: { a: 13, ...damaged } }, { step: -1, classed_at: { x: 13 } }],
      weight_dtypes: { bfloat16: 2, negative: -1, both: { value: 1 } } };
    const section = fieldsPart(incident, []);
    const parsed = JSON.parse(section.querySelector(".raw-json").textContent);
    equal(parsed.classed_at, { attempt: 1234567890123 });
    equal(parsed.onsets, [{ step: 12, classed_at: { a: 13 } }]);
    equal(parsed.weight_dtypes, { bfloat16: 2 });
    equal(field(incident, "Classed at").textContent.replaceAll(",", ""), "attempt1234567890123");
    const zero = { kind: "stalled_weights", step: 0, classed_at: { a: 0 } };
    equal(field(zero, "Classed at").textContent, "a0");
    const peer = fieldsPart({ kind: "replica_activation_mismatch", numbers: { "blocks.0": { 0: { std: 0.5, abs_max: 1, nonfinite: 0 },
      1: 9912345 }, wrong: { 0: "private" } } }, []);
    equal(JSON.parse(peer.querySelector(".raw-json").textContent).numbers["blocks.0"], { 0: { std: 0.5, abs_max: 1, nonfinite: 0 } });
    equal(/private|9912345/.test(peer.textContent), false);
  },
};
