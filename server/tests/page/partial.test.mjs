import * as L from "../../ui/js/logic.js";

function equal(actual, expected, what) {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  if (a !== e) throw new Error((what ? what + ": " : "") + "got " + a + ", wanted " + e);
}

function check(ok, what) {
  if (!ok) throw new Error(what);
}

const LAYERS = { check: "layers", coverage: "partial", modules: ["unused"], step: 0,
  reason: "layer not read: unused: no record carried its output: it was not called on any step recorded" };
const DATA_HASH = { check: "data_hash", coverage: "partial", step: 0,
  reason: "no record that drew a batch carries a batch hash, so data_stalled could not see the same batch drawn again (same_batch)" };
const STARVE_PARTIAL = { check: "starve_traffic", coverage: "partial", routers: ["low"], step: 49,
  reason: "router low: every window of 50 steps expected fewer than 100 tokens an expert, so starvation was not judged" };
const STARVE_NONE = { ...STARVE_PARTIAL, coverage: "none", kinds: ["starved_experts"] };
const GRADIENTS = { check: "gradients", parameters: ["w"], reason: "gradient not read: w" };
const IMBALANCE_PARTIAL = { check: "imbalance_traffic", coverage: "partial", routers: ["low"], step: 0,
  steps_not_judged: { low: 40 }, assignments: { low: [16, 16] },
  reason: "router low: 40 of 40 recorded steps routed too few assignments (16 assignments) for an expert's share to be told from uniform routing: uniform routing would cross the share threshold more often than the 0.135% its three standard deviations claim, so imbalance was not judged on them" };
const IMBALANCE_NONE = { ...IMBALANCE_PARTIAL, coverage: "none", kinds: ["moe_imbalance"] };
const ATTENTION_PARTIAL = { check: "attention_not_read", coverage: "partial", modules: ["blocks.1"], step: 1,
  reason: "the probe read no attention of blocks.1: switching it raised RuntimeError" };
const ATTENTION_KINDS = ["attention_collapse", "attention_uniform", "attention_logit_growth"];
const ATTENTION_NONE = { check: "attention_not_read", coverage: "none", kinds: ATTENTION_KINDS, modules: ["blocks.0", "blocks.1"], step: 1,
  reason: "the probe read no attention of blocks.0: switching it raised RuntimeError; the probe read no attention of blocks.1: switching it raised RuntimeError" };
const ATTENTION_READER = { check: "attention_not_read", coverage: "partial", kinds: ATTENTION_KINDS, readers: ["_BrokenModules"], step: 1,
  reason: "the attention reader _BrokenModules failed: its modules() raised RuntimeError" };

function attentionUnavailable(entry) {
  const checks = { grad_spike: { value: "checked" } };
  for (const kind of ATTENTION_KINDS) checks[kind] = { value: "unavailable", check: entry.check, reason: entry.reason };
  return { rank: 0, kind_checks: checks, not_checked: [entry] };
}

const CASES = {
  modules_not_judged: { kind: "dead_activations", check: { value: "checked", modules_not_judged: ["unused"] }, entry: LAYERS, words: "modules unused not judged" },
  routers_not_judged: { kind: "starved_experts", check: { value: "checked", routers_not_judged: ["low"] }, entry: STARVE_PARTIAL, words: "routers low not judged" },
  reasons_not_judged: { kind: "data_stalled", check: { value: "checked", reasons_not_judged: ["same_batch"] }, entry: DATA_HASH, words: "same_batch not looked for" },
  parameters_not_judged: { kind: "stalled_weights", check: { value: "checked", parameters_not_judged: ["w"] }, entry: GRADIENTS, words: "parameters w not judged" },
  imbalance_routers_not_judged: { kind: "moe_imbalance", check: { value: "checked", routers_not_judged: ["low"] }, entry: IMBALANCE_PARTIAL, words: "routers low not judged" },
  attention_modules_not_judged: { kind: "attention_collapse", check: { value: "checked", modules_not_judged: ["blocks.1"] }, entry: ATTENTION_PARTIAL, words: "modules blocks.1 not read at one probe or more" },
};

function report(rank, kind, check, entry) {
  return { rank, kind_checks: { grad_spike: { value: "checked" }, [kind]: check }, not_checked: [entry] };
}

function degraded(checks) {
  return { run_state: { state: "degraded", reasons: [{ checks, code: "not_checked", detail: "not checked: " + checks.join(", "), state: "degraded" }] }, ranks: [] };
}

export const tests = {
  "packed checks keep independent gaps beside findings"() {
    const kinds = ["packed_position_mismatch", "packed_first_token_supervised", "packed_padding_supervised"];
    const old = { rank: 0, checked: ["reply_terminator_masked"],
      kind_checks: { reply_terminator_masked: { value: "checked" } } };
    const historical = L.checkedParts([old], []);
    equal(historical.notChecked.map(entry => entry.kind).sort(), [...kinds].sort());
    check(historical.outdated, "a legacy report cannot prove complete packed coverage");
    const both = L.checkedParts([{ ...old, training_loss: {} }], []);
    check(both.outdated.includes("Packed") && both.outdated.includes("training loss"), "retain both coverage gaps");
    const rank = { rank: 0, attempt: 1, last_step: 4, report: { attempt: 1, last_step: 2 } };
    const lag = L.runStanding({ parts: historical, incidents: [], ranks: [rank], status: { run_state: { state: "healthy" } }, last: 4 });
    check(lag.partial && lag.why.includes("3 to 4") && lag.why.includes("Packed"), "show incomplete coverage and lag");
    const codes = ["note_missing", "identity_invalid", "layout_missing", "layout_untrusted", "layout_invalid",
      "policy_unknown", "positions_missing", "positions_invalid", "targets_missing", "targets_invalid",
      "target_conflict", "padding_unknown", "attention_invalid", "padding_conflict", "capture_unavailable", "record_invalid"];
    for (const kind of kinds) {
      const hit = { kind, rank: 1, attempt: 101, step: 7, mb: 3, train_mb: 2, reason: "wrong reset" };
      equal(L.classOf(hit), "invariant");
      equal(L.seriesFor(hit), L.seriesFor({ kind: "loss_mask_empty" }));
      for (const text of ["1", "101", "7", "microbatch 2", "wrong reset"]) check(L.incidentSentence(hit).includes(text), text);
      const gaps = codes.map(code => ({ check: "packed_" + code, reason: "missing " + code, kinds: [kind] }));
      const clean = { rank: 0, kind_checks: Object.fromEntries(kinds.map(k => [k, { value: "checked" }])) };
      const mixed = { rank: 1, kind_checks: { ...clean.kind_checks, [kind]: { value: "unavailable" } }, not_checked: gaps };
      const parts = L.checkedParts([clean, mixed], []);
      equal(parts.clear.includes(kind), false);
      const fired = L.checkedParts([clean, mixed], [hit]).fired[0];
      for (const gap of gaps) {
        check(parts.notChecked[0].reason.includes(gap.reason), gap.check);
        check(fired.reason.includes(gap.reason), gap.check);
      }
      check(parts.outdated, "an incomplete report cannot show a healthy verdict");
      equal(L.checkedParts([clean, { rank: 1, kind_checks: {} }], []).clear, []);
    }
  },
  "loss_weighting_requires_current_reports_and_shows_every_refusal"() {
    const kind = "loss_weighting_mismatch";
    const hit = { kind, step: 2, observed: 1.25, expected: 1.85, objective: "token_mean", tolerance: 0.0000026, name: "<b>nll</b>" };
    equal(L.classOf(hit), "invariant");
    check(L.seriesFor(hit).none, "a scalar is no substitute");
    for (const word of ["token_mean", "1.25", "1.85", "tolerance"]) check(L.incidentSentence(hit).includes(word), word);
    const pending = { check: "loss_weighting_participants", records: 2, reason: "loss weighting requires all declared ranks", kinds: [kind] };
    const reports = [0, 1].map(rank => ({ rank, attempt: rank + 1, last_step: 2, not_checked: [pending],
      kind_checks: { [kind]: { value: "unavailable", ...pending } } }));
    const result = { check: { value: "checked", records: 2 }, compared: 2, missing: 0,
      last: { ...hit, ranks: [0, 1] }, incidents: [hit], not_checked: [] };
    const replica = { made_with: { loss_weighting: 1 }, covers: { 0: [1, 2], 1: [2, 2] }, loss_weighting: result };
    equal(L.mergeIncidents([], { replica }, reports), [hit]);
    const clean = { ...replica, loss_weighting: { ...result, incidents: [] } };
    equal(L.checkedParts(reports, [], { replica: clean }).clear, [kind]);
    check(L.checkedParts(reports, [], { replica: clean }).weighting[0].includes("2 compared"), "pass details");
    equal(L.checkedParts([{ kind_checks: { [kind]: { value: "checked" } } }, { kind_checks: {} }], []).clear, []);
    for (const bad of [{ missing: 1 }, { check: null }, { incidents: null }, { last: null }, { not_checked: [null] }]) {
      equal(L.checkedParts(reports, [], { replica: { ...clean, loss_weighting: { ...result, ...bad } } }).clear, []);
    }
    for (const stale of [null, { ...replica, waiting: { 0: "part" } }, { ...replica, not_made: "oversize" },
      { ...replica, remake_pending: true }, { ...replica, covers: { 0: [1, 2], 1: [1, 2] } }]) {
      equal(L.checkedParts(reports, [], { replica: stale }).notChecked[0].reason, pending.reason);
      equal(L.mergeIncidents([], { replica: stale }, reports), []);
    }
    for (const reason of ["loss weighting objective or rank reduction is missing or unsupported",
      "loss weighting precision is missing or unsupported", "loss weighting contributions do not match the backward window",
      "missing or invalid independent loss sums or target counts", "loss weighting inputs are non-finite or out of range",
      "loss weighting ranks or windows do not agree", "loss weighting mean is undefined for zero targets"]) {
      const gap = { ...pending, check: "loss_weighting", reason };
      const partial = [{ ...reports[0], not_checked: [pending, gap] }, reports[1]];
      equal(L.checkedParts(partial, [], { replica: clean }).notChecked[0].reason, reason);
      equal(L.checkedParts(partial, [hit], { replica }).fired[0].reason, reason);
    }
    const gap = { ...pending, check: "loss_weighting", ranks: [1] };
    const missing = { ...replica, loss_weighting: { ...result, missing: 1, check: { value: "unavailable", records: 2 },
      not_checked: [{ ...gap, records: 1, step: 3 }] } };
    equal(L.checkedParts(reports, [], { replica: missing }).clear, []);
    check(L.checkedParts(reports, [hit], { replica: missing }).fired[0].reason.includes("rank 1"), "missing rank");
  },

  "a batch plan says each category's numbers and calls no attempted update applied"() {
    const kind = "batch_plan_mismatch";
    const hit = { kind, rank: 1, attempt: 7, step: 2, category: "grouping", planned: 2, observed: 1, unit: "microbatches",
      reason: "the update holds fewer microbatches than planned, and its pass went on" };
    equal(L.classOf(hit), "invariant");
    check(L.seriesFor(hit).none, "counts are no series");
    const said = [[hit, ["grouping", "step 2", "rank 1", "1 microbatches", "2 planned", hit.reason]],
      [{ ...hit, category: "units", planned: 8, observed: 6, unit: "rows" }, ["units", "6 rows", "8 planned"]],
      [{ ...hit, category: "total_updates", planned: 5, observed: 6, unit: "updates" }, ["total updates", "6 attempted updates", "5 planned"]],
      [{ ...hit, category: "plan_inconsistent", planned: 5, observed: 9, unit: "updates" }, ["9 attempted updates before the session", "5 planned in all"]],
      [{ ...hit, rank: undefined, ranks: [0, 1], category: "units", planned: 16, observed: 14, unit: "rows" }, ["across the job", "14 rows"]]];
    for (const [incident, words] of said) {
      const sentence = L.incidentSentence(incident);
      for (const word of words) check(sentence.includes(word), word + " in: " + sentence);
      check(!sentence.includes("applied"), "attempted is not applied");
    }
    check(L.incidentSentence({ ...hit, reason: "<b>x</b>" }).includes("<b>x</b>"), "a run's text stays text");
  },
  "a batch plan count that is only the least there can have been is said as at least"() {
    const hit = { kind: "batch_plan_mismatch", rank: 1, attempt: 7, step: 4, planned: 3, observed: 4, unit: "updates", reason: "r" };
    const said = [[{ ...hit, category: "total_updates" }, "4 attempted updates, 3 planned"],
      [{ ...hit, category: "plan_inconsistent" }, "4 attempted updates before the session, 3 planned in all"]];
    for (const [incident, words] of said) {
      equal(L.incidentSentence({ ...incident, lower_bound: true }).includes(": at least " + words), true);
      for (const exact of [incident, { ...incident, lower_bound: false }, { ...incident, lower_bound: "true" }]) {
        const sentence = L.incidentSentence(exact);
        check(sentence.includes(": " + words) && !sentence.includes("at least"), "exact: " + sentence);
      }
    }
  },
  "a batch plan that waits is never clear, and a fired one still names what was not compared"() {
    const kind = "batch_plan_mismatch";
    const states = { grouping: "matched", units: "matched", total_updates: "pending", plan_inconsistent: "matched" };
    const waiting = { rank: 0, attempt: 1, last_step: 3, not_checked: [],
      kind_checks: { [kind]: { value: "checked", records: 4, records_needed: 9, enough_history: false, categories: states, pending: ["total_updates"] } },
      batch_plan: { categories: { total_updates: { state: "pending", waits_for: "batch_plan_incomplete_trace" } } } };
    let parts = L.checkedParts([waiting], []);
    equal(parts.clear, []);
    equal(parts.notChecked[0].value, "not_finished");
    check(parts.notChecked[0].reason.includes("total updates not finished: waits for the rest of the planned attempted updates"), parts.notChecked[0].reason);
    const bare = { rank: 0, kind_checks: { [kind]: { value: "checked", enough_history: false } } };
    equal(L.checkedParts([bare], []).clear, []);
    const settled = { rank: 0, kind_checks: { [kind]: { value: "checked", enough_history: true, categories: { ...states, total_updates: "matched" } } } };
    equal(L.checkedParts([settled], []).clear, [kind]);
    equal(L.checkedParts([settled, waiting], []).clear, []);
    equal(L.checkedParts([{ rank: 0, kind_checks: { [kind]: { value: "not_configured", needs: "a batch plan" } } }], []).notChecked[0].reason, "needs a batch plan");
    const gap = { check: "batch_units_unknown", kinds: [kind], category: "units", step: 1, reason: "the update has a training microbatch whose rows nothing states" };
    const mixed = { ...waiting, not_checked: [gap], kind_checks: { [kind]: { ...waiting.kind_checks[kind], value: "unavailable" } } };
    parts = L.checkedParts([mixed], []);
    for (const word of ["units not compared", "at step 1", "total updates not finished"]) check(parts.notChecked[0].reason.includes(word), word);
    const hit = { kind, rank: 0, step: 2, category: "grouping", planned: 2, observed: 1, unit: "microbatches" };
    const fired = L.checkedParts([mixed], [hit]).fired[0];
    for (const word of ["units not compared", "total updates not finished"]) check(fired.reason.includes(word), word);
  },
  "the comparison across ranks settles the units of a job's plan, or says why not"() {
    const kind = "batch_plan_mismatch";
    const reports = [0, 1].map((rank) => ({ rank, attempt: rank + 1, last_step: 2, not_checked: [],
      kind_checks: { [kind]: { value: "checked", enough_history: false, categories: { units: "pending" }, pending: ["units"] } },
      batch_plan: { categories: { units: { state: "pending", waits_for: "batch_ranks_missing" } } } }));
    const result = { v: 1, scope: "job", launches: [], not_checked: [], incidents: [], check: { value: "checked", records: 3, pending: [] },
      categories: { units: { state: "matched" }, plan_inconsistent: { state: "matched" } } };
    const status = (batch_plan, more = {}) => ({ replica: { made_with: { batch_plan: 1 }, covers: { 0: [1, 2], 1: [2, 2] }, batch_plan, ...more } });
    check(L.checkedParts(reports, []).notChecked[0].reason.includes("every rank's records"), "waits without the job's comparison");
    equal(L.checkedParts(reports, [], status(result)).clear, [kind]);
    for (const stale of [{ made_with: {} }, { waiting: { 0: "part" } }, { remake_pending: true }, { covers: { 0: [1, 2], 1: [2, 1] } }]) {
      equal(L.checkedParts(reports, [], status(result, stale)).clear, []);
    }
    const open = { ...result, categories: { ...result.categories, units: { state: "pending", waits_for: "batch_ranks_missing" } } };
    equal(L.checkedParts(reports, [], status(open)).notChecked[0].value, "not_finished");
    const gap = { check: "batch_ranks_missing", kinds: [kind], category: "units", step: 1, ranks: [1], reason: "an update lacks a rank of the job" };
    const missing = L.checkedParts(reports, [], status({ ...result, not_checked: [gap], check: { value: "unavailable" } })).notChecked[0];
    equal(missing.value, "unavailable");
    check(missing.reason.includes("rank 1"), missing.reason);
    const hit = { kind, category: "units", step: 1, ranks: [0, 1], planned: 16, observed: 14, unit: "rows", reason: "fewer" };
    equal(L.mergeIncidents([], status({ ...result, incidents: [hit] }), reports), [hit]);
    equal(L.mergeIncidents([], status({ ...result, incidents: [hit] }, { remake_pending: true }), reports), []);
    check(L.incidentSentence({ kind, category: "plan_inconsistent", step: 0, ranks: [0, 1], reason: "the ranks declare different plans" })
      .includes("contradicted at step 0 across the job (the ranks declare different plans)"), "ranks that disagree");
  },
  "every category of one rank is listed, and an older server that lists one of them disputes nothing"() {
    const kind = "batch_plan_mismatch";
    const early = { kind, rank: 0, step: 1, category: "grouping", planned: 2, observed: 1, unit: "microbatches" };
    const over = { ...early, step: 3, category: "total_updates", planned: 3, observed: 4, unit: "updates" };
    const same = { ...early, category: "units", planned: 8, observed: 4, unit: "rows" };
    const summary = { ranks: [{ rank: 0, report: { incidents: 1 } }], incidents: { invariant: 1 }, first_incident: { rank: 0, kind, step: 1 } };
    const evidence = L.incidentEvidence({ incidents: [early] }, summary, {}, [{ rank: 0, incidents: [early, same, over] }]);
    equal(evidence.incidents.map((i) => i.category).sort(), ["grouping", "total_updates", "units"]);
    equal(evidence.pending, false);
    equal(evidence.disputed, []);
    equal(new Set(L.incidentKeys(evidence.incidents)).size, 3);
    const moved = L.incidentEvidence({ incidents: [early] }, summary, {}, [{ rank: 0, incidents: [{ ...early, step: 2 }] }]);
    equal(moved.disputed, [0]);
  },

  "loss_verdict_uses_only_the_backward_source"() {
    const hit = { kind: "non_finite", step: 1, training_loss: { name: "<b>objective</b>", value: "-inf" } };
    check(L.seriesFor(hit).none, "loss has no gradient or logged scalar series");
    check(L.incidentSentence(hit).includes("<b>objective</b> = -inf"), "name and sign stay text");
    equal(L.seriesFor({ ...hit, gradients: ["p"] }).kind, "param_grad");
    const reason = "no identified training loss";
    const entry = { check: "training_loss", kinds: ["non_finite"], reason };
    const rank = { rank: 0, kind_checks: { non_finite: { value: "checked" } }, not_checked: [entry] };
    for (const hits of [[], [hit]]) {
      const parts = L.checkedParts([rank], hits);
      equal(parts.fired.length, hits.length);
      equal(parts.clear, []);
      equal(parts.notChecked.length, hits.length ? 0 : 1);
      equal((hits.length ? parts.fired : parts.notChecked)[0].reason, reason);
    }
    const old = L.checkedParts([{ ...rank, not_checked: [], training_loss: { known: 1 } }], []);
    equal(old.clear, []);
    equal(old.notChecked[0].kind, "non_finite");
    const waiting = L.runStanding({ incidents: [], parts: old, ranks: [{rank: 0, report: {last_step: 1}}],
      status: {run_state: {state: "healthy"}}, last: 1 });
    equal(waiting.mark, "not_checked");
    const mixed = L.checkedParts([{ ...rank, not_checked: [entry, { ...entry, reason: "invalid training loss evidence" }] }], [hit]);
    check(mixed.fired[0].reason.includes(reason) && mixed.fired[0].reason.includes("invalid"), "both gaps shown");
    const later = L.checkedParts([{ ...rank, training_loss: { first_non_finite: {step: 2, name: "nll", value: "inf"} } }],
      [{kind: "non_finite", step: 1}]);
    check(later.fired[0].detail.includes("nll = inf"), "later loss named");
  },

  "a kind judged only in part is not checked and clear, and says what it rests on"() {
    for (const [key, item] of Object.entries(CASES)) {
      const parts = L.checkedParts([report(0, item.kind, item.check, item.entry)], []);
      equal(parts.clear, ["grad_spike"], key + ": only the whole kind is clear");
      const reason = "not judged whole (" + item.words + "): " + item.entry.reason;
      equal(L.partialReason(item.check, [item.entry], item.kind), reason, key);
      const shown = key === "parameters_not_judged" ? "Gradient reader · not judged whole · detail withheld." : reason;
      equal(parts.notChecked, [{ kind: item.kind, reason: shown, value: "partial", ranks: null }], key);
    }
  },

  "an unnamed layer gap remains beside measurements and incidents on a peer"() {
    const gap = { check: "layers", coverage: "partial", modules: [], step: 0, reason: "selection gap" };
    const checked = { value: "checked", records: 120, enough_history: true };
    for (const kind of ["activation_spike", "activation_drift", "dead_activations"]) {
      const mixed = [report(0, kind, checked, gap), report(1, kind, checked, {})];
      const parts = L.checkedParts(mixed, []);
      equal(parts.clear, ["grad_spike"]);
      equal(parts.notChecked.map(item => [item.kind, item.value, item.ranks, item.reason]), [[kind, "partial", [0], gap.reason]]);
      const hit = { kind, rank: 1, step: 121 };
      const fired = L.checkedParts(mixed, [hit]);
      equal(fired.clear, ["grad_spike"]);
      equal(fired.fired, [{ kind, cls: "anomaly", reason: gap.reason }]);
      const both = L.checkedParts([...mixed, report(2, kind, { ...checked, modules_not_judged: ["unused"] }, LAYERS)], [hit]);
      check(both.fired[0].reason.includes(gap.reason) && both.fired[0].reason.includes(LAYERS.reason), kind);
      const loss = { check: "columns_not_read", kinds: [kind], reason: "unread column" };
      const incomplete = { ...mixed[0], not_checked: [gap, loss],
        kind_checks: { ...mixed[0].kind_checks, [kind]: { value: "unavailable", reason: loss.reason } } };
      const missed = L.checkedParts([incomplete, mixed[1]], [hit]).fired[0];
      check(missed.reason.includes(gap.reason) && missed.reason.includes(loss.reason), kind + " keeps both gaps");
    }
  },

  "a kind judged in part on one rank and whole on another is named for that rank"() {
    const item = CASES.routers_not_judged;
    const parts = L.checkedParts([report(0, item.kind, item.check, item.entry), report(1, item.kind, { value: "checked" }, { check: "other" })], []);
    equal(parts.clear, ["grad_spike"]);
    equal(parts.notChecked.map((entry) => [entry.kind, entry.value, entry.ranks]), [["starved_experts", "partial", [0]]]);
  },

  "a report that lacks a kind which another rank's covers leaves the kind not checked on its rank, and the run not judged whole"() {
    const full = (rank) => ({ rank, kind_checks: { grad_spike: { value: "checked" }, non_finite: { value: "checked" } }, not_checked: [] });
    const older = (rank) => ({ rank, kind_checks: { grad_spike: { value: "checked" } }, not_checked: [] });
    const parts = L.checkedParts([older(0), full(1), older(2)], []);
    equal(parts.clear, ["grad_spike"]);
    equal(parts.notChecked, [{ kind: "non_finite", reason: "The report does not cover this kind.", value: "unknown", ranks: [0, 2] }]);
    equal(parts.outdated, "The reports of ranks 0, 2 do not cover every kind that the others do: an older judge wrote them.");
    // Reports that name one kind in not_checked alone, or that all lack it, are of one judge.
    const named = L.checkedParts([full(0), { ...full(1), not_checked: [{ check: "dumps", kinds: ["collective_hang"], reason: "dumps stay on the nodes" }] }], []);
    equal([named.clear, named.notChecked.map((entry) => [entry.kind, entry.ranks]), named.outdated], [["grad_spike", "non_finite"], [["collective_hang", [1]]], undefined]);
    equal(L.checkedParts([older(0), older(1)], []).outdated, undefined);
    // The report's own word on the kind stands.
    const said = L.checkedParts([full(0), { ...older(1), not_checked: [{ check: "layers", kinds: ["non_finite"], reason: "no layer read" }] }], []);
    equal([said.notChecked[0].reason, said.outdated], ["no layer read", undefined]);
  },

  "a kind not judged at all keeps the reason of the entry that names it"() {
    const parts = L.checkedParts([report(0, "starved_experts", { value: "unavailable", reason: STARVE_NONE.reason }, STARVE_NONE)], []);
    equal(parts.notChecked, [{ kind: "starved_experts", reason: STARVE_NONE.reason, value: "not_checked", ranks: null }]);
  },

  "each kind that names routers not judged reads the reason of its own entry"() {
    const both = { rank: 0, kind_checks: { starved_experts: { value: "checked", routers_not_judged: ["low"] }, moe_imbalance: { value: "checked", routers_not_judged: ["low"] } },
      not_checked: [STARVE_PARTIAL, IMBALANCE_PARTIAL] };
    const parts = L.checkedParts([both], []);
    equal(parts.clear, []);
    equal(parts.notChecked.map((entry) => [entry.kind, entry.reason]), [
      ["moe_imbalance", "not judged whole (routers low not judged): " + IMBALANCE_PARTIAL.reason],
      ["starved_experts", "not judged whole (routers low not judged): " + STARVE_PARTIAL.reason],
    ]);
    equal(L.partialReason({ value: "checked", routers_not_judged: ["low"] }, [STARVE_PARTIAL], "moe_imbalance"), "not judged whole (routers low not judged)");
  },

  "an attention kind that names modules not read reads the reason of the attention entry, not a layers entry"() {
    const both = { rank: 0, kind_checks: { attention_collapse: { value: "checked", modules_not_judged: ["blocks.1"] },
      dead_activations: { value: "checked", modules_not_judged: ["unused"] } }, not_checked: [LAYERS, ATTENTION_PARTIAL] };
    equal(L.checkedParts([both], []).notChecked.map((entry) => [entry.kind, entry.reason]), [
      ["attention_collapse", "not judged whole (modules blocks.1 not read at one probe or more): " + ATTENTION_PARTIAL.reason],
      ["dead_activations", "not judged whole (modules unused not judged): " + LAYERS.reason],
    ]);
  },

  "each attention kind says its modules were not read at one probe or more, and a layers kind still says not judged"() {
    const check = { value: "checked", modules_not_judged: ["blocks.0", "<b>blocks.1</b>"] };
    for (const kind of ATTENTION_KINDS) {
      equal(L.partialReason(check, [LAYERS, ATTENTION_PARTIAL], kind),
        "not judged whole (modules blocks.0, <b>blocks.1</b> not read at one probe or more): " + ATTENTION_PARTIAL.reason, kind);
    }
    for (const kind of ["dead_activations", "activation_spike"]) {
      equal(L.partialReason(check, [LAYERS, ATTENTION_PARTIAL], kind), "not judged whole (modules blocks.0, <b>blocks.1</b> not judged): " + LAYERS.reason, kind);
    }
  },

  "the attention kinds with no module read, or beside a reader that could not list its modules, are not checked with the entry's reason"() {
    for (const [name, entry] of Object.entries({ none: ATTENTION_NONE, reader_failed: ATTENTION_READER })) {
      const parts = L.checkedParts([attentionUnavailable(entry)], []);
      equal(parts.clear, ["grad_spike"], name + ": no attention kind is clear");
      equal(parts.notChecked, ATTENTION_KINDS.slice().sort().map((kind) => ({ kind, reason: entry.reason, value: "not_checked", ranks: null })), name);
    }
  },

  "a partial key with no entry beside it still keeps the kind out of the clear list"() {
    const parts = L.checkedParts([{ rank: 0, kind_checks: { data_stalled: { value: "checked", reasons_not_judged: ["same_batch"] } } }], []);
    equal(parts.clear, []);
    equal(parts.notChecked[0].reason, "not judged whole (same_batch not looked for)");
    equal(L.partialReason({ value: "checked" }, []), "");
    equal(L.partialReason({ value: "checked", modules_not_judged: [] }, [LAYERS]), "");
  },

  "a degraded status from each new entry gives no check mark and no up to date in the verdict"() {
    const ranks = L.joinRanks([0].map((rank) => ({ rank, attempt: 1, last_step: 69, report: { attempt: 1, last_step: 69 } })),
      { ranks: [{ rank: 0, attempt: 1, state: "finished", last_step: 69 }] });
    const runs = {
      data_hash: [CASES.reasons_not_judged, ["data_hash"]],
      layers: [CASES.modules_not_judged, ["layers"]],
      starve_traffic_partial: [CASES.routers_not_judged, ["starve_traffic"]],
      starve_traffic_none: [{ kind: "starved_experts", check: { value: "unavailable", reason: STARVE_NONE.reason }, entry: STARVE_NONE }, ["starve_traffic"]],
      imbalance_traffic_partial: [CASES.imbalance_routers_not_judged, ["imbalance_traffic"]],
      imbalance_traffic_none: [{ kind: "moe_imbalance", check: { value: "unavailable", reason: IMBALANCE_NONE.reason }, entry: IMBALANCE_NONE }, ["imbalance_traffic"]],
      attention_not_read_partial: [CASES.attention_modules_not_judged, ["attention_not_read"]],
      attention_not_read_none: [{ kind: "attention_collapse", report: attentionUnavailable(ATTENTION_NONE) }, ["attention_not_read"], 3],
      attention_reader_failed: [{ kind: "attention_collapse", report: attentionUnavailable(ATTENTION_READER) }, ["attention_not_read"], 3],
    };
    for (const [name, [item, checks, off = 1]] of Object.entries(runs)) {
      const status = degraded(checks);
      const parts = L.checkedParts([item.report || report(0, item.kind, item.check, item.entry)], []);
      check(!parts.clear.includes(item.kind), name + ": the kind is not listed clear");
      const standing = L.runStanding({ incidents: [], ranks, status, first: 0, last: 69 });
      equal([standing.look, standing.partial, standing.mark], [false, true, "not_checked"], name + ": no check mark");
      equal(standing.words, "Not judged whole: the server says degraded: not checked: " + checks.join(", "), name);
      const verdict = L.verdictLines({ incidents: [], parts, first: 0, last: 69, ranks, status });
      equal(verdict.lead, "The server does not call this run healthy (degraded): not checked: " + checks.join(", ") + ".", name);
      equal(verdict.second, "Nothing fired in 1 kind checked over steps 0 to 69; " + (off === 1 ? "1 kind was" : off + " kinds were") + " not checked.", name);
      for (const text of [verdict.lead, verdict.second, standing.words]) check(!/up to date/.test(text), name + ": " + text);
    }
  },
};
