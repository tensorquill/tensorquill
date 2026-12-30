import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { guidanceView } from "../../ui/js/logic/guidance.js";
import { displayIncident } from "../../ui/js/logic/register.js";

const sample = "evidence.samples at the incident's step";
const stored = JSON.parse(readFileSync(new URL("./guidance-fixtures.json", import.meta.url), "utf8")).identical[0];

function guidance(kind, measurements, facts = []) {
  const supporting_measurements = measurements.map(([name, value, step = 20, status = "present", note = null, extra = {}]) =>
    ({ name, value, status, step, note, ...extra }));
  const observed = { ...stored.observed, facts };
  const view = guidanceView({ kind, step: 20, guidance: { ...stored, kind, observed, supporting_measurements } });
  return view.parts.slice(0, 2).flatMap(section => section.lines).join("\n");
}

export const tests = {
  "skip reporters retain their own counts only in reported skip evidence"() {
    const name = "evidence.skipped_updates";
    const counts = { caller: 0, scaler: 12, both: 0, optimizer: 2, partial: 1 };
    const shown = guidance("loss_scale_trouble", [[name, counts], [name, { ...counts, name: "sample_id", caller: 9912345 }],
      [name, { caller: 9912345 }, null, "present", null, { source_field: "sample_id" }],
      ["scalars", { caller: 9912345 }], [name, { caller: -1, optimizer: 0.5, partial: 2 ** 53 }]]);
    assert.ok(shown.includes(JSON.stringify(counts)), shown);
    assert.doesNotMatch(shown, /9912345|"caller":-1|"optimizer":0.5|9007199254740992/);
  },

  "router evidence keeps the measured assignments and only the inputs of its named overload rule"() {
    const counts = [660, 20, 20, 20, 20, 20, 20, 0];
    for (const rule of [{ rule: "share", threshold: 0.35 }, { rule: "collapse", threshold: 0.271 },
      { rule: "traffic", threshold: 0.4, chance: 0.04 }, { rule: "diversity_drop", drop: 0.6, jump: 0.25 }]) {
      const value = { counts, assignments: 780, experts_per_token: 1, overload_rule: { ...rule, note: "raw-marker" } };
      const shown = guidance("moe_imbalance", [[sample, value]]);
      assert.ok(shown.includes(JSON.stringify(counts)) && shown.includes(JSON.stringify(rule)), shown);
      assert.match(shown, /"assignments":780/);
      assert.match(shown, /"experts_per_token":1/);
      assert.doesNotMatch(shown, /raw-marker/);
    }
    assert.doesNotMatch(guidance("grad_spike", [[sample, { assignments: 9912345 }]]), /9912345/);
    const hidden = { assignments: 9912345, overload_rule: { rule: "share", threshold: 0.42 } };
    const bad = guidance("moe_imbalance", [["scalars", hidden], [sample, { ...hidden, name: "sample_id" }],
      [sample, { overload_rule: { rule: "other", threshold: 9912345 }, experts_per_token: -1 }],
      [sample, { overload_rule: { rule: "share", threshold: "9912345" }, assignments: 1.5 }]]);
    assert.doesNotMatch(bad, /9912345|overload_rule|experts_per_token|assignments/);
  },

  "a missing router count cannot supply an assignment or a rule from another step"() {
    const name = "evidence.samples marked missing";
    for (const kind of ["moe_imbalance", "starved_experts", "routing_entropy_collapse"]) {
      const lines = guidance(kind, [[name, 0, null, "present", "raw-marker"], [name, -1, null],
        [name, 9912345, null, "present", null, { label: "sample_id" }],
        [name, 9912345, null, "missing"], [name + " sample_id", 9912345, null], [sample, { assignments: 9912345 }, 19]]);
      assert.ok(lines.includes(name) && /\b0\b/.test(lines), lines);
      assert.doesNotMatch(lines, /9912345|-1|raw-marker|assignments|overload_rule/);
    }
    const many = { counts: Array(1200).fill(1), assignments: 1200, experts_per_token: 1, overload_rule: { rule: "share", threshold: 0.3 } };
    assert.match(guidance("moe_imbalance", [[sample, many]]), /"threshold":0.3/);
  },

  "a model check reports its own record counts without filling missing history from a different check"() {
    for (const kind of ["activation_spike", "activation_drift", "dead_activations", "attention_collapse", "attention_uniform",
      "attention_logit_growth", "stalled_weights"]) {
      const source = "kind_checks." + kind;
      const counts = { records: 20, records_needed: 11 };
      const output = guidance(kind, [[source, { ...counts, modules_not_judged: ["raw-marker"] }, null]]);
      assert.ok(output.includes(JSON.stringify(counts)), output);
      assert.doesNotMatch(output, /raw-marker/);
      const unknown = guidance(kind, [[source, { records: 0, records_needed: 0.5 }, null],
        [source, { records: -1, records_needed: 2 ** 53 }, null], [source, { ...counts, label: "sample_id" }, null],
        [source, counts, 25], [source, counts, null, "unavailable"]]);
      assert.match(unknown, /"records":0/);
      assert.doesNotMatch(unknown, /"records_needed"|"records":(?:20|-1)/);
      assert.doesNotMatch(guidance("grad_spike", [[source, counts, null]]), /"records"/);
    }
    assert.doesNotMatch(guidance("activation_drift", [["kind_checks.activation_spike", { records: 20 }, null]]), /"records"/);
  },

  "only a complete canonical job batch plan count map reaches the record"() {
    const job = { kind: "batch_plan_mismatch", category: "units", ranks: [0, 1], unit: "rows", planned: 16,
      observed: 24, by_rank: { 0: 12, 1: 12 } };
    assert.deepEqual(displayIncident(job).by_rank, job.by_rank);
    assert.deepEqual(displayIncident({ ...job, by_rank: { 0: 0, 1: 24 } }).by_rank, { 0: 0, 1: 24 });
    for (const bad of [{}, { 0: 24 }, { "01": 0 }, { 2147483648: 0 }, { sample_id: 9912345 }, { 0: 2 ** 53 },
      { 0: 12, 1: -1 }, { 0: 3.5 }, { 0: "3" }, [0, 12]]) {
      assert.equal(displayIncident({ ...job, by_rank: bad }).by_rank, undefined);
    }
    assert.equal(displayIncident({ ...job, kind: "grad_spike" }).by_rank, undefined);
    assert.equal(displayIncident({ ...job, label: "sample_id" }).by_rank, undefined);
  },

  "resume position flags belong to a load change and cannot stand for a checkpoint step"() {
    const change = { inside: true, after_step: true, saved_after_step: null };
    const result = displayIncident({ kind: "resume_incomplete", after_step: true, changes: [change, { saved_after_step: 0 }, {}] });
    assert.deepEqual(result.changes, [change, { saved_after_step: 0 }, {}]);
    assert.equal(result.after_step, undefined);
    const config = displayIncident({ kind: "resume_config_mismatch", changes: [
      { after_step: true, checkpoint: { id: "raw-marker", rank: 0, attempt: 1, after_step: 4 } },
      { checkpoint: { after_step: true } },
    ] });
    assert.deepEqual(config.changes, [{ checkpoint: { rank: 0, attempt: 1, after_step: 4 } }, { checkpoint: {} }]);
  },

  "optimizer and scheduler positions stay on the component finding that supplied them"() {
    const optimizer = { component: "optimizer", finding: "not_loaded", steps_after: [0, 12], checkpoint_steps: [10, 12] };
    const scheduler = { component: "scheduler", finding: "position", last_epoch: 6, saved_last_epoch: 8, resumes_at: 9 };
    const findings = [optimizer, scheduler, { component: "optimizer", step_after: 8, checkpoint_step: 6 },
      { component: "optimizer", step_then: 6, step_now: 8, first_loaded_at: 12 }];
    const item = displayIncident({ kind: "resume_incomplete", step_after: 9912345, changes: [{ findings: [
      ...findings, { component: "model", step_then: 9912345 }, { component: "optimizer", steps_after: [1, "bad"] },
    ] }] });
    assert.deepEqual(item.changes[0].findings, [...findings, { component: "model" }, { component: "optimizer" }]);
    assert.equal(item.step_after, undefined);
  },

  "resume comparisons keep finite learning rates and closed setting names without configuration payloads"() {
    const difference = { field: "learning_rate", saved: 0.001, current: 0.0005 };
    const groups = { field: "learning_rate", saved: [0.001, 0.005], current: [0, 0.0005] };
    const keys = { only_saved: ["optimizer", "grad_accum"], only_current: ["warmup_steps", "learning_rate"] };
    const entry = { ...keys, differences: [{ ...difference, unit: "raw-marker" }, groups,
      { ...difference, field: "sample_id", saved: 9912345 }, { ...difference, label: "sample_id", saved: 9912345 },
      ...[Infinity, [], Array(17).fill(1), "raw-marker", [1, null]].map(saved => ({ ...difference, saved }))] };
    const unsafe = { only_saved: ["raw-marker"], only_current: [9912345] };
    const item = displayIncident({ kind: "resume_config_mismatch", changes: [entry, unsafe] });
    const masked = "Private detail withheld.";
    const unavailable = { field: masked, saved: masked, current: masked };
    assert.deepEqual(item.changes, [{ ...keys, differences: [difference, groups, unavailable, unavailable,
      ...Array(5).fill({ ...difference, saved: masked })] }, { only_saved: [masked], only_current: [masked] }]);
    const facts = Object.entries(entry).map(([key, value]) => ({ label: key, source_field: "changes.0." + key, value }));
    facts.push({ label: "fields", source_field: "changes.1.only_saved", value: unsafe.only_saved });
    facts.push({ label: ["sample_id"], source_field: "changes.0.differences", value: [{ ...difference, saved: 9912345 }] });
    const shown = guidance("resume_config_mismatch", [], facts);
    assert.ok(shown.includes(JSON.stringify(difference)), shown);
    assert.doesNotMatch(shown, /9912345|raw-marker/);
  },

  async "raw report names use the same protected boundaries in series and in supporting evidence"() {
    const { reportName, hasPrivateName } = await import("../../ui/js/logic/words.js");
    const { seriesFor } = await import("../../ui/js/logic/series.js");
    for (const name of ["sample_id.9912345", "userSampleId", "sampleIdSlot", "patHostNameSlot", "pİd", "ſampleId",
      "apiKey", "workerToKen", "workerURL", "filePath", "worker_pid", "πHostName", "promptness", "private_key", "sample.9912345", "indices.9912345", "env.9912345"]) {
      assert.equal(reportName(name), false, name);
      assert.equal(hasPrivateName("At step 4, module " + name + " spiked."), true, name);
      for (const row of [
        { kind: "grad_spike", parameters: [{ name }] },
        { kind: "update_spike", parameters: [{ name }] },
        { kind: "stalled_weights", parameters: [name] },
        { kind: "activation_spike", modules: [{ module: name, stat: "abs_max" }] },
        { kind: "attention_uniform", modules: [{ module: name }] },
        { kind: "non_finite", gradients: [name] },
        { kind: "routing_entropy_collapse", router: name },
        { kind: "starved_experts", experts: [{ router: name }] },
      ]) {
        const spec = seriesFor(row);
        assert.equal(spec.kind, undefined, name);
        assert.ok(!JSON.stringify(spec).includes(name));
      }
    }
    for (const name of ["blocks.0.std", "layer.0.weight", "token_entropy", "mask_token_ids", "sampleIdentity"]) {
      assert.equal(reportName(name), true, name);
    }
    assert.equal(seriesFor({ kind: "activation_spike", modules: [{ module: "blocks.0", stat: "std" }] }).name, "blocks.0.std");
    const outlier = { kind: "activation_drift", modules: [{ module: "blocks.0", stat: "abs_max/std" }] };
    assert.equal(displayIncident(outlier).modules[0].stat, "abs_max/std");
    assert.doesNotMatch(seriesFor(outlier).none, /withheld/i);
    assert.equal(displayIncident({ kind: "packed_first_token_supervised" }).kind, "packed_first_token_supervised");
    assert.equal(displayIncident({ kind: "loss_weighting_mismatch", objective: "token_mean" }).objective, "token_mean");
  },

  "a raw report cannot repeat a private name in arrays, named evidence, guidance or prose"() {
    const name = "sample_id.9912345";
    const hit = { module: name, stat: "std", value: 0.16 };
    const summary = "The affected module was " + name + " at this step.";
    const item = { kind: "activation_spike", step: 20, modules: [hit, { module: "blocks.0", stat: "std" }],
      sentence: summary, layers: [name], parameters: { userSampleId: { baseline: 11 }, safe: { baseline: 1 } },
      gradients: ["pİd", "blocks.0"], routers: [{ router: "patHostNameSlot" }],
      evidence: { [name]: { value: 9912345 } }, classed_at: { workerURL: 30 },
      guidance: { ...stored, observed: { summary, facts: [{ label: "modules", value: [hit], source_field: "modules" }] },
        location: { ...stored.location, entities: { modules: [name], parameters: ["userSampleId"] } },
        supporting_measurements: [{ name: "userSampleId", value: 9912345, status: "present", step: 20, note: null }],
        next_check: { ...stored.next_check, action: summary } } };
    const safe = displayIncident(item);
    const rendered = JSON.stringify([safe, guidanceView(item)]);
    assert.doesNotMatch(rendered, /9912345|sample_id|userSampleId|patHostName|workerURL|pİd/);
    assert.match(rendered, /withheld/i);
    assert.equal(safe.modules[1].module, "blocks.0");
    assert.deepEqual(safe.parameters.safe, { baseline: 1 });
  },

  "a truncated router sample keeps its qualification and never implies a complete vector"() {
    const value = { counts: Array(10).fill(100), assignments: 4400, experts_per_token: 1,
      overload_rule: { rule: "share", threshold: 0.35 } };
    const note = "Only 10 of 32 are listed under counts.";
    const shown = guidance("moe_imbalance", [[sample, value, 20, "present", note]],
      [{ label: "overloaded", source_field: "overloaded", value: [12] }]);
    assert.match(shown, /10 of 32/);
    assert.match(shown, /\[12\]/);
    assert.match(shown, /"assignments":4400/);
    const alone = guidance("moe_imbalance", [["evidence.samples marked missing", 0, null]]);
    assert.match(alone, /retain/i);
    assert.doesNotMatch(alone, /"counts"|overload_rule/);
  },

  "a launch comparison carries separate rank plans and differing keys without arbitrary plan fields"() {
    const plans = [{ ranks: [0], plan: { rows: 16, scope: "job" } }, { ranks: [1], plan: { rows: 4, scope: "job" } }];
    const item = { kind: "batch_plan_mismatch", category: "plan_inconsistent", step: 0, ranks: [0, 1],
      affected_updates: 1, keys: ["rows"], plans };
    assert.deepEqual(displayIncident(item), item);
    const facts = ["plans", "keys"].map(key => ({ source_field: key, label: key, value: item[key] }));
    const shown = guidance(item.kind, [], facts);
    assert.ok(shown.includes(JSON.stringify(plans)), shown);
    for (const bad of [{ ranks: [0], plan: { rows: 4 } }, { ranks: [1], plan: { rows: 0 } },
      { ranks: [1], plan: { scope: "private" } }, { ranks: [1], plan: { sample_id: 9912345 } }]) {
      const result = displayIncident({ ...item, plans: [plans[0], bad], keys: ["sample_id"] });
      assert.equal(result.plans, undefined);
      assert.equal(result.keys, undefined);
    }
    assert.equal(displayIncident({ ...item, kind: "grad_spike" }).plans, undefined);
    const partial = { kind: "loss_mask_empty", coverage_complete: false, step_loss_tokens: 0, batches_counted: 1 };
    assert.deepEqual(displayIncident(partial), partial);
  },

  "each configuration side retains its typed value or an explicit omission through guidance"() {
    const differences = [
      { field: "precision", saved: "bf16_mixed", current: "fp16-mixed" },
      { field: "param_dtype", saved: "float16", current: "bfloat16" },
      { field: "weight_decay", saved: 0.05, current: [0.01, 0] },
      { field: "eps", saved: 1e-8, current: 1e-9 },
      { field: "betas", saved: [0.9, 0.999], current: [[0.8, 0.99], [0.9, 0.999]] },
      { field: "nesterov", saved: [true, false], current: true },
      { field: "packing", saved: false, current: true },
      { field: "optimizer", saved: "adamw", current: "sgd" },
      { field: "scheduler", saved: "cosine", current: "linear" },
    ];
    const unsafe = [{ field: "optimizer", saved: "unapproved", current: "sgd" },
      { field: "sample_id", saved: 9912345, current: "/private/value" }];
    const item = { kind: "resume_config_mismatch", changes: [{ differences }, { differences: unsafe }] };
    const result = displayIncident(item);
    assert.deepEqual(result.changes[0].differences, differences);
    const blocked = "Private detail withheld.";
    assert.deepEqual(result.changes[1].differences, [{ field: "optimizer", saved: blocked, current: "sgd" },
      { field: blocked, saved: blocked, current: blocked }]);
    const facts = item.changes.map(({ differences }, index) =>
      ({ source_field: "changes." + index + ".differences", label: "differences", value: differences }));
    const shown = guidance(item.kind, [], facts);
    assert.match(shown, /fp16-mixed/);
    assert.match(shown, /withheld/);
    assert.doesNotMatch(shown, /9912345|unapproved|private\/value|sample_id/);
  },

  async "a protected report entity is withheld wherever the producer repeats it while measurements keep their scope"() {
    const { incidentSentence, locationText, locate, scalarRows } = await import("../../ui/js/logic/incidents.js");
    const { reportName } = await import("../../ui/js/logic/words.js");
    const { seriesFor } = await import("../../ui/js/logic/series.js");
    for (const name of ["www/Users/alice/x", "model/mnt/team/weights", "layer/Volumes/user/run", "sample.alice", "worker.env.alice",
      "weights.ref.hidden", "private_sample_name", "private.worker.env", "pİd.worker", "sample_id.9912345"]) {
      const module = { module: name, stat: "abs_max", value: 30, ratio: 10, note: "Extreme in " + name };
      const sentence = "Activation spike at step 15 in " + name + ": abs_max 10× its recent median";
      const summary = "At step 15 the abs_max of " + name + ", the first module listed, was 30.";
      const fact = { label: "Modules", source_field: "modules", value: [module] };
      const item = { kind: "activation_spike", rank: 0, step: 15, sentence, affected: 2,
        modules: [module, { module: "blocks.0", stat: "std", value: 11 }],
        layers: [name, "blocks.0"], gradients: [name], blocks: [name], routers: [{ router: name }], parameter: name,
        evidence: { [name]: { value: 5 }, "blocks.0": { value: 10 } }, dtype_not_read: [name], tensors: [name],
        guidance: { ...stored, observed: { summary, facts: [fact] }, location: { ...stored.location, entities: { layers: [name] } },
          supporting_measurements: [{ name: "activation", step: 15, status: "present", note: summary, value: [module] }],
          next_check: { ...stored.next_check, action: "Inspect " + name, inspect: [name] },
          incomplete_evidence_notes: ["The reader missed " + name + "."] } };
      const record = displayIncident(item);
      assert.equal(reportName(name), false, name);
      assert.equal(seriesFor(item).kind, undefined);
      assert.equal(record.affected, 2);
      assert.equal(record.modules[0].value, 30);
      assert.equal(record.modules[0].note, "Private detail withheld.");
      assert.equal(record.modules[1].module, "blocks.0");
      assert.equal(record.layers[1], "blocks.0");
      assert.equal(record.evidence["blocks.0"].value, 10);
      assert.ok(!JSON.stringify(record).includes(name), "record " + name);
      assert.ok(!JSON.stringify(guidanceView(item)).includes(name), "guidance " + name);
      assert.ok(!incidentSentence(item).includes(name), "sentence " + name);
      assert.ok(!locationText(locate(item)).includes(name), "location " + name);
      assert.ok(!JSON.stringify(scalarRows({ [name]: 9912345 }, {})).includes(name), "scalar " + name);
      const second = { ...item, modules: [item.modules[1], module], sentence: "First in blocks.0, largest in " + name + "." };
      assert.ok(!incidentSentence(second).includes(name), "second name " + name);
      const loss = { kind: "non_finite", step: 20, training_loss: { name, value: "nan" } };
      assert.ok(!incidentSentence(loss).includes(name), "generated headline " + name);
      const guidanceOnly = { kind: "activation_spike", guidance: { ...stored, observed: { summary, facts: [fact] } } };
      assert.ok(!JSON.stringify(guidanceView(guidanceOnly)).includes(name), "typed guidance " + name);
    }
  },

  async "a router selector and repeated labels agree on protected names and keep normal training vocabulary"() {
    const { routerFor } = await import("../../ui/js/logic/heatmap.js");
    const { incidentSentence, locationText, locate } = await import("../../ui/js/logic/incidents.js");
    for (const router of ["sample.alice", "model/Users/alice/x", "blocks.0"]) {
      const event = { kind: "moe_imbalance", step: 15, router, sentence: "At step 15 router " + router + " was overloaded." };
      const route = routerFor(event);
      if (router === "blocks.0") {
        assert.equal(route.router, router);
        assert.equal(incidentSentence(event), event.sentence);
        assert.equal(locationText(locate(event)), router);
      } else {
        assert.equal(route.router, undefined);
        assert.equal(routerFor({ kind: "starved_experts", experts: [{ router, expert: 1 }] }).router, undefined);
        assert.equal(routerFor({ kind: "routing_entropy_collapse", router }).router, undefined);
      }
    }
    const safe = { kind: "non_finite", layers: ["blocks.0"], gradients: ["<total before clipping>"],
      training_loss: { name: "train/loss", value: "nan" } };
    assert.deepEqual(displayIncident(safe), safe);
  },
};
