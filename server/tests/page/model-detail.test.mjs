import assert from "node:assert/strict";
import { displayIncident } from "../../ui/js/logic/register.js";
import * as model from "../../ui/js/logic/model-detail.js";
import { incidentKey } from "../../ui/js/logic/incidents.js";
import { onOpenPage, runAnswers } from "./open-page.mjs";

const incident = { rank: 0, step: 20, attempt: 9, class: "anomaly" };
const run = { runId: "run" };

export const tests = {
  "token entropy collapse reads the normalized token share even with balanced assignments"() {
    const item = { ...incident, kind: "routing_entropy_collapse", router: "gate", share: .3, n_experts: 8,
      confirmed_step: 22, baseline: .82, baseline_records: 20, diversity: 1 };
    const facts = Object.fromEntries(model.modelDetail(displayIncident(item), run).facts);
    assert.equal(facts["Mean token entropy share"], "0.3");
    assert.equal(facts["Baseline share"], "0.82");
    assert.equal(facts["Experts"], "8");
    assert.equal(facts["Confirmed at step"], "22");
    delete item.share;
    assert.equal(Object.fromEntries(model.modelDetail(displayIncident(item), run).facts)["Mean token entropy share"], "Unavailable");
  },
};

for (const [kind, field, label, expected] of [
  ["activation_spike", "value", "Extreme", "30"],
  ["activation_drift", "recent", "Recent median", "3.82"],
  ["dead_activations", "recent", "Recent zero fraction", "0.4375"],
  ["attention_collapse", "value", "Mean entropy share", "0.3"],
  ["attention_uniform", "value", "Mean entropy share", "0.99"],
  ["attention_logit_growth", "value", "Largest logit", "10"],
]) {
  tests[kind + " keeps the measured module and baseline when the reading is absent"] = () => {
    const hit = { module: "blocks.0", stat: "std", [field]: Number(expected), baseline: .7, heads: 4, baseline_probes: 5 };
    const facts = () => Object.fromEntries(model.modelDetail(displayIncident({ ...incident, kind, modules: [hit] }), run).facts);
    assert.equal(facts().Module, "blocks.0");
    assert.equal(facts()[label], expected);
    assert.equal(facts().Baseline, "0.7");
    if (kind.startsWith("attention")) assert.equal(facts()["Baseline probes"], "5");
    delete hit[field];
    assert.equal(facts()[label], "Unavailable");
    hit.module = "https://private.test";
    assert.equal(facts().Module, "Unavailable");
  };
}

tests["imbalance preserves reported zero diversity and distinguishes it from a missing measurement"] = () => {
  const item = { ...incident, kind: "moe_imbalance", router: "gate", diversity: 0, overloaded: [1], dead: [3] };
  const facts = () => Object.fromEntries(model.modelDetail(displayIncident(item), run).facts);
  assert.equal(facts().Diversity, "0");
  assert.equal(facts()["Overloaded experts"], "1");
  delete item.diversity;
  assert.equal(facts().Diversity, "Unavailable");
};

tests["starvation preserves each router, expert, first flagged step and missing window shares"] = () => {
  const item = { ...incident, kind: "starved_experts", experts: [
    { router: "gate", step: 20, expert: 8, window_share: .00125 }, { router: "other", step: 21, expert: 2 }
  ] };
  assert.deepEqual(model.modelDetail(displayIncident(item), run).facts, [
    ["gate · Expert 8 · Step 20", "0.00125"], ["other · Expert 2 · Step 21", "Unavailable"]
  ]);
  assert.equal(model.modelDetail({ kind: "grad_spike" }, run), null);
};

const probe = { ...incident, kind: "attention_uniform", confirmed_step: 27,
  modules: [{ module: "a", heads: 2 }, { module: "b", heads: 2 }] };
const generation = "f".repeat(32);
const record = { id: "a".repeat(64), rank: 0, attempt: "9", reader: "record", attachment: "training", version: 1,
  source: "record", family: "probe", name: "attention", kind: "summary", entity: "a", status: "available", count: 1 };
const catalog = { generation, scan_complete: true, items: [record] };
function page(descriptor, value, step = "20") {
  return { generation, resolution: "exact", history: "resolved", rank: 0, mode: "rows", complete: true,
    id: descriptor.id, descriptor, items: [{ status: "available", step, attempt: "9", value }] };
}

tests["the exact affected and confirming probes exclude same-step replays, other ranks, attempts and withheld labels"] = () => {
  const choices = model.modelChoices(probe);
  assert.deepEqual(choices.map(c => [c.entity, c.step]), [["a", 20], ["a", 27], ["b", 20], ["b", 27]]);
  const chosen = choices[0];
  assert.deepEqual(model.modelChoices({ ...probe, attempt: null }), []);
  assert.deepEqual(model.modelChoices(displayIncident({ ...probe, modules: [{ module: "/private/path" }] })), []);
  for (const change of [{ source: "probe", family: "measurement" }, { rank: 1 }, { attempt: "10" },
      { attachment: "scalar" }, { entity: "b" }, { label_omitted: true }, { version: 2 }, { name: "head" }]) {
    assert.deepEqual(model.modelSources(chosen, [{ ...record, ...change }]), []);
  }
  const summary = { rows: 2, invalid_rows: 0, masked_rows: 1, entropy_share: [.99,.98], max_logit: [3,2], key_len: 2, query_len: 1 };
  const map = { ...record, id: "b".repeat(64), name: "map", kind: "matrix", shape: [1,2] };
  const p = page(record, summary);
  const current = model.modelProbe("run", chosen, { ...catalog, items: [record, map] }, [p, page(map, [[.5,.5]])]);
  assert.deepEqual(current.detail.map, [[.5,.5]]);
  assert.equal(current.detail.tables[0].rows[0][2], .99);
  assert.equal(current.detail.tables[0].rows[1][3], 2);
  for (const change of [{ generation: "0".repeat(32) }, { history: "historical" }, { descriptor: { ...record, entity: "b" } },
      { items: [{ ...p.items[0], displaced: true }] }, { items: [{ ...p.items[0], ordinal: "0" }] }, { items: [...p.items,...p.items] },
      { items: [{ ...p.items[0], step: "19" }] }, { items: [{ ...p.items[0], value: { entropy_share: [.99] } }] }]) {
    assert.equal(model.modelProbe("run", chosen, catalog, [{ ...p, ...change }]), null);
  }
};

tests["drift uses eligible module history and preserves omitted reductions from the verified report"] = () => {
  const item = { ...incident, kind: "activation_drift", modules: [{ module: "a", stat: "std" }] };
  const report = { rank: 0, attempt: 9, kind_checks: { activation_drift: { records: 113, records_needed: 110,
    modules_not_judged: ["b"] } }, not_checked: [{ check: "layer_overflow", overflowed: {
    b: { step: 7, stats: ["std"], abs_max: 11 }, "/private/name": {step: 6, stats: ["std"], abs_max: 14} } }] };
  const history = model.modelHistory(item, report);
  assert.match(history, /113/);
  assert.match(history, /110/);
  assert.match(history, /b.*7/);
  assert.doesNotMatch(history, /private/);
};

const router = { ...record, entity: "gate", family: "router", name: "counts", kind: "vector", axes: ["expert"], shape: [2], top_k: 1 };
const tokens = { ...router, id: "b".repeat(64), name: "tokens", kind: "scalar", scoring: "softmax", shape: undefined };
const entropy = { ...tokens, id: "c".repeat(64), name: "token_entropy" };
const group = { ...catalog, items: [router, tokens, entropy] };
tests["a router tile keeps assignment entropy separate from observed token entropy and gaps"] = () => {
  const [choice] = model.modelChoices({ ...incident, router: "gate", kind: "routing_entropy_collapse", confirmed_step: 22 });
  const counts = page(router, [4,4]);
  const inputs = [counts, page(tokens, 8), page(entropy,.13)];
  const range = { first: 20n, last: 22n };
  const plot = model.modelRouter(choice, group, inputs, range);
  assert.equal(plot.segment.columns[0].tokenEntropy, .13);
  assert.equal(plot.segment.columns[0].loadEntropy, Math.log(2));
  assert.equal(plot.segment.scoring, "softmax");
  assert.equal(plot.segment.window, null);
  assert.equal(plot.partial, true);
  assert.equal(model.modelRouter(choice, group, [counts], range).segment.columns[0].tokenEntropy, null);
  assert.equal(model.modelRouter(choice, group, [{ ...counts, generation: "0".repeat(32) }], range), null);
  assert.equal(model.modelRouter(choice, group, [page(router,[8,0],"21")], range), null);
  assert.equal(model.modelRouter(choice, group, [page({ ...router, entity: "other" }, [4,4])], range), null);
};

tests["starvation opens the reported expert's sampled traffic window, skipping no-traffic steps"] = () => {
  const [choice] = model.modelChoices({ ...incident, kind: "starved_experts", experts: [
    { router: "gate", step: 20, expert: 2, window_share: .01 }] });
  const counts = page(router, [98,2]);
  counts.items.unshift(page(router,[4,4],"1").items[0], page(router,[100,0],"12").items[0],page(router,[0,0],"13").items[0]);
  const result = model.modelRouter(choice, group, [counts], { first: 0n, last: 20n }, 2);
  assert.equal(result.origin, 12n);
  assert.equal(result.segment.window, null);
  assert.deepEqual(result.segment.columns.map(c => c.step), ["12","13","20"]);
  assert.equal(model.modelRouter({ ...choice, expert: 3 }, group, [counts], { first: 0n, last: 20n }, 2), null);
};

tests["changing affected module while its probe loads discards the older response"] = onOpenPage(async ui => {
  const run = "two-observed-modules";
  const reply = runAnswers(run, { last: 27, attempt: 9, incidents: [probe], report: { run_id: run, judge_revision: 8 } });
  const other = { ...record, entity: "b", id: "b".repeat(64) };
  const asked = ui.serve(path => {
    if (path.includes("/measurements?")) return { ...catalog, items: [record, other], scan_in_progress: false, missing_ranges: [] };
    if (path.includes("/measurements/read?")) {
      const first = path.includes(record.id);
      return page(first ? record : other, { rows: 12, masked_rows: 0, invalid_rows: 0,
        entropy_share: first ? [.98,.99] : [.97,.96], max_logit: first ? [3,7] : [8,9] });
    }
    return reply(path);
  });
  const serve = globalThis.fetch;
  const late = Promise.withResolvers();
  let signal;
  globalThis.fetch = async (path, options) => {
    if (String(path).includes(record.id)) {
      signal = options.signal;
      await late.promise;
    }
    return serve(path);
  };
  const { main } = await ui.open({ view: "incident", run, key: incidentKey(probe) }, { polls: false });
  const picker = main.querySelector(".model-detail select");
  assert.ok(picker);
  await ui.until(() => signal, () => asked.join(", "));
  picker.selectedIndex = 2;
  picker.listeners.change[0]();
  assert.ok(signal.aborted);
  late.resolve();
  await ui.until(() => main.querySelector(".model-detail").textContent.includes("0.97"), () => main.textContent);
  await new Promise(setImmediate);
  const evidence = main.querySelector(".model-detail").textContent;
  assert.match(evidence, /0\.97/);
  assert.doesNotMatch(evidence, /0\.98/);
});

tests["head support counts finite onset entropy shares independently of logits and confirmation"] = () => {
  const [first, confirmation] = model.modelChoices({ ...probe, modules: [{ module: "a", heads: 1 }] });
  const mixed = { entropy_share: [.98,"nan"], max_logit: [3,2] };
  assert.ok(model.modelProbe("run", first, catalog, [page(record,mixed)]));
  assert.ok(model.modelProbe("run", confirmation, catalog, [page(record,{ entropy_share: [.99,.99] },"27")]));
  const [growth] = model.modelChoices({ ...probe, kind: "attention_logit_growth", modules: [{ module: "a", heads: 0 }] });
  assert.ok(model.modelProbe("run", growth, catalog, [page(record, { max_logit: ["-inf", 5] })]));
  assert.equal(model.modelProbe("run", growth, catalog, [page(record, { max_logit: ["-inf"] })]), null);
  assert.deepEqual(model.modelSources({ ...growth, family: "router", entity: "gate" }, [{ ...entropy, scoring: "private" }]), []);
};

tests["the affected expert opens at its first flagged step without overwriting another pin"] = () => {
  const [choice] = model.modelChoices({ ...incident, kind: "starved_experts", experts: [{ router: "gate", step: 20, expert: 2 }] });
  const counts = page(router, [98,2]);
  counts.items.unshift(page(router,[100,0],"19").items[0]);
  const plot = { ...model.modelRouter(choice, group, [counts], { first: 0n, last: 20n }, 2), run: "run", generation };
  const initial = model.modelSelection(choice, plot, {});
  assert.equal(initial.preview.entity, "2");
  assert.equal(initial.preview.sample.step, "20");
  const other = { pin: { sample: { step: "19" } } };
  assert.equal(model.modelSelection(choice, plot, other), other);
};

tests["drift keeps sparse step coordinates, zero fractions and overflow distinct from the reported medians"] = () => {
  const [choice] = model.modelChoices({ ...incident, kind: "activation_drift", modules: [{ module: "a", stat: "std" }] });
  const std = { ...record, family: "layer", name: "std", kind: "scalar" };
  const zeros = { ...std, id: "b".repeat(64), name: "zero_frac" };
  const items = [std, zeros];
  const parts = [page(std, 3.8),page(zeros,0)];
  parts[0].items.unshift(page(std,1,"2").items[0],page(std,"inf","8").items[0]);
  const result = model.modelProbe("run", choice, { ...catalog,items }, parts);
  assert.deepEqual(result.detail.tables[0].rows, [
    ["20","3.8","Unavailable","0"],["8","inf","Unavailable","Unavailable"],["2","1","Unavailable","Unavailable"]
  ]);
  assert.equal(model.modelProbe("run", choice, { ...catalog,items }, [
    { ...parts[0], items: parts[0].items.slice(0,2) }]), null);
};

tests["leaving a finding cancels its outstanding exact probe read"] = onOpenPage(async ui => {
  const run = "pending-model-release";
  const reply = runAnswers(run, { last: 27, attempt: 9, incidents: [probe], report: { run_id: run, judge_revision: 8 } });
  ui.serve(path => path.includes("/measurements?") ? { ...catalog, scan_in_progress: false, missing_ranges: [] } : reply(path));
  const serve = globalThis.fetch;
  const late = Promise.withResolvers();
  let signal;
  globalThis.fetch = async (path, options) => {
    if (String(path).includes(record.id)) {
      signal = options.signal;
      await late.promise;
    }
    return serve(path);
  };
  const { shell } = await ui.open({ view: "incident", run, key: incidentKey(probe) }, { polls: false });
  await ui.until(() => signal, () => "No probe read");
  await shell.show({ view: "ranks", run });
  late.resolve();
  await new Promise(setImmediate);
  assert.ok(signal.aborted);
});

tests["only the verified report supplies configured router thresholds and measured support"] = () => {
  const owner = { rank: 0, thresholds: { overload_threshold: .37, starve_ratio: .08, starve_window: 43 } };
  const imbalance = { ...incident, kind: "moe_imbalance", threshold: .52 };
  const text = model.modelHistory(imbalance, owner);
  assert.match(text, /base.*0\.37/i);
  assert.doesNotMatch(text, /0\.52/);
  assert.match(model.modelHistory({ ...incident, kind: "starved_experts" }, owner), /43.*0\.08/);
  assert.doesNotMatch(model.modelHistory(imbalance, { rank: 0, thresholds: { overload_threshold: "0.37" } }), /0\.37/);
};

tests["sensitive module and router names are withheld from findings, history and measurement selection"] = () => {
  for (const name of ["sample_id.9912345","stack.sampleId.41","blocks.path.shadow"]) {
    const layer = { ...probe, modules: [{ module: name }] };
    const imbalance = { ...incident, kind: "moe_imbalance", router: name };
    const starved = { ...incident, kind: "starved_experts", experts: [{ router: name, expert: 2, step: 20 }] };
    for (const item of [layer, imbalance, starved]) {
      assert.deepEqual(model.modelChoices(item), []);
      assert.ok(!JSON.stringify(model.modelDetail(item,run)).includes(name));
    }
    const history = model.modelHistory({ kind: "activation_drift" }, {
      kind_checks: { activation_drift: { modules_not_judged: [name,"blocks.0"] } },
      not_checked: [{ check: "layer_overflow", overflowed: { [name]: { step: 4, stats: ["std"] } } }]
    });
    assert.ok(!history.includes(name));
    assert.ok(history.includes("blocks.0"));
  }
};

tests["a missed attention probe leaves a module's measured probes eligible"] = () => {
  const entry = { modules_not_judged: ["blocks.0"], records: 9, records_needed: 4 };
  const text = model.modelHistory(probe, { kind_checks: { attention_uniform: entry } });
  assert.match(text, /not read at one probe or more.*blocks\.0/i);
  assert.doesNotMatch(text, /not judged/i);
};

tests["exact probe intervals distinguish whole descriptor counts from incomplete and omitted rows"] = () => {
  const choice = model.modelChoices(probe)[0];
  const descriptor = { ...record, count: 51 };
  const source = { ...catalog, items: [descriptor] };
  const p = page(descriptor,{ entropy_share: [.98,.99], max_logit: [1,3] });
  const reading = changes => model.modelProbe("run",choice,source,[{ ...p, ...changes }]);
  assert.equal(reading({}).coverage, "");
  for (const change of [{ complete: false }, { missing_ranges: [{ domain: "step", first: "20", last: "21" }] },
      { missing_omitted: 2 }, { omitted: null }, { omitted: 3 }, { projection_omitted: 1 },
      { items: [{ ...p.items[0], omitted: 2 }] }]) {
    const result = reading(change);
    assert.match(result.coverage, /partial/i);
    assert.equal(result.detail.tables[0].rows[0][2], .98);
  }
  assert.match(reading({ omitted: 3 }).coverage, /3/);
  assert.match(reading({ omitted: null }).coverage, /unknown/i);
  assert.match(reading({ projection_omitted: 1 }).coverage, /1/);
};

tests["the router reading qualifies scoring, omitted coverage and unavailable token entropy"] = () => {
  const [choice] = model.modelChoices({ ...incident, router: "gate", kind: "moe_imbalance" });
  const reading = model.modelRouter(choice, group, [{ ...page(router,[2,2]), omitted: 4 }], { first:20n, last:20n });
  assert.equal(reading.partial,true);
  assert.equal(reading.segment.window,null);
  assert.match(reading.note, /scoring unavailable/i);
  assert.match(reading.note, /token entropy unavailable/i);
};

tests["the reported outlier statistic keeps its ratio notation"] = () => {
  const item = displayIncident({ ...incident, kind: "activation_drift", modules: [{ module: "blocks.0", stat: "abs_max/std" }] });
  assert.equal(Object.fromEntries(model.modelDetail(item, run).facts).Statistic, "abs_max/std");
};

function moduleRun(ui, name) {
  const second = { ...record, id: "c".repeat(64), entity: "b" };
  const report = { run_id: name, judge_revision: 8 };
  const reply = runAnswers(name, { last: 27, attempt: 9, incidents: [probe], report });
  const state = { unavailable: false, endpoint: "", n: 0, report, second };
  const requests = ui.serve(path => {
    if (state.endpoint === "offline" && path.includes("/measurements?")) throw new Error("offline");
    if (state.endpoint && path.includes(state.endpoint)) return { status: 503, body: { error: { code: "busy" } } };
    if (path.includes("/measurements?")) return { ...catalog, items: state.unavailable ? [record] : [record, second],
      scan_in_progress: false, missing_ranges: [] };
    if (path.includes("/measurements/read?")) {
      const b = path.includes(second.id);
      return page(b ? second : record, { entropy_share: b ? [.87,.88] : [.97,.98] });
    }
    const body = reply(path);
    if (path.endsWith("/status")) body.run_state.reasons = ["refresh " + state.n];
    return body;
  });
  return { state, requests, route: { view: "incident", run: name, key: incidentKey(probe) } };
}

tests["an area return and live refresh restore the exact module, disclosures and focus without first-module substitution"] = onOpenPage(async ui => {
  const { state, route } = moduleRun(ui,"model-restore");
  const { main, shell } = await ui.open(route, { polls: false });
  const panel = () => main.querySelector(".model-detail");
  const picker = panel().querySelector("select");
  picker.selectedIndex = 2;
  picker.listeners.change[0]();
  await ui.until(() => panel().textContent.includes("0.87"), () => main.textContent);
  picker.focus();
  const fold = panel().querySelector("details");
  fold.open = false;
  fold.listeners.toggle[0]();
  await shell.show({ view: "ranks", run: route.run });
  await shell.show(route);
  await new Promise(setImmediate);
  assert.equal(panel().querySelector("select").selectedIndex, 2);
  assert.match(panel().textContent, /0\.87/);
  assert.equal(panel().querySelector("details").open, false);
  assert.equal(document.activeElement, panel().querySelector("select"));
  state.n++;
  state.unavailable = true;
  await shell.refresh();
  await new Promise(setImmediate);
  assert.doesNotMatch(panel().textContent, /0\.87|0\.97/);
  assert.match(panel().textContent, /unavailable|no matching/i);
});

tests["a transient model read retains only dated inactive evidence and retries on an unchanged summary"] = onOpenPage(async ui => {
  const { state, route } = moduleRun(ui,"model-retry");
  const { main, shell } = await ui.open(route, { polls: false });
  const panel = () => main.querySelector(".model-detail");
  await ui.until(() => panel().textContent.includes("0.97"), () => main.textContent);
  const held = ui.hold();
  for (const endpoint of ["/measurements/read?", "/report", "offline"]) {
    state.n++;
    state.endpoint = endpoint;
    await shell.refresh();
    await new Promise(setImmediate);
    assert.match(panel().textContent, /stale.*UTC/i);
    assert.match(panel().textContent, /0\.97/);
    assert.ok(panel().querySelector(".probe-detail").inert);
    assert.ok(held.waits());
    state.endpoint = "";
    await held.fire();
    await new Promise(setImmediate);
    assert.doesNotMatch(panel().textContent, /stale/i);
    assert.match(panel().textContent, /0\.97/);
    assert.ok(!panel().querySelector(".probe-detail").inert);
  }
  state.n++;
  state.report.judge_revision++;
  state.endpoint = "/measurements/read?";
  await shell.refresh();
  await new Promise(setImmediate);
  assert.doesNotMatch(panel()?.textContent ?? "", /0\.97/);
});

tests["a delayed panel read cannot hide the original support or activate stale values"] = onOpenPage(async ui => {
  const { route, state } = moduleRun(ui,"retained-model-support");
  const { main, shell } = await ui.open(route, { polls: false });
  const panel = () => main.querySelector(".model-detail");
  await ui.until(() => panel().textContent.includes("0.97"), () => main.textContent);
  const held = ui.hold();
  state.endpoint = "/measurements/read?";
  state.n++;
  await shell.refresh();
  await new Promise(setImmediate);
  assert.match(panel().textContent, /stale.*UTC.*Rank 0.*Attempt 9/i);
  assert.ok(held.waits());
  const picker = panel().querySelector("select");
  picker.selectedIndex = 2;
  picker.listeners.change[0]();
  await new Promise(setImmediate);
  assert.doesNotMatch(panel().textContent, /0\.97/);
  state.endpoint = "";
  await held.fire();
  await new Promise(setImmediate);
  assert.match(panel().textContent, /0\.87/);
});

tests["an unreadable field cannot establish full coverage of a recorded layer interval"] = () => {
  const choice = model.modelChoices({ ...probe, kind: "activation_drift" })[0];
  const std = { ...record, name: "std", family: "layer", kind: "scalar" };
  const zero = { ...std, id: "e".repeat(64), name: "zero_frac" };
  const result = model.modelProbe("run",choice,{ ...catalog, items:[std,zero] },[page(std,3.8),page(zero,"invalid")]);
  assert.match(result.coverage,/partial.*unreadable/i);
};

for (const [item, descriptor, reading, value] of [
  [probe, record, { entropy_share: [.97,.98] }, "0.97"],
  [{ ...incident, kind: "activation_spike", modules: [{ module: "a", stat: "std" }] },
    { ...record, family: "layer", name: "std", kind: "scalar" }, 42.75, "42.75"],
  [{ ...incident, kind: "moe_imbalance", router: "gate", diversity: .4 }, router, [23,77], "77%"],
]) {
  async function openObservation(ui) {
    const run = "generation-" + descriptor.family;
    const report = { run_id: run, judge_revision: 8, kind_checks: { [item.kind]: { value: "checked", records: 39, records_needed: 4 } } };
    const reply = runAnswers(run, { last: 27, attempt: 9, incidents: [item], report });
    const state = { generation: "a".repeat(32), source: descriptor, busy: false, n: 0 };
    ui.serve(path => {
      const { generation, source, busy, n } = state;
      if (path.includes("/measurements?"))
        return { ...catalog, generation, items: [source], scan_in_progress: false, missing_ranges: [] };
      if (path.includes("/measurements/read?")) {
        if (busy) return { status: 503, body: { error: { code: "busy" } } };
        const projection = { ...page(source, reading), generation };
        return path.includes("mode=tile") ? { ...projection, mode: "tile", expert_from: 0, expert_to: 2, total_experts: 2 } : projection;
      }
      const body = reply(path);
      if (path.endsWith("/status")) body.run_state.reasons = ["refresh " + n];
      return body;
    });
    const { main, shell } = await ui.open({ view: "incident", run, key: incidentKey(item) }, { polls: false });
    const text = () => main.querySelector(".model-detail").textContent;
    await ui.until(() => text().includes(value), () => main.textContent);
    return { text, shell, state };
  }

  tests[descriptor.family + " retires an earlier generation before a busy projection and recovers on retry"] = onOpenPage(async ui => {
    const { text, shell, state } = await openObservation(ui);
    const hold = ui.hold();
    for (const change of ["same", "generation", "source"]) {
      state.busy = true;
      state.n++;
      if (change === "generation") state.generation = "b".repeat(32);
      if (change === "source") state.source = { ...descriptor, id: "d".repeat(64) };
      await shell.refresh();
      await new Promise(setImmediate);
      assert.ok(hold.waits());
      assert.equal(text().includes(value), change === "same", text());
      assert.equal(/stale/i.test(text()), change === "same");
      state.busy = false;
      await hold.fire();
      await new Promise(setImmediate);
      assert.ok(text().includes(value), text());
      assert.doesNotMatch(text(), /stale/i);
    }
  });

  tests["a disputed report retires history and ignores late " + descriptor.family + " readings"] = onOpenPage(async ui => {
    const { text, shell, state } = await openObservation(ui);
    assert.match(text(), /39/);
    const serve = globalThis.fetch;
    const late = Promise.withResolvers();
    let signal;
    globalThis.fetch = async (path, options) => {
      if (String(path).includes("/measurements/read?")) {
        signal = options.signal;
        await late.promise;
      }
      return serve(path);
    };
    state.n++;
    await shell.refresh();
    await ui.until(() => signal, text);
    shell.shown().ctx.reportChanged();
    late.resolve();
    await new Promise(setImmediate);
    assert.ok(signal.aborted);
    assert.doesNotMatch(text(), /39/);
    assert.ok(!text().includes(value));
  });
}

tests["a discovery restart or changed source withdraws the prior observation before a busy continuation"] = onOpenPage(async ui => {
  const run = "probe-rescan";
  const reply = runAnswers(run, { last: 27, attempt: 9, incidents: [probe], report: { run_id: run, judge_revision: 8 } });
  let n = 0, change = "";
  ui.serve(path => {
    if (path.includes("/measurements?")) {
      if (change === "busy" || path.includes("page_token")) return { status: 503, body: { error: { code: "busy" } } };
      if (change === "restart") {
        change = "busy";
        return { status: 409, body: {} };
      }
      const current = { ...catalog, scan_in_progress: false, missing_ranges: [] };
      if (change === "scan") return { ...current, generation: "8".repeat(32), scan_complete: false,
        scan_in_progress: true, next_page_token: "scan", items: [] };
      if (change === "source") return { ...current, items: [{ ...record, id: "d".repeat(64) }], next_page_token: "more" };
      return current;
    }
    if (path.includes("/measurements/read?")) return page(record, { entropy_share: [.97,.98] });
    const body = reply(path);
    if (path.endsWith("/status")) body.run_state.reasons = ["refresh " + n];
    return body;
  });
  const { main, shell } = await ui.open({ view: "incident", run, key: incidentKey(probe) }, { polls: false });
  const text = () => main.querySelector(".model-detail").textContent;
  const hold = ui.hold();
  for (const stage of ["restart", "scan", "source"]) {
    await ui.until(() => text().includes("0.97"), () => main.textContent);
    change = stage;
    n++;
    await shell.refresh();
    await new Promise(setImmediate);
    assert.ok(hold.waits());
    assert.doesNotMatch(text(), /0\.97|stale/i, stage);
    change = "";
    await hold.fire();
  }
});
