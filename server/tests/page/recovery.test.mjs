import assert from "node:assert/strict";
import { recoveryReader } from "../../ui/js/recovery-data.js";
import { recoveryEvidence, recoverySelection } from "../../ui/js/logic/recovery.js";

const span = { rank: 0, attempt: "80", order: 0, order_state: "recorded", first_step: "0", last_step: "15", cutoff: null, scalar: false };
function source(entries, spans = [span]) {
  const descriptors = new Map();
  const pages = [];
  for (const [name, value, step = 9, { rank, attempt } = span, family = "measurement"] of entries) {
    const key = [rank, attempt, family, name].join("/");
    if (!descriptors.has(key)) {
      const descriptor = { name, rank, attempt, family, reader: "record", attachment: "training", status: "available",
        id: String(descriptors.size).padStart(64, "0"), kind: family === "measurement" ? "calls" : "summary",
        source: family === "measurement" ? "continuity" : "record", version: 1, count: 0, complete: true, omitted: 0 };
      const page = { generation: "a", rank, id: descriptor.id, descriptor, history: "historical", mode: "rows", resolution: "exact",
        status: "available", projection_omitted: 0, complete: true, items: [], next_page_token: null };
      descriptors.set(key, page);
      pages.push(page);
    }
    const page = descriptors.get(key);
    page.items.push({ attempt, step: String(step), ordinal: family === "measurement" ? String(page.items.length) : null,
      seq: null, displaced: false, status: "available", value, omitted: 0 });
    page.descriptor.count++;
  }
  return { run: "demo", generation: "a", pages, catalog: { generation: "a", spans, spans_omitted: 0, setup_state: "not_checked", setup: null,
    items: pages.map(p => p.descriptor), scan_complete: true, next_page_token: null, missing_ranges: [], missing_omitted: 0 } };
}
const save = (event_id, ordinal = event_id, after_step = 4) => ["save", [{ event_id, ordinal, group: 1,
  ...(after_step === null ? { before_first: true } : { after_step }) }]];
const receipt = (event_id, success = true) => ["receipt", [{ event_id, success }], 10];
const load = (event_id, parent_id, overrides = {}) => ["load", [{ event_id, ordinal: event_id, group: 1,
  after_step: 8, saved_after_step: 4, saved_before_first: false, remapped: false,
  ...(parent_id == null ? {} : { parent_id, parent_attempt: 80, parent_rank: 0 }), ...overrides }]];

// The calculation response is independently bound to one load and its named save.
function calculated(input, outcomes) {
  const find = name => input.pages.find(p => p.descriptor.name === name);
  const page = find("load"), event = page.items[0], id = event.value[0];
  const items = [];
  for (const [name, slot, result] of outcomes) {
    const samples = input.pages.filter(p => p.descriptor.name === name).flatMap(p => p.items)
      .filter(sample => sample.value[0].slot === slot);
    const saved = samples.find(v => v.value[0].event_id === id.parent_id);
    const loaded = samples.find(v => v.value[0].event_id === id.event_id && !v.value[0].post_load);
    const post = samples.find(v => v.value[0].event_id === id.event_id && v.value[0].post_load);
    items.push({ type: "recovery_component", kind: "derived", rank: page.rank, attempt: event.attempt, step: event.step,
      status: result === "unverified" ? "partial" : "available", reason: result === "unverified" ? "unverified" : null,
      value: { kind: "load", event_id: String(id.event_id), name, slot: String(slot), result,
        parent: { rank: id.parent_rank, attempt: String(id.parent_attempt), event_id: String(id.parent_id) },
        saved: saved.value[1], loaded: loaded.value[1], post: post.value[1],
        attached_steps: { saved: saved.step, loaded: loaded.step, post: post.step } } });
  }
  input.comparisons = { calculation: "recovery", history: "historical", generation: input.generation, items,
    status: "available", next_page_token: null, rank: null, attempt: null, reason: null, complete: true,
    missing_ranges: [], missing_omitted: 0 };
  return input;
}

export const tests = {
  "checkpoint history keeps pre-first and same-step saves in producer order across delayed receipts"() {
    const result = recoveryEvidence(source([save(2), save(1), save(0, 0, null), load(3, 1), load(4), receipt(2, false), receipt(1)]));
    const [first, a, b, restored, unknown] = result.rows;
    assert.deepEqual(result.rows.map(row => row.eventId), ["0", "1", "2", "3", "4"]);
    assert.equal(first.position, "Before first");
    assert.equal(first.receipt, "pending");
    assert.equal(a.receipt, "completed");
    assert.equal(b.receipt, "failed");
    assert.equal(restored.link, "confirmed");
    assert.equal(restored.parentKey, a.key);
    assert.equal(restored.savedPosition, "After step 4");
    assert.equal(restored.attached, "9");
    assert.equal(unknown.link, "unknown");
    assert.equal(unknown.parentKey, null);
  },
  async "checkpoint components require a compatible parent scope, explicit load and pre-consumption observation"() {
    const entries = [save(1), load(2, 1), receipt(1)];
    function observe(name, slot, saved, post, loaded = { loaded: true }) {
      const position = { slot, post_load: false };
      entries.push([name, [{ event_id: 1, ...position }, saved], 11],
        [name, [{ event_id: 2, ...position }, loaded]],
        [name, [{ event_id: 2, slot, post_load: true }, { ...saved, ...post }]]);
    }
    const common = { source_id: 5, boundary_id: 8, observed: true, before_use: true };
    const tensor = { ...common, name_id: 8, shape_id: 2, dtype_id: 4, shard_id: 1, algorithm_id: 4 };
    observe("model", 1, tensor, {});
    observe("trainable", 2, { ...tensor, fingerprint_id: 4 }, { fingerprint_id: 5 });
    observe("optimizer", 0, { ...tensor, fingerprint_id: 4, group_id: 1 }, { group_id: 2 });
    observe("rng", 1, { ...common, stream_id: 2, algorithm_id: 1, fingerprint_id: "9007199254740993" }, {});
    observe("cursor", 0, { ...common, dataset_id: 4, sampler_id: 3, epoch: 0, partition_id: 5, unit_id: 1, next_position: 42 }, {});
    observe("counter", 0, { ...common, name_id: 4, unit_id: 1, value: 0 }, {});
    observe("counter", 1, { ...common, name_id: 4, unit_id: 1, value: 18 }, { before_use: false });
    observe("rate", 1, { ...common, group_id: 0, value: 0.001 }, {}, { present: true });
    observe("loss_scale", 1, { ...common, value: 8192 }, { value: 4096 });
    observe("next_step", 0, { ...common, value: 5 }, { redacted: true, value: 123456 });
    observe("settings", 0, { ...common, name_id: 1, algorithm_id: 1, fingerprint_id: 4 }, {}, { refused: true });
    const input = source(entries);
    assert.equal(recoveryEvidence(input).rows[1].components[2].result, "unverified");
    calculated(input, [
      ["cursor", 0, "verified"], ["loss_scale", 1, "mismatch"], ["rng", 1, "verified"],
      ["counter", 0, "verified"], ["optimizer", 0, "incompatible"], ["trainable", 2, "mismatch"],
      ["next_step", 0, "unverified"], ["counter", 1, "unverified"], ["model", 1, "unverified"],
      ["rate", 1, "unverified"], ["settings", 0, "unverified"],
    ]);
    const generation = "a".repeat(32);
    const reader = recoveryReader("demo", async path => {
      const query = new URL(path, "http://localhost").searchParams;
      if (query.has("calculation")) {
        assert.equal(query.get("calculation"), "recovery");
        assert.equal(query.get("generation"), generation);
        return input.comparisons;
      }
      if (query.has("mode")) return { ...input.pages.find(p => p.id === query.get("id")), generation, missing_omitted: 0 };
      return { ...input.catalog, generation, run_id: "demo", scan_in_progress: false };
    });
    await assert.rejects(reader.load(), { status: 409 });
    input.comparisons.generation = generation;
    const result = recoveryEvidence(await reader.load());
    const other = input.comparisons.items[0].value;
    other.parent.rank = 100000;
    assert.equal(recoveryEvidence(await reader.load()).rows[1].components[2].result, "unverified");
    other.parent.rank = 2 ** 31;
    await assert.rejects(reader.load(), { status: 409 });
    other.parent.rank = 0;
    input.comparisons.generation = input.generation;
    const [, restored] = result.rows;
    assert.deepEqual(restored.components.map(v => [v.name, v.slot, v.result]), [
      ["counter", "0", "verified"], ["counter", "1", "unverified"], ["cursor", "0", "verified"],
      ["loss_scale", "1", "mismatch"], ["model", "1", "unverified"], ["next_step", "0", "unverified"],
      ["optimizer", "0", "incompatible"], ["rate", "1", "unverified"], ["rng", "1", "verified"],
      ["settings", "0", "unverified"], ["trainable", "2", "mismatch"],
    ]);
    assert.match(restored.components[2].post, /42/);
    assert.match(restored.components[9].loaded, /refused/i);
    assert.doesNotMatch(JSON.stringify(result), /123456/);
    const cursor = input.comparisons.items[0];
    cursor.value.result = "mismatch";
    assert.equal(recoveryEvidence(input).rows[1].components[2].result, "mismatch");
    cursor.value.parent.attempt = "12";
    assert.equal(recoveryEvidence(input).rows[1].components[2].result, "unverified");
  },
  "checkpoint eligibility follows rank pair remapping and exact event identity through repeated deliveries"() {
    const peer = { ...span, rank: 1, attempt: "11" };
    const saved = { observed: true, before_use: true, source_id: 1, boundary_id: 0, value: 5 };
    const observation = (event_id, post_load, value, owner) =>
      ["next_step", [{ event_id, slot: 0, post_load }, value], 11, owner];
    function replay(remapped, ...other) {
      return recoveryEvidence(calculated(source([save(1), receipt(1), observation(1, false, saved, span),
        [...load(2, 1, { group: 3, remapped }), 9, peer], observation(2, false, { loaded: true }, peer),
        observation(2, true, saved, peer), ...other], [span,peer]), [["next_step", 0, "verified"]]));
    }
    assert.equal(replay(false).rows[1].components[0].result, "unverified");
    assert.equal(replay(true, save(1)).rows[1].components[0].result, "verified");
    for (const conflict of [save(1, 1, 5), save(3, 1), receipt(1, false)]) {
      const result = replay(true, conflict);
      const loaded = result.rows.at(-1);
      assert.equal(loaded.link, "conflict");
      assert.equal(loaded.components[0].result, "unverified");
      assert.equal(result.complete, false);
    }
    const contested = replay(true, observation(1, false, { ...saved, value: 7 }, span));
    assert.equal(contested.rows[1].components[0].result, "unverified");
    assert.equal(contested.complete, false);
    const invalid = replay(true, ["receipt", [{ event_id: "1", success: true }]], receipt(7));
    assert.equal(invalid.complete, false);
    assert.ok(invalid.gaps.length >= 2);
  },
  "displaced checkpoint selection survives rank-local rollback without a numeric fallback or step substitution"() {
    const prior = { ...span, cutoff: "7" };
    const extra = { ...span, order: 1, attempt: "30", first_step: null, last_step: null, scalar: true };
    const later = { ...span, order: 2, attempt: "10", first_step: "7" };
    const input = source([[...save(1), 10, later], save(2), save(3), [...load(4), 9, later]], [later, prior, extra]);
    for (const page of input.pages) if (page.descriptor.attempt === "80") for (const item of page.items) item.displaced = true;
    const result = recoveryEvidence(input);
    assert.deepEqual(result.rows.map(r => r.eventId), ["2", "3", "1", "4"]);
    assert.deepEqual(result.spans.map(s => s.attempt), ["80", "30", "10"]);
    assert.equal(result.spans[0].displaced, true);
    assert.deepEqual(result.spans.map(s => s.band), [{from:0,to:1,rollback:7/16},undefined,{from:7/16,to:1}]);
    assert.match(result.spans[1].range, /scalar/i);
    assert.equal(result.rows[3].parentKey, null);
    assert.deepEqual(new Set(result.rows[3].candidates), new Set(result.rows.slice(0, 3).map(r => r.key)));
    const pin = result.rows[1].target;
    const selection = recoverySelection(result, { pin });
    assert.equal(selection.selected.eventId, "3");
    assert.equal(selection.selected.target.displaced, true);
    assert.equal(selection.previous.eventId, "2");
    assert.equal(selection.next.eventId, "1");
    const lost = recoverySelection(recoveryEvidence(source([save(2)])), { pin });
    assert.equal(lost.lost, true);
    assert.equal(lost.selected, null);
    const unordered = recoveryEvidence(source([save(2),receipt(2),load(4,2)], [{ ...prior, order_state: "read_error", order: null }]));
    assert.equal(unordered.spans[0].displaced, null);
    assert.equal(unordered.spans[0].band, undefined);
    assert.equal(unordered.rows[0].displaced, null);
    assert.equal(unordered.rows[1].link, "confirmed");
    assert.equal(unordered.complete, false);
  },
  "partial, withheld and foreign generation recovery pages cannot certify or replace a receipt"() {
    const input = () => source([save(1), receipt(1), load(2, 1)]);
    for (const damage of [
      v => { v.pages[1].generation = "b"; },
      v => { v.pages[1].items[0].attempt = "20"; },
      v => { v.pages[1].items[0].status = "unreadable"; },
      v => { v.pages[1].items[0].projection_omitted = true; },
      v => { v.pages[1].descriptor.attachment = "scalar"; },
      v => { v.pages[1].descriptor.version = 9; },
      v => { v.partial = true; },
    ]) {
      const data = input(); damage(data);
      const result = recoveryEvidence(data);
      assert.equal(result.complete, false);
      assert.notEqual(result.rows.at(-1).link, "confirmed");
    }
    const data = input();
    data.pages[0].items[0].omitted = 2;
    const unknown = recoveryEvidence(data);
    assert.equal(unknown.complete, false);
    assert.match(unknown.gaps.join(" "), /2/);
  },
  "legacy checkpoint positions and scoped counters preserve pre-first and additional saves without inferring a parent"() {
    const block = { save: { after_step: 7, after_load: true, counters: { global_step: 3 } },
      more_saves: [{ after_step: 0 }, { after_step: null }], load: { saved_after_step: 0, after_step: 7,
        components: { model: {}, optimizer: { step: 5 }, scaler: { scale: 8192 } },
        tensors: { model: 4, matched: 4, state: "compared" }, folder: "/private/local" },
      optimizer: { entries_before: 4, entries_after: 4, step_after: 6 } };
    const result = recoveryEvidence(source([["checkpoint", block, 7, span, "training"]]));
    assert.deepEqual(result.rows.map(r => r.kind), ["save", "save", "load", "save"]);
    const [first, zero, loaded, last] = result.rows;
    assert.equal(first.position, "Before first");
    assert.equal(zero.position, "After step 0");
    assert.equal(last.position, "After step 7");
    assert.equal(loaded.savedPosition, "After step 0");
    assert.equal(loaded.link, "unknown");
    assert.equal(loaded.parentKey, null);
    assert.equal(loaded.components.find(c => c.name === "model").result, "unverified");
    assert.ok(loaded.details.some(([name, value]) => /step after/i.test(name) && value === "6"));
    assert.equal(new Set(result.rows.map(r => r.key)).size, 4);
    assert.doesNotMatch(JSON.stringify(result), /private/);
  },
  "legacy load precedes an immediate after-load save and resume selection distinguishes missing and invalid"() {
    const carrier = (step, value) => ["checkpoint", value, step, span, "training"];
    const adjacent = source([carrier(3, { save: { after_step: 3, after_load: true } }),
      carrier(4, { load: { saved_after_step: "invalid", tensors: { refused: "short_file" } } }),
      ["resume_position", { next_step: 0, source: "trainer", trainer_next_step: 0 }, 0, span, "training"]]);
    adjacent.pages[0].items[0].training_index = "2";
    adjacent.pages[0].items[1].training_index = "3";
    const result = recoveryEvidence(adjacent);
    assert.deepEqual(result.rows.map(r => r.kind), ["load", "save"]);
    assert.equal(result.rows[0].savedPosition, "Invalid position");
    assert.ok(result.rows[0].details.some(([name, value]) => /refused/i.test(name) && value === "short_file"));
    assert.match(result.spans[0].resume, /0/);
    assert.equal(result.spans[0].resumeStep, "0");
    assert.equal(result.spans[0].band.resume, 0);
    const broken = source([["resume_position", {}, 0, span, "training"]]);
    broken.pages[0].items[0].status = "unreadable";
    assert.match(recoveryEvidence(broken).spans[0].resume, /invalid/i);
    assert.equal(recoveryEvidence(source([])).spans[0].resume, "Not recorded");
    assert.equal(result.complete, false);
  },
  "recovery replays exact large values and reports observed gaps without adding scalar evidence"() {
    const id = "9007199254740993";
    const input = source([save(id, 0), receipt(id), load(2, id), ["rate", [{ event_id: id, slot: 1, post_load: false },
      { source_id: 1, boundary_id: 1, group_id: 1, observed: true, before_use: true, value: "9007199254740992" }]],
      ["rate", [{ event_id: 2, slot: 1, post_load: false }, { loaded: true }]],
      ["rate", [{ event_id: 2, slot: 1, post_load: true },
        { source_id: 1, boundary_id: 1, group_id: 1, observed: true, before_use: true, value: 9007199254740992.0 }]]]);
    const samples = input.pages.find(p => p.descriptor.name === "rate").items;
    const repeated = structuredClone(samples[0]);
    repeated.value[1].value = 9007199254740992.0;
    samples.push(repeated);
    const result = recoveryEvidence(calculated(input, [["rate", 1, "verified"]]));
    assert.equal(result.rows[0].eventId, id);
    assert.equal(result.rows[1].components[0].result, "verified");
    const empty = { ...input.pages[0], complete: false, next_page_token: "next", items: [] };
    input.pages[0].request_token = "next";
    input.pages.unshift(empty);
    assert.equal(recoveryEvidence(input).complete, true);
    repeated.value[1].value = id;
    assert.equal(recoveryEvidence(input).rows[1].components[0].result, "unverified");
    const incomplete = source([save(0), receipt(0), load(1,0)]);
    incomplete.pages[1].projection_omitted = 1;
    incomplete.pages[1].complete = false;
    const partial = recoveryEvidence(incomplete);
    assert.equal(partial.complete, false);
    assert.notEqual(partial.rows[1].link, "confirmed");
  },
  "missing position, conflicting parent, group changes and gaps retain independent outcomes"() {
    const observations = [
      ["next_step", [{ event_id: 1, slot: 0, post_load: false }, { source_id: 1, boundary_id: 0, observed: true, before_use: true, value: 0 }]],
      ["next_step", [{ event_id: 2, slot: 0, post_load: false }, { loaded: true }]],
      ["next_step", [{ event_id: 2, slot: 0, post_load: true }, { source_id: 1, boundary_id: 0, observed: true, before_use: true, value: 0 }]],
    ];
    for (const [remapped,expected] of [[true, "verified"],[false,"unverified"]]) {
      const input = source([save(1), receipt(1), load(2,1,{ group: 2, remapped }), ...observations]);
      input.catalog.scan_complete = false;
      input.catalog.missing_ranges = [{ domain: "attempts", rank: 0, reason: "unreadable" }];
      input.catalog.spans = [{ ...span, order: null, order_state: "read_error" }];
      const result = recoveryEvidence(calculated(input, [["next_step", 0, "verified"]]));
      assert.equal(result.complete, false);
      assert.equal(result.rows[1].components[0].result, expected);
    }
    const ordinary = source([save(1), receipt(1), load(2, 1, { saved_after_step: 9 }), load(3, 7), load(4)]);
    delete ordinary.pages[2].items[2].value[0].saved_after_step;
    const result = recoveryEvidence(ordinary);
    assert.deepEqual(result.rows.map(r => r.link), ["", "conflict", "missing", "unknown"]);
    assert.equal(result.rows[3].savedPosition, "Unknown");
    const wrong = { ...result.rows[0].target, rank: 3 };
    assert.equal(recoverySelection(result, { pin: wrong }).selected, null);
  },
  "a delayed counter belongs only to its earlier same-step save and unverified slots stay independent"() {
    const counter = (event_id, value, post_load = false) => ["counter", [{ event_id, slot: 0, post_load },
      { name_id: 7, unit_id: 1, source_id: 0, boundary_id: 1, value, observed: true, before_use: true }], 13];
    const input = source([save(1), save(2), receipt(1), receipt(2), counter(2, 5), load(3, 1), counter(1, 0),
      ["counter", [{ event_id: 3, post_load: false, slot: 0 }, { loaded: true }]], counter(3, 0, true)]);
    const output = recoveryEvidence(calculated(input, [["counter", 0, "verified"]]));
    assert.equal(output.rows[2].components[0].result, "verified");
    assert.match(output.rows[2].components[0].saved, /value 0/);
    assert.match(output.rows[1].components[0].saved, /value 5/);
    assert.ok(output.rows[2].components[0].details.some(([label,text]) => /attached/i.test(label) && /13/.test(text)));
  },
};

tests["only an actual training predecessor can move a legacy save behind a sparse load"] = () => {
  for (const [step, index, kinds] of [
    [7, "9007199254740994", ["save", "load", "save", "save"]],
    [4, "9007199254740995", ["save", "save", "save", "load"]],
    [4, null, ["save", "save", "save", "load"]],
  ]) {
    const input = source([
      ["checkpoint", { more_saves: [{ after_step: 3 }, { after_step: 3, after_load: true }],
        save: { after_step: 3, after_load: true } }, 3, span, "training"],
      ["checkpoint", { load: { saved_after_step: 1 } }, step, span, "training"],
    ]);
    const [prior, next] = input.pages[0].items;
    prior.training_index = "9007199254740993";
    next.training_index = index;
    const result = recoveryEvidence(input);
    assert.deepEqual(result.rows.map(r => r.kind), kinds);
    assert.equal(result.rows.find(r => r.kind === "load").attached, String(step));
    assert.equal(result.rows.find(r => r.kind === "load").savedPosition, "After step 1");
    assert.equal(result.rows.at(-1).attached, index === "9007199254740994" ? "3" : "4");
    const pin = result.rows.find(r => r.kind === "load").target;
    input.catalog.generation = input.pages[0].generation = input.generation = "b";
    next.training_index = "9007199254740996";
    assert.equal(recoverySelection(recoveryEvidence(input), { pin }).lost, true);
  }
};

tests["a noncheckpoint measurement sharing the continuity source cannot change a verified historical selection"] = () => {
  const input = source([save(1),receipt(1),load(2,1),["score",0]]);
  input.catalog.run_id = input.run;
  input.pages.at(-1).descriptor.kind = "scalar";
  const result = recoveryEvidence(input);
  assert.equal(result.rows[1].link, "confirmed");
  assert.equal(result.complete, true);
  input.catalog.run_id = "other";
  const foreign = recoveryEvidence(input);
  assert.deepEqual(foreign.rows, []);
  assert.equal(foreign.setup.manifest, null);
};

tests["legacy predecessor order follows training indexes across reversed part names and page boundaries"] = () => {
  for (const gap of [0,1]) {
    const input = source([
      ["checkpoint", { load: { saved_after_step: 1 } }, 100000000, span, "training"],
      ["checkpoint", { save: { after_step: 99999999, after_load: true } }, 99999999, span, "training"],
    ]);
    const page = input.pages[0];
    const prior = page.items.pop();
    prior.training_index = "9";
    page.items[0].training_index = String(10 + gap);
    page.next_page_token = "next";
    input.pages.push({ ...page, items: [prior], request_token: "next", next_page_token: null });
    const result = recoveryEvidence(input);
    assert.equal(result.complete, true);
    assert.deepEqual(result.rows.map(r => r.kind), gap ? ["save", "load"] : ["load", "save"]);
    assert.equal(result.rows.find(r => r.kind === "save").attached, "99999999");
  }
};

tests["same-step legacy carriers keep their own marked saves and exact pin through reversed reads and gaps"] = () => {
  const input = source([
    ["checkpoint", { more_saves: [{ after_step: 3 }, { after_step: 3, after_load: true }],
      save: { after_step: 3, after_load: true, counters: { step: 15 } } }, 3, span, "training"],
    ["checkpoint", { load: { saved_after_step: 1 }, save: { after_step: 3, counters: { step: 16 } } }, 3, span, "training"],
  ]);
  const [a,b] = input.pages[0].items;
  a.training_index = "9007199254740992";
  b.training_index = "9007199254740993";
  const result = recoveryEvidence(input);
  assert.deepEqual(result.rows.map(r => r.kind), ["save","load","save","save","save"]);
  assert.equal(new Set(result.rows.map(r => r.key)).size, 5);
  assert.equal(new Set(result.rows.map(r => r.eventId)).size, 5);
  const pin = result.rows[4].target;
  assert.equal(recoverySelection(result, { pin }).selected, result.rows[4]);
  assert.equal(recoverySelection(result, { pin }).previous, result.rows[3]);
  const page = input.pages[0];
  const replay = recoveryEvidence({ ...input, pages: [
    { ...page, items: [b], next_page_token: "next" },
    { ...page, items: [a], request_token: "next" },
  ] });
  assert.deepEqual(replay.rows.map(r => r.key), result.rows.map(r => r.key));
  assert.ok(recoverySelection(replay, { pin }).selected.details.some(([,v]) => v === "16"));
  b.training_index = "9007199254740994";
  const gap = recoveryEvidence(input);
  assert.equal(recoverySelection(gap, { pin }).lost, true);
  assert.deepEqual(gap.rows.map(r => r.kind), ["save","save","save","load","save"]);
  for (const index of ["2", null, undefined, "01", "18446744073709551616"]) {
    a.training_index = b.training_index = index;
    const conflict = recoveryEvidence(input);
    assert.equal(conflict.complete, false);
    assert.equal(conflict.rows.length, 0);
    assert.equal(recoverySelection(conflict, { pin }).lost, true);
  }
  input.pages[0].items = [a];
  a.training_index = null;
  const unknown = recoveryEvidence(input);
  assert.equal(unknown.complete, false);
  assert.equal(unknown.rows.length, 3);
  const partial = recoveryEvidence({ ...input, incompleteIds: [input.pages[0].id] });
  assert.equal(partial.complete, false);
  assert.deepEqual(partial.rows, []);
  input.catalog.generation = input.pages[0].generation = input.generation = "later";
  assert.equal(recoverySelection(recoveryEvidence(input), { pin: unknown.rows[2].target }).lost, true);
};

tests["a new generation cannot reuse a legacy pin when a restored prefix or replacement occupies its old index"] = () => {
  const carrier = epoch => ["checkpoint", { save: { after_step: 3, counters: { epoch } } }, 3, span, "training"];
  const input = source([carrier(61), carrier(62), save(9)]);
  const [first, second] = input.pages[0].items;
  first.training_index = "0";
  second.training_index = "1";
  const original = recoveryEvidence(input);
  const pin = original.rows.at(-1).target;
  const explicit = original.rows.find(r => r.eventId === "9").target;
  input.catalog.generation = input.generation = "new";
  for (const page of input.pages) page.generation = input.generation;
  for (const prefix of [true, false]) {
    first.training_index = prefix ? "1" : "0";
    second.training_index = prefix ? "2" : "1";
    second.value.save.counters.epoch = prefix ? 62 : 63;
    const refreshed = recoveryEvidence(input);
    const occupant = refreshed.rows.find(r => r.eventId === original.rows.at(-1).eventId);
    assert.ok(occupant.details.some(([,v]) => v === (prefix ? "61" : "63")));
    assert.equal(recoverySelection(refreshed, { pin }).lost, true);
    assert.equal(recoverySelection(refreshed, { pin: explicit }).selected.eventId, "9");
    assert.equal(recoverySelection(refreshed, { pin: occupant.target }).selected, occupant);
  }
};
