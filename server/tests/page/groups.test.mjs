import assert from "node:assert/strict";
import { onOpenPage, runAnswers } from "./open-page.mjs";
import { openRoute } from "../../ui/js/dom.js";
import * as L from "../../ui/js/logic.js";

import { installFakeDom, element } from "./fake-dom.mjs";

installFakeDom();
const run = await import("../../ui/js/views/run.js");
const detail = await import("../../ui/js/views/incident.js");

const batch = {
  rank: 0, attempt: 101, step: 10, step_skipped: false, microbatches: 4, train_batches: 4,
  batch_hash: "v2:f68fa927b529f60f", incomplete: ["references_partial"],
  references: [{ mb: 0, ref: { indices: [40] } }, { mb: 2, ref: { indices: [42] } }],
};

function finding(kind, changes = {}) {
  const own = { ...batch, ...changes };
  return { kind, class: L.KIND_CLASS[kind], step: own.step, rank: own.rank, batch: own };
}

const activation = finding("activation_spike");
const gradient = finding("grad_spike");
const update = finding("update_spike");
const loss = finding("non_finite");

function rows(...items) {
  return L.incidentRows("run", L.mergeIncidents(items));
}

function draw(target, items, entry = {}, stale = null) {
  const status = { ranks: [{ rank: 0, attempt: 101, state: "finished", last_step: 12, ...entry }] };
  const ranks = L.joinRanks([{ rank: 0, attempt: 101, last_step: 12, report: { attempt: 101, last_step: 12, threshold_group: 0 } },
    { rank: 1, last_step: null, report: null }], status);
  run.draw(target, { runId: "run", summary: { state: "finished", ranks }, status, ranks, reports: [],
    incidents: L.mergeIncidents(items), first: 0, last: 12, judged: -1, hasJudge: true }, { view: "run", run: "run" }, stale);
}

export const tests = {
  "history restores a group and focused member after its lead and position change": onOpenPage(async (page) => {
    const id = "revisit-group";
    const incidents = [gradient, activation];
    page.serve(runAnswers(id, { state: "finished", attempt: 101, last: 12, incidents }));
    const route = { view: "run", run: id };
    const { main, shell } = await page.open(route, { polls: false });
    const related = main.querySelector("details.related");
    related.open = true;
    const member = related.querySelector("a");
    member.focus();
    const href = member.getAttribute("href");
    await shell.show({ view: "data", run: id });
    incidents.push(loss, ...Array.from({ length: 12 }, (_, step) => ({ kind: "hardware_errors", step, rank: 0 })));
    await shell.show(route);
    assert.ok(main.querySelector("details.related")?.open);
    assert.equal(document.activeElement.getAttribute("href"), href);
  }),

  "projected areas cannot hide evidence that defeats a batch group"() {
    const repeated = { rank: 0, kind: "repeated_steps", step: 10, steps: [10], repeated: 1 };
    const conflict = finding("activation_spike", { batch_hash: null });
    for (const view of ["model", "curves", "data"]) {
      for (const other of [repeated, conflict]) {
        const incidents = L.mergeIncidents([gradient, update, other]);
        const target = element("div");
        const summary = { state: "finished", ranks: [] };
        run.draw(target, { runId: "area", summary, ranks: [], reports: [], incidents, first: 0, last: 12, judged: -1 },
          { view, run: "area" }, null);
        assert.ok(!target.querySelector(".related"));
        const shown = Array.from(target.querySelectorAll(".incident-row"), (a) => openRoute(a.getAttribute("href")).key);
        assert.deepEqual(shown, L.areaEvidence(view, { incidents }).incidents.map(L.incidentKey));
        assert.equal(target.querySelector(".all-incidents").getAttribute("href"), "#/runs/area/incidents");
      }
    }
  },

  "grouped run text stays text"() {
    const target = element("div");
    const hostile = '<img src=x onerror="bad()"><script>bad()</script>';
    const fields = { references: [{ mb: 0, ref: { ids: [hostile] } }] };
    const a = { ...finding("activation_spike", fields), sentence: hostile };
    const g = { ...finding("grad_spike", fields), parameter: hostile };
    draw(target, [a, g]);
    const group = target.querySelector(".rows details");
    group.open = true;
    assert.ok(target.querySelector(".incident-row").textContent.includes(hostile));
    assert.ok(group.textContent.includes(hostile));
    const panel = detail.fieldsPart(g, []);
    assert.ok(panel.querySelector(".fields").textContent.includes("<img src=x"));
    for (const node of [target, panel]) {
      for (const tag of ["img", "script", "[onerror]"]) assert.equal(node.querySelectorAll(tag).length, 0);
    }
    assert.equal(group.querySelectorAll("a").length, 1);
    const href = group.querySelector("a").getAttribute("href");
    assert.ok(!decodeURIComponent(href).includes(hostile));
    assert.ok(Array.from(target.querySelectorAll(".ribbon a")).some((a) => a.getAttribute("href") === href));
    assert.equal(openRoute(href).key, L.incidentKey(g));
    assert.equal(openRoute(href.replace("/run/", "/other/")).view, "unavailable");
  },

  "a collapsed group keeps partial evidence and stopped and missing ranks visible"() {
    const target = element("div");
    draw(target, [activation, gradient]);
    assert.match(target.querySelector(".verdict").textContent, /no current report .*rank 1/);
    const stopped = { state: "capture_stopped", capture_stopped: { step: 12, reason: "sink_error" } };
    draw(target, [activation, gradient], stopped);
    assert.ok(!target.querySelector(".rows details").open);
    const lead = target.querySelector(".incident-row").textContent;
    assert.match(lead, /attempt 101.*2 of 4.*references_partial.*capture stopped.*step 12.*sink_error.*unknown/);
    assert.doesNotMatch(target.textContent, /up to date|Every stored step judged|Judged, nothing fired/);
    assert.match(target.textContent, /rank 1/i);
  },

  "replay and refresh preserve the same members and disclosure"() {
    const target = element("div");
    const disclosure = () => target.querySelector(".rows details");
    draw(target, [gradient, activation]);
    disclosure().open = true;
    draw(target, [activation, gradient, loss]);
    assert.equal(disclosure().open, true);
    assert.equal(target.querySelector(".incident-row").getAttribute("href"), "#/runs/run/incidents/rank0%3Anon_finite%3A10~attempt%3D101");
    assert.equal(target.querySelectorAll(".incident-row").length, 3);
    draw(target, [loss, activation, gradient], {}, { lastGood: Date.now() - 5000 });
    assert.equal(disclosure().open, true);
    assert.match(target.textContent, /last known/i);
    const earlier = Array.from({ length: 10 }, (_, step) => ({ rank: 1, step, kind: "hardware_errors" }));
    draw(target, [...earlier, loss, activation, gradient]);
    assert.ok(disclosure()?.open);
    draw(target, [gradient, activation, finding("update_spike", { batch_hash: null })]);
    assert.equal(disclosure(), null);
    draw(target, [gradient, activation]);
    assert.ok(!disclosure().open);
    disclosure().open = true;
    draw(target, [finding("grad_spike", { attempt: 77 }), finding("activation_spike", { attempt: 77 })]);
    assert.ok(!disclosure().open);
  },

  "each grouped finding opens its original record"() {
    const target = element("div");
    const items = [loss, activation, update, gradient];
    draw(target, items);
    const group = target.querySelector(".rows details");
    assert.ok(group && !group.open);
    assert.match(group.querySelector("summary").textContent, /4 findings/);
    assert.equal(target.querySelector("h2 .count").textContent, "4");
    const expected = ["non_finite", "activation_spike", "update_spike", "grad_spike"];
    for (const open of [true, false, true]) {
      group.open = open;
      const links = Array.from(target.querySelectorAll(".incident-row"));
      assert.equal(links.length, 4);
      assert.equal(group.querySelectorAll(".incident-row").length, 3);
      assert.equal(target.querySelector("h2 .count").textContent, "4");
      for (const [i, link] of links.entries()) {
        const route = openRoute(link.getAttribute("href"));
        assert.equal(route.key, "rank0:" + expected[i] + ":10~attempt=101");
        const item = items[L.findIncident(items, route.key)];
        const { references, ...coverage } = items[i].batch;
        assert.deepEqual(JSON.parse(detail.fieldsPart(item, []).querySelector(".raw pre").textContent), { ...items[i], batch: coverage });
      }
    }
    const many = Array.from({ length: 11 }, (_, step) => ({ step: step < 9 ? step : step + 2, rank: 0, kind: "hardware_errors" }));
    draw(target, [...many, activation, gradient]);
    assert.equal(target.querySelectorAll(".incident-row").length, 11);
    const more = target.querySelector(".more");
    assert.equal(more.textContent, "Show 2 more");
    more.listeners.click[0]();
    assert.equal(target.querySelectorAll(".incident-row").length, 13);
  },

  "late findings keep the affected update and the most severe lead"() {
    const delayed = { ...gradient, confirmed_step: 12, spike_steps: [11, 12] };
    const later = finding("update_spike", { step: 12 });
    const before = rows(delayed, activation, later);
    assert.deepEqual(before.map((r) => r.members), [[activation, delayed], [later]]);
    const tied = rows(update, activation, delayed);
    assert.deepEqual(tied[0].members, [activation, update, delayed]);
    const snapshot = [update, delayed, loss, activation];
    const original = structuredClone(snapshot);
    const final = L.incidentRows("run", snapshot);
    assert.deepEqual(final[0].members, [loss, activation, update, delayed]);
    assert.equal(final[0].key, before[0].key);
    assert.deepEqual(L.incidentRows("run", snapshot.slice().reverse()), final);
    assert.deepEqual(snapshot, original);
    assert.deepEqual(rows(update, activation, delayed, loss), final);
  },

  "a rollback and a peer retain separate incident links"() {
    const earlier = rows(activation, gradient)[0];
    for (const change of [{ attempt: 77 }, { rank: 1 }, { step: 11 }]) {
      const a = finding("activation_spike", change);
      const g = finding("grad_spike", change);
      assert.equal(rows(activation, g).length, 2);
      const pairs = rows(activation, gradient, a, g);
      assert.equal(pairs.length, 2);
      assert.notEqual(pairs[0].key, pairs[1].key);
      assert.notEqual(earlier.key, rows(a, g)[0].key);
      assert.equal(L.findIncident([a, g], L.incidentKey(activation)), -1);
    }
    assert.notEqual(earlier.key, L.incidentRows("other", [activation, gradient])[0].key);
    const missing = { ...gradient, batch: undefined };
    assert.equal(rows(activation, update, missing).length, 2);
    const malformed = { rank: 0, kind: "repeated_steps", step: 10, steps: ["10"], repeated: 1 };
    assert.equal(rows(activation, gradient, malformed).length, 3);
    const here = { ...malformed, steps: [10] };
    const elsewhere = { ...malformed, step: 12, steps: [12] };
    assert.equal(rows(activation, gradient, here, elsewhere).length, 4);
    assert.equal(rows(activation, gradient, elsewhere, here).length, 4);
  },

  "only a shared update and full batch hash group findings"() {
    assert.deepEqual(rows(), []);
    assert.deepEqual(rows(gradient), [{ key: null, members: [gradient], label: null }]);
    const pair = rows(gradient, activation);
    assert.equal(pair.length, 1);
    assert.deepEqual(pair[0].members, [activation, gradient]);
    assert.match(pair[0].label, /2 findings.*batch hash.*[Cc]ause unknown/);
    const noRefs = { references: [], incomplete: ["references_unavailable"] };
    for (const fields of [noRefs, { ...noRefs, incomplete: ["references_unavailable", "references_limited"] },
      { step_skipped: null }, { step_skipped: true }]) {
      assert.equal(rows(finding("activation_spike", fields), finding("non_finite", fields)).length, 1);
    }
    for (const hash of ["f68fa927b529f60f", "v3:f68fa927b529f60f"]) {
      assert.equal(rows(finding("activation_spike", { batch_hash: hash }), finding("grad_spike", { batch_hash: hash })).length, 1, hash);
    }
    assert.equal(rows(activation, finding("grad_spike", { batch_hash: "v2:F68FA927B529F60F" })).length, 2);
    const original = { references: [{ mb: 0, ref: { indices: [40], shard: "x" } }] };
    const reordered = { references: [{ ref: { shard: "x", indices: [40] }, mb: 0 }] };
    assert.equal(rows(finding("activation_spike", original), finding("grad_spike", reordered)).length, 1);
    const bounded = { references: [{ mb: 0, ref: { ids: ["x".repeat(128)] } }] };
    const limited = { ...bounded, incomplete: ["references_partial", "references_limited"] };
    assert.equal(rows(finding("activation_spike", limited), finding("grad_spike", limited)).length, 1);
    for (const fields of [
      bounded, { batch_hash: null }, { batch_hash: "v9:f68fa927b529f60f" }, { batch_hash: "v2:f68fa927b529f60" },
      { batch_hash: "f68fa927" }, { batch_hash: "V2:f68fa927b529f60f" }, { batch_hash: "v2:f68fa927b529f60f0" }, { microbatches: null },
      { train_batches: 2, references: batch.references.slice(0, 1), incomplete: ["count_mismatch", "references_partial"] },
      { incomplete: ["phase_unknown"] }, { incomplete: [] }, { references: [batch.references[0], batch.references[0]] },
      { references: [{ mb: 0, ref: { indices: [2 ** 53] } }] }, { attempt: -1 }, { step: 2 ** 53 },
      { references: [{ mb: 0, ref: { ids: ["x"], ids_truncated: 4 } }] },
    ]) {
      assert.equal(rows(finding("activation_spike", fields), finding("grad_spike", fields)).length, 2, JSON.stringify(fields));
    }
    for (const conflict of [
      finding("update_spike", { batch_hash: "v3:f68fa927b529f60f" }), finding("update_spike", { step_skipped: true }),
      finding("update_spike", { references: batch.references.slice(0, 1) }), { ...update, attempt: 77 },
      { ...update, class: "observation" }, { ...update, severity: "critical" }, { ...update, step_skipped: true },
      { ...update, batch: { ...batch, rank: 1 } }, gradient,
      { rank: 0, kind: "repeated_steps", step: 10, steps: [10], repeated: 1 },
      { rank: 0, kind: "repeated_steps", step: 1, steps: [1], repeated: 25 },
    ]) {
      assert.equal(rows(activation, gradient, conflict).length, 3, JSON.stringify(conflict));
    }
    assert.equal(rows(activation, finding("hardware_errors"), finding("grad_spike", { step: 11 })).length, 3);
    assert.equal(rows(activation, { ...gradient, batch: undefined }).length, 2);
    const named = { ...gradient, parameter: "9:z" };
    const collision = { rank: 0, kind: "grad_spike:10", step: 9, parameter: "z~attempt=101" };
    assert.equal(L.incidentKey(named), L.incidentKey(collision));
    assert.equal(rows(collision, activation, named).length, 3);
  },
};
