import assert from "node:assert/strict";
import { openRoute } from "../../ui/js/dom.js";
import * as L from "../../ui/js/logic.js";

import { installFakeDom, element } from "./fake-dom.mjs";
import { onOpenPage, runAnswers } from "./open-page.mjs";

installFakeDom();
const run = await import("../../ui/js/views/run.js");

// Every expected value below is read off what the case plants: the run, rank 0, step 12,480 and the attempt each finding names.
const STEP = 12480;
const batch = (attempt, step = STEP) => ({
  rank: 0, attempt, step, step_skipped: false, microbatches: 4, train_batches: 4,
  batch_hash: "v2:f68fa927b529f60f", incomplete: ["references_partial"],
  references: [{ mb: 0, ref: { indices: [40] } }, { mb: 2, ref: { indices: [42] } }],
});
// As a judge's report gives a batch finding now: its batch's attempt, and the same attempt beside it.
const spike = (kind, attempt, step = STEP) => ({ kind, class: L.KIND_CLASS[kind], rank: 0, step, attempt, batch: batch(attempt, step) });
const plan = (attempt) => ({ kind: "batch_plan_mismatch", class: L.KIND_CLASS.batch_plan_mismatch, rank: 0, step: STEP, attempt,
  category: "total_updates", planned: 100, observed: 90, reason: "the plan" });
const packed = (attempt) => ({ kind: "packed_position_mismatch", class: L.KIND_CLASS.packed_position_mismatch, rank: 0, step: STEP,
  attempt, train_mb: 0, reason: "positions restart" });
// A kind whose record names no attempt, as a judge's report gives it now, with the attempt that holds its step.
const judged = (attempt) => ({ kind: "stalled_weights", class: L.KIND_CLASS.stalled_weights, rank: 0, step: STEP, parameters: ["w"], attempt });
const silent = (rank, attempt) => ({ rank, attempt, last_step: STEP, state: "silent" });
const stall = (...ranks) => ({ kind: "job_stalled", step: STEP, assessment: "suspected_hang", ranks });

function opened(list, key) {
  const at = L.findIncident(list, key);
  return at < 0 ? null : list[at];
}

function links(target) {
  return Array.from(target.querySelectorAll(".incident-row"), (link) => openRoute(link.getAttribute("href")).key);
}

// Each drawn link, with the record it opens in `list` and what its own row shows: the sentence and the place.
function rowsOpen(target, list) {
  return Array.from(target.querySelectorAll(".incident-row"), (row) => {
    const record = opened(list, openRoute(row.getAttribute("href")).key);
    const where = record && L.locate(record);
    return { record, shows: [row.querySelector(".sentence").textContent, row.querySelector(".where").textContent],
      opens: record && [L.incidentSentence(record), where ? L.locationText(where) : ""] };
  });
}

function draw(target, items) {
  const status = { ranks: [{ rank: 0, attempt: 2, state: "finished", last_step: STEP + 10 }] };
  const ranks = L.joinRanks([{ rank: 0, attempt: 2, last_step: STEP + 10, report: { attempt: 2, last_step: STEP + 10 } }], status);
  run.draw(target, { runId: "run", summary: { state: "finished", ranks }, status, ranks, reports: [],
    incidents: L.mergeIncidents(items), first: 0, last: STEP + 10, judged: -1, hasJudge: true }, { view: "run", run: "run" }, null);
}

export const tests = {
  "duplicate exact finding addresses cannot select either record by order"() {
    const a = spike("grad_spike", 1);
    const b = { ...a, spike_steps: [STEP, STEP + 2] };
    const key = L.incidentKey(a);
    for (const list of [[a, b], [b, a]]) {
      assert.equal(opened(list, key), null);
      assert.equal(L.unopenedAddress(list, key).reason, "ambiguous");
    }
  },
  "a held address keeps its resolved attempt and clock after another finding and a rollback": onOpenPage(async (page) => {
    for (const legacy of [true, false]) {
      const run = "held-" + legacy;
      const item = (attempt) => ({ rank: 0, step: 1, kind: "hardware_errors", attempt, xid: [79] });
      const other = { ...item(1), step: 2 };
      let first = item(1);
      page.serve((path) => runAnswers(run, { incidents: [first, other], attempt: first.attempt })(path));
      const route = { view: "incident", run, key: legacy ? L.incidentKey({ ...first, attempt: undefined }) : L.incidentKey(first) };
      const { main, shell } = await page.open(route, { polls: false });
      const held = main.querySelector(".selected-event").getAttribute("href");
      const at = shell.shown().place.selection?.at;
      await shell.show({ ...route, key: L.incidentKey(other) });
      first = item(2);
      await shell.show(route);
      assert.ok(!main.querySelector("details.raw"));
      assert.equal(main.querySelector(".selected-event")?.getAttribute("href"), held);
      const saved = shell.shown().place.selection;
      assert.ok(saved.lost && Number.isFinite(at));
      assert.equal(saved.at, at);
      assert.equal(saved.attempt, 1);
      if (legacy) {
        const dated = openRoute(held);
        await shell.show(dated);
        assert.deepEqual(shell.shown().place.selection, saved);
        assert.equal(main.querySelector(".selected-event")?.getAttribute("href"), held);
        assert.ok(!main.querySelector("details.raw"));
      }
      await shell.show({ ...route, key: L.incidentKey(item(2)) });
      assert.ok(main.querySelector("details.raw"));
    }
  }),

  "a first visit to the dated link from another area carries only the same run's selection": onOpenPage(async (page) => {
    const item = { rank: 0, step: 5, kind: "hardware_errors", attempt: 1 };
    let incidents = [item];
    const run = "selection-return";
    page.serve((path) => runAnswers(path.split("/")[3], { incidents })(path));
    const legacy = { view: "incident", run, key: L.incidentKey({ ...item, attempt: undefined }) };
    const { main, shell } = await page.open(legacy, { polls: false });
    const saved = shell.shown().place.selection;
    incidents = [{ ...item, attempt: 2 }];
    await shell.show({ view: "incidents", run });
    const dated = openRoute(main.querySelector(".selected-event").getAttribute("href"));
    await shell.show(dated);
    assert.deepEqual(shell.shown().place.selection, { ...saved, lost: true });
    await shell.show({ ...dated, run: "elsewhere" });
    assert.ok(!shell.shown().place.selection);
    await shell.show({ ...legacy, run: "elsewhere" });
    assert.equal(shell.shown().place.selection.attempt, 2);
    incidents = [item];
    await shell.show(dated);
    assert.ok(main.querySelector("details.raw"));
    assert.equal(shell.shown().place.selection.attempt, 1);
    assert.ok(!shell.shown().place.selection.lost);
  }),

  "an imprecise finding cannot emit a legacy address for a later exact replacement"() {
    const target = element("div");
    const exact = judged(11);
    for (const field of ["attempt", "rank", "step"]) {
      const bad = { ...exact, [field]: 2 ** 53 };
      draw(target, [bad]);
      for (const selector of [".incident-row", ".ribbon a", ".finding-lead"]) {
        const href = target.querySelector(selector)?.getAttribute("href");
        if (href) assert.equal(openRoute(href).view, "unavailable");
      }
      assert.equal(opened([exact], L.incidentKey(bad)), null);
    }
    const unsafe = 2 ** 53;
    for (const patch of [{ group: [{ rank: unsafe }] }, { group: [1, unsafe] }, { group: { id: unsafe, size: 4 } },
      { experts: [{ router: "layer", expert: unsafe }] }, { launch: unsafe }, { epoch: unsafe }]) {
      assert.equal(L.incidentKey({ ...exact, ...patch }), null);
    }
    draw(target, [exact]);
    assert.equal(opened([exact], links(target)[0]), exact);
  },

  "an address of the first attempt at 12,480 never opens the second attempt's finding there"() {
    for (const make of [(a) => spike("grad_spike", a), plan, packed, judged, (a) => ({ ...judged(a), kind: "grad_spike", class: L.KIND_CLASS.grad_spike })]) {
      const first = make(1);
      const second = make(2);
      const key = L.incidentKey(first);
      assert.notEqual(key, L.incidentKey(second), first.kind + ": the two attempts have two addresses");
      assert.equal(opened([second], key), null, first.kind + ": after the rollback the first attempt's address opens nothing");
      assert.equal(opened([second, first], key), first, first.kind + ": both stored, it opens its own");
      assert.equal(opened([first, second], L.incidentKey(second)), second, first.kind + ": the second keeps its own");
      if (!first.batch) assert.equal(opened([second], L.incidentKey(first).split("~")[0]), second, first.kind + ": an address made before attempts were named opens the only one it names");
    }
  },

  "a report made before the judge named the attempt keeps the address it gave, and that address still opens its finding"() {
    const { attempt, ...older } = judged(1);
    assert.equal(L.incidentKey(older), "rank0:stalled_weights:12480:w");
    assert.equal(L.incidentKey(judged(1)), "rank0:stalled_weights:12480:w~attempt=1");
    const one = [judged(1)];
    assert.equal(opened(one, L.incidentKey(older)), one[0]);
    const hang = (a) => ({ kind: "collective_hang", class: L.KIND_CLASS.collective_hang, rank: 0, step: STEP, collective: "all_reduce",
      group: { id: "0", desc: "default_pg", size: 8 }, attempt: a });
    const { attempt: none, ...unnamed } = hang(1);
    assert.equal(L.incidentKey(hang(1)), L.incidentKey(unnamed).replace("~", "~attempt=1:"));
    const hung = [hang(1)];
    assert.equal(opened(hung, L.incidentKey(unnamed)), hung[0], "an older address with other parts of its own");
    assert.equal(opened([hang(1), hang(2)], L.incidentKey(unnamed)), null, "two attempts have it now: it names neither");
    assert.equal(L.unopenedAddress([hang(1), hang(2)], L.incidentKey(unnamed)).reason, "ambiguous");
  },

  "an episode with an imprecise member cannot name or match a subset"() {
    for (const kind of ["job_stalled", "rank_silent"]) {
      const first = silent(0, 1);
      const exact = { ...stall(first), kind };
      const key = L.incidentKey(exact);
      for (const bad of [silent(1, 2 ** 53), silent(2 ** 53, 2), silent(1, null)]) {
        for (const ranks of [[bad], [first, bad], [first, silent(1, 1), bad]]) {
          const event = { ...exact, ranks };
          assert.equal(L.incidentKey(event), null);
          assert.equal(opened([event], key), null);
          assert.equal(opened([event], key.split("~")[0]), null);
          const target = element("div");
          draw(target, [event]);
          for (const link of target.querySelectorAll(".ribbon a")) assert.equal(openRoute(link.getAttribute("href")).view, "unavailable");
        }
      }
      const grown = { ...exact, ranks: [first, silent(1, 2)] };
      assert.equal(opened([grown], key), grown);
    }
  },

  "a new stall at the old step is another episode, and a stall that grows is the same one"() {
    const key = L.incidentKey(stall(silent(0, 1)));
    assert.equal(opened([stall(silent(0, 2))], key), null, "the new attempt's stall at 12,480 is not the one the address named");
    const grown = stall(silent(0, 1), silent(1, 1));
    assert.equal(opened([grown], key), grown, "another rank stopping in the same episode keeps the address");
    const moved = { ...stall(silent(0, 1)), step: STEP + 2 };
    assert.equal(opened([moved], key), moved, "the step moves, the episode does not");
    assert.equal(L.incidentKey({ kind: "job_stalled", step: 29, assessment: "lost_connection", ranks: [] }), "run:job_stalled:lost_connection",
      "a stall that names no rank keeps the address it had");
    const now = stall(silent(0, 2));
    assert.equal(opened([now], "run:job_stalled:suspected_hang"), now, "an address made before episodes were told apart opens the only stall it names");
  },

  "an address that opens nothing says whether its finding was replaced, is ambiguous or is gone"() {
    const replaced = L.unopenedAddress([spike("grad_spike", 2)], L.incidentKey(spike("grad_spike", 1)));
    assert.equal(replaced.reason, "replaced");
    assert.match(replaced.sentence, /attempt 1\b.*replaced.*step 12,480.*rank 0.*attempt 2\b/);
    const episode = L.unopenedAddress([stall(silent(0, 2))], L.incidentKey(stall(silent(0, 1))));
    assert.equal(episode.reason, "replaced");
    assert.match(episode.sentence, /attempt 1\b.*attempt 2\b/);
    const drift = (group) => ({ kind: "replica_drift", step: 5, parameters: ["w"], source: "replica", launch: "L", group });
    const two = L.mergeIncidents([], { replica: { replica_drift: [drift([0, 1]), drift([2, 3])] } });
    const ambiguous = L.unopenedAddress(two, "run:replica_drift:5:w");
    assert.equal(ambiguous.reason, "ambiguous");
    assert.match(ambiguous.sentence, /2 incidents/);
    assert.equal(L.unopenedAddress(two, "run:replica_drift:5:w~2").reason, "ambiguous", "an old counter names a place in a list");
    const gone = L.unopenedAddress([spike("grad_spike", 2)], L.incidentKey(spike("update_spike", 1)));
    assert.equal(gone.reason, "gone");
    const hostile = L.unopenedAddress([], "rank0:<img src=x onerror=1>:5");
    assert.equal(hostile.reason, "gone");
    assert.equal(typeof hostile.sentence, "string");
  },

  "an address that opens nothing says replaced only of an attempt older than the one now in its place"() {
    const later = L.unopenedAddress([judged(1)], L.incidentKey(judged(2)));
    assert.equal(later.reason, "gone", "attempt 2 is not older than attempt 1: " + later.sentence);
    assert.doesNotMatch(later.sentence, /replaced/);
    const older = L.unopenedAddress([judged(2)], L.incidentKey(judged(1)));
    assert.equal(older.reason, "replaced");
  },

  "the sentence of a replaced finding names a rank only where the finding has one"() {
    const { rank, ...rankless } = { ...judged(2), kind: "batch_plan_mismatch", class: L.KIND_CLASS.batch_plan_mismatch, category: "c" };
    const said = L.unopenedAddress([rankless], L.incidentKey({ ...rankless, attempt: 1 }));
    assert.equal(said.reason, "replaced");
    assert.doesNotMatch(said.sentence, /undefined/);
    assert.match(said.sentence, /step 12,480 now belongs to attempt 2\./);
  },

  "a stall address whose ranks name no attempt reads gone, never an attempt undefined"() {
    const said = L.unopenedAddress([stall(silent(0, 1))], "run:job_stalled:suspected_hang~ranks=0");
    assert.equal(said.reason, "gone");
    assert.doesNotMatch(said.sentence, /undefined/);
  },

  "after a rollback with nothing in its place the old address says its attempt was replaced and the rank's attempt now"() {
    const ranks = [{ rank: 0, attempt: 2 }];
    const said = L.unopenedAddress([], L.incidentKey(spike("grad_spike", 1)), ranks);
    assert.equal(said.reason, "replaced");
    assert.equal(said.sentence, "It named a finding of attempt 1, which was replaced: rank 0 is now in attempt 2. This page shows no other incident in its place.");
    assert.equal(L.unopenedAddress([], L.incidentKey(spike("grad_spike", 3)), ranks).reason, "gone", "a newer attempt than the rank's");
    assert.equal(L.unopenedAddress([], L.incidentKey(spike("grad_spike", 2)), ranks).reason, "gone", "the rank's own attempt");
    assert.equal(L.unopenedAddress([], L.incidentKey(spike("grad_spike", 1))).reason, "gone", "no ranks read");
  },

  "a stall address whose ranks are in two stalls of its kind opens neither and says so"() {
    const two = [stall(silent(0, 1), silent(1, 1)), stall(silent(0, 1), silent(2, 1))];
    const key = L.incidentKey(stall(silent(0, 1)));
    assert.equal(L.findIncident(two, key), -1);
    const said = L.unopenedAddress(two, key);
    assert.equal(said.reason, "ambiguous");
    assert.match(said.sentence, /are in 2 stalls of its kind now, so it names none of them\./);
    assert.equal(L.findIncident(two, L.incidentKey(two[1])), 1, "each stall's own address still opens it");
    assert.equal(L.findIncident([two[1]], key), 0, "one stall that holds the ranks still opens");
  },

  "an address of a replaced attempt says nothing of what the later attempt found, also where its first finding of the kind is earlier"() {
    // The list holds a rank's first finding of each kind, and the later attempt may not have reached the step, or found it again there.
    const [first, later] = [1766620000000, 1766620900000];
    const earlier = spike("grad_spike", later, 100);
    const said = L.unopenedAddress([earlier], L.incidentKey(spike("grad_spike", first)), [{ rank: 0, attempt: later }]);
    assert.equal(said.sentence, "It named a finding of the attempt started 2025-12-24 23:46:40 UTC, which was replaced: rank 0 is now in the attempt " +
      "started 2025-12-25 00:01:40 UTC. This page shows no other incident in its place.");
    const others = [
      L.unopenedAddress([earlier], L.incidentKey(spike("grad_spike", first))),
      L.unopenedAddress([spike("grad_spike", later)], L.incidentKey(spike("grad_spike", first))),
      L.unopenedAddress([stall(silent(0, later))], L.incidentKey(stall(silent(0, first)))),
      L.unopenedAddress([stall(silent(0, 1), silent(1, 1)), stall(silent(0, 1), silent(2, 1))], L.incidentKey(stall(silent(0, 1)))),
      L.unopenedAddress([], "run:replica_drift:5:w~2"),
    ];
    for (const { sentence } of [said, ...others]) {
      assert.doesNotMatch(sentence, /no such|has none|did not find|found no|not found|has not|did not repeat|clear|healthy/i, sentence);
    }
  },

  "every link of the list, lead and member, opens its own finding after a late insertion and a refreshed collapse"() {
    const target = element("div");
    const members = [spike("non_finite", 1), spike("activation_spike", 1), spike("update_spike", 1), spike("grad_spike", 1)];
    const twin = { kind: "activation_spike", class: L.KIND_CLASS.activation_spike, rank: 0, step: STEP + 1, modules: [{ module: "b", stat: "std" }] };
    const sibling = { ...twin, modules: [{ module: "c", stat: "std" }] };
    const before = [...members, twin, sibling];
    draw(target, before);
    const group = target.querySelector(".rows details");
    group.open = true;
    const keys = links(target);
    assert.equal(keys.length, 6);
    assert.equal(new Set(keys).size, 6, "two same-kind findings at one step have two addresses");
    const records = keys.map((key) => opened(before, key));
    for (const [i, record] of records.entries()) assert.equal(record, before[i], keys[i] + " opens the finding drawn in its place");
    for (const row of rowsOpen(target, before)) assert.deepEqual(row.shows, row.opens, "each link opens the finding its own row shows");
    assert.deepEqual(rowsOpen(target, before).slice(4).map((row) => row.shows[1]), ["b", "c"]);
    const earlier = spike("grad_spike", 1, STEP - 40);
    const late = [earlier, { kind: "hardware_errors", class: L.KIND_CLASS.hardware_errors, rank: 0, step: 3 }, ...before];
    draw(target, late);
    assert.equal(target.querySelector(".rows details").open, true, "the open group stays open after the insertion");
    assert.equal(target.querySelector("h2 .count").textContent, "8", "every finding is counted, the group's members too");
    assert.match(target.querySelector(".incident-row").parentNode.textContent + target.textContent, /references_partial/);
    for (const row of rowsOpen(target, late)) assert.deepEqual(row.shows, row.opens, "after the insertion each link opens its own row's finding");
    for (const [i, key] of keys.entries()) assert.equal(opened(late, key), records[i], key);
    const collapsed = [...before.slice(0, 3), { ...members[3], batch: { ...members[3].batch, batch_hash: null } }, twin, sibling];
    draw(target, collapsed);
    for (const [i, key] of keys.entries()) assert.equal(opened(collapsed, key), collapsed[before.indexOf(records[i])], key);
    for (const row of rowsOpen(target, collapsed)) assert.deepEqual(row.shows, row.opens, "after the collapse each link opens its own row's finding");
    assert.deepEqual(links(target).sort(), keys.slice().sort(), "after the collapse each finding still has the address it had");
    const replay = before.map((item) => (item.batch ? { ...item, attempt: 2, batch: { ...item.batch, attempt: 2 } } : item));
    for (const key of keys.slice(0, 4)) assert.equal(opened(replay, key), null, "a rollback leaves the first attempt's members unopened");
  },

  "the served incident view shows the original finding or says why it cannot, after refresh and back navigation": onOpenPage(async (page) => {
    const first = plan(1);
    const second = plan(2);
    let incidents = [first];
    page.serve((path) => runAnswers("rolled", { state: "finished", last: STEP + 10, attempt: 2, incidents })(path));
    const route = { view: "incident", run: "rolled", key: L.incidentKey(first) };
    const { shell, main, text } = await page.open(route, { polls: false });
    assert.match(text(".headline"), /Batch plan, total updates, at step 12,480 on rank 0/);
    assert.match(text(".raw-json"), /"attempt": 1/);
    incidents = [second];
    await shell.show({ view: "run", run: "rolled" });
    await shell.show(route);
    assert.equal(text(".headline"), "No incident of this run has this identity now.");
    assert.match(text(".prose"), /It named a finding of attempt 1, which was replaced: step 12,480 of rank 0 now belongs to attempt 2\./);
    assert.equal(main.querySelectorAll(".raw-json").length, 0, "no record of another attempt in its place");
    incidents = [second, first];
    await shell.show(route);
    assert.match(text(".raw-json"), /"attempt": 1/);
    incidents = [];
    await shell.show(route);
    assert.match(text(".prose"), /It named a finding of attempt 1, which was replaced: rank 0 is now in attempt 2\. This page shows no other incident in its place\./,
      "nothing in its place, the rank in a later attempt");
  }),
};
