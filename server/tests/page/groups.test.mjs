import assert from "node:assert/strict";
import * as L from "../../ui/js/logic.js";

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

export const tests = {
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
      { step_skipped: null }, { step_skipped: true }, { references: batch.references.map(({ mb, ref }) => ({ ref, mb })) }]) {
      assert.equal(rows(finding("activation_spike", fields), finding("non_finite", fields)).length, 1);
    }
    for (const fields of [
      { batch_hash: null }, { batch_hash: "v9:f68fa927b529f60f" }, { microbatches: null },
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
  },
};
