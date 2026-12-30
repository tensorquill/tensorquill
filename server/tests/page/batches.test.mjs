import assert from "node:assert/strict";
import { element, installFakeDom } from "./fake-dom.mjs";
import * as L from "../../ui/js/logic.js";

installFakeDom();
const run = await import("../../ui/js/views/run.js");
const detail = await import("../../ui/js/views/incident.js");

const hostile = '<img src=x onerror="bad()"><script>bad()</script>';
const batch = {
  rank: 0, attempt: 101, step: 10, step_skipped: false, microbatches: 4, train_batches: 4,
  batch_hash: "v2:f68fa927b529f60f", incomplete: ["references_partial"],
  references: [{ mb: 0, ref: { ids: [hostile] } }, { mb: 2, ref: { indices: [42] } }],
};
const incident = { rank: 0, step: 10, kind: "non_finite", class: "invariant", batch };

function batchText(item, ranks) { return L.batchDisplay(item, ranks).text; }

function data(entry = {}) {
  const status = { ranks: [{ rank: 0, attempt: 101, last_step: 12, state: "finished", ...entry }] };
  const ranks = L.joinRanks([{ rank: 0, attempt: 101, last_step: 12, report: { attempt: 101, last_step: 12 } }], status);
  return { runId: "r", summary: { state: "finished", last_step: 12, ranks }, status, ranks, reports: [],
    incidents: [incident], first: 0, last: 12, judged: L.judgedThrough(ranks, 12, 0), hasJudge: true };
}

export const tests = {
  "private scalar labels suppress both the observation and median and stop reasons stay bounded"() {
    const scalars = L.scalarRows({ sample_id: 9912345, "batch/sample_ids": 9912346, "user.token": 7932145, loss: 1.125 },
      { sample_id: { value: 9912347, median_before: 9912348 }, indices: { value: 9912349, median_before: 9912340 },
        "/private/name": { value: 9912345, median_before: 9912348 }, loss: { value: 4, median_before: 1.5 } });
    assert.doesNotMatch(JSON.stringify(scalars).replaceAll(",", ""), /991234|7932145|private\/name/);
    assert.deepEqual(scalars.find(row => row.name === "loss"), { name: "loss", value: "1.125", before: "1.5" });
    for (const reason of ["sink_error", "/private/user/path", "Bearer never-show", "sample_id=9912345"]) {
      const current = data({ state: "capture_stopped", capture_stopped: { reason, step: 12 } });
      const target = element("div");
      run.draw(target, current, { view: "run", run: "r" }, null);
      for (const text of [target.textContent, detail.fieldsPart(incident, current.ranks).textContent]) {
        assert.doesNotMatch(text, /never-show|private\/user|9912345/);
        assert.match(text, reason === "sink_error" ? /sink_error/ : /capture stopped/i);
      }
    }
  },

  "a stopped rank keeps the report from its own attempt"() {
    const target = element("div");
    const stopped = { state: "capture_stopped", capture_stopped: { step: 12, reason: "sink_error" } };
    const current = data(stopped);
    run.draw(target, current, { view: "run", run: "r" }, null);
    assert.match(target.querySelector(".incident-row").textContent, /capture stopped in attempt 101.*step 12.*sink_error/);
    const report = [...target.children].filter(node => !node.classList.contains("service-health")).map(node => node.textContent).join("\n");
    assert.doesNotMatch(report, /earlier attempt|earlier report/);
    assert.doesNotMatch(target.textContent, /no judge has looked|has not yet reported|No step judged|Not judged yet|not judged:/);
    assert.match(target.querySelector(".verdict").textContent, /No rank has a current report/i);
    assert.match(target.querySelector(".ribbon-caption").textContent, /no current report/i);
    assert.match(target.querySelector(".ribbon").getAttribute("aria-label"), /dashed outline.*steps 0 to 12/i);
    assert.match(target.querySelector(".open title").textContent, /steps 0 to 12/i);
    assert.equal(L.hasCurrentReport(current.ranks[0]), false);
    assert.match(L.runStanding(current).why, /no current report/);
    current.incidents = [];
    run.draw(target, current, { view: "run", run: "r" }, null);
    assert.match(target.querySelector(".verdict").textContent, /capture stopped on rank 0/i);
    current.ranks.push({ rank: 1, report: null });
    run.draw(target, current, { view: "run", run: "r" }, null);
    assert.match(target.querySelector(".verdict").textContent, /rank 1/i);
    current.ranks.push({ rank: 2, report: { attempt: 33, last_step: 9 }, entry: { attempt: 66 } });
    run.draw(target, current, { view: "run", run: "r" }, null);
    const verdict = target.querySelector(".verdict").textContent;
    assert.match(verdict, /No matching report for rank 1\./);
    assert.match(verdict, /rank 2 has a report of an earlier attempt/i);
    assert.doesNotMatch(verdict, /rank 0 has a report of an earlier attempt/i);

    run.draw(target, data({ ...stopped, attempt: 77 }), { view: "run", run: "r" }, null);
    assert.match(target.querySelector(".verdict").textContent, /rank 0 has a report of an earlier attempt/i);
    assert.match(target.querySelector(".incident-row").textContent, /attempt 101.*earlier report.*attempt 77/);
    assert.doesNotMatch(target.textContent, /no judge has looked/);
  },

  "a malformed or contradictory batch cannot expose sample content in the record panel"() {
    const references = [{ mb: 0, ref: { text: "secret" } }];
    for (const bad of [
      { rank: 0, attempt: 101, step: 10, references, incomplete: [] },
      { ...batch, references },
      { ...batch, references: [{ mb: 0, ref: { indices: [1], text: "secret" } }] },
      { ...batch, incomplete: ["non_training_notes"] },
      { ...batch, microbatches: 0, incomplete: ["count_mismatch"] },
      { ...batch, batch_hash: "v2:f68fa927b529f60" }, { ...batch, batch_hash: "v2:f68fa927b529f60f0" },
    ]) {
      const item = { ...incident, batch: bad };
      const display = L.batchDisplay(item, data().ranks);
      assert.match(display.text, /Batch attribution unavailable/);
      assert.ok(!display.references && !("batch" in display.record));
      const shown = detail.fieldsPart(item, data().ranks).textContent;
      assert.doesNotMatch(shown, /secret|onerror|f68fa927b529f60f/);
    }
  },

  "a hash whose prefix is not written in lower case is not shown as recorded, as the SDK and the grouping refuse it"() {
    for (const prefix of ["V2:", "v3:".toUpperCase()]) {
      const item = { ...incident, batch: { ...batch, batch_hash: prefix + "f68fa927b529f60f" } };
      assert.match(L.batchDisplay(item, data().ranks).text, /Batch attribution unavailable in this report/, prefix);
    }
    const upper = { ...incident, batch: { ...batch, batch_hash: "v2:F68FA927B529F60F" } };
    assert.match(L.batchDisplay(upper, data().ranks).text, /Hash v2:F68FA927B529F60F/, "hex digits in either case, as the SDK takes them");
  },

  "a stop after rollback cannot make the previous attempt’s batch look current"() {
    const capture_stopped = { reason: "sink_error", step: 7 };
    const current = data({ attempt: 77, last_step: 7, capture_stopped });
    const target = element("div");
    run.draw(target, current, { view: "run", run: "r" }, null);
    const record = detail.fieldsPart(incident, current.ranks);
    for (const text of [target.querySelector(".incident-row").textContent, record.querySelector(".fields").textContent]) {
      assert.match(text, /attempt 101/);
      assert.match(text, /earlier report/);
      assert.match(text, /attempt 77/);
      assert.match(text, /capture stopped.*step 7.*sink_error/);
    }
    assert.doesNotMatch(batchText(incident, data({ capture_stopped: { step: 12 } }).ranks), /earlier report/);
    assert.match(batchText(incident, data({ last_step: 15, capture_stopped: { step: 15 } }).ranks), /earlier report/);
  },

  "the incident list and record preserve partial batch coverage and withhold sample identifiers"() {
    const target = element("div");
    const current = data();
    run.draw(target, current, { view: "run", run: "r" }, null);
    const line = target.querySelector(".incident-row").textContent;
    const record = detail.fieldsPart(incident, current.ranks);
    for (const text of [line, record.querySelector(".fields").textContent]) {
      for (const fact of ["attempt 101", "step 10", batch.batch_hash, "2 of 4", "Incomplete", "references_partial"]) {
        assert.ok(text.includes(fact), fact);
      }
    }
    assert.doesNotMatch(record.textContent, /<img src=x|onerror|"ids"|"indices"|"references"/);
    assert.doesNotMatch(JSON.stringify(L.batchDisplay(incident, current.ranks)), /<img src=x|"ids"|"indices"/);
    assert.ok(!line.includes("onerror"));
    for (const tag of ["a", "img", "script", "[onerror]"]) assert.equal(record.querySelectorAll(tag).length, 0);
  },

  "batch coverage names skips, stops, lag, missing reports and missing identities"() {
    for (const kind of ["non_finite", "grad_spike", "activation_spike", "update_spike"]) {
      const one = { ...incident, kind, batch: { ...batch, microbatches: 1, train_batches: 1, step_skipped: true,
        references: [batch.references[0]], incomplete: [] } };
      const text = batchText(one, data().ranks);
      assert.match(text, /update skipped/);
      assert.doesNotMatch(text, /Incomplete/);
      assert.match(batchText({ ...one, batch: undefined }, data().ranks), /Batch attribution unavailable/);
      assert.match(batchText(one, data({ attempt: 102 }).ranks), /earlier report/);
      assert.match(batchText(one, data({ last_step: 15 }).ranks), /earlier report/);
      const stopped = batchText(one, data({ capture_stopped: { reason: "sink_error", step: 12 } }).ranks);
      assert.match(stopped, /capture stopped.*12.*sink_error.*unknown/i);
      assert.ok(stopped.includes(batch.batch_hash));
      assert.match(batchText({ ...one, batch: { ...one.batch, batch_hash: null } }, data().ranks), /Incomplete/);
    }
    const subset = { ...batch, train_batches: 2, references: [batch.references[0], { ...batch.references[1], mb: 1 }],
      incomplete: ["count_mismatch", "references_partial"] };
    assert.match(batchText({ ...incident, batch: subset }, data().ranks), /Hash of noted subset only/);
    assert.equal(batchText({ ...incident, kind: "activation_drift" }, data().ranks), null);
  },

  "a batch from a reused step cannot replace the selected attempt or show a rounded sample identifier"() {
    const next = { ...incident, batch: { ...batch, attempt: 77 } };
    assert.equal(L.findIncident([next], L.incidentKey(incident)), -1);
    const unsafe = (attempt) => ({ ...incident, batch: { ...batch, attempt } });
    assert.equal(L.findIncident([unsafe(2 ** 53 + 2)], L.incidentKey(unsafe(2 ** 53))), -1);
    assert.equal(L.findIncident([next], L.incidentKey({ ...incident, batch: undefined })), -1);
    assert.ok(!batchText(unsafe(2 ** 53), data().ranks).includes(batch.batch_hash));
    for (const field of [{ rank: 3 }, { step: 8 }]) {
      const text = detail.fieldsPart({ ...incident, batch: { ...batch, ...field } }, data().ranks).textContent;
      assert.ok(!text.includes(batch.batch_hash));
      assert.match(text, /unavailable/);
    }
    for (const field of [{ attempt: 2 ** 53 }, { references: [{ mb: 0, ref: { indices: [2 ** 53] } }] }]) {
      const text = detail.fieldsPart({ ...incident, batch: { ...batch, ...field } }, data().ranks).textContent;
      assert.match(text, /precision/);
      assert.doesNotMatch(text, /9007199254740992/);
    }
  },

  "an attempt that is a start time is said by its start in UTC in the incident's sentences, as the ranks view says it"() {
    const started = 1766620000000;
    const own = { ...batch, attempt: started };
    const status = { ranks: [{ rank: 0, attempt: started, last_step: 12, state: "capture_stopped", capture_stopped: { step: 12, reason: "sink_error" } }] };
    const ranks = L.joinRanks([{ rank: 0, attempt: started, last_step: 12, report: { attempt: started, last_step: 12 } }], status);
    const text = batchText({ ...incident, batch: own }, ranks);
    assert.match(text, /^Batch for rank 0, the attempt started 2025-12-24 23:46:40 UTC, step 10\./);
    assert.match(text, /Rank 0 capture stopped in the attempt started 2025-12-24 23:46:40 UTC after step 12 \(sink_error\)\./);
    assert.match(batchText(incident, data().ranks), /^Batch for rank 0, attempt 101, step 10\./, "a small attempt as before");
    const packed = L.incidentSentence({ kind: "packed_position_mismatch", rank: 0, attempt: started, step: 4, train_mb: 1 });
    assert.match(packed, /on rank 0, the attempt started 2025-12-24 23:46:40 UTC, step 4, training microbatch 1\./);
    assert.doesNotMatch(text + packed, /1766620000000/);
  },
};
