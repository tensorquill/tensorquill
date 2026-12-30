import assert from "node:assert/strict";
import { findingLead } from "../../ui/js/logic/top-bar.js";
import { coverageNow } from "../../ui/js/logic/guidance.js";
import { displayStatus } from "../../ui/js/logic/status-read.js";
import { reportsAsked, listingModel, listedEntry } from "../../ui/js/logic/runs.js";
import * as evidence from "../../ui/js/logic/distributed-detail.js";

import { findIncident, incidentEvidence, incidentKey, incidentSentence, incidentSpan, mergeIncidents } from "../../ui/js/logic/incidents.js";
import { detectorRegister, findingProof } from "../../ui/js/logic/register.js";
import { familyDetail } from "../../ui/js/logic/families.js";

function snapshot() {
  const ranks = [0, 1].map(rank => ({ rank, attempt: 1, last_step: 9,
    report: { attempt: 1, last_step: 9, training_parts: 1, threshold_group: 0 } }));
  const reports = ranks.map(r => ({ rank: r.rank, ...r.report, judge_revision: 9, thresholds: { spike_sustain: 3, drift_tolerance: 1e-6 }, incidents: [] }));
  return { runId: "trial", summary: { ranks }, ranks, reports, status: { ranks, replica: {
    covers: { 0: [1, 9], 1: [1, 9] }, training_parts: { 0: 1, 1: 1 }, tolerance: 1e-6,
    v: 1, made_with: { judge_revision: 9, activation_compare: 1, columns_not_read: 8, duplicate_window: 4096,
      numerical_settings: 2, batch_plan: 1, loss_weighting: 1, whole_norms: 1, drift_tolerance: 1e-6 },
  } } };
}

function inspect(item, data) {
  return Object.fromEntries(familyDetail(findingProof(item, false).item, data).facts);
}

const report = (finding, coverage = {}) => ({
  source_kind: "records_folder", scope: [0, 1], identity: { revision: "a".repeat(64), ranks: [
    { rank: 0, attempt: "15", launch: "L" }, { rank: 1, attempt: "16", launch: "L" },
  ] },
  generated_at_utc: "2026-12-29T01:00:00Z", omissions: { findings: 0 },
  coverage: { world_size: 2, missing: [], stopped: [], degraded: [], unjudged: [], external: {}, ...coverage },
  payload: { findings: finding ? [{ index: 1, step: null, occurrences: null, in_scope: [], ...finding }] : [] },
});

export const tests = {
  "a scoped Python comparison keeps the high rank and a missing peer without lending steps across ranks"() {
    const inputs = [
      { rank: 0, attempt: "15", step: "7", state: "checked", peak_allocated: "1073741824" },
      { rank: 1, attempt: "16", step: "8", state: "checked", peak_allocated: "10737418240" },
    ];
    const hit = { kind: "memory_imbalance", step: "8", memory: {
      ranks: [1], peak_allocated: { 0: "1073741824", 1: "10737418240" }, median_peak_allocated: 5905580032,
    } };
    const subject = report(hit, { world_size: 3, missing: [2], memory_inputs: inputs });
    const [detail] = evidence.suppliedDetails(subject, "exact");
    assert.deepEqual(detail.tables[0].rows, [[0, "15", "7", "1073741824", "Compared"], [1, "16", "8", "10737418240", "Affected"]]);
    assert.match(detail.facts.join(" "), /5905580032/);
    assert.match(detail.facts.join(" "), /1[.]25.*1 GiB/);
    assert.match(detail.facts.join(" "), /Next check.*shard/);
    assert.match(detail.facts.join(" "), /Missing rank 2/);
    assert.deepEqual(evidence.suppliedDetails(report(null, { memory_inputs: [inputs[1]] }), "exact"), []);
  },
  "a supplied legacy memory observation alone cannot verify the current rule"() {
    const memory = { ranks: [1], peak_allocated: { 0: "1024", 1: "1026" }, median_peak_allocated: 1025 };
    for (const coverage of [{}, { memory_inputs: [] }]) {
      const [detail] = evidence.suppliedDetails(report({ kind: "memory_imbalance", memory }, coverage), "exact");
      assert.match(detail.facts.join(" "), /Supplied median.*1025.*rule.*unavailable/i);
      assert.doesNotMatch(detail.facts.join(" "), /1[.]25|1 GiB/);
      assert.equal(detail.tables[0].rows[1][3], "1026");
    }
  },
  "a recorder from an earlier launch retains a sequence, unknown entrants and a dated source assessment only"() {
    const collective = { expected_ranks: [0, 1], missing_ranks: [], all_ranks_entered: null, collective_seq_id: "9007199254740993", collective: "all_reduce" };
    const recorder = { flight_recorder: { dumped_ranks: [0], incomplete_dumps: true }, external: { flight_recorder: "carried" } };
    const hit = { kind: "collective_hang", collective };
    const subject = report(hit, recorder);
    subject.payload.findings.unshift({ kind: "job_stalled", index: 2, step: "7", watchdog: {
      written_at_ms: "2500", assessment: "confirmed_hang", corroborated_by: "collective_hang", missing_ranks: [],
      ranks: [{ rank: 0, attempt: "15", last_step: "7", stopped: true }],
    } });
    const [detail, watch] = evidence.suppliedDetails(subject, "historical");
    assert.match(detail.facts[0], /Historical/);
    assert.match(detail.facts.join(" "), /Next check.*participants/);
    assert.match(detail.facts.join(" "), /all_reduce.*9007199254740993/);
    assert.deepEqual(detail.tables[0].rows, [[0, "Supplied", "Unknown"], [1, "Missing", "Unknown"]]);
    assert.match(watch.facts[0], /Historical/);
    assert.match(watch.facts.join(" "), /Next check.*phase/);
    assert.match(watch.facts.join(" "), /2500/);
    assert.match(watch.facts.join(" "), /collective_hang/);
    collective.missing_ranks = [1];
    collective.all_ranks_entered = false;
    recorder.flight_recorder = { dumped_ranks: [0, 1], incomplete_dumps: false };
    const [complete] = evidence.suppliedDetails(report(hit, recorder), "exact");
    assert.deepEqual(complete.tables[0].rows[1], [1, "Supplied", "Did not enter"]);
    const desync = report({ kind: "collective_desync", collective: { ...collective, all_ranks_entered: true, missing_ranks: [] } }, recorder);
    const [different] = evidence.suppliedDetails(desync, "incompatible");
    assert.match(different.facts[0], /incompatible/i);
    assert.match(different.facts.join(" "), /Next check.*sequence/);
    assert.deepEqual(evidence.suppliedDetails(report(null, recorder), "exact"), []);
  },
  "rule reports keep unknown steps, repeats and file context without inferring a training incident"() {
    const traincheck = { distinct_invariants_violated: 2, multiple_files: false, violations: [
      { first_step: "0", last_step: "6", occurrences: 9 }, { first_step: null, last_step: null, occurrences: 2 },
    ] };
    const source = report({ kind: "traincheck_violation", traincheck }, { external: { traincheck: "carried" } });
    const [result] = evidence.suppliedDetails(source, "separate");
    assert.deepEqual(result.tables[0].rows, [[1, "0", "6", 9], [2, "—", "—", 2]]);
    assert.match(result.facts.join(" "), /Next check.*rule/);
    assert.deepEqual(evidence.suppliedDetails(report(null, { external: { traincheck: "read_error" } }), "separate"), []);
  },
  "only the matched batch comparison supplies first duplicate, shared window and excluded peers"() {
    const data = snapshot();
    const hit = { kind: "duplicate_batches", step: 6, ranks: [0, 1], ranks_compared: [0, 1], duplicated_steps: 4 };
    const watch = { kind: "rank_silent", step: 8, ranks: [], missing_ranks: [2], other_ranks: [0, 1].map(rank => ({ rank, attempt: 1, last_step: 9, state: undefined })) };
    Object.assign(data.status, { duplicate_batches: hit, ranks_compared: [0, 1], incidents: [hit, watch], missing_ranks: [2] });
    const read = () => incidentEvidence(null, data.summary, data.status, data.reports).incidents;
    assert.deepEqual(read(), [hit, watch]);
    const facts = inspect(hit, data);
    assert.equal(facts["First match"], "Step 6 · ranks 0, 1");
    assert.equal(facts["Duplicate steps"], "4 · Last step unavailable");
    assert.equal(facts["Excluded ranks"], "2");
    data.status.replica.training_parts[1] = 2;
    assert.deepEqual(read(), [watch]);
    data.status.replica.training_parts[1] = 1;
    data.status.replica.remake_pending = true;
    assert.deepEqual(read(), [watch]);
    delete data.status.replica.remake_pending;
    data.status.ranks_compared = [0];
    assert.equal(inspect(hit, data)["First match"], undefined);
  },
  "replica drift keeps the selected group gaps apart from rank-local gathered spreads"() {
    const data = snapshot();
    const drift = { kind: "replica_drift", step: 4, source: "replica", launch: "L1", group: [0, 1], parameters: ["w"] };
    data.status.replica.steps = [ { ...drift, coverage: "complete", fingerprints: "drift" },
      { ...drift, step: 6, coverage: "insufficient", missing: [1] },
      { ...drift, launch: "L2", step: 8, coverage: "insufficient", missing: [0] } ];
    data.status.replica.replica_drift = [drift];
    const facts = inspect(drift, data);
    assert.equal(facts["Replica group"], "0, 1");
    assert.equal(facts["Tolerance"], "0.000001");
    assert.equal(facts["Parameters"], "w");
    assert.equal(facts["Missing peers"], "Step 6 · rank 1");
    const local = { kind: "replica_drift", step: 4, rank: 0, tolerance: 0,
      parameters: { w: { norm_spread: 0, sum_spread: 1e-5, projection_spread: 3.5 } } };
    const gathered = inspect(local, data);
    assert.equal(gathered["Tolerance"], "0");
    assert.equal(gathered["Replica group"], "Unavailable");
    assert.equal(gathered.w, "Norm 0 · Sum 0.00001 · Projection 3.5");
    assert.equal(inspect({ ...drift, launch: null }, data)["Missing peers"], undefined);
    data.summary.ranks[0].report.history_changed = true;
    assert.deepEqual(incidentEvidence(null, data.summary, data.status, data.reports).incidents, []);
  },
  "a group-only finding cannot give any single rank its scalar context"() {
    for (const kind of ["rank_silent", "job_stalled", "replica_activation_mismatch", "duplicate_batches", "replica_drift"])
      assert.equal(evidence.distributedGroup({ kind }), true);
    assert.equal(evidence.distributedGroup({ kind: "replica_drift", rank: 0 }), false);
  },
  "probe support follows the exact launch, group and step, including eligibility and unavailable outputs"() {
    const data = snapshot();
    const key = { launch: "L1", step: 7, group: [0, 1, 2] };
    const hit = { ...key, kind: "replica_activation_mismatch", blocks: ["blocks.0"], numbers: {
      "blocks.0": { 0: { std: 0, abs_max: 1, nonfinite: 0 }, 1: { std: 0.75, abs_max: 1, nonfinite: 0 } },
    } };
    const entry = { ...key, result: "differ", compared: [0, 1], missing: [2], can_raise: true };
    const probe = data.status.replica.probe = { v: 2, steps: { count: 3 }, compared: { count: 1, can_raise: 1 },
      not_compared: { count: 2, by_why: { input: 1, launch: 1 } }, differ: { entries: [entry] }, incidents: [hit] };
    const facts = inspect(hit, data);
    assert.equal(facts["Compared ranks"], "0, 1");
    assert.equal(facts["Missing peers"], "2");
    assert.match(facts["blocks.0 · Rank 0"], /Std 0 · Max absolute 1 · Non-finite 0/);
    assert.match(facts["Not compared"], /input.*1.*launch.*1/i);
    for (const change of [{ can_raise: false }, { step: 8 }, { group: [0, 1] }, { launch: "L2" }, { launch: null }]) {
      probe.differ.entries = [{ ...entry, ...change }];
      assert.equal(inspect(hit, data)["Compared ranks"], undefined);
    }
    data.status.replica.covers[0] = [2, 9];
    assert.deepEqual(incidentEvidence(null, data.summary, data.status, data.reports).incidents, []);
  },
  "watcher observations retain silent, lost and absent ranks independently of comparison progress"() {
    const data = snapshot();
    data.status.ranks = [
      { rank: 0, attempt: 1, state: "active", last_step: 9 },
      { rank: 1, attempt: 1, state: "silent", last_step: 3, seconds_since_progress: 5, heartbeat_age_seconds: 1,
        critical_after_seconds: 8, silence_threshold_seconds: 2 },
    ];
    const silent = { kind: "rank_silent", step: 3, ranks: [data.status.ranks[1]], missing_ranks: [2], written_at_ms: 12000 };
    Object.assign(data.status, { summary: "degraded", written_at_ms: 12000, server_running: true, refresh_seconds: 5,
      missing_ranks: [2], incidents: [silent], pauses: { eval: { count: 1, total_seconds: 65, max_seconds: 65, last_seconds: 65 } } });
    const facts = inspect(silent, data);
    assert.match(facts["Rank 1"], /Silent.*step 3.*5 s/);
    assert.match(facts["Rank 1"], /00:00:11 UTC/);
    assert.match(facts["Peer 0"], /step 9/);
    assert.equal(facts["Rank 2"], "Never connected");
    assert.match(facts["Pause · eval"], /65 s/);
    data.old = true;
    assert.match(inspect(silent, data)["Peer 0"], /Active at observation/);
    data.status.ranks[1].state = "lost";
    data.status.ranks[0].state = "capture_stopped";
    const stalled = { ...silent, kind: "job_stalled", ranks: data.status.ranks };
    const old = inspect(stalled, data);
    assert.match(old["Rank 1"], /Lost/);
    assert.match(old["Rank 0"], /Capture stopped/);
    assert.match(old["Observation"], /Last known/);
    data.status.ranks[0].attempt_without_steps = true;
    assert.doesNotMatch(inspect(stalled, data)["Rank 0"], /step 9/);
    for (const event of [silent, stalled]) {
      const { status } = displayStatus({ ...data.status, incidents: [event], missing_ranks: "unreadable" });
      assert.deepEqual(status.incidents, []);
    }
  },
  "peer coverage names every declared rank and hash comparisons offer a specific next check"() {
    const data = snapshot();
    const incident = { kind: "replica_drift", step: 4, group: [0, 1], launch: "L1" };
    for (const kind of ["replica_drift", "replica_activation_mismatch"]) {
      const coverage = coverageNow({ ...data, incident: { ...incident, kind } });
      assert.match(coverage.lines.join(" "), /Rank 0.*Rank 1/);
    }
    assert.match(findingProof({ kind: "duplicate_batches" }, false).next, /hash/);
  },
  "versioned peer verdicts need matching settings while independent watches and local spreads survive"() {
    const { status, summary, reports } = snapshot();
    const duplicate = { kind: "duplicate_batches", step: 0 };
    const watch = { kind: "job_stalled", step: 3 };
    const drift = { kind: "replica_drift", source: "replica", launch: "L", group: [0, 1], step: 1 };
    const local = { kind: "replica_drift", step: 4, rank: 0, parameters: { w: { norm_spread: 0.03 } } };
    const probe = { kind: "replica_activation_mismatch", launch: "L", group: [0, 1], step: 2 };
    status.incidents = [duplicate, watch];
    const settings = status.replica.made_with;
    Object.assign(status.replica, { replica_drift: [drift], probe: { incidents: [probe] } });
    const read = () => incidentEvidence({ incidents: [local] }, summary, status, reports).incidents;
    assert.deepEqual(read(), [duplicate, drift, probe, watch, local]);
    for (const r of reports) r.thresholds.drift_tolerance = 0.01;
    assert.deepEqual(read(), [watch, local]);
    for (const r of reports) r.thresholds.drift_tolerance = 1e-6;
    assert.deepEqual(incidentEvidence(null, summary, status, reports.slice(0, 1)).incidents, [watch]);
    reports[0].judge_revision = 8;
    assert.deepEqual(read(), [watch, local]);
    reports[0].judge_revision = 10;
    assert.deepEqual(read(), [duplicate, drift, probe, watch, local]);
    settings.drift_tolerance = 0.1;
    assert.deepEqual(read(), [watch, local]);
    settings.drift_tolerance = 1e-6;
    status.cross_rank_unread = { unreadable: true };
    assert.deepEqual(read(), [watch, local]);
    delete status.cross_rank_unread;
    summary.ranks[1].report.threshold_group = 1;
    assert.deepEqual(read(), [watch, local]);
  },
  "a gathered spread in run status without a group stays separate from fingerprint evidence"() {
    const data = snapshot();
    const spread = { source: "replica_spread", step: 6, kind: "replica_drift", parameters: ["w"] };
    const detail = familyDetail(findingProof(spread, false).item, data);
    assert.match(detail.heading, /Gathered/);
    assert.equal(Object.fromEntries(detail.facts)["Replica group"], "Unavailable");
  },
  "a late training part suppresses the probe total as well as the listed occurrence"() {
    const data = snapshot();
    data.reports = data.ranks.map(r => ({ rank: r.rank, ...r.report, judge_revision: 9,
      thresholds: { spike_sustain: 3, drift_tolerance: 1e-6 }, incidents: [] }));
    data.reading = { read: 2, total: 2, pending: 0 };
    const hit = { kind: "replica_activation_mismatch", step: 1, launch: "L", group: [0, 1] };
    data.status.replica.probe = { incidents_total: 3, incidents: [hit] };
    const register = () => detectorRegister({ ...data, ...incidentEvidence(null, data.summary, data.status, data.reports) });
    const current = register();
    assert.equal(current.groupsTotal, 3);
    data.status.replica.training_parts[1] = 2;
    const stale = register();
    assert.deepEqual([stale.groups, stale.groupsTotal, stale.fired], [0, 0, 0]);
  },
  "only transient loss of a matching source keeps a dated verified comparison"() {
    const before = snapshot();
    const item = { kind: "duplicate_batches", step: 6, ranks: [0, 1] };
    before.incidents = [item];
    const problem = { status: 503, retryAfter: 25000 };
    const data = { ...snapshot(), comparisonFailure: { item, problem }, incidents: [], reading: { failed: [1] } };
    data.reports.pop();
    const retained = () => evidence.comparisonUnavailable(data, before, incidentKey(item));
    assert.equal(retained(), problem);
    data.reports[0].thresholds.drift_tolerance = 0.01;
    assert.equal(retained(), null);
    data.reports[0].thresholds.drift_tolerance = 1e-6;
    data.status.replica.covers[1] = [2, 9];
    assert.equal(retained(), null);
    data.status.replica.covers[1] = [1, 9];
    data.summary.ranks[1].report.rebuilds = 2;
    assert.equal(retained(), null);
    delete data.summary.ranks[1].report.rebuilds;
    data.comparisonFailure.item = { ...item, ranks: [2, 3] };
    assert.equal(retained(), null);
    data.comparisonFailure.item = item;
    data.runId = "other";
    assert.equal(retained(), null);
  },

  "an unavailable comparison is separate from a displaced selection"() {
    assert.match(evidence.comparisonNotice({ comparisonPending: true }), /comparison/i);
    assert.equal(evidence.comparisonNotice({ pending: true }), null);
  },

  "duplicate keys bind the matching ranks while counts grow, and old links resolve only once"() {
    const hit = { kind: "duplicate_batches", step: 6, ranks: [0, 1], duplicated_steps: 1 };
    const key = incidentKey(hit);
    const later = { ...hit, ranks: [2, 3] };
    assert.notEqual(key, incidentKey(later));
    assert.equal(key, incidentKey({ ...hit, ranks: [1, 0], duplicated_steps: 3 }));
    assert.equal(findIncident([later], key), -1);
    assert.equal(findIncident([hit], "run:duplicate_batches:6"), 0);
    assert.equal(findIncident([later], "run:duplicate_batches:6", false), -1);
    assert.equal(incidentKey({ ...hit, ranks: [0, 2 ** 53] }), null);
  },

  "absent peers need attempt evidence for navigation and an observed zero for a step"() {
    const hit = { kind: "rank_silent", ranks: [], assessment: "ranks_never_connected", step: 0 };
    const read = (missing_ranks, attempt, last_step = null, attempt_without_steps = false) =>
      mergeIncidents([], { ranks: [{ rank: 0, attempt, last_step, attempt_without_steps }], missing_ranks,
        incidents: [{ ...hit, missing_ranks, newest_step: 0 }] })[0];
    const initial = read([2], 8);
    assert.equal(initial.step, null);
    assert.equal(initial.newest_step, null);
    assert.equal(incidentSpan(initial), null);
    assert.doesNotMatch(incidentSentence(initial), /step 0/i);
    assert.equal(read([2], 8, 0).step, 0);
    assert.match(findingLead(read([2], 8, 0)), /Job step 0/);
    assert.equal(read([2], 8, 0, true).step, null);
    const key = incidentKey(initial);
    assert.ok(key);
    assert.equal(findIncident([read([2], 8, 0)], key), 0);
    assert.equal(findIncident([read([1], 8)], key), -1);
    assert.equal(findIncident([read([2], 9)], key), -1);
    assert.equal(incidentKey(read([2], undefined)), null);
    assert.equal(findIncident([read([2], undefined)], "run:rank_silent:ranks_never_connected"), -1);
  },

  "block exclusions are scoped to the selected probe and make otherwise complete coverage partial"() {
    const data = snapshot();
    data.reading = { read: 2, total: 2, pending: 0 };
    const key = { launch: "L", group: [0, 1], step: 3 };
    const hit = { ...key, kind: "replica_activation_mismatch", blocks: ["a"], numbers: { a: { 0: {}, 1: {} } } };
    const entry = { ...key, compared: [0, 1], result: "differ", can_raise: true, blocks_compared: 1,
      blocks_not_compared: { b: "dtype", c: "shape", d: "not read on rank 1", "secret.name": "private instructions" },
      blocks_not_compared_total: 21 };
    const probe = data.status.replica.probe = { v: 2, steps: {count: 1}, compared: { count: 1, can_raise: 1 },
      differ: { entries: [entry] }, incidents: [hit] };
    data.incidents = [hit];
    const row = () => detectorRegister(data).rows.find(r => r.kind === hit.kind);
    assert.equal(row().state, "partial");
    for (const text of [row().reasons.join(" "), inspect(hit, data)["Evidence"]]) {
      assert.match(text, /21 blocks/);
      assert.match(text, /dtype.*shape.*not read on rank 1/);
      assert.doesNotMatch(text, /secret|private instructions/i);
    }
    delete entry.blocks_not_compared;
    delete entry.blocks_not_compared_total;
    assert.equal(row().state, "checked");
    probe.differ.entries.push({ ...entry, launch: "other", blocks_not_compared: { x: "shape" } });
    assert.doesNotMatch(inspect(hit, data)["Evidence"], /shape/);
    assert.match(incidentSentence({ ...hit, group: [0, 1, 2] }), /on ranks 0, 1\.$/);
  },

  "probe totals distinguish omitted names from exclusions and the statistics preview"() {
    const data = snapshot();
    data.reading = { read: 2, total: 2, pending: 0 };
    const key = { launch: "L", group: [0, 1], step: 3 };
    const blocks = Array.from({ length: 20 }, (_, i) => "blocks." + i);
    blocks[1] = "password=hidden";
    const numbers = Object.fromEntries(blocks.map(b => [b, { 0: {}, 1: {} }]));
    const hit = { ...key, kind: "replica_activation_mismatch", blocks, blocks_total: 25, numbers };
    const entry = { ...key, compared: [0, 1], result: "differ", can_raise: true, blocks_not_compared: { other: "shape" } };
    data.status.replica.probe = { v: 2, steps: { count: 1 }, compared: { count: 1, can_raise: 1 },
      differ: { entries: [entry] }, incidents: [hit] };
    data.incidents = [hit];
    const facts = inspect(hit, data);
    const note = detectorRegister(data).rows.find(r => r.kind === hit.kind).members[0].note;
    for (const text of [facts["Differing blocks"], note]) assert.match(text, /25.*20.*5 omitted/);
    assert.match(incidentSentence(findingProof(hit, false).item), /blocks.0 and 24 more/);
    assert.match(facts.Evidence, /1 block excluded/);
    assert.match(facts.Preview, /3 blocks/);
    assert.doesNotMatch(JSON.stringify(facts), /password|hidden/);
    for (const invalid of [2 ** 53, 19, 25.75, "25"]) {
      hit.blocks_total = invalid;
      assert.doesNotMatch(inspect(hit, data)["Differing blocks"], /omitted/);
    }
  },

  "the list defers settings verification to the run without polling for omitted reports"() {
    const { status, summary } = snapshot();
    const run = { run_id: "trial", last_step: 9, incidents: {}, state: "active" };
    const duplicate = { kind: "duplicate_batches", step: 1, ranks: [0, 1] };
    status.incidents = [duplicate];
    status.run_state = { state: "healthy", reasons: [{ code: "incidents", kinds: ["duplicate_batches"] }] };
    summary.last_step = 9;
    const kept = { summary, status, last: 9, first: 0, at: 1, counts: {}, incidents: [duplicate] };
    assert.deepEqual(reportsAsked(run, kept), []);
    const list = () => {
      const data = incidentEvidence(null, summary, status, [], "listing");
      assert.equal(data.pending, false);
      return listingModel({ entries: [listedEntry(run, { ...kept, ...data })] }, null, 1).rows[0];
    };
    const row = list();
    assert.equal(row.view.mark, "not_checked");
    assert.equal(row.category, "partial");
    assert.match(row.view.counts, /open the run/i);
    assert.deepEqual(row.view.incidents, []);
    status.incidents.push({ kind: "job_stalled", step: 3 });
    const both = list();
    assert.equal(both.category, "look");
    assert.deepEqual(both.view.incidents.map(i => i.kind), ["job_stalled"]);
    assert.match(both.findings.join(" "), /open the run/i);
  },
};
