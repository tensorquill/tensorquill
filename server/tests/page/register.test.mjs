import assert from "node:assert/strict";
import { groupNotChecked } from "../../ui/js/logic/checked.js";
import { detectorRegister, filterDetectors } from "../../ui/js/logic/register.js";
import * as detectors from "../../ui/js/logic/register.js";
import { incidentEvidence } from "../../ui/js/logic/incidents.js";
import { KIND_CLASS } from "../../ui/js/logic/kinds.js";
import { serverKind } from "../../ui/js/logic/local-report.js";

function read(size = 2) {
  const status = { run_id: "r", world_size: size, summary: "finished", written_at_ms: 500,
    ranks: Array.from({ length: size }, (_, rank) => ({ rank, state: "finished", attempt: rank + 1, last_step: 359 })),
    replica: { v: 1, covers: {}, training_parts: {}, made_with: { judge_revision: 9, columns_not_read: 8,
      numerical_settings: 2, activation_compare: 1, batch_plan: 1, loss_weighting: 1, drift_tolerance: 1e-6,
      whole_norms: 1, duplicate_window: 4096 }, tolerance: 1e-6, steps: [] }, ranks_compared: [] };
  const reports = status.ranks.map(({ rank, attempt, last_step }) => {
    status.replica.covers[rank] = [attempt, last_step];
    status.replica.training_parts[rank] = 1;
    const kind_checks = Object.fromEntries(Object.keys(KIND_CLASS).filter(serverKind).map((k) =>
      [k, ["grad_spike", "repeated_steps", "non_finite"].includes(k)
        ? { value: "checked", enough_history: true } : { value: "not_configured", enough_history: false }]));
    return { rank, run_id: "r", attempt, last_step, training_parts: 1, judge_revision: 9, thresholds: { spike_sustain: 3, drift_tolerance: 1e-6 }, kind_checks,
      incidents: [], not_checked: [] };
  });
  const ranks = status.ranks.map(entry => ({ ...entry, entry, report: {
    attempt: entry.attempt, last_step: entry.last_step, training_parts: 1, threshold_group: 0 } }));
  return { runId: "r", status, reports, ranks, summary: { run_id: "r", ranks }, readAt: 500, withReports: true, notRead: [],
    reading: { total: size, read: size, failed: [], earlier: [], pending: 0 }, pending: false, incidents: [] };
}

const spike = { kind: "grad_spike", step: 190, rank: 0, attempt: 1, spike_steps: [190, 286], spike_count: 2, proven: "gpu" };
const row = (register, kind) => register.rows.find(r => r.kind === kind);

export const tests = {
  "listed records remain independent of the registered detector denominator and unavailable checks"() {
    const data = read();
    data.incidents = [spike];
    data.reports[0].incidents = [spike];
    const model = detectorRegister(data);
    const totals = detectors.detectorSummary(model);
    assert.deepEqual(totals, { invariant: 0, anomaly: 0, observation: 1, unknown: 0, clear: 4, unchecked: 39 });
    const hit = row(model, "grad_spike");
    const checked = row(model, "repeated_steps");
    assert.equal(detectors.detectorStatus(hit, model.checked), "checked");
    assert.equal(detectors.detectorStatus(checked, model.checked), "clear");
    assert.equal(detectors.detectorStatus(checked, null), "checked");
    for (const change of [{ localGroups: 1 }, { groupsTotal: null }, { groupsTotal: 1 }]) {
      assert.equal(detectors.detectorStatus({ ...checked, ...change }, model.checked), "checked");
    }
    const stale = detectors.detectorSummary(detectorRegister(data, true));
    assert.deepEqual(stale, { ...totals, clear: null, unchecked: null });
    data.incidents.push({ rank: 0, kind: "unregistered", step: 0 });
    assert.deepEqual(detectors.detectorSummary(detectorRegister(data)), { ...stale, unknown: 1 });
    data.reports[0].incidents.push(data.incidents[1]);
    const withExtra = detectors.detectorSummary(detectorRegister(data));
    assert.equal(withExtra.unknown, 1);
    assert.equal(withExtra.unchecked, 39);
    assert.equal(withExtra.clear, 4);
    data.incidents.push({ ...spike, kind: "repeated_steps" }, { ...spike, kind: "update_spike" });
    assert.deepEqual(filterDetectors(detectorRegister(data).rows, { state: "findings" }).map(r => r.kind),
      ["repeated_steps", "update_spike", "grad_spike", "unregistered"]);
  },

  "a reader refusal is protected at every length and at every contributing rank"() {
    const data = read(1);
    const report = data.reports[0];
    const see = (kind, check, extra, text, partial) => {
      const gap = {check, step:0, kinds:[kind], ...extra, reason:text};
      report.not_checked = [gap];
      report.kind_checks[kind] = partial || {value:"unavailable",check,reason:text};
      const model = detectorRegister(data);
      const entry = model.parts.notChecked.find(item => item.kind === kind);
      const display = [row(model,kind).reasons.join(" "), entry.reason, groupNotChecked([entry])[0].reason];
      for (const shown of display) {
        assert.doesNotMatch(shown,/node17|101, 102|indices=|private prose/);
        assert.match(shown,/withheld/i);
      }
      assert.equal(entry.detail,undefined);
      if (!partial) {
        for (const [checked, missing] of [[check, "other"], [undefined, check], ["other", check]]) {
          report.not_checked = [{...gap, check:missing}];
          report.kind_checks[kind] = {value:"unavailable", check:checked, reason:text};
          const mismatched = detectorRegister(data);
          assert.doesNotMatch(JSON.stringify([row(mismatched,kind).reasons, mismatched.parts.notChecked]), /node17|101, 102|indices=|private prose/);
        }
        report.kind_checks[kind] = {value:"unavailable",check,reason:text};
      }
    };
    for (const body of ["indices=[2]", "on node17.cluster.example.org for sample indices [101, 102]", "private prose ".repeat(30)]) {
      const gradient = "gradient not read for weight: gradient reader remote: " + body;
      see("grad_spike","gradients",{parameters:["weight"]},gradient);
      see("stalled_weights","gradients",{parameters:["weight"],kinds:["grad_spike"]},gradient,
        {value:"checked",parameters_not_judged:["weight"]});
      const attention = "the probe read no attention of block: attention reader remote: " + body;
      see("attention_collapse","attention_not_read",{modules:["block"],coverage:"none"},attention);
      see("attention_collapse","attention_not_read",{modules:["block"],coverage:"none"},
        "the probe read no attention of block: switching it raised RuntimeError: " + body);
      see("attention_collapse","attention_not_read",{readers:["reader"],coverage:"none"},
        "the attention reader reader failed: its modules() raised RuntimeError: " + body);
      see("attention_collapse","attention_not_read",{modules:["block"],coverage:"partial",kinds:undefined},attention,
        {value:"checked",modules_not_judged:["block"]});
      see("moe_imbalance","router",{routers:["gate"]},'router gate is not counted: routers="auto" matched Gate (pair) but cannot name its routers: ' + body);
      see("routing_entropy_collapse","token_entropy",{routers:["gate"],routers_read:0},
        "router gate is not read: router reader pair: " + body + ": to have it read, use logits");
    }
  },

  "a checkpoint gap from an earlier attempt never receives the current report's attempt"() {
    const data = read(1);
    const report = data.reports[0];
    const kind = "resume_incomplete";
    const reason = "the model's tensors of the checkpoint loaded inside attempt 0, at step 1, not compared: checkpoint reader archive (saved_names): ValueError: private prose";
    report.kind_checks[kind] = {value:"unavailable",check:"resume_state",reason};
    report.not_checked = [{check:"resume_state",step:1,rank:0,reason}];
    const model = detectorRegister(data);
    const entry = model.parts.notChecked.find(item => item.kind === kind);
    for (const shown of [entry.reason, ...row(model,kind).reasons]) {
      assert.match(shown,/saved_names.*ValueError.*step 1.*withheld/);
      assert.doesNotMatch(shown,/attempt|private prose/);
    }
  },

  "checkpoint reader failures retain scope without forwarding exception payloads to any coverage preview"() {
    const data = read(2);
    const report = data.reports[1];
    const kind = "resume_incomplete";
    data.reports[0].kind_checks[kind] = {value:"checked",enough_history:true};
    for (const cause of ["indices=[2]", "cannot recover names on node17.cluster.example.org for sample indices [101, 102]"]) {
      const reason = "the model's tensors of the checkpoint loaded inside attempt 2, at step 1, not compared: " +
        "checkpoint reader archive (saved_names): ValueError: " + cause;
      report.kind_checks[kind] = { value: "unavailable", check: "resume_state", reason };
      const gap = { check: "resume_state", rank: 1, step: 1, reason };
      for (const gaps of [[gap], [], [{...gap, rank: 0}]]) {
        report.not_checked = gaps;
        const model = detectorRegister(data);
        const entry = model.parts.notChecked.find(item => item.kind === kind);
        const shown = JSON.stringify([row(model,kind).reasons, entry.reason, groupNotChecked([entry])]);
        assert.doesNotMatch(shown, /node17|101, 102|indices=/);
        assert.match(shown, /withheld/i);
        assert.deepEqual(entry.ranks, [1]);
      }
    }
  },

  "corroboration belongs to every contributing rank and to the exact typed reader subjects"() {
    const data = read(2);
    const kind = "attention_collapse";
    const reason = "blocks.1 was not put back after the probe at step 1: its restore raised RuntimeError, so it may still hold what the attention reader switched it to";
    const gap = {check:"attention_not_read", step:1, coverage:"partial", modules:["blocks.1"], reason};
    for (const report of data.reports) {
      report.kind_checks[kind] = {value:"checked", modules_not_judged:["blocks.1"]};
      report.not_checked = [gap];
    }
    const detail = name => detectorRegister(data).parts.notChecked.find(e => e.kind === name)?.detail;
    assert.ok(detail(kind)?.includes(reason));
    const peer = data.reports[1];
    for (const invalid of [{...gap, rank:0}, {...gap,step:4}, {...gap,modules:["blocks.2"]}, {...gap,kinds:[kind]}, {...gap,kinds:["other"]}]) {
      peer.not_checked = [invalid];
      assert.equal(detail(kind),undefined);
    }
    peer.not_checked = [gap];
    peer.kind_checks[kind].modules_not_judged = ["blocks.2"];
    assert.equal(detail(kind),undefined);
    const long = "gradient not read for remote: gradient reader remote: RuntimeError; weight: reading its main_grad raised RuntimeError";
    for (const report of data.reports) {
      report.kind_checks.stalled_weights = {value:"checked", parameters_not_judged:["remote","weight"]};
      report.not_checked = [{check:"gradients", kinds:["grad_spike"], parameters:["remote","weight"], step:2, reason:long}];
    }
    assert.ok(detail("stalled_weights")?.includes(long));
    peer.kind_checks.stalled_weights.parameters_not_judged = ["other"];
    assert.equal(detail("stalled_weights"),undefined);
  },

  "an idle router does not hide a second router's logits remedy or permit a checked count refusal"() {
    const data = read(1);
    const report = data.reports[0];
    const kind = "routing_entropy_collapse";
    const reason = "router gates.0 was asked for and never called in a training step recorded, so its token entropy was not read; " +
      "router gates.1 is not read: router reader pair: its output at step 0 supplied usable logits for 0 of 1 forwards: to have it read, name in its place a module whose output is the router's logits " +
      "(an nn.Linear gate inside it), with no indices=: routers={'<that module>': tensorquill.Router(3, 2)}, or keep it and give it two functions of its output, " +
      "indices= returning the chosen expert ids and logits= returning its pre-softmax logits of width 3: tensorquill.Router(3, 2, indices=..., logits=...)";
    const gap = {check:"token_entropy",step:0,routers:["gates.0","gates.1"],routers_read:1,kinds:[kind],reason};
    report.kind_checks[kind] = {value:"checked"};
    report.not_checked = [gap];
    const detail = name => detectorRegister(data).parts.notChecked.find(e => e.kind === name)?.detail;
    assert.equal(detail(kind),reason);
    gap.routers_read = 0;
    assert.equal(detail(kind),undefined);
    const count = 'router gates.1 is not counted: routers="auto" reads the chosen experts at output[2], and found a float32 tensor, not integer expert indices. ' +
      'routers="auto" chose this router for model.Pair (pair). To count it, pass routers={' +
      "'gates.1': tensorquill.Router(3, 2, indices=...)} by hand with a function that returns the chosen expert indices from its output";
    report.not_checked = [{check:"router",step:0,routers:["gates.1"],kinds:["moe_imbalance"],reason:count}];
    report.kind_checks.moe_imbalance = {value:"checked"};
    assert.equal(detail("moe_imbalance"),undefined);
  },

  "the watched two-rank run has five sufficient kinds, one group and two exact observations"() {
    const data = read();
    data.incidents = [spike];
    data.reports[0].incidents = [spike];
    const model = detectorRegister(data);
    assert.deepEqual([model.total, model.checked, model.fired, model.groups, model.occurrences], [44, 5, 1, 1, 2]);
    const hit = row(model, "grad_spike");
    assert.deepEqual([hit.state, hit.through, hit.eligible, hit.affected], ["checked", 359, [0, 1], [0]]);
    assert.equal(row(model, "hardware_errors").state, "not_configured");
    assert.deepEqual(filterDetectors(model.rows, { state: "findings", query: "gradient", cls: "observation", rank: 0 }), [hit]);
    assert.deepEqual(filterDetectors(model.rows, { state: "findings", rank: 1 }), []);
    assert.equal(model.total, 44);
  },

  "a faster rule, unresolved history, contradictory typed groups and a stale peer survive together"() {
    const data = read(3);
    const hit = { rank: 0, attempt: 1, step: 0, kind: "hardware_errors", xid: [79] };
    data.incidents.push(hit);
    data.reports[0].kind_checks.hardware_errors = { value: "checked", enough_history: false, records: 1, records_needed: 2 };
    data.reports[1].kind_checks.hardware_errors = { value: "checked" };
    data.reports[2].kind_checks.hardware_errors = { value: "unavailable", reason: "counter failed" };
    data.ranks[1].report.threshold_group = 1;
    data.reading = { total: 3, read: 2, failed: [2], pending: 0, earlier: [{rank: 2, step: 359, at: 350}] };
    const model = detectorRegister(data);
    const actual = row(model, "hardware_errors");
    assert.deepEqual([actual.state, actual.groups, actual.affected], ["incompatible", 1, [0]]);
    assert.ok(actual.reasons.length >= 4);
    assert.equal(model.checked, null);
    assert.equal(model.parts.clear.includes("repeated_steps"), false);
    assert.ok(model.parts.fired[0].reason);
    data.ranks[1].report.threshold_group = 0;
    data.reading = { total: 3, read: 3, failed: [], pending: 0, earlier: [] };
    assert.equal(row(detectorRegister(data), hit.kind).state, "partial");
    for (const report of data.reports) report.kind_checks.hardware_errors = { value: "checked", enough_history: false };
    assert.equal(row(detectorRegister(data), hit.kind).state, "warming");
    data.incidents = [];
    for (const report of data.reports) report.kind_checks.hardware_errors = { value: "checked" };
    assert.equal(row(detectorRegister(data), hit.kind).state, "unknown");
    assert.ok(!detectorRegister(data).parts.clear.includes(hit.kind));
  },

  "a rejected, stale, limited or superseded report cannot clear a check or move its covered prefix"() {
    for (const change of [
      d => { d.reading.failed.push(1); },
      d => { d.reading.pending = 1; },
      d => { d.reading.limited = [1]; },
      d => { d.reading.earlier.push({ rank: 1, step: 359, at: 450 }); },
      d => { d.ranks[1].entry.attempt_without_steps = true; },
      d => { d.ranks[1].entry.capture_stopped = {step: 359}; },
      d => { d.ranks[1].report.history_changed = true; },
      d => { d.reports[1].training_parts = 2; },
      d => { d.reports[1].run_id = "other"; },
      d => { d.ranks[1].report.threshold_group = undefined; },
      d => { d.reports[1].thresholds.spike_sustain = "3"; },
      d => { d.reports.pop(); },
      d => { d.summary.ranks_omitted = 1; },
      d => { d.status.world_size = 3; },
      d => { d.pending = true; },
    ]) {
      const data = read();
      change(data);
      const model = detectorRegister(data);
      assert.notEqual(row(model, "grad_spike").state, "checked", String(change));
      assert.ok(!model.parts.clear.includes("grad_spike"));
    }
    const data = read();
    data.incidents.push(spike);
    data.reports[0].incidents = [spike];
    assert.equal(row(detectorRegister(data, true), "grad_spike").state, "stale");
    assert.equal(row(detectorRegister(data, true), "grad_spike").historical, true);
    data.ranks[1].last_step = 375;
    const prefix = row(detectorRegister(data), "grad_spike");
    assert.equal(prefix.through, 359);
    assert.notEqual(prefix.state, "checked");
    data.ranks[1].report.history_changed = true;
    assert.deepEqual(row(detectorRegister(data), "grad_spike").eligible, [0]);
    data.ranks[0].report.history_changed = true;
    assert.equal(row(detectorRegister(data), "grad_spike").historical, true);
  },

  "the watcher can stand alone, while an unwatched rank, stopped watcher and unread input prevent a clear result"() {
    const data = read();
    data.reports = [];
    data.ranks.forEach(r => r.report = null);
    const watch = d => row(detectorRegister(d), "job_stalled");
    assert.equal(detectorRegister(data).checked, null);
    assert.equal(watch(data).state, "checked");
    assert.equal(row(detectorRegister(data), "grad_spike").state, "pending");
    data.status.ranks[1].liveness = "not_checked";
    data.status.ranks[1].liveness_reason = "no beat file";
    assert.deepEqual([watch(data).state, watch(data).eligible], ["partial", [0]]);
    data.status.summary = "server_stopped";
    data.status.ranks[0].state = "active";
    assert.equal(watch(data).state, "unavailable");
    data.status.summary = "active";
    data.notRead = ["ranks[].last_step"];
    assert.equal(watch(data).state, "unavailable");
    data.status = null;
    assert.equal(watch(data).state, "unavailable");
  },

  "late comparisons follow every training part, compared ranks and withheld inputs"() {
    const data = read();
    const { replica } = data.status;
    const cross = kind => row(detectorRegister(data), kind);
    const duplicate = "duplicate_batches", probe = "replica_activation_mismatch";
    replica.probe = { steps: { count: 2 }, compared: { count: 2, can_raise: 2 } };

    replica.steps = [{ step: 2, launch:"L", group:[0,1], coverage: "complete", fingerprints: "agree" }];
    replica.probe.differ = { entries: [{ step: 2, launch:"L", group:[0,1], observed:[0,1], can_raise:true },
      { step: 3, launch:"L", group:[0,1], observed:[0,1], can_raise:true }] };
    data.status.ranks_compared = [0, 1];
    for (const kind of [duplicate, probe, "replica_drift"]) assert.equal(cross(kind).state, "checked");
    replica.made_with.drift_tolerance = 2e-6;
    assert.notEqual(cross(duplicate).state, "checked");
    replica.made_with.drift_tolerance = 1e-6;
    replica.training_parts[1] = 2;
    for (const kind of [duplicate, probe, "replica_drift"]) assert.equal(cross(kind).state, "pending");
    replica.training_parts[1] = 1;
    data.status.ranks_compared = [];
    assert.equal(cross(duplicate).state, "not_configured");
    data.status.ranks_compared = [0, 1];
    replica.columns_not_read = { 1: { data_json: {}, extra_json: {} } };
    for (const kind of [duplicate, probe, "replica_drift"]) assert.equal(cross(kind).state, "unavailable");
    assert.equal(cross("job_stalled").state, "checked");
    delete replica.columns_not_read;
    replica.probe.compared.can_raise = 0;
    assert.equal(cross(probe).state, "unavailable");
    replica.probe.compared.can_raise = 1;
    assert.equal(cross(probe).state, "partial");
    replica.steps.push({ coverage: "insufficient", missing: [1] });
    assert.equal(cross("replica_drift").state, "partial");
  },

  "source identity merges peers with different measurements, keeps named entities separate and preserves unlisted observations"() {
    const data = read();
    const first = { ...spike, parameters: [{name: "a", ratio: 27}], spike_count: 21 };
    const peer = { ...spike, rank: 1, attempt: 2, parameters: [{name: "a", ratio: 31}] };
    const other = { ...peer, parameters: [{name: "b"}], spike_steps: [], spike_count: 0 };
    data.incidents = [first, peer, other];
    const model = detectorRegister(data);
    const hit = row(model, "grad_spike");
    assert.deepEqual([model.groups, model.occurrences, hit.affected], [2, 3, [0, 1]]);
    assert.equal(hit.groups, 2);
    assert.match(hit.members[0].note, /2 of 21/);
    data.incidents = [{ kind: "job_stalled", step: 25, ranks: [{rank: 0}, {rank: 1}] },
      { kind: "future_rule", step: 0, rank: 1 }, { kind: "__proto__", rank: 0 }];
    const unknown = detectorRegister(data);
    assert.equal(unknown.rows.length, 46);
    assert.deepEqual([unknown.total, unknown.fired, unknown.groups, unknown.occurrences], [44, 1, 3, null]);
    assert.equal(row(unknown, "__proto__").registered, false);
    assert.equal(row(unknown, "future_rule").state, "unknown");
    assert.deepEqual(row(unknown, "job_stalled").affected, [0, 1]);
    assert.equal(unknown.rows[0].groups, 1);
  },

  "file gaps and explicitly supplied findings do not join or inflate live totals"() {
    const data = read();
    const kind = "collective_hang";
    const subject = { source_kind: "rank_file", scope: [0], generated_at_utc: "2026-12-29T00:00:00Z",
      identity: { ranks: [{ rank: 0 }] }, omissions: { findings: 0 },
      payload: { findings: [{ kind, step: null, occurrences: null, members: [], in_scope: [], index: 1 }] },
      coverage: { offline_checks: [{check: kind, value: "checked", enough_history: true}], world_size: 2,
        offline_waiting: [], offline_disabled: [], external: { flight_recorder: "carried", traincheck: "read_error" },
        origins: {}, missing: [1], degraded: [], file_results: { flight_recorder: { problem_count: 1, ignored_before_buffer_start: 0 } },
        flight_recorder: { dumped_ranks: [0], incomplete_dumps: true } } };
    const local = { subject, match: "exact" };
    const register = detectorRegister(data, false, local);
    const item = row(register, kind);
    assert.deepEqual([item.state, item.localGroups, item.localOccurrences], ["partial", 1, null]);
    assert.deepEqual(item.expected, []);
    assert.equal(row(register, "traincheck_violation").state, "unavailable");
    assert.deepEqual([register.checked, register.groups], [5, 0]);
    assert.ok(item.local.length);
    assert.ok(filterDetectors(register.rows, { state: "findings" }).includes(item));
    assert.equal(row(detectorRegister(data, false, { ...local, match: "historical" }), kind).state, "historical");
    assert.equal(row(detectorRegister(data, false, { ...local, match: "incompatible" }), kind).state, "incompatible");
    const removed = row(detectorRegister(data), kind);
    assert.deepEqual([removed.state, removed.localGroups, removed.local], ["not_configured", 0, []]);
  },

  "a replaced attempt, malformed identity or foreign status cannot date a retained hit as current"() {
    for (const corrupt of [
      d => { d.ranks[0].entry.attempt = 10; },
      d => { d.status.run_id = "elsewhere"; },
      d => { d.summary.run_id = "elsewhere"; },
      d => { d.reports.push(d.reports[0]); },
      d => { d.reports[0].behind = true; },
      d => { d.status.ranks.push(d.status.ranks[0]); },
      d => { d.ranks[0].report.threshold_group = null; },
    ]) {
      const data = read(1);
      data.incidents.push(spike);
      corrupt(data);
      const model = detectorRegister(data);
      const hit = row(model, "grad_spike");
      assert.equal(model.checked, null, String(corrupt));
      assert.equal(hit.historical, true, String(corrupt));
      assert.equal(hit.through, null, String(corrupt));
      assert.ok(hit.reasons.length);
      assert.equal(hit.groups, 1);
    }
  },

  "independent gaps stay beside a hit and evidence from a replaced comparison stays historical"() {
    const data = read(1);
    const kind = "grad_spike";
    data.incidents = [spike];
    data.reports[0].not_checked = [{ kinds: [kind], reason: "incomplete inputs" }, { kinds: [kind], reason: "unread probe" }];
    const item = row(detectorRegister(data), kind);
    assert.equal(item.state, "partial");
    assert.ok(item.reasons.some(r => r.includes("incomplete inputs")));
    assert.ok(item.reasons.some(r => r.includes("unread probe")));
    const comparison = read();
    comparison.incidents = [{ kind: "duplicate_batches", ranks: [0,1], step: 0 }];
    comparison.status.replica.training_parts[1] = 3;
    assert.equal(row(detectorRegister(comparison), "duplicate_batches").historical, true);
  },

  "unread probe input on a rank and restart comparison gaps override positive coverage"() {
    const data = read();
    const kind = "replica_activation_mismatch";
    data.status.replica.probe = { steps: {count: 1}, compared: {count: 1, can_raise: 1} };
    data.reports[0].not_checked = [{ kinds: [kind], check: "columns_not_read", reason: "extra_json omitted" }];
    assert.equal(row(detectorRegister(data), kind).state, "unavailable");
    data.reports[0].not_checked = [];
    data.status.replica.probe.compared = { count: 0, can_raise: 1 };
    assert.notEqual(row(detectorRegister(data), kind).state, "checked");
    data.status.ranks_compared = [0,1];
    data.status.cross_rank_unread = {unsupported: true};
    assert.notEqual(row(detectorRegister(data), "duplicate_batches").state, "checked");
    assert.equal(row(detectorRegister(data), "job_stalled").state, "checked");
  },

  "the register preserves missing peers and keeps separately reported reasons with a common rank scope"() {
    const data = read();
    const hardware = row(detectorRegister(data), "hardware_errors");
    assert.deepEqual(hardware.expected, [0, 1]);
    assert.equal(hardware.reasons.length, 1);
    data.status.missing_ranks = [2];
    data.status.world_size = 3;
    data.incidents = [{ kind: "rank_silent", ranks: [], missing_ranks: [2], step: 10 }];
    const absent = row(detectorRegister(data), "rank_silent");
    assert.deepEqual([absent.state, absent.affected, absent.expected], ["partial", [2], [0, 1, 2]]);
  },

  "a rank can supply an early check, a named omission and a missing measurement at the same time"() {
    const data = read(1);
    const kind = "grad_spike";
    data.incidents.push(spike);
    data.reports[0].kind_checks[kind] = { value: "checked", enough_history: false, records: 11, records_needed: 13 };
    data.reports[0].not_checked = [{ check: "clip_groups", kinds: [kind], reason: "probe failed" }];
    const hit = row(detectorRegister(data), kind);
    assert.equal(hit.state, "partial");
    assert.ok(hit.reasons.some(r => r.includes("11") && r.includes("13")));
    assert.ok(hit.reasons.some(r => r.includes("probe failed")));
  },

  "unknown labels and gap previews isolate controls and withhold private text from discovery"() {
    const data = read(1);
    data.incidents = [{ kind: "next\u202echeck", step: 4 }, { kind: "Bearer private-value", step: 6 }];
    data.reports[0].kind_checks.grad_spike = { value: "unavailable", reason: "failed in /home/private/file" };
    const model = detectorRegister(data);
    assert.equal(filterDetectors(model.rows, {query: "private-value"}).length, 0);
    assert.ok(!row(model, "grad_spike").reasons.join("").includes("/home/"));
    assert.ok(!model.rows.some(r => r.name.includes("\u202e") || r.name.includes("private-value")));
  },
  "subgroups and failed probe peers name only the ranks whose observations survived"() {
    const data = read(3);
    const replica = data.status.replica;
    const step = { launch: "L", step: 17, group: [0, 1], coverage: "complete", fingerprints: "agree" };
    replica.steps = [step];
    const drift = () => row(detectorRegister(data), "replica_drift");
    assert.deepEqual([drift().state, drift().eligible], ["partial", [0, 1]]);
    replica.steps.push({ ...step, launch: null, group: [1, 2] }, null);
    assert.deepEqual(drift().eligible, [0, 1]);
    replica.steps = [step, { ...step, group: [1, 2], launch: "L2" }];
    assert.notEqual(drift().state, "checked");
    const kind = "replica_activation_mismatch";
    const probe = replica.probe = { steps: { count: 1 }, compared: { count: 1, can_raise: 1 } };
    const get = () => row(detectorRegister(data), kind);
    assert.deepEqual(get().eligible, []);
    assert.notEqual(get().state, "checked");
    const entry = { ...step, can_raise: true, group: [0, 1, 2], observed: [0, 1], missing: [2] };
    probe.differ = { entries: [entry] };
    const item = { kind, launch: "L", step: 17, group: [0, 1, 2], numbers: { block: { 0: {}, 1: {} } } };
    data.incidents = probe.incidents = [item];
    assert.deepEqual([get().eligible, get().affected, get().state], [[0, 1], [0, 1], "partial"]);
    assert.match(get().reasons.join(" "), /rank 2/i);
    assert.deepEqual(filterDetectors([get()], {rank: 2}), []);
    probe.not_run = [null, { rank: 2, reason: "failure" }];
    probe.differ.entries.push(null);
    assert.deepEqual(get().eligible, [0, 1]);
    assert.match(get().reasons.join(" "), /failure/);
    assert.equal(row(detectorRegister(data), "grad_spike").state, "checked");
    delete item.numbers;
    assert.deepEqual(get().affected, [0,1]);
    entry.compared = [0,1];
    delete entry.observed;
    assert.deepEqual(get().eligible, [0,1]);
    entry.launch = "elsewhere";
    assert.deepEqual(get().affected, []);
    assert.ok(get().reasons.some(r => r.includes("Affected ranks unknown")));
    replica.batch_plan = {v:1,categories:{units:{},plan_inconsistent:{},other:null},not_checked:[],incidents:[],check:{value:"checked"}};
    assert.equal(row(detectorRegister(data), "grad_spike").state,"checked");
  },

  "replica parameter names distinguish source groups and truncated probes preserve explicit totals"() {
    const data = read();
    const get = kind => row(detectorRegister(data), kind);
    const item = { kind: "replica_drift", step: 4, rank: 0, parameters: {a: 1} };
    data.incidents = [item, { ...item, rank: 1, parameters: {a: 2} }, { ...item, rank: 1, parameters: {b: 1} }];
    assert.equal(get(item.kind).groups, 2);
    const kind = "replica_activation_mismatch";
    for (const [total, listed] of [[60, 20], [3, 1]]) {
      const incidents = Array.from({length: listed}, (_, i) => ({ kind, group: [0,1], launch: "L", step: i * 10, last_step: i * 10 + 8, steps: 3 }));
      data.status.replica.probe = { incidents, incidents_total: total };
      data.incidents = incidents;
      const r = get(kind);
      assert.deepEqual([r.groups, r.occurrences, r.members.length], [listed, listed * 2, listed]);
      assert.equal(r.groupsTotal, total);
      assert.match(r.members[0].note, /3.*8/);
    }
    for (const [k, facts] of [["duplicate_batches", {duplicated_steps: 5}], ["activation_spike", {affected_steps: 5}], ["stalled_weights", {stalled_steps: 5}]]) {
      data.incidents = [{kind:k,step:0,...facts}];
      assert.equal(get(k).occurrences, 1);
      assert.match(get(k).members[0].note, /5/);
    }
  },

  "same-step replacements are pending per member and a retained prior attempt is still supported"() {
    const data = read();
    const first = { ...spike, attempt: 0, parameters: [{ name: "a" }] };
    const peer = { ...first, rank: 1, attempt: 2 };
    data.incidents = [first, peer];
    data.listed = { run_id: "r", incidents: data.incidents };
    data.reports[0].incidents = [first];
    data.reports[1].incidents = [peer];
    const hit = () => row(detectorRegister(data), first.kind);
    const readHead = () => incidentEvidence(data.listed, data.summary, data.status, data.reports);
    for (const change of [{attempt: 1}, {parameters: [{ name: "b" }]}, {spike_steps: [190, 287]}, {spike_count: 3}]) {
      data.reports[0].incidents = [{...first, ...change}];
      assert.deepEqual(readHead().disputed, [0]);
      assert.equal(readHead().pending, true);
      assert.equal(hit().state, "pending");
      assert.deepEqual(hit().eligible, [1]);
      assert.deepEqual(hit().members.map(m => m.age), ["Pending", ""]);
    }
    data.reports[0].incidents = [Object.fromEntries(Object.entries(first).reverse())];
    assert.equal(readHead().pending, false);
    data.listed.incidents = [peer];
    assert.equal(hit().members[0].age,"Pending");
    data.listed.incidents = [first,peer];
    assert.deepEqual(hit().members.map(m => m.age), ["", ""]);
    data.reports[1].run_id = "another";
    assert.equal(readHead().pending, true);
    assert.deepEqual(readHead().disputed, [1]);
    assert.equal(hit().historical, false);
    assert.equal(hit().members[0].age, "");
    assert.match(hit().members[1].age, /Historical/);
    data.reading.earlier = [{rank:1,at:1200}];
    assert.equal(hit().members[1].age, "Pending");
    assert.deepEqual([detectors.detectorStep({step:0}),detectors.detectorStep({step: 5.2}),detectors.detectorStep({step: 2**54})], [0,null,null]);
    assert.equal(detectors.detectorLabel({kind: "Bearer private-value"}), "Label withheld");
    assert.equal(detectors.detectorLabel(first), "grad_spike");
    assert.deepEqual(detectors.displayIncident(first), first);
    const raw = { kind:"Bearer private-value", rank:0, attempt:2, step:0, sentence:"Bearer private-value" };
    assert.deepEqual(detectors.displayIncident(raw), { kind:"Label withheld", rank:0, attempt:2, step:0, class:"unknown" });
  },

  "local memory dates and evidence gaps remain independent of the reference and disabled files"() {
    const data = read();
    const subject = { source_kind: "records_folder", scope: [0,1], identity: {ranks:[0,1].map(rank => ({rank, launch:"L",attempt:"7"}))},
      generated_at_utc:"2026-12-29T00:00:00Z", payload:{findings:[]},omissions:{findings:0},
      coverage:{ external:{flight_recorder:"carried",traincheck:"not_configured"}, world_size:2,offline_checks:[{check:"memory_imbalance",value:"checked",enough_history:true}],
        offline_waiting:[], offline_disabled:["traincheck_violation"],missing:[],stopped:[],degraded:[],
        flight_recorder:{dumped_ranks:[0,1],incomplete_dumps:false}, file_results:{flight_recorder:{problem_count:2,ignored_before_buffer_start:4}},
        memory_inputs: [0,1].map(rank => ({rank,state:"checked",step:"9",attempt:rank?"7":"6",peak_allocated:"500"}))} };
    const get = (k="memory_imbalance") => row(detectorRegister(data,false,{subject,match:"exact"}), k);
    const c = subject.coverage;
    assert.equal(get().state, "historical");
    assert.match(get().local.join(" "), /attempt 6/);
    assert.equal(get("collective_hang").state,"partial");
    assert.match(get("collective_hang").local.join(" "), /2.*4/);
    c.memory_inputs[0].attempt = "7";
    c.stopped = [1];
    assert.equal(get().state,"partial");
    assert.match(get().local.join(" "), /stopped/i);
    c.stopped = [];
    subject.identity.ranks[0].launch = "other";
    assert.equal(get().state,"incompatible");
    subject.identity.ranks[0].launch = "L";
    c.memory_inputs[0] = {rank:0,state:"unavailable",reason:"not_recorded",peak_allocated:null};
    assert.match(get().local.join(" "), /not_recorded/);
    c.missing = [2];
    assert.equal(get("traincheck_violation").state, "not_configured");
    assert.match(get("traincheck_violation").local.join(" "), /rank 2/);
  },
  "only the retained member of the rank report receives that report's date"() {
    const data = read();
    const prior = {...spike, parameters:[{name:"layer"}]};
    const peer = {...spike,rank:1,attempt:2};
    const current = {...prior,step:350,spike_steps:[350],spike_count:1};
    data.reports[0].incidents = [prior];
    data.reports[0].last_step = 320;
    data.reports[1].incidents = [peer];
    data.reading = {total:2,read:1,failed:[0],pending:0,earlier:[{rank:0,step:320,at:1200}]};
    data.listed = {run_id:"r",incidents:[prior,peer]};
    const get = (item, stale = false) => {
      data.incidents = data.listed.incidents = [item,peer];
      return row(detectorRegister(data,stale),spike.kind);
    };
    for (const hit of [current,{...prior,attempt:0},{...prior,parameters:[{name:"other"}]},
      {...prior,spike_steps:[190,287]},{...prior,spike_count:3}]) {
      const selected = get(hit);
      assert.deepEqual(selected.members.map(m => m.age), ["Pending",""]);
      assert.match(selected.reasons.join(" "), /1970-01-01 00:00:01/);
      assert.equal(get(hit,true).members[0].age,"Pending");
    }
    assert.match(get(prior).members[0].age,/Historical.*1970-01-01 00:00:01/);
    assert.match(get(prior,true).members[0].age,/1970-01-01 00:00:01/);
    data.reading.earlier[0].at = null;
    assert.equal(get(prior).members[0].age,"Historical");
    data.reading.earlier[0].at = 1200;
    for (const invalid of [{run_id:"different"},{attempt:3},{last_step:319},{incidents:[]},{incidents:[null]}]) {
      const stored = data.reports[0];
      data.reports[0] = {...stored,...invalid};
      assert.equal(get(prior).members[0].age,"Pending");
      data.reports[0] = stored;
    }
    data.reports[0].incidents = [current];
    assert.equal(get(current).members[0].age,"Pending");
    data.reports.shift();
    assert.equal(get(prior).members[0].age,"Pending");
    data.reading = {total:2,read:1,failed:[],pending:1,earlier:[]};
    assert.equal(get(prior).members[0].age,"Pending");
    data.reading = {total:2,read:1,failed:[0],pending:0,earlier:[]};
    assert.equal(get(prior,true).members[0].age,"Pending");
  },

  "probe limitations survive every coverage path including unread columns and a cut withheld list"() {
    const data = read();
    const replica = data.status.replica;
    const kind = "replica_activation_mismatch";
    const get = () => row(detectorRegister(data),kind);
    for (const reason of ["cuda measurement unavailable","probe input was a callable","buffers differed"]) {
      replica.probe = {steps:{count:1},compared:{count:1,can_raise:0},not_checked:{reason}};
      assert.equal(get().state,"unavailable");
      assert.ok(get().reasons.includes(reason));
      assert.ok(get().reasons.some(text => text.includes("1 compared") && text.includes("0 could report")));
    }
    replica.probe = {steps:{count:7},compared:{count:7,can_raise:7},not_raised:[],
      not_raised_steps:{count:4,first:10,last:13},not_run:[null,{rank:1,reason:"failed on /private/value"}],
      not_checked:{reason:"failed at /home/private/value"}};
    const limits = () => {
      const text = get().reasons.join(" ");
      assert.match(text,/4 probe differences withheld/);
      assert.match(text,/10.*13/);
      assert.ok(!text.includes("/private/"));
      assert.notEqual(get().state,"checked");
      assert.equal(get().groups,0);
    };
    limits();
    replica.columns_not_read = {1:{extra_json:{records:4}}};
    limits();
    assert.equal(get().state,"unavailable");
    data.pending = true;
    limits();
    assert.equal(get().state,"pending");
    data.pending = false;
    replica.probe.compared.can_raise = 0;
    limits();
    replica.probe.not_checked.reason = "x".repeat(220);
    assert.ok(get().reasons.some(s => s.startsWith("xxx") && Array.from(s).length <= 160));
    replica.probe.not_checked.reason = null;
    limits();
  },

  "a parameter lead does not fill a capped total-norm list or create missing addresses"() {
    const data = read();
    const listed = Array.from({length:20}, (_,i) => 30+3*i);
    const first = {...spike,trigger:"parameter",step:20,spike_steps:listed,spike_count:21};
    data.incidents = [first,{...first,rank:1,attempt:2,spike_steps:[...listed,90]}];
    const get = () => row(detectorRegister(data),spike.kind);
    assert.deepEqual([get().groups,get().occurrences],[1,22]);
    assert.match(get().members[0].note,/20 of 21.*total/);
    assert.equal(get().members[1].note,"");
    data.incidents.pop();
    assert.equal(get().occurrences,21);
    first.spike_steps = [20,20,21];
    first.spike_count = 3;
    assert.deepEqual([get().occurrences,get().members[0].note],[2,""]);
    first.spike_steps = [NaN,0];
    assert.match(get().members[0].note,/1 of 3/);
    assert.equal(get().occurrences,2);
  },

  "supplied group totals remain independent of active filters and safely reject contradictions"() {
    const data = read();
    const kind = "replica_activation_mismatch";
    const incidents = [{kind,step:2,last_step:8,steps:4}];
    data.status.replica.probe = {incidents,incidents_total:3};
    data.incidents = [...incidents,spike,{...spike,rank:1,attempt:2}];
    const model = detectorRegister(data);
    const held = row(model,kind);
    assert.deepEqual([held.groups,held.groupsTotal,model.groups,model.groupsTotal,model.occurrences],[1,3,2,4,4]);
    assert.equal(filterDetectors(model.rows,{query:"grad_spike"}).length,1);
    assert.equal(model.groupsTotal,4);
    for (const invalid of [0,-2,1.5,null,2**53]) {
      data.status.replica.probe.incidents_total = invalid;
      const result = detectorRegister(data);
      assert.deepEqual([row(result,kind).groupsTotal,result.groupsTotal],[null,null]);
    }
    data.status.replica.probe.incidents_total = Number.MAX_SAFE_INTEGER;
    assert.equal(detectorRegister(data).groupsTotal,null);
    delete data.status.replica.probe.incidents_total;
    assert.equal(detectorRegister(data).groupsTotal,2);
    data.incidents = [];
    data.status.replica.probe = { incidents: [], incidents_total: 3 };
    const empty = detectorRegister(data);
    assert.deepEqual([empty.groups, empty.groupsTotal, empty.fired, empty.occurrences], [0,3,1,0]);
    assert.deepEqual(filterDetectors(empty.rows,{state:"findings"}),[row(empty,kind)]);
    assert.deepEqual(filterDetectors(empty.rows,{state:"findings",rank:0}),[]);
    assert.equal(row(empty,kind).members.length,0);
    assert.equal(empty.pending,true);
    assert.notEqual(row(empty,kind).state,"checked");
    assert.ok(!empty.parts.clear.includes(kind));
    data.status.replica.probe = { incidents: [], incidents_total: 1, steps:{count:1}, compared:{count:1,can_raise:1},
      differ:{entries:[{can_raise:true,group:[0,1],launch:"L",step:0,compared:[0,1]}]} };
    const addressed = detectorRegister(data);
    assert.equal(addressed.pending,true);
    assert.equal(row(addressed,kind).state,"pending");
    data.status.replica.probe.incidents_total = -1;
    const invalid = detectorRegister(data);
    assert.equal(invalid.fired,0);
    assert.deepEqual(filterDetectors(invalid.rows,{state:"findings"}),[]);
  },
  "a rollback preserves the exact repeat or resume member beyond the newest attempt's tip"() {
    for (const kind of ["repeated_steps", "resume_lr_change", "resume_data_mismatch", "resume_incomplete", "resume_config_mismatch"]) {
      const data = read(1);
      const report = data.reports[0], rank = data.ranks[0];
      report.last_step = rank.report.last_step = rank.last_step = rank.entry.last_step = 6;
      report.kind_checks[kind] = { value: "checked", enough_history: true };
      const member = { kind, attempt: 0, step: 7 };
      const get = (item = member) => {
        data.incidents = [{ ...item, rank: 0 }];
        data.listed = { run_id: data.runId, incidents: data.incidents };
        return row(detectorRegister(data), item.kind).members[0];
      };
      report.incidents = [member];
      assert.equal(get().source, "current", kind);
      assert.equal(get({...member,attempt:2}).source, "pending", kind);
      data.reading.earlier = [{ rank: 0, step: 6, at: 1200 }];
      assert.match(get().age, /Historical.*1970-01-01 00:00:01/);
      assert.equal(get({...member,step:8}).source, "pending", kind);
      for (const changed of [{attempt:1}, {attempt:undefined}, {attempt:-1}, {attempt:2**54}, {kind:"grad_spike"}]) {
        const item = {...member,...changed};
        report.incidents = [item];
        assert.equal(get(item).source, "pending", kind);
        data.reading.earlier = [];
        assert.equal(get(item).source, "pending", kind);
        data.reading.earlier = [{ rank: 0, step: 6, at: 1200 }];
      }
    }
  },

  "an over-cap probe preserves its finding and reported cause without inventing zero comparisons"() {
    const data = read();
    const kind = "replica_activation_mismatch";
    const stub = { v: 2, not_sent: "over_cap", not_checked:{check:"replica_probe"}, incidents: [{kind,step:0}], incidents_total:60 };
    const get = probe => {
      data.status.replica.probe = probe;
      data.incidents = probe.incidents ?? [];
      return row(detectorRegister(data), kind);
    };
    const capped = get(stub);
    assert.deepEqual([capped.state,capped.groups,capped.groupsTotal,capped.occurrences],["unavailable",1,60,1]);
    assert.equal(capped.members[0].item.step,0);
    assert.match(capped.reasons.join(" "), /over_cap/);
    for (const probe of [stub,{steps:{count:1}},{compared:{count:0,can_raise:0}},
      {steps:{count:1},compared:{count:1}},{steps:{count:1},compared:{can_raise:0}}]) {
      const reasons = get(probe).reasons.join(" ");
      assert.match(reasons,/counts unknown/);
      assert.doesNotMatch(reasons,/No comparable|0 could report/);
    }
    const zero = get({steps:{count:1},compared:{count:0,can_raise:0}});
    assert.equal(zero.state,"unavailable");
    assert.match(zero.reasons.join(" "),/No comparable/);
    data.pending = true;
    assert.match(get(stub).reasons.join(" "),/counts unknown/);
    data.pending = false;
    data.status.replica.columns_not_read = {1:{extra_json:{records:1}}};
    assert.match(get(stub).reasons.join(" "),/counts unknown/);
  },
  "the packed first-token requirement keeps its detector and rank scope alongside other coverage gaps"() {
    const data = read();
    const kind = "packed_first_token_supervised";
    const needs = "declared packed first-token targets";
    const reason = "needs " + needs;
    const peer = "target eligibility is missing";
    for (const report of data.reports) report.kind_checks[kind] = {value:"not_configured", needs};
    const summary = model => model.parts.notChecked.find(entry => entry.kind === kind)?.reason;
    let model = detectorRegister(data);
    assert.equal(summary(model), reason);
    assert.deepEqual(row(model,kind).reasons, ["Ranks 0, 1 · " + reason]);
    data.reports[1].kind_checks[kind] = {value:"unavailable",reason:peer};
    model = detectorRegister(data,true);
    assert.equal(summary(model), reason + "; " + peer);
    assert.ok(row(model,kind).reasons.includes("Rank 0 · " + reason));
    assert.ok(row(model,kind).reasons.includes("Rank 1 · " + peer));
    data.reports[1].kind_checks[kind].reason = "token=private";
    assert.equal(summary(detectorRegister(data)), reason + "; Private detail withheld.");
    data.reports[1].kind_checks[kind].reason = peer;
    const item = {kind,rank:1,attempt:2,step:7};
    data.incidents = data.reports[1].incidents = [item];
    model = detectorRegister(data);
    const fired = model.parts.fired.find(entry => entry.kind === kind);
    assert.ok(fired.reason.includes("Rank 0 · " + reason));
    assert.ok(fired.reason.includes(peer));
    data.reports[1].kind_checks[kind] = {value:"unavailable",needs};
    assert.equal(detectorRegister(data).parts.fired[0].reason, reason + "; Ranks 0, 1 · " + reason);
  },

  "standard packed and token inputs preserve their exact requirement and private reason precedence"() {
    const data = read(1);
    const requirements = {
      packed_position_mismatch: "declared packed positions",
      packed_padding_supervised: "declared packed padding targets",
      loss_mask_empty: "data with token and loss-mask counts (batch_stats=True)",
      routing_entropy_collapse: "token_entropy (token_entropy=True on a router read from its logits)",
    };
    for (const [name,needs] of Object.entries(requirements)) data.reports[0].kind_checks[name] = {value:"not_configured",needs};
    const kind = "packed_first_token_supervised";
    data.reports[0].kind_checks[kind] = {value:"unavailable",needs:"declared packed first-token targets",reason:"token=private"};
    const model = detectorRegister(data);
    for (const [name,needs] of Object.entries(requirements)) {
      assert.equal(model.parts.notChecked.find(e => e.kind === name).reason, "needs " + needs);
      assert.deepEqual(row(model,name).reasons,["Rank 0 · needs " + needs]);
    }
    assert.equal(model.parts.notChecked.find(e => e.kind === kind).reason,"Private detail withheld.");
    assert.deepEqual(row(model,kind).reasons,["Private detail withheld."]);
  },

  "private variants of a public packed requirement stay withheld in both coverage lists and the register"() {
    const kind = "packed_first_token_supervised";
    const needs = "declared packed first-token targets";
    for (const [name, text] of [
      [kind, needs + " "], [kind, "extra " + needs], [kind, needs + " /home/private/path"],
      [kind, needs + "; token=hidden"], [kind, needs + "\u202eprivate"], [kind, needs + "\nBearer private-value"],
      [kind, "declared packed first-token targetsExtra"], ["packed_padding_supervised",needs], ["other",needs],
    ]) {
      const data = read(1);
      data.reports[0].kind_checks[name] = {value:"unavailable",needs:text};
      const model = detectorRegister(data);
      const off = model.parts.notChecked.find(entry => entry.kind === name);
      assert.equal(off.reason,"Private detail withheld.");
      assert.deepEqual(row(model,name).reasons, name === "other" ? ["Unregistered detector."] : ["Private detail withheld."]);
      if (name !== kind) continue;
      data.incidents = data.reports[0].incidents = [{kind,step:2,rank:0,attempt:1}];
      assert.equal(detectorRegister(data).parts.fired[0].reason,"Private detail withheld.");
    }
  },

  "a rank can report separate packed requirements and private gaps without cancelling its other reasons"() {
    const kind = "packed_first_token_supervised";
    const needs = "declared packed first-token targets";
    const required = "needs " + needs;
    const peer = "target eligibility is missing";
    const second = "records not retained";
    const hidden = "Private detail withheld.";
    const only = read(1);
    only.reports[0].kind_checks[kind] = {value:"unavailable",needs};
    only.reports[0].not_checked = [{kinds:[kind],reason:peer}];
    const single = detectorRegister(only);
    assert.deepEqual(row(single,kind).reasons,["Rank 0 · " + required, "Rank 0 · " + peer]);
    assert.equal(single.parts.notChecked.find(entry => entry.kind === kind).reason,required + "; " + peer);
    for (const reversed of [false,true]) {
      const data = read(2);
      const [one,two] = data.reports;
      one.kind_checks[kind] = reversed ? {value:"unavailable",reason:peer} : {value:"unavailable",needs};
      two.kind_checks[kind] = {value:"not_configured",needs};
      one.not_checked = [reversed ? required : peer, second, peer, required + "; token=hidden", "token=hidden"]
        .map(reason => ({kinds:[kind],reason}));
      if (reversed) data.reports.reverse();
      const model = detectorRegister(data);
      const lines = row(model,kind).reasons;
      assert.deepEqual([...lines].sort(), ["Ranks 0, 1 · " + required, "Rank 0 · " + peer, "Rank 0 · " + second, hidden].sort());
      const off = model.parts.notChecked.filter(e => e.kind === kind);
      const summary = [required,peer,second,hidden].join("; ");
      assert.equal(off[0].reason,summary);
      assert.equal(groupNotChecked(off)[0].reason,summary);
      data.incidents = one.incidents = [{kind,step:2,rank:0,attempt:1}];
      const fired = detectorRegister(data);
      assert.deepEqual(row(fired,kind).reasons,lines);
      assert.ok(fired.parts.fired[0].reason.startsWith(summary));
      assert.ok(fired.parts.fired[0].reason.includes("Ranks 0, 1 · " + required));
      assert.doesNotMatch(fired.parts.fired[0].reason,/hidden/);
    }
  },

  "private and oversized check values never escape through a degraded diagnostic or its fallback"() {
    const data = read(2);
    const kind = "grad_spike";
    data.reports[1].kind_checks[kind] = {value:"unavailable",reason:"measurements missing"};
    const group = (value,reason) => {
      data.reports[0].kind_checks[kind] = {value,reason};
      const off = detectorRegister(data).parts.notChecked.filter(e => e.kind === kind);
      const [result] = groupNotChecked(off);
      assert.equal(result.heading,"Could not be checked");
      assert.match(result.reason,/measurements missing/);
      assert.doesNotMatch(off[0].reason + result.reason,/hidden|secret|\/Users\/|privateToken/);
      assert.ok(result.reason.length <= 160);
      return result.reason;
    };
    for (const value of ["access_token_hidden", "auth=hidden", "host=hidden", "/Users/hidden", {token:"hidden"}, {nested:[{privateToken:"hidden"}]},
      {token_ids:["hidden"]}, {nested:["cookie=hidden"]},
      {nested:["/Users/hidden"]}, {nested:["Bearer hidden"]}, {sample_ids:["hidden"]}]) {
      assert.match(group(value),/withheld/);
      assert.equal(group(value,"evidence missing"),"evidence missing; measurements missing (check value withheld)");
    }
    assert.match(group({schema:2,detail:["old",false]},"token=hidden"),/the check reads {"schema":2,"detail":\["old",false\]}/);
    let deep = "hidden";
    for (let i=0;i<10000;i++) deep = [deep];
    for (const value of [deep, Array(20000).fill("item"), Array(32).fill("named"), "x".repeat(10000)]) {
      assert.match(group(value),/withheld/);
    }
    const long = groupNotChecked([{kind,value:"half_checked",reason:"old record ".repeat(60)}])[0].reason;
    assert.ok(long.length <= 160);
    assert.match(long,/… \(the check reads "half_checked"\)/);
    assert.match(group("half_checked"),/half checked; measurements missing \(the check reads "half_checked"\)/);
  },
};
