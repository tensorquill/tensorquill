import assert from "node:assert/strict";
import { digest, inspect, report } from "./local-import.test.mjs";
import { snapshot } from "./rank-evidence.test.mjs";
import { localMatch } from "../../ui/js/logic/local.js";
import { serviceHealth, serviceSignature } from "../../ui/js/logic/service-health.js";

function live() {
  const model = snapshot();
  return { ...model, runId: "trial", status: { ...model.status, run_id: "trial" }, summary: { run_id: "trial" },
    capture: { state: "active", retry: false }, reports: [], reading: { total: 0, read: 0, pending: 0, failed: [] } };
}

function document() {
  return { schema_version: 1, summary: report(), scope: [0], observations: [], stops: {}, benchmarks: [], omitted: [], history: null,
    risk: { state: "rank", incident: "non_finite", hours: 0, elapsed_seconds: 0, since_step: "7", until_step: "7", reason: null } };
}

export function retryDocument() {
  const doc = document();
  const target = { target: "webhook", alias: 7, revision: 1 };
  const route = { ...target, delivery: digest("delivery") };
  doc.history = { version: 1, cutoff_ms: 30, scope: { run: digest("trial"), launch: digest("launch"), attempt: "15" },
    incomplete: false, overflow: false, events: [
      { ...target, stage: "configured", at_ms: 0 },
      { ...route, stage: "matched", at_ms: 1, finding: digest("finding"), kind: "non_finite", ranks: [0],
        attempts_by_rank: { 0: "15" }, stopped_at: {}, step: "7" },
      ...["failed", "acknowledged"].flatMap((result, i) => ["reserved", "invoked", result].map((stage, j) =>
        ({ ...route, stage, retry: i + 1, at_ms: 2 + 3*i + j }))),
    ] };
  return doc;
}

async function supplied(doc, ref = doc.summary, past) {
  const subject = await inspect(doc);
  const reference = ref && await inspect(ref);
  const earlier = past && await inspect(past);
  return serviceHealth(live(), false, { subject, reference, earlier, match: localMatch(subject, reference, earlier) });
}

function rows(view, title) {
  return view.flatMap(section => section.tables).find(table => table.title === title)?.rows;
}

export const tests = {
  async "a trainer beyond a stop and an ingest refusal do not extend the judged evidence"() {
    const doc = document();
    doc.summary.coverage.stopped = [0];
    doc.stops[0] = "7";
    doc.observations = [
      { source: "transport", rank: 0, at_ms: 12, refused_batches: 1, ledger: { stored: 1, replayed: 1, conflict: 1, late: 0 } },
      { source: "trainer", rank: 0, at_ms: 15, training_step: "20" },
      { source: "watchdog", rank: 0, at_ms: 16, read_error: true },
      { source: "capture", rank: 0, at_ms: 2, queue_depth: 0, lost_observations: 2 },
    ];
    const view = await supplied(doc);
    assert.deepEqual(rows(view, "Report coverage"), [[0, "15", "7", "7", "Stopped", "7"]]);
    assert.deepEqual(rows(view, "Trainer observations"), [[0, 15, "20"]]);
    assert.deepEqual(rows(view, "Transport history"), [[0, 12, "—", 1]]);
    assert.deepEqual(rows(view, "Ledger counts"), [[0, 12, 1, 1, 1, "—", 0, "—", "—"]]);
    assert.deepEqual(rows(view, "Capture history"), [[0, 2, "—", "—", "—", 0, "—", 2]]);
    assert.deepEqual(rows(view, "Service read failures"), [[0, 16, "watchdog"]]);
    assert.match(view[1].facts.join(" "), /exact reference/i);
    assert.match((await supplied(doc, report("changed"), doc.summary))[1].facts.join(" "), /historical/i);
    assert.match((await supplied(doc, report("changed")))[1].facts.join(" "), /separate/i);
  },
  async "replayed delivery history counts each attempt once and transport acknowledgment leaves receipt unknown"() {
    const doc = retryDocument();
    const events = doc.history.events;
    events.push(...structuredClone(events));
    const view = await supplied(doc);
    assert.deepEqual(rows(view, "Deliveries"), [[1, "Webhook 7", 1, "non finite", "7", 2, "Unknown"]]);
    assert.deepEqual(rows(view, "Delivery attempts"), [[1, 1, 2, 3, 4, "Failed", "—"], [1, 2, 5, 6, 7, "Acknowledged", "—"]]);
    events.push({ ...events.at(-1), stage: "confirmed", at_ms: 8 });
    assert.equal(rows(await supplied(doc), "Deliveries")[0].at(-1), "Confirmed");
  },
  async "only the supplied qualifying incident starts a span, including a zero interval or a clock reversal"() {
    const doc = document();
    assert.deepEqual(rows(await supplied(doc), "Risk intervals"), [[0, "non finite", "7", "7", 0, "Measured"]]);
    Object.assign(doc.risk, { reason: "clock_backwards", hours: null, elapsed_seconds: null });
    assert.deepEqual(rows(await supplied(doc), "Risk intervals"), [[0, "non finite", "7", "7", "—", "clock backwards"]]);
    doc.summary.payload.findings[0].kind = "grad_spike";
    doc.risk = { state: "no_incident" };
    const view = await supplied(doc);
    assert.equal(rows(view, "Risk intervals"), undefined);
    assert.match(view.flatMap(s => s.facts).join(" "), /no qualifying incident/i);
  },
  async "reported rank-hours retain unknown peers and local clock gaps without inferring a total"() {
    const doc = document();
    const { summary } = doc;
    summary.source_kind = "records_folder";
    summary.identity.ranks[0].last_step = "12";
    summary.identity.ranks.push({ ...summary.identity.ranks[0], rank: 1 });
    summary.scope.push(1);
    doc.scope.push(1);
    for (const [name, state] of Object.entries(summary.coverage.blocks)) {
      if (state === "not_recorded") summary.coverage.blocks[name] = "not_in_judged_evidence";
    }
    Object.assign(summary.payload.findings[0], { members: [0, 1], in_scope: [0, 1] });
    Object.assign(summary.coverage, { missing: [2], unjudged: [{ rank: 2, state: "nothing_stored" }] });
    doc.risk = { state: "run", since_rank: 0, since_step: "7", rank_hours: null, ranks: { 0: 0.15 },
      unavailable: { 1: "missing_clock" }, ranks_unknown: [2], ranks_without_incident: [] };
    const partial = await supplied(doc);
    assert.deepEqual(rows(partial, "Risk intervals"), [[0, "non finite", "7", "12", 0.15, "Measured"],
      [1, "non finite", "7", "12", "—", "missing clock"], [2, "—", "—", "—", "—", "nothing stored"]]);
    assert.match(partial.flatMap(s => s.facts).join(" "), /rank-hours unavailable/i);
    Object.assign(doc.risk, { rank_hours: 0.25, ranks: { 0: 0.15, 1: 0.1 }, unavailable: {} });
    assert.match((await supplied(doc)).flatMap(s => s.facts).join(" "), /0.25 rank-hours/);
  },
  async "overhead compares warmed alternating trials by rank and collector with inclusive control spread"() {
    function trials(collector, on, off, spread, reverse = false) {
      const trial = (mode, ms_per_update) => ({ rank: 0, mode, ms_per_update, collector, setup: digest("setup"), revision: digest("revision"),
        warmup: 10, p50_ms: 99, p95_ms: 120, peak_bytes: null, queue_high_water: 0, lost_observations: 2 });
      return [spread, off, off, off, off].flatMap(ms => reverse ? [trial("on", on), trial("off", ms)] : [trial("off", ms), trial("on", on)]);
    }
    const doc = document();
    doc.benchmarks = [...trials("host", 101, 100, 99), ...trials("device", 99, 100, 98, true),
      ...trials("combined", 103, 100, 99), ...trials("writer", 99, 100, 99.5), ...trials("phase", 1.1, 1, 0.9)];
    const view = await supplied(doc);
    assert.deepEqual(rows(view, "Matched controls"), [
      [0, "host", 5, 100, 101, 1, "+1%", "Level"], [0, "device", 5, 100, 99, 2, "-1%", "Level"],
      [0, "combined", 5, 100, 103, 1, "+3%", "Slower"], [0, "writer", 5, 100, 99, 0.5, "-1%", "Faster"],
      [0, "phase", 5, 1, 1.1, 0.1, "+10%", "Level"],
    ]);
    assert.deepEqual(rows(view, "Capture trials")[0], [0, "host", "off", 10, 99, 99, 120, "—", 0, 2]);
    doc.benchmarks[4].setup = digest("changed");
    doc.benchmarks[11].mode = "on";
    doc.benchmarks[27].warmup = 0;
    doc.benchmarks[30].revision = digest("changed");
    doc.benchmarks.pop();
    const missing = rows(await supplied(doc), "Matched controls");
    assert.equal(missing.length, 5);
    assert.ok(missing.every(row => row.at(-1) === "Unknown" && row[6] === "—"));
  },
  "finished capture leaves termination unknown and a late judgment cannot repair stopped coverage"() {
    const data = live();
    data.status.summary = data.capture.state = "finished";
    data.ranks.forEach((r, i) => {
      r.entry = data.status.ranks[i];
      r.entry.state = r.state = "finished";
      r.report.threshold_group = 0;
      data.reports.push({ ...r.report, rank: i, thresholds: { spike_sustain: 3 } });
    });
    const [first, second] = data.status.ranks;
    Object.assign(first, { ended: { state: "closed" }, phase: "private", refused_batches: 1, late_steps_confirmed: 0 });
    Object.assign(second, { ended: { state: "closed", outcome: "raised", exception: "private" }, heartbeat_age_seconds: 0 });
    data.status.cross_rank_unread = { reason: "private" };
    const view = serviceHealth(data, false);
    assert.deepEqual(rows(view, "Rank status"), [[0, 11, "—", "Finished", "—", "Unknown", "Other", "—", 100, "—"],
      [1, 12, "—", "Finished", "—", "Raised", "train", 0, 104, "—"]]);
    assert.deepEqual(rows(view, "Ingest counts")[0], [0, 1, "—", "—", "—", 0, "—", "—", "—"]);
    assert.deepEqual(rows(view, "Judge progress")[0], [0, 11, 100, "Matched"]);
    assert.match(view[0].facts.join(" "), /comparison withheld/i);
    assert.doesNotMatch(JSON.stringify(view), /private/);
    first.capture_stopped = { step: 95 };
    first.state = data.ranks[0].state = data.capture.state = data.status.summary = "capture_stopped";
    data.ranks[0].report.last_step = data.reports[0].last_step = 101;
    data.reading.failed.push(1);
    const stopped = serviceHealth(data, false);
    assert.equal(rows(stopped, "Rank status")[0].at(-1), 95);
    assert.deepEqual(rows(stopped, "Judge progress"), [[0, 11, "—", "Capture stopped"], [1, 12, "—", "Read failed"]]);
    first.attempt++;
    assert.deepEqual(rows(serviceHealth(data, false), "Judge progress")[0], [0, 11, "—", "Attempt unverified"]);
  },
  "a superseded judgment is distinct from absence and last-known service state remains dated"() {
    const data = live();
    data.ranks.forEach((r, i) => { r.entry = data.status.ranks[i]; });
    data.ranks[0].report.behind = true;
    data.ranks[1].report = null;
    const view = serviceHealth(data, true);
    assert.deepEqual(rows(view, "Judge progress"), [[0, 11, "—", "Superseded"], [1, 12, "—", "Absent"]]);
    assert.match(view[0].facts.join(" "), /stale/i);
    data.status.summary = "server_stopped";
    data.status.server_running = false;
    assert.match(serviceHealth(data, false)[0].facts.join(" "), /watchdog stopped/i);
    data.status = null;
    assert.equal(rows(serviceHealth(data, false), "Rank status"), undefined);
  },
  async "trigger revisions and targets stay separate, a configured trigger alone implies no attempt"() {
    const doc = retryDocument();
    const events = doc.history.events;
    const [configured, match, reserved, invoked, failed] = events;
    events.splice(5, 0, { ...configured, revision: 2 }, { ...match, revision: 2 });
    for (const event of events.slice(7)) event.revision = 2;
    for (const event of [configured, match, reserved, invoked, { ...failed, stage: "completed" }]) {
      events.push({ ...event, target: "command" });
    }
    events.push({ ...configured, alias: 2 });
    doc.history.overflow = true;
    const view = await supplied(doc);
    assert.deepEqual(rows(view, "Deliveries").map(row => [row[1], row[2], row[5], row[6]]), [
      ["Webhook 7", 1, 1, "Unknown"], ["Webhook 7", 2, 1, "Unknown"], ["Command 7", 1, 1, "Unknown"],
    ]);
    assert.deepEqual(rows(view, "Delivery attempts").map(row => row[5]), ["Failed", "Acknowledged", "Completed"]);
    assert.equal(rows(view, "Configured triggers").length, 4);
    assert.match(view.at(-1).facts.join(" "), /overflow/);
    events.push({ ...invoked, at_ms: 12 });
    await assert.rejects(supplied(doc));
  },
  async "a displaced replica comparison withholds its delivery even with a recorded confirmation"() {
    const doc = retryDocument();
    const events = doc.history.events;
    Object.assign(events[1], { kind: "replica_drift", comparison: digest("old"), ranks: [0, 1],
      attempts_by_rank: { 0: "15", 1: "16" } });
    events.push({ ...events.at(-1), stage: "confirmed", at_ms: 8 });
    const view = await supplied(doc);
    assert.equal(rows(view, "Deliveries"), undefined);
    assert.equal(rows(view, "Delivery attempts"), undefined);
    assert.match(view.at(-1).facts.join(" "), /partial/i);
  },
  "a stop in the rank list alone cannot make a mismatched active status current"() {
    const data = live();
    data.ranks.forEach((r, i) => {
      r.entry = data.status.ranks[i];
      r.report.threshold_group = 0;
      data.reports.push({ ...r.report, rank: i, thresholds: { spike_sustain: 3 } });
    });
    data.ranks[0].state = "capture_stopped";
    const view = serviceHealth(data, false);
    assert.deepEqual(rows(view, "Judge progress")[0], [0, 11, "—", "Pending"]);
  },
  "ingest counters belong to the rank across attempts and distinguish missing folder counts from zero"() {
    const data = live();
    data.ranks[0].attempt = 200;
    Object.assign(data.status.ranks[0], { attempt: 200, superseded_rows: 10, lines_skipped: 0, lines_left_out: 4 });
    const view = serviceHealth(data, false);
    assert.equal(rows(view, "Rank status")[0][1], 200);
    assert.equal(rows(view, "Judge progress")[0][1], 200);
    assert.deepEqual(rows(view, "Ingest counts"), [
      [0, "—", "—", "—", "—", "—", 10, 0, 4], [1, "—", "—", "—", "—", "—", "—", "—", "—"],
    ]);
    assert.match(view[0].facts.join(" "), /rank.*earlier attempts/i);
    for (const field of ["lines_skipped", "lines_left_out"]) {
      const before = serviceSignature(data);
      data.status.ranks[0][field]++;
      assert.notDeepEqual(serviceSignature(data), before);
    }
  },
  "unchecked liveness never promotes an open stream to a live process"() {
    const data = live();
    const [folder, stopped] = data.status.ranks;
    Object.assign(folder, { stream: "open", liveness: "not_checked", liveness_reason: "private" });
    Object.assign(stopped, { stream: "finished", state: "capture_stopped", capture_stopped: { step: 0 },
      liveness: "not_checked", ended: { state: "closed", outcome: "closed" } });
    const view = serviceHealth(data, false);
    assert.deepEqual(rows(view, "Rank status"), [
      [0, 11, "open", "No stop recorded", "Not checked", "Unknown", "train", "—", 100, "—"],
      [1, 12, "finished", "Stopped", "Not checked", "Closed normally", "train", "—", 104, 0],
    ]);
    assert.doesNotMatch(JSON.stringify(view), /private/);
    const before = serviceSignature(data);
    folder.stream = "dropped";
    assert.notDeepEqual(serviceSignature(data), before);
    folder.liveness = folder.stream = "private";
    const invalid = serviceHealth(data, false);
    assert.deepEqual(rows(invalid, "Rank status")[0].slice(2, 5), ["—", "No stop recorded", "Unknown"]);
    assert.doesNotMatch(JSON.stringify(invalid), /private/);
  },
  "stream loss and lack of response remain visible alongside a stopped capture without a training outcome"() {
    const data = live();
    for (const [stream, state] of [["dropped", "lost"], ["dropped", "reconnecting"], ["open", "unresponsive"]]) {
      Object.assign(data.status.ranks[0], { state, stream, capture_stopped: { step: 7 } });
      const row = rows(serviceHealth(data, false), "Rank status")[0];
      assert.deepEqual(row.slice(2, 6), [stream, "Stopped", state, "Unknown"]);
      assert.equal(row.at(-1), 7);
    }
  },
};
