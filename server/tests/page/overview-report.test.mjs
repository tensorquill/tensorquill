import assert from "node:assert/strict";
import { stepsChanged } from "../../ui/js/logic/verdict.js";
import { snapshot, judge } from "./rank-evidence.test.mjs";
import { overviewFrame, overviewVerdict, overviewOwner, overviewCatalogs, overviewTrend, overviewSignature, observationNotes, overviewCharts, overviewTip, overviewQueries, overviewReadings } from "../../ui/js/logic/overview-report.js";

function live() {
  const data = snapshot();
  const label = "/private/secret?token=private";
  data.runId = data.status.run_id = label;
  data.summary = { run_id: label, name: label, world_size: 2 };
  data.incidents = [];
  data.reading = { total: 2, read: 2, failed: [], pending: 0 };
  data.reports = [];
  judge(data, data);
  for (const rank of data.ranks) {
    rank.entry = data.status.ranks[rank.rank];
    rank.report.threshold_group = 0;
    data.reports[rank.rank].run_id = label;
  }
  return data;
}

function project(data, stale = false, local) {
  return overviewFrame(data, stale, local, true).report;
}

export const tests = {
  "both browser formats keep the same scoped counts and omit private labels"() {
    const data = live();
    const old = project(data);
    const doc = JSON.parse(old.json);
    assert.equal(doc.scope.registered, 44);
    assert.equal(doc.scope.reported, 0);
    assert.equal(doc.scope.reported_clear, 0);
    assert.equal(doc.scope.reported_fired, 0);
    assert.equal(doc.scope.checked, null);
    assert.match(old.markdown, /44/);
    assert.doesNotMatch(JSON.stringify(old), /\/private|token=|secret/);
    assert.ok(Object.isFrozen(old) && Object.isFrozen(old.facts));
  },
  "only a verified forward prefix has a quantified trailing gap and earlier previews retain their generation"() {
    const data = live();
    const old = project(data);
    const rank = data.ranks[1];
    rank.last_step = rank.entry.last_step = 105;
    rank.report.behind = true;
    data.pending = true;
    const late = project(data);
    const each = snapshot => JSON.parse(snapshot.json).ranks[1];
    assert.deepEqual([each(late).attempt, each(late).observed_step, each(late).judged_step, each(late).unjudged_steps], [12, 105, 104, 1]);
    rank.last_step = rank.entry.last_step = 104;
    const same = project(data);
    assert.equal(each(same).unjudged_steps, null);
    rank.report.behind = false;
    rank.report.training_parts = 2;
    assert.equal(each(project(data)).judged_step, null);
    data.reports[1].training_parts = 2;
    data.status.replica.training_parts[1] = 2;
    data.pending = false;
    const repaired = project(data);
    assert.deepEqual([each(old).training_parts, each(repaired).training_parts], [1, 2]);
    assert.deepEqual([each(old).unjudged_steps, each(late).unjudged_steps, each(same).unjudged_steps, each(repaired).unjudged_steps], [0, 1, null, 0]);
    assert.match(late.markdown, /105/);
    assert.notEqual(old.markdown, repaired.markdown);
    assert.equal(each(project(data, true)).unjudged_steps, null);
  },
  "attempt changes, stops, failed and limited reads, and rank omissions keep separate causes"() {
    const data = live();
    data.summary.ranks_omitted = 5;
    data.ranks[0].entry.lines_skipped = 7;
    data.ranks[1].entry.lines_left_out = 2;
    data.reading.failed = [0, 1];
    data.reading.limited = [1];
    const failed = JSON.parse(project(data).json);
    assert.deepEqual(failed.ranks.map(r => r.state), ["Read failed", "Read limit"]);
    assert.equal(failed.omissions.ranks, 5);
    assert.deepEqual(failed.ranks.map(r => [r.lines_left_out, r.lines_skipped]), [[null, 7], [2, null]]);
    assert.ok(failed.ranks.every(r => r.unjudged_steps === null));
    data.reading.failed = data.reading.limited = [];
    data.status.ranks[0].capture_stopped = { step: 0 };
    data.ranks[1].attempt++;
    const stopped = JSON.parse(project(data).json);
    assert.deepEqual(stopped.ranks.map(r => r.state), ["Capture stopped", "Attempt unverified"]);
    assert.ok(stopped.ranks.every(r => r.judged_step === null));
  },
  "the supported finding leads while disputed, historical and unknown entries keep safe identities"() {
    const data = live();
    const hidden = { rank: 0, attempt: 11, step: 12, kind: "/private/secret", class: "payload", sentence: "payload" };
    const visible = { rank: 1, attempt: 12, step: 20, kind: "grad_spike", spike_steps: [20, 103], spike_count: 2 };
    data.incidents = [hidden, visible];
    data.reports[1].incidents = [visible];
    const current = project(data);
    const doc = JSON.parse(current.json);
    assert.equal(current.leadIndex, 1);
    assert.deepEqual(doc.findings.map(r => [r.kind, r.source, r.rank, r.attempt, r.step]), [
      ["unregistered", "pending", 0, 11, 12], ["grad_spike", "current", 1, 12, 20],
    ]);
    assert.doesNotMatch(JSON.stringify(current), /secret|payload/);
    assert.equal(doc.detectors.length, 44);
    assert.equal(doc.detectors.find(r => r.kind === "grad_spike").occurrences, 2);
    assert.equal(doc.scope.occurrences, 3);
    assert.equal(doc.scope.groups, 2);
    assert.match(current.markdown, /grad_spike.*current.*1.*12.*20/);
    data.reading.earlier = [{ rank: 1, step: 104, at: 1234 }];
    const past = project(data);
    assert.equal(JSON.parse(past.json).findings[1].source, "historical");
    assert.notEqual(past.leadLabel, "");
    assert.equal(JSON.parse(past.json).scope.historical, 1);
    assert.equal(JSON.parse(past.json).scope.pending, 1);
    assert.equal(JSON.parse(current.json).findings[1].source, "current");
  },
  "unread incident reasons retain their distinct identities by rank without exporting raw text"() {
    const data = live();
    const unread = reason => ({ check: "incidents_not_read", reason });
    data.notRead.push("incidents");
    data.reports[0].not_checked = [unread("hidden A"), unread("hidden A"), unread("hidden B")];
    data.reports[1].not_checked = [unread("hidden B"), { check: "hidden C" }, { check: "columns_not_read" }];
    data.reports[1].incidents = [null, { kind: "" }];
    const report = project(data);
    const doc = JSON.parse(report.json);
    const ids = n => doc.gaps.filter(row => row.rank === n && row.cause === "incidents_not_read").map(row => row.reason);
    assert.equal(ids(null).length, 1);
    assert.equal(ids(0).length, 2);
    assert.equal(ids(1).length, 2);
    assert.equal(ids(0)[1], ids(1)[0]);
    assert.equal(doc.omissions.unread_incident_reasons, 4);
    assert.ok(doc.gaps.some(g => g.rank === 1 && g.cause === "columns_not_read"));
    assert.doesNotMatch(JSON.stringify(report), /hidden/);
    assert.match(report.markdown, /incidents_not_read/);
    data.reports[1].not_checked.push(unread(null), unread(undefined), unread(null));
    assert.equal(JSON.parse(project(data).json).omissions.unread_incident_reasons, 5);
  },
  "a new or legacy run cannot imply a checked scope or invent the missing rule inputs"() {
    const data = live();
    delete data.ranks[1].report.threshold_group;
    delete data.reports[1].thresholds;
    const doc = JSON.parse(project(data).json);
    assert.equal(doc.ranks[1].unjudged_steps, null);
    assert.equal(doc.scope.checked, null);
    data.ranks = data.status.ranks = data.reports = [];
    data.reading = { total: 0, read: 0, failed: [], pending: 0 };
    const waiting = JSON.parse(project(data).json);
    assert.equal(waiting.scope.state, "pending");
    assert.equal(waiting.scope.checked, null);
  },
  "an incident uses the current matching judge gradient series and refreshes when the source changes"() {
    const data = live();
    const spike = { kind: "grad_spike", class: "observation", rank: 1, attempt: 12, step: 52, grad_norm: 3.16 };
    const report = data.reports[1];
    data.incidents = [spike];
    report.incidents = [spike];
    report.gradient_trend = { series: "clip_grad_norm" };
    const original = overviewSignature(data);
    assert.deepEqual([...project(data).preClip], [0]);
    assert.equal(project(data, true).preClip.size, 0);
    report.gradient_trend.series = "grad_norm";
    assert.notDeepEqual(overviewSignature(data), original);
    assert.equal(project(data).preClip.size, 0);
    report.gradient_trend.series = "clip_grad_norm";
    report.incidents = [{ ...spike, grad_norm: 42 }];
    assert.equal(project(data).preClip.size, 0);
  },
  "only supplemental observation notes may be folded beside a finding"() {
    const data = live();
    data.status.run_state = { state: "unhealthy", reasons: [
      { code: "observations", detail: "A" }, { code: "capture_stopped", detail: "B" },
    ] };
    assert.deepEqual(observationNotes({status: data.status, ranks: data.ranks, shown: []}), ["A."]);
    assert.deepEqual(observationNotes({status: data.status, ranks: data.ranks, stopped: true}), []);
    data.status.run_state.reasons.push({ code: "unavailable", detail: "A" });
    assert.deepEqual(observationNotes({status: data.status, ranks: data.ranks}), []);
  },
  "recent evidence pairs the backward sum and total gradient at one rank step without borrowing a later scalar"() {
    const data = live();
    const tip = overviewTip(data);
    assert.deepEqual(tip, { rank: 1, attempt: 12, step: 104 });
    const generation = "a".repeat(32);
    const metric = (id, family, name) => ({ id: id.repeat(64), rank: 1, attempt: "12", family, name,
      reader: "record", source: "record", attachment: "training", kind: "scalar", version: 1, entity: null,
      last: { step: "104" }, complete: true, status: "available", omitted: 0 });
    const loss = { ...metric("1", "backward", "/private/objective"), population: "rank", reduction: "sum" };
    const grad = metric("2", "training", "grad_norm");
    const logged = { ...metric("3", "scalar", loss.name), attachment: "scalar", last: { step: "123" } };
    const catalog = { generation, items: [logged, loss, grad], scan_complete: true, scan_in_progress: false, missing_ranges: [],
      missing_omitted: 0, next_page_token: null };
    const owner = overviewOwner(data);
    data.status.written_at_ms++;
    assert.equal(overviewOwner(data), owner);
    data.ranks[1].report.training_parts++;
    assert.notEqual(overviewOwner(data), owner);
    data.ranks[1].report.training_parts--;
    assert.deepEqual(overviewCatalogs(tip).map(q => [q.q, q.rank, q.attempt, q.limit]), [
      ["backward", 1, "12", 100], ["training", 1, "12", 100],
    ]);
    const queries = overviewCatalogs(tip).flatMap(q => overviewQueries(tip, catalog, q.q));
    assert.deepEqual(queries.map(q => [q.id, q.from_step, q.to_step]), [[loss.id, "104", "105"], [grad.id, "104", "105"]]);
    const pages = [loss, grad].map((descriptor, index) => ({
      generation, mode: "rows", history: "resolved", rank: 1, id: descriptor.id, descriptor, resolution: "exact", complete: true,
      status: "available", thinned: false, next_page_token: null, missing_ranges: [], missing_omitted: 0, projection_omitted: 0,
      requested: { from_step: "104", to_step: "105" }, omitted: 0,
      items: [{ status: "available", step: "104", attempt: "12", seq: null, ordinal: null, displaced: false,
        value: index ? 5 : 0, contributions: 1 }],
    }));
    const at = Date.UTC(2026, 6, 2);
    const backward = { catalog, page: pages[0], at };
    const training = { catalog, page: pages[1], at };
    const input = { backward, training };
    const get = () => overviewReadings(data, false, input);
    const charts = () => overviewCharts(get(), input);
    assert.deepEqual(charts().page.items.map(d => d.id), [loss.id, grad.id]);
    assert.deepEqual(charts().query, { rank: 1, limit: 100 });
    assert.ok(charts().page.items.every(d => d.attempt === "12"));
    assert.equal(charts().page.generation, generation);
    assert.equal(overviewCharts(overviewReadings(data, true, input), input), null);
    const clip = { ...metric("8", "training", "clip_grad_norm"), count: 0 };
    catalog.items.push(clip);
    assert.ok(!charts()?.clip);
    clip.count = 1;
    assert.deepEqual(charts().page.items, [loss, grad, clip]);
    assert.ok(charts().clip);
    clip.attempt = "11";
    assert.ok(!charts()?.clip);
    catalog.items.pop();
    const rows = Array.from({ length: 33 }, (_, i) => ({ ...pages[1].items[0], step: String(72 + i), value: 1 + i / 8 }));
    const series = { ...pages[1], items: rows };
    const trend = page => overviewTrend("gradient", page, training);
    assert.equal(trend(series).from, 72);
    assert.equal(trend(series).change, 400);
    assert.equal(trend(series).values.length, 33);
    const small = trend({ ...series, items: [{ ...rows[0], value: 4.999 }, ...rows.slice(1)] });
    assert.ok(small.change > 0 && small.change < 0.05);
    for (const patch of [{ generation: "b" }, { rank: 0 }, { id: loss.id }, { thinned: true }, { history: "historical" },
      { missing_ranges: [{}] }, { complete: false }, { items: rows.slice(1) }, { descriptor: { ...grad, attempt: "11" } }]) {
      assert.equal(trend({ ...series, ...patch }), null);
    }
    for (const patch of [{ value: 0 }, { value: null }, { value: "inf" }, { displaced: true }, { step: "71" }, { attempt: "11" }]) {
      assert.equal(trend({ ...series, items: [{ ...rows[0], ...patch }, ...rows.slice(1)] }), null);
    }
    const buckets = rows.map(({ value, step, displaced }) => {
      const point = { value, step, displaced, seq: null, ordinal: null };
      return { min: point, max: point, count: 1, masked: 0, nan: 0, posinf: 0, neginf: 0 };
    });
    const overview = { ...series, mode: "overview", items: buckets };
    assert.deepEqual(trend(overview), trend(series));
    for (const partial of [0, 14, 32]) {
      const sums = rows.map((row, i) => ({ ...row, contributions: i === partial ? 1 : 2, value: i === partial ? 1 : 2 }));
      const exact = { ...backward, page: { ...backward.page, items: [sums.at(-1)] } };
      const individual = { ...backward.page, items: sums };
      const singleton = { ...individual, mode: "overview", items: buckets.map((bucket, i) => {
        const point = { ...bucket.min, value: sums[i].value };
        return { ...bucket, min: point, max: point };
      }) };
      for (const page of [individual, singleton]) {
        const recorded = overviewTrend("loss", page, exact);
        assert.deepEqual(recorded.values, sums.map(row => row.value));
        assert.equal(recorded.change, null);
        assert.equal(recorded.join, false);
      }
    }
    assert.equal(trend(overview).join, true);
    buckets[0].count = 2;
    assert.equal(trend(overview), null);
    buckets[0].count = 1;
    buckets[0].max = { ...buckets[0].min, value: 19 };
    assert.equal(trend(overview), null);
    pages[1].items[0].value = 4;
    assert.equal(trend(series), null);
    pages[1].items[0].value = 5;
    assert.equal(get().loss, "0");
    assert.match(get().lossNote, /1 contribution/);
    assert.match(get().gradient, /^5\b/);
    assert.doesNotMatch(JSON.stringify(get()), /private/);
    assert.match(overviewReadings(data, true, input).lossAge, /2026-07-02/);
    const partial = overviewReadings(data, false, { backward, training: "failed" });
    assert.equal(partial.lossExact, "0");
    assert.equal(partial.gradientExact, "");
    pages[1].items[0].value = 5.123456789;
    training.failed = true;
    assert.equal(trend(series), null);
    assert.deepEqual(charts().page.items, [loss]);
    assert.equal(get().gradient, "5.123");
    assert.equal(get().gradientExact, "5.123456789");
    assert.match(get().gradientAge, /2026-07-02/);
    training.failed = false;
    training.catalog = { ...catalog, generation: "b".repeat(32) };
    assert.equal(charts(), null);
    assert.equal(get().lossExact, "");
    training.catalog = catalog;
    pages[1].items[0].value = 5;
    catalog.items.push({ ...grad, id: "4".repeat(64) });
    assert.deepEqual(charts().page.items, [loss]);
    assert.equal(get().gradientExact, "");
    catalog.items.pop();
    pages[1].generation = "b".repeat(32);
    assert.doesNotMatch(get().gradient, /^5\b/);
    pages[1].generation = generation;
    pages[0].items[0].displaced = true;
    assert.deepEqual(charts().page.items, [grad]);
    assert.doesNotMatch(get().loss, /^0\b/);
    pages[0].items[0].displaced = false;
    catalog.next_page_token = "private";
    assert.equal(charts(), null);
    assert.deepEqual(overviewQueries(tip, catalog, "backward"), []);
    catalog.next_page_token = null;
    pages[0].items[0].step = "103";
    assert.deepEqual(charts().page.items, [grad]);
    assert.doesNotMatch(get().loss, /^0\b/);
    catalog.items = [logged];
    assert.deepEqual(overviewQueries(tip, catalog, "backward"), []);
    assert.doesNotMatch(get().loss, /^0\b/);
    data.stepsChanged = true;
    assert.equal(overviewTip(data), null);
  },
  async "validated local evidence keeps attribution and limits separate from the live report on replacement"() {
    const { inspect, report } = await import("./local-import.test.mjs");
    const source = report();
    source.coverage.unread_incidents = [1,2];
    source.coverage.degraded = ["incidents_not_read","incidents_not_read"];
    const subject = await inspect(source);
    const data = live();
    const old = project(data, false, { subject, match: "separate" });
    const local = JSON.parse(old.json).local;
    assert.equal(local.source, "rank_file");
    assert.equal(local.relation, "separate");
    assert.equal(local.unread_incident_reasons, 2);
    assert.equal(local.findings, 1);
    const blocks = JSON.parse(old.json).local_blocks;
    assert.equal(blocks.find(b => b.cause === "not_from_records").count, 3);
    assert.equal(blocks.find(b => b.cause === "not_recorded").count, 19);
    assert.match(old.markdown, /not_from_records/);
    assert.equal(JSON.parse(old.json).scope.groups, 0);
    assert.ok(old.markdown.includes("rank_file"));
    assert.ok(!JSON.stringify(old).includes(source.identity.revision));
    const newer = project(data, false, { match: "separate", error: "invalid" });
    assert.equal(JSON.parse(newer.json).local.source, "read_failed");
    assert.equal(JSON.parse(project(data).json).local.source, "not_supplied");
    assert.notEqual(newer.markdown, old.markdown);
  },
  "bounded report excerpts preserve omitted row counts and a supported lead beyond the excerpt"() {
    const data = live();
    const hidden = Array.from({ length: 260 }, (_, i) => ({ rank: 0, attempt: 11, kind: "private_" + i, step: i }));
    const last = { rank: 1, attempt: 12, kind: "grad_spike", step: 103 };
    data.incidents = [...hidden, last];
    data.reports[1].incidents = [last];
    data.reports[0].not_checked = hidden.map(({ kind }) => ({ check: "incidents_not_read", reason: kind }));
    const view = project(data);
    const doc = JSON.parse(view.json);
    assert.equal(view.leadIndex, 260);
    assert.equal(doc.findings.at(-1).kind, "grad_spike");
    assert.equal(doc.findings.at(-1).source, "current");
    assert.equal(doc.findings.length, 256);
    assert.equal(doc.omissions.findings, 5);
    assert.equal(doc.omissions.gap_rows, 4);
    assert.equal(doc.omissions.unread_incident_reasons, 260);
    assert.doesNotMatch(view.markdown + view.json, /private_/);
  },
  "only current detector findings set severity and first step, even under a stalled watchdog"() {
    const data = live();
    const unconfirmed = { kind: "non_finite", rank: 0, attempt: 11, step: 12 };
    const current = { kind: "grad_spike", rank: 1, attempt: 12, step: 20 };
    data.incidents = [unconfirmed, current];
    data.reports[1].incidents = [current];
    const view = (stale = false) => {
      const { register, report } = overviewFrame(data, stale, undefined, true);
      const verdict = overviewVerdict(report, { ...data, first: 0, last: 104, parts: register.parts, pending: register.pending });
      return { verdict, doc: JSON.parse(report.json) };
    };
    const mixed = view();
    assert.match(mixed.verdict.lead, /Observations only.*step 20/);
    assert.doesNotMatch(mixed.verdict.lead, /Unhealthy|step 12/);
    assert.equal(mixed.doc.scope.current, 1);
    assert.equal(mixed.doc.scope.pending, 1);
    for (const list of [[current, unconfirmed], [unconfirmed, current]]) {
      data.incidents = list;
      for (const stalled of [true, false]) {
        data.status.summary = stalled ? "stalled" : "active";
        const { verdict, doc } = view();
        assert.match(stalled ? verdict.second : verdict.lead, /Observations only.*step 20/);
        assert.equal(doc.scope.current_fired, 1);
        assert.equal(doc.scope.reported_fired, 2);
        assert.equal(doc.findings[list.indexOf(unconfirmed)].source, "pending");
        if (stalled) assert.match(verdict.lead, /Stalled/);
        const stale = view(true);
        assert.equal(stale.doc.scope.pending, 1);
        assert.equal(stale.doc.scope.historical, 1);
        assert.equal(stale.doc.scope.current_fired, 0);
        assert.match(stalled ? stale.verdict.second : stale.verdict.lead, /^Pending confirmation/);
      }
    }
    data.status.summary = "stalled";
    data.incidents = [unconfirmed];
    assert.match(view().verdict.second, /^Pending confirmation/);
    assert.match(view(true).verdict.second, /^Pending confirmation/);
    assert.equal(view(true).doc.findings[0].source, "pending");
    data.incidents = [current];
    assert.match(view(true).verdict.second, /^Previous findings/);
    data.incidents = [];
    assert.doesNotMatch(view().verdict.second, /Previous findings|Pending confirmation/);
  },
  "the combined breakdown keeps cross-rank, watchdog and single rank findings distinct"() {
    const data = live();
    const local = { kind: "grad_spike", rank: 1, attempt: 12, step: 20 };
    const cross = { kind: "duplicate_batches", ranks: [0, 1], step: 32 };
    const watchdog = { kind: "job_stalled", step: 50 };
    data.incidents = [local, cross, watchdog];
    data.reports[1].incidents = [local];
    data.reports[1].kind_checks = { grad_spike: { value: "checked" } };
    const report = project(data);
    const doc = JSON.parse(report.json);
    assert.deepEqual(doc.findings.map(f => f.scope), ["rank", "run", "watchdog"]);
    assert.equal(doc.scope.breakdown, "combined");
    assert.equal(doc.scope.reported_fired, 3);
    assert.equal(doc.scope.current_fired, 3);
    assert.deepEqual(doc.ranks.map(r => r.kind_checks), [null, 1]);
    assert.match(report.markdown, /combined/i);
    assert.equal(JSON.parse(project(data, true).json).scope.current_fired, 0);
  },
  "a declared launch keeps waiting peers separate from named missing and previous job ranks"() {
    const data = live();
    const status = data.status;
    status.world_size = 6;
    status.ranks.push({ rank: 3, attempt: 15, last_step: 19, state: "active" });
    status.missing_ranks = [];
    const get = () => JSON.parse(project(data).json);
    const peerRanks = state => get().ranks.filter(r => r.state === state).map(r => r.rank);
    const grace = get();
    assert.deepEqual([grace.membership.world_size, grace.membership.observed, grace.membership.unobserved,
      grace.membership.named_missing], [6, 3, 3, 0]);
    assert.deepEqual(peerRanks("Unobserved"), [2, 4, 5]);
    status.missing_ranks = [2, 4, 5];
    assert.deepEqual(peerRanks("Missing rank"), [2, 4, 5]);
    assert.equal(get().membership.unobserved, 0);
    status.missing_ranks = [];
    status.world_size = 2;
    status.restart = [{ rank: 3, previous_job: true }];
    assert.deepEqual(peerRanks("Previous job"), [3]);
    assert.equal(get().membership.observed, 2);
    assert.equal(get().membership.unobserved, 0);
    status.world_size = 500;
    assert.equal(get().ranks.length, 100);
    assert.equal(get().omissions.rank_rows, 400);
    status.missing_ranks_omitted = 12;
    assert.equal(get().membership.unobserved, null);
    assert.equal(get().omissions.missing_ranks, 12);
  },
  "a failed refresh cannot turn a status step mismatch into a previous finding"() {
    const data = live();
    const hit = { rank: 0, attempt: 11, kind: "non_finite", step: 12 };
    const prior = { rank: 1, attempt: 12, kind: "grad_spike", step: 20 };
    data.reports[0].incidents = [hit];
    data.reports[1].incidents = [prior];
    data.readAt = 1000;
    data.status.ranks[0].last_step++;
    function assess(stale) {
      data.stepsChanged = data.pending = stepsChanged(data.summary, data.status, data.ranks);
      const { register, report } = overviewFrame(data, stale, undefined, true);
      const verdict = overviewVerdict(report, { ...data, first: 0, last: 104, parts: register.parts, pending: register.pending });
      return { report, doc: JSON.parse(report.json), verdict };
    }
    for (const mixed of [false, true]) {
      data.reading.earlier = mixed ? [{ rank: 1, step: 104, at: 1000 }] : [];
      data.incidents = mixed ? [hit, prior] : [hit];
      for (const stalled of [false, true]) {
        data.status.summary = stalled ? "stalled" : "active";
        for (const old of [false, true]) {
          data.old = old;
          for (const stale of [false, true]) {
            const { report, doc, verdict } = assess(stale);
            assert.equal(data.stepsChanged, true);
            assert.equal(doc.findings[0].source, "pending");
            assert.equal(doc.scope.pending, 1);
            assert.equal(doc.scope.historical, Number(mixed));
            assert.equal(doc.scope.current, 0);
            assert.match(report.markdown, /non_finite\s*\|.*\| pending/);
            assert.match(report.leadLabel, /Pending/);
            assert.match(stalled ? verdict.second : verdict.lead, /^Pending confirmation/);
            if (mixed) {
              assert.equal(doc.findings[1].source, "historical");
              assert.match(report.markdown, /grad_spike\s*\|.*\| historical/);
            }
          }
        }
      }
    }
    data.old = false;
    data.status.ranks[0].last_step--;
    const repaired = assess(false);
    assert.equal(data.stepsChanged, false);
    assert.deepEqual(repaired.doc.findings.map(f => f.source), ["current", "historical"]);
    assert.match(repaired.verdict.second, /^Unhealthy.*step 12/);
    assert.match(repaired.report.markdown, /non_finite\s*\|.*\| current/);
    assert.deepEqual(assess(true).doc.findings.map(f => f.source), ["historical", "historical"]);
  },
};
