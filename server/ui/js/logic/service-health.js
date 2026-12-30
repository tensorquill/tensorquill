/** @import { RunData } from "../../../types/app" */
/** @import { LocalOperations, LocalState, LocalTable, RetryStage, DeliveryMatch } from "../../../types/local" */
/** @typedef {{title: string, facts: string[], tables: LocalTable[]}} Section */

import { comparisonField, riskStarts } from "./local-operations.js";
import { comparisonReady, reportScope } from "./register.js";
import { previousRanks, rankMembership } from "./rank-evidence.js";
import { partsChanged } from "./reports.js";
import { STATE_WORDS, validTime } from "./ranks.js";
import { isIncidentStep } from "./incidents.js";
import { capital, plural, utcText } from "./words.js";

/** @typedef {NonNullable<LocalOperations["history"]>["events"][number]} Event */
/** @typedef {Partial<Record<RetryStage, number>>} Attempt */

/** @param {Event} row */
function destination(row) {
  return capital(row.target) + " " + row.alias;
}

/** @param {LocalOperations} doc @returns {Section} */
function alerts(doc) {
  const history = doc.history;
  const title = "Local alert delivery";
  if (!history) return { title, facts: ["No delivery history supplied."], tables: [] };
  /** @type {Map<string, Event>} */
  const targets = new Map();
  /** @type {Map<string, {match: Event & DeliveryMatch, attempts: Map<number, Attempt>}>} */
  const deliveries = new Map();
  for (const event of history.events) {
    const route = [event.target, event.alias, event.revision].join("/");
    if (event.stage === "configured") {
      targets.set(route, event);
      continue;
    }
    const key = route + "/" + event.delivery;
    if (event.stage === "matched") {
      const field = comparisonField(event, doc.summary);
      if (field && !doc[field]?.ranks) continue;
      if (!deliveries.has(key)) deliveries.set(key, { match: event, attempts: new Map() });
      continue;
    }
    const delivery = deliveries.get(key);
    if (!delivery) continue;
    const { attempts } = delivery;
    const attempt = attempts.get(event.retry) ?? {};
    attempt[event.stage] = event.at_ms;
    attempts.set(event.retry, attempt);
  }

  const facts = [
    plural(deliveries.size, "delivery", "deliveries") + " · " + plural(targets.size, "configuration", "configurations") +
      " · attempt " + history.scope.attempt + " · cutoff " + history.cutoff_ms + " ms",
    "Transport acknowledgment and command completion leave receipt unknown until explicitly confirmed.",
  ];
  if (doc.historyState === "partial") facts.push("Partial history" + (history.overflow ? " · overflow" : "") +
    (history.incomplete ? " · incomplete" : "") + ". Missing evidence may hide attempts or matches.");
  /** @type {LocalTable[]} */
  const tables = [];
  /** @type {LocalTable["rows"]} */
  const matches = [];
  const participants = [], retries = [];
  for (const { match, attempts } of deliveries.values()) {
    const id = matches.length + 1;
    const confirmed = [...attempts.values()].some(a => a.confirmed !== undefined);
    matches.push([id, destination(match), match.revision, match.kind.replaceAll("_", " "), match.step ?? "—",
      attempts.size, confirmed ? "Confirmed" : "Unknown"]);
    for (const n of match.ranks) participants.push([id, match.at_ms, n, match.attempts_by_rank[n],
      match.sample_steps?.[n] ?? "—", match.stopped_at[n] ?? "—"]);
    for (const [retry, a] of attempts) {
      const result = a.failed !== undefined ? "Failed" : a.acknowledged !== undefined ? "Acknowledged" :
        a.completed !== undefined ? "Completed" : a.invoked !== undefined ? "Invoked" : "Reserved";
      retries.push([id, retry, a.reserved ?? "—", a.invoked ?? "—", a.failed ?? a.acknowledged ?? a.completed ?? "—",
        result, a.confirmed ?? "—"]);
    }
  }
  if (matches.length) tables.push({ title: "Deliveries", columns: ["ID", "Target", "Revision", "Finding", "Step", "Attempts", "Receipt"], rows: matches });
  if (retries.length) tables.push({ title: "Delivery attempts", columns: ["ID", "Try", "Reserved (ms)", "Invoked (ms)", "Result (ms)", "Result", "Confirmed (ms)"], rows: retries });
  if (participants.length) tables.push({ title: "Matched ranks", columns: ["ID", "Matched (ms)", "Rank", "Attempt", "Sample step", "Stopped at"], rows: participants });
  if (targets.size) tables.push({ title: "Configured triggers", columns: ["Target", "Revision", "Configured (ms)"],
    rows: [...targets.values()].map(e => [destination(e), e.revision, e.at_ms]) });
  return { title, facts, tables };
}

/** @param {RunData} data @param {boolean} stale @param {LocalState} [local] @returns {Section[]} */
export function serviceHealth(data, stale, local) {
  const doc = local?.subject;
  const live = serverHealth(data, stale);
  if (!local || !doc?.summary) {
    live.facts.push(local?.busy ? "Reading local evidence…" : local?.error ? "Import failed. Choose another operations summary in Local evidence." : "Choose an operations summary in Local evidence for capture costs, compute at risk and alert history.");
    return [live];
  }
  return [live, observationHistory(doc, local), riskIntervals(doc), costs(doc), alerts(doc)];
}

/** @param {LocalOperations} doc @param {LocalState} local @returns {Section} */
function observationHistory(doc, local) {
  const { summary, observations, stops } = doc;
  const relation = { exact: "Exact reference match", historical: "Historical reference match",
    separate: "Separate file · no matching reference", incompatible: "Incompatible evidence sources" };
  const facts = [relation[local.match] + " · " + summary.generated_at_utc,
    "User-supplied report only. Its ranks and times are independent of server status."];
  if (local.busy) facts.push("Reading another file. Showing the previous selection.");
  if (local.error) facts.push("Import failed. Showing the previous selection.");
  if (Object.keys(stops).length) facts.push("Capture ends at the stop. Independent trainer observations may continue.");
  if (!observations.length) facts.push("No service observations supplied.");
  const ranks = new Set(doc.scope);
  const windows = summary.identity.ranks.filter(w => ranks.has(w.rank));
  const coverage = summary.coverage;
  if (ranks.size !== summary.identity.ranks.length) facts.push(ranks.size + " of " +
    summary.identity.ranks.length + " training ranks selected.");
  /** @type {LocalTable[]} */
  const tables = [];
  /** @param {string} title @param {string[]} columns @param {LocalTable["rows"]} rows */
  function table(title, columns, rows) {
    if (rows.length) tables.push({ title, columns, rows });
  }
  table("Report coverage", ["Rank", "Attempt", "Last stored step", "Last judged step", "Capture", "Stop step"],
    windows.map(w => [w.rank, w.attempt, w.last_step, w.last_step,
      Object.hasOwn(stops, w.rank) ? "Stopped" : "No stop recorded", stops[w.rank] ?? "—"]));
  table("Report gaps", ["Rank", "Reason"], [
    ...coverage.unjudged.map(r => [r.rank, r.state.replaceAll("_", " ")]),
    ...coverage.missing.map(n => [n, "Missing"]),
    ...coverage.records_unreadable.map(n => [n, "Records unreadable"]),
  ]);
  const errors = observations.filter(r => r.read_error);
  const records = observations.filter(r => !r.read_error);
  const transport = records.filter(r => r.source === "transport");
  table("Service read failures", ["Rank", "At (ms)", "Source"], errors.map(r => [r.rank, r.at_ms, r.source]));
  table("Trainer observations", ["Rank", "At (ms)", "Training step"],
    records.filter(r => r.source === "trainer").map(r => [r.rank, r.at_ms, r.training_step ?? "—"]));
  table("Capture history", ["Rank", "At (ms)", "Start (ms)", "Stop (ms)", "Flushes", "Queued", "Queue peak", "Lost"],
    records.filter(r => r.source === "capture").map(r => [r.rank, r.at_ms, r.started_ms ?? "—", r.stopped_ms ?? "—",
      r.flushes ?? "—", r.queue_depth ?? "—", r.queue_high_water ?? "—", r.lost_observations ?? "—"]));
  table("Transport history", ["Rank", "At (ms)", "Lag (ms)", "Refused batches"],
    transport.map(r => [r.rank, r.at_ms, r.lag_ms ?? "—", r.refused_batches ?? "—"]));
  table("Ledger counts", ["Rank", "At (ms)", "Stored", "Replayed", "Conflict", "Gap", "Late", "Unproven", "Dropped"],
    transport.map(r => [r.rank, r.at_ms, r.ledger?.stored ?? "—", r.ledger?.replayed ?? "—", r.ledger?.conflict ?? "—",
      r.ledger?.gap ?? "—", r.ledger?.late ?? "—", r.ledger?.unproven ?? "—", r.ledger?.dropped ?? "—"]));
  table("Watchdog history", ["Rank", "At (ms)", "Phase", "Heartbeat age (s)", "Contact"],
    records.filter(r => r.source === "watchdog").map(r => [r.rank, r.at_ms, r.phase ?? "—",
      r.heartbeat_age_seconds ?? "—", r.contact ?? "—"]));
  return { title: "Local operations", facts, tables };
}

/** @param {LocalOperations} doc @returns {Section} */
function riskIntervals(doc) {
  const { risk, summary } = doc;
  const title = "Local compute at risk";
  const facts = [];
  /** @type {LocalTable["rows"]} */
  const rows = [];
  if (risk.state === "rank") {
    const rank = doc.scope[0];
    rows.push([rank, risk.incident.replaceAll("_", " "), risk.since_step ?? "—", risk.until_step ?? "—",
      risk.hours ?? "—", risk.reason?.replaceAll("_", " ") ?? "Measured"]);
  } else if (risk.state === "run") {
    const first = riskStarts(doc);
    const gaps = new Map(summary.coverage.unjudged.map(r => [r.rank, r.state]));
    const until = new Map(summary.identity.ranks.map(w => [w.rank, w.last_step]));
    const unknown = new Set(risk.ranks_unknown);
    facts.push((risk.rank_hours === null ? "Rank-hours unavailable" : risk.rank_hours + " rank-hours covered") +
      (risk.since_step === null ? " · first step unknown" : " · first incident at step " + risk.since_step + " on rank " + risk.since_rank));
    for (const n of until.keys()) {
      const incident = first.get(n);
      const state = risk.unavailable[n]?.replaceAll("_", " ") ?? (incident ? "Measured" : "No qualifying incident");
      rows.push([n, incident?.kind.replaceAll("_", " ") ?? "—", incident?.step ?? "—",
        !incident || risk.unavailable[n] === "missing_step" ? "—" : until.get(n) ?? "—", risk.ranks[n] ?? "—",
        state + (unknown.has(n) ? " · capture stopped" : "")]);
    }
    for (const [n, why] of gaps) rows.push([n, "—", "—", "—", "—", why.replaceAll("_", " ")]);
  } else {
    facts.push({ no_incident: "No qualifying incident in the covered evidence.", unavailable: "Stored reports do not carry risk intervals.",
      narrowed: "Risk unavailable for a narrowed selection." }[risk.state]);
  }
  if (rows.length) facts.push("Each rank uses its own clock from its first qualifying incident. Hours at risk are not confirmed waste.");
  return { title, facts, tables: rows.length ? [{ title: "Risk intervals", columns: ["Rank", "Finding", "From step", "To step", "Hours", "Coverage"], rows }] : [] };
}

/** @typedef {LocalOperations["benchmarks"]} Trials */

/** @param {Trials} trials @param {"on" | "off"} mode */
function timings(trials, mode) {
  const values = trials.filter(t => t.mode === mode).map(t => t.ms_per_update).sort((a, b) => a - b);
  const middle = Math.floor(values.length / 2);
  return { a: values[Math.floor((values.length - 1) / 2)], b: values[middle], min: values[0], max: values[values.length - 1] };
}

// Compare decimal differences as the reader does, including exact ties at the control spread.
/** @param {Trials} trials */
function cost(trials) {
  const first = trials[0];
  const id = [first.rank, first.collector];
  const unknown = [...id, "—", "—", "—", "—", "—", "Unknown"];
  if (trials.length < 10 || trials.length % 2 || !first.warmup ||
    trials.some((t, i) => t.warmup !== first.warmup || t.revision !== first.revision || t.setup !== first.setup ||
      (t.mode === first.mode) !== (i % 2 === 0))) return unknown;
  const off = timings(trials, "off"), on = timings(trials, "on");
  const decimals = [off.a, off.b, on.a, on.b, off.max, off.min].map(value => {
    const [digits, exponent] = value.toExponential().split("e");
    const n = digits.replace(".", "");
    return { n: BigInt(n), power: Number(exponent) + 1 - n.length };
  });
  const scale = Math.min(...decimals.map(d => d.power));
  const [a, b, c, d, high, low] = decimals.map(v => v.n * 10n ** BigInt(v.power - scale));
  const delta = c + d - a - b;
  const spread = high - low;
  const baseline = Number((a + b) * 5n + "e" + (scale - 1));
  const enabled = Number((c + d) * 5n + "e" + (scale - 1));
  const percent = Number(delta * 50n + "e" + scale) / baseline;
  if (!Number.isFinite(percent)) return unknown;
  const change = (percent > 0 ? "+" : "") + Number(percent.toPrecision(5)) + "%";
  const comparison = (delta < 0n ? -delta : delta) <= 2n * spread ? "Level" : delta < 0n ? "Faster" : "Slower";
  return [...id, trials.length / 2, baseline, enabled, Number(spread + "e" + scale), change, comparison];
}

/** @param {LocalOperations} doc @returns {Section} */
function costs(doc) {
  const title = "Local capture costs";
  const trials = doc.benchmarks;
  if (!trials.length) return { title, facts: ["No benchmark trials supplied."], tables: [] };
  const groups = Map.groupBy(trials, t => t.rank + "/" + t.collector);
  const facts = [
    "Median ms/update with capture off and on. Changes within the control range count as level.",
    "Requires five or more alternating pairs with matching revision, setup and warmup. Combined costs are measured separately.",
  ];
  return { title, facts, tables: [
    { title: "Matched controls", columns: ["Rank", "Collector", "Pairs", "Off (ms)", "On (ms)", "Spread (ms)", "Change", "Result"],
      rows: Array.from(groups.values(), cost) },
    { title: "Capture trials", columns: ["Rank", "Collector", "Mode", "Warmup", "ms/update", "p50 (ms)", "p95 (ms)", "Peak bytes", "Queue peak", "Lost"],
      rows: trials.map(t => [t.rank, t.collector, t.mode, t.warmup, t.ms_per_update, t.p50_ms, t.p95_ms, t.peak_bytes ?? "—",
        t.queue_high_water ?? "—", t.lost_observations ?? "—"]) },
  ] };
}

/** @param {unknown} value */
function count(value) {
  return isIncidentStep(value) ? value : "—";
}

/** @param {string | null | undefined} state */
function statusName(state) {
  if (state === "active") return "active";
  return state && Object.hasOwn(STATE_WORDS, state) ? STATE_WORDS[state] ?? "Unknown" : "Unknown";
}

/** @param {RunData} data @param {boolean} stale */
export function judgmentScope(data, stale) {
  const { status, old, ranks, source, notRead } = data;
  const scope = reportScope(data);
  const membership = rankMembership({ status, old, ranks, source, notRead, token: null, byClock: false });
  const { members, absent, retry } = membership;
  const changing = data.stepsChanged || retry;
  const past = stale || old || status?.summary === "server_stopped" || status?.server_running === false;
  const byRank = new Map(ranks.map(r => [r.rank, r]));
  /** @param {number} n */
  function judgment(n) {
    const rank = byRank.get(n);
    const entry = members.get(n);
    const report = rank?.report;
    const through = report?.last_step;
    const matched = rank && entry && !scope.ambiguous && isIncidentStep(rank.attempt) && entry.attempt === rank.attempt;
    const verified = matched && !entry.capture_stopped && entry.state !== "capture_stopped" &&
      scope.verified.has(n) && !changing && isIncidentStep(through) && isIncidentStep(rank.last_step) &&
      through <= rank.last_step && report?.attempt === rank.attempt;
    const state = absent.has(n) ? "Missing rank" : !matched ? "Attempt unverified" :
      entry.capture_stopped || entry.state === "capture_stopped" ? "Capture stopped" :
      scope.failed.has(n) ? data.reading?.limited?.includes(n) ? "Read limit" : "Read failed" :
      scope.earlier.has(n) ? "Previous read" : !report ? "Absent" :
      partsChanged(rank) || report.attempt !== rank.attempt ? "Superseded" :
      !verified ? data.pending || changing || data.reading?.pending ? "Pending" : "Unverified" :
      past ? "At last read" : through < Number(rank.last_step) ? "Behind" : "Matched";
    return { rank, entry, matched, through: verified ? through : null, state };
  }
  return { scope, membership, members, changing, past, judgment };
}

/** @param {RunData} data @param {boolean} stale @returns {Section} */
function serverHealth(data, stale) {
  const { status, old, notRead } = data;
  const { scope, members, changing, past, judgment } = judgmentScope(data, stale);
  const at = status?.written_at_ms;
  const watcher = !status || scope.ambiguous ? "Watchdog unavailable" :
    status.summary === "server_stopped" || status.server_running === false ? "Watchdog stopped" :
    old ? "Watchdog stale" : status.server_running === true ? "Watchdog running at cutoff" : "Watchdog state unknown";
  const facts = [
    (stale ? "Stale snapshot · " : "") + watcher + (validTime(at) ? " · " + utcText(at) : " · cutoff unknown"),
    "— means unavailable. Observed steps come from the watchdog. Check Ranks for confirmed storage.",
    ...scope.scope,
  ];
  if (changing) facts.push("Reads changed. Waiting for matching evidence.");
  if (status?.cross_rank_unread || notRead?.includes("cross_rank_unread") || status?.replica &&
      (past || changing || !comparisonReady(data, scope))) facts.push("Cross-rank comparison withheld.");
  /** @type {LocalTable[]} */
  const tables = [];
  if (members.size && !scope.ambiguous) {
    facts.push("Ingest counts are per rank and may include earlier attempts.");
    const observations = [], counters = [];
    for (const r of members.values()) {
      const end = r.ended?.state === "closed" ? r.ended.outcome : undefined;
      const outcome = end === "closed" ? "Closed normally" : end === "raised" ? "Raised" : "Unknown";
      const phase = !r.phase ? "—" : ["train", "eval", "checkpoint", "probe", "not_a_step"].includes(r.phase) ? r.phase : "Other";
      const age = r.heartbeat_age_seconds;
      const stream = r.stream && ["open", "finished", "dropped"].includes(r.stream) ? r.stream : "—";
      const capture = r.capture_stopped || r.state === "capture_stopped" ? "Stopped" :
        r.state === "finished" ? "Finished" : notRead?.includes("ranks[].capture_stopped") ? "—" : "No stop recorded";
      const liveness = r.liveness === "not_checked" ? "Not checked" :
        r.liveness !== undefined || notRead?.includes("ranks[].liveness") ? "Unknown" :
        r.state === "finished" || r.state === "capture_stopped" ? "—" : statusName(r.state);
      observations.push([count(r.rank), count(r.attempt), stream, capture, liveness, outcome,
        phase, age != null && Number.isFinite(age) && age >= 0 ? age : "—",
        r.attempt_without_steps ? "—" : count(r.last_step), count(r.capture_stopped?.step)]);
      counters.push([count(r.rank), count(r.refused_batches), count(r.dropped_rows), count(r.rows_not_newer),
        count(r.scalars_not_newer), count(r.late_steps_confirmed), count(r.superseded_rows), count(r.lines_skipped), count(r.lines_left_out)]);
    }
    tables.push({ title: "Rank status", columns: ["Rank", "Attempt", "Stream", "Capture", "Rank liveness", "Training outcome",
      "Phase", "Heartbeat age (s)", "Observed step", "Stop step"], rows: observations });
    tables.push({ title: "Ingest counts", columns: ["Rank", "Refused batches", "Dropped rows (max)", "Rows not newer",
      "Scalars not newer", "Late steps (min)", "Superseded rows", "Lines skipped", "Lines left out"], rows: counters });
  }
  if (scope.expected.length) tables.push({ title: "Judge progress", columns: ["Rank", "Attempt", "Judged through", "Report"],
    rows: scope.expected.map(n => {
      const { rank, through, state } = judgment(n);
      return [count(n), count(rank?.attempt), through ?? "—", state];
    }) });
  return { title: "Service health", facts, tables };
}

/** @param {RunData} data */
export function serviceSignature({ status }) {
  return [status?.written_at_ms, [...previousRanks(status)], status?.ranks?.map(rank => [
    rank.stream, rank.phase, rank.heartbeat_age_seconds, rank.dropped_rows, rank.refused_batches, rank.rows_not_newer,
    rank.scalars_not_newer, rank.late_steps_confirmed, rank.superseded_rows, rank.lines_skipped, rank.lines_left_out,
  ])];
}
