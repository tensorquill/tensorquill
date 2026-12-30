/** @import { LocalOperations, DeliveryMatch, LocalReport, LocalWindow, HistoryState, RetryHistory, LocalFinding } from "../../../types/local" */
import { KIND_CLASS } from "./kinds.js";
import { count, digest, equal, keys, list, long, one, ranks, real, reference, requireValid as check } from "./local-json.js";
import { serverKind, validateReport } from "./local-report.js";

const clocks = ["missing_step", "missing_clock", "invalid_clock", "clock_backwards"];
const fields = {
  trainer: "training_step",
  capture: "started_ms stopped_ms flushes queue_high_water queue_depth lost_observations",
  transport: "lag_ms ledger refused_batches",
  watchdog: "phase heartbeat_age_seconds contact",
};
const maximum = Number.MAX_SAFE_INTEGER;

/** @param {unknown} value */
function positive(value) {
  const n = real(value);
  check(n >= 0 && n <= maximum);
  return n;
}

/** @param {LocalOperations} doc */
export function riskStarts(doc) {
  const { summary, scope } = doc;
  /** @type {(LocalOperations["omitted"][number] & { basis?: string })[]} */
  const all = [...summary.payload.findings, ...doc.omitted];
  /** @type {Map<number, Pick<LocalFinding, "step" | "kind">>} */
  const first = new Map();
  const single = summary.source_kind === "rank_file";
  for (const row of all.sort((a,b) => a.index - b.index)) {
    if (KIND_CLASS[row.kind] === "observation" && !["job_stalled", "rank_silent"].includes(row.kind)) continue;
    const step = single && row.step === null && ["traincheck", "flight_recorder"].includes(row.basis ?? "") ?
      summary.identity.ranks[0].last_step : row.step;
    for (const rank of single ? scope : row.members) {
      const prev = first.get(rank);
      if (!prev || (step !== null && (prev.step === null || long(step) < long(prev.step)))) first.set(rank, { kind: row.kind, step });
    }
  }
  return first;
}

/** @param {LocalOperations} doc */
function risk(doc) {
  const { summary, scope, risk: r } = doc;
  const omitted = list(doc.omitted);
  const narrowed = scope.length < summary.identity.ranks.length;
  if (narrowed || summary.source_kind === "server_store_reports") {
    keys(r, "state");
    check(!omitted.length && r.state === (narrowed ? "narrowed" : "unavailable"));
    return;
  }
  const seen = new Set(summary.payload.findings.map(f => f.index));
  check(omitted.length === summary.omissions.unsupported);
  for (const row of omitted) {
    keys(row, "index kind step members");
    check(count(row.index, summary.payload.total) && !seen.has(row.index));
    check(serverKind(row.kind) && ranks(row.members).length && row.members.every((n) => scope.includes(n)));
    if (row.step !== null) long(row.step);
    seen.add(row.index);
  }
  const first = riskStarts(doc);
  const single = summary.source_kind === "rank_file";
  for (const [rank, { step }] of first) {
    if ((single ? "reason" in r && r.reason : "unavailable" in r && r.unavailable[rank]) === "missing_step") continue;
    const spans = [...summary.identity.ranks, ...summary.coverage.earlier_spans];
    check(spans.some((span) => span.rank === rank && long(span.first_step) <= long(step) && long(step) <= long(span.last_step) &&
      (span.superseded_from_step == null || long(step) < long(span.superseded_from_step))));
  }
  if (!first.size) {
    keys(r, "state");
    check(r.state === "no_incident");
  } else if (single) {
    keys(r, "state incident hours elapsed_seconds since_step until_step reason");
    const item = first.get(scope[0]);
    check(item && r.state === "rank" && r.incident === item.kind && r.since_step === item.step);
    if (r.until_step !== null) check(r.until_step === summary.identity.ranks[0].last_step && long(r.since_step) <= long(r.until_step));
    if (r.hours === null) check(clocks.includes(r.reason) && r.elapsed_seconds === null && (r.reason === "missing_step") === (r.until_step === null));
    else check(positive(r.hours) === positive(r.elapsed_seconds) / 3600 && r.reason === null && r.until_step !== null);
  } else {
    keys(r, "state since_rank since_step rank_hours ranks unavailable ranks_unknown ranks_without_incident");
    check(r.state === "run" && equal(ranks(r.ranks_without_incident), scope.filter((n) => !first.has(n))));
    const c = summary.coverage;
    check(equal(ranks(r.ranks_unknown), [...new Set([...c.stopped, ...c.unjudged.map((v) => v.rank)])].sort((a,b) => a-b)));
    keys(r.ranks, "", [...first.keys()].join(" "));
    keys(r.unavailable, "", [...first.keys()].join(" "));
    let total = 0, earliest = null;
    for (const n of scope) {
      if (!first.has(n)) continue;
      check(Object.hasOwn(r.ranks, n) !== Object.hasOwn(r.unavailable, n));
      if (Object.hasOwn(r.ranks, n)) total += positive(r.ranks[n]);
      else one(r.unavailable[n], clocks);
      const step = first.get(n)?.step;
      if (step != null && (earliest === null || long(step) < long(first.get(earliest)?.step))) earliest = n;
    }
    check(r.since_rank === earliest && r.since_step === (earliest === null ? null : first.get(earliest)?.step ?? null));
    if (Object.keys(r.unavailable).length) check(r.rank_hours === null);
    else check(Math.abs(positive(r.rank_hours) - total) <= total * 1e-12);
  }
}

/** @param {LocalOperations} doc */
function observations(doc) {
  for (const row of list(doc.observations)) {
    check(typeof row.source === "string" && Object.hasOwn(fields, row.source) && doc.scope.includes(row.rank));
    count(row.at_ms, maximum);
    keys(row, "rank at_ms source", row.read_error === true ? "read_error" : fields[row.source]);
    check(Object.keys(row).length > 3);
    for (const [key, v] of Object.entries(row)) {
      if (key === "ledger") {
        check(v && typeof v === "object");
        keys(v, "", "stored replayed conflict gap late unproven dropped");
        for (const n of Object.values(v)) count(n, maximum);
      } else if (key === "training_step") long(v);
      else if (key === "phase") one(v, ["train", "eval", "checkpoint", "other"]);
      else if (key === "contact") one(v, ["current", "stale", "unknown"]);
      else if (key === "lag_ms" || key === "heartbeat_age_seconds") positive(v);
      else if (key !== "source" && key !== "read_error") count(v, maximum);
    }
  }
  keys(doc.stops, doc.summary.coverage.stopped.filter((n) => doc.scope.includes(n)).join(" "));
  for (const step of Object.values(doc.stops)) if (step !== null) long(step);
  for (const row of list(doc.benchmarks)) {
    keys(row, "rank collector mode revision setup warmup ms_per_update p50_ms p95_ms peak_bytes queue_high_water lost_observations");
    check(doc.scope.includes(row.rank) && ["on", "off"].includes(row.mode));
    one(row.collector, ["host", "device", "clipping", "default", "combined", "router", "probe", "writer", "phase", "transfer", "storage", "optimizer", "input"]);
    digest(row.revision);
    digest(row.setup);
    count(row.warmup, maximum);
    check(positive(row.ms_per_update) > 0 && positive(row.p50_ms) <= positive(row.p95_ms));
    for (const v of [row.peak_bytes, row.queue_high_water, row.lost_observations]) if (v !== null) count(v, maximum);
  }
}

/** @param {DeliveryMatch} event @param {LocalReport} summary */
export function comparisonField(event, summary) {
  if (event.kind === "replica_activation_mismatch") return "activation";
  if (event.kind !== "replica_drift") return null;
  const gathered = summary.payload.findings.some((f) => f.kind === event.kind && f.step === event.step &&
    f.basis !== "run" && event.ranks.every((n) => f.members.includes(n)));
  return !event.comparison && gathered ? null : "fingerprint";
}

/** @param {DeliveryMatch} event @param {LocalOperations} doc @param {LocalWindow[]} owners */
function participants(event, doc, owners) {
  const { kind, step } = event;
  check(typeof kind === "string" && (kind === "other" || Object.hasOwn(KIND_CLASS, kind)));
  digest(event.finding);
  if (step !== null) long(step);
  const peers = ranks(event.ranks);
  check(peers.length && (peers.length >= 2 || !["duplicate_batches", "replica_activation_mismatch"].includes(kind)));
  const names = peers.join(" ");
  keys(event.attempts_by_rank, names);
  keys(event.stopped_at, ["rank_silent", "job_stalled"].includes(kind) ? names : "");
  if (event.sample_steps !== undefined) {
    check(kind === "memory_imbalance");
    keys(event.sample_steps, names);
    for (const sample of Object.values(event.sample_steps)) check(long(sample) <= long(step));
  }
  if (event.comparison !== undefined) {
    check(["replica_activation_mismatch", "replica_drift"].includes(kind) && peers.length >= 2);
    digest(event.comparison);
  }
  const field = comparisonField(event, doc.summary);
  if (field && !doc[field]?.ranks) {
    Object.values(event.attempts_by_rank).forEach(long);
    return false;
  }
  if (event.sample_steps && doc.summary.coverage.memory_inputs) {
    const finding = doc.summary.payload.findings.find((f) => f.kind === kind);
    check(finding?.memory && finding.step === step && equal(finding.memory.ranks, peers));
    for (const n of peers) {
      const observed = doc.summary.coverage.memory_inputs.find((r) => r.rank === n);
      check(observed && observed.step === event.sample_steps[n] && observed.attempt === event.attempts_by_rank[n]);
    }
  }
  for (const n of peers) {
    const attempt = event.attempts_by_rank[n];
    long(attempt);
    const position = Object.hasOwn(event.stopped_at, n) ? event.stopped_at[n] : event.sample_steps?.[n] ?? step;
    if (position !== null) long(position);
    const row = owners.find((r) => r.rank === n);
    const span = row?.attempt === attempt ? row : doc.summary.coverage.earlier_spans.find((r) => r.rank === n && r.attempt === attempt);
    check(row && span);
    if (span !== row && (kind !== "memory_imbalance" || event.sample_steps)) {
      const retained = span.superseded_from_step === null || long(position) < long(span.superseded_from_step) ||
        ["repeated_steps", "resume_lr_change", "resume_data_mismatch", "resume_incomplete", "resume_config_mismatch"].includes(kind);
      check(doc.summary.payload.findings.some((f) => f.kind === kind && f.step === (event.sample_steps ? step : position) &&
        (retained || event.comparison && f.basis === "run") && (f.basis === "run" || f.members.includes(n) && (f.rank !== n || f.attempt === attempt))));
    }
    if (position !== null && (kind !== "memory_imbalance" || event.sample_steps)) {
      check(long(span.first_step) <= long(position) && long(position) <= long(span.last_step));
    }
  }
  return kind !== "memory_imbalance" || event.sample_steps !== undefined;
}

/** @param {LocalOperations} doc @returns {Promise<HistoryState>} */
async function journal(doc) {
  const { history: h, summary } = doc;
  if (h === null) {
    check(!Object.hasOwn(doc, "activation") && !Object.hasOwn(doc, "fingerprint"));
    return "not_supplied";
  }
  keys(h, "version scope overflow incomplete cutoff_ms events");
  keys(h.scope, "run launch attempt");
  check(h.version === 1 && typeof h.overflow === "boolean" && typeof h.incomplete === "boolean");
  const owners = summary.identity.ranks.filter((r) => r.launch === h.scope.launch);
  check(h.scope.run === summary.identity.run && owners.some((r) => r.attempt === h.scope.attempt) && doc.scope.length === summary.identity.ranks.length);
  count(h.cutoff_ms, maximum);
  check(list(h.events).length <= 256);
  /** @type {Map<string, number>} */
  const configured = new Map();
  /** @type {Map<string, string>} */
  const matched = new Map(), witnesses = new Map();
  /** @type {Map<string, RetryHistory>} */
  const retries = new Map();
  let partial = h.incomplete || h.overflow;
  for (const event of h.events) {
    const { target, stage, delivery, retry, at_ms: time } = event;
    count(time, h.cutoff_ms);
    one(target, ["command", "webhook"]);
    const route = [target, count(event.alias), count(event.revision)].join("/");
    const common = "target alias revision stage at_ms";
    if (stage === "configured") {
      keys(event, common);
      check(!configured.has(route) || configured.get(route) === time);
      configured.set(route, time);
      continue;
    }
    check(configured.has(route));
    digest(delivery);
    const id = route + "/" + delivery;
    if (stage === "matched") {
      keys(event, common + " delivery finding kind step ranks attempts_by_rank stopped_at", "sample_steps comparison");
      if (!participants(event, doc, owners)) partial = true;
      const witness = JSON.stringify([event.finding, event.kind, event.step, event.ranks, event.attempts_by_rank,
        event.stopped_at, event.sample_steps, event.comparison]);
      check(!witnesses.has(delivery) || witnesses.get(delivery) === witness);
      witnesses.set(delivery, witness);
      const record = JSON.stringify([time, witness]);
      check(!matched.has(id) || matched.get(id) === record);
      matched.set(id, record);
      continue;
    }
    keys(event, common + " delivery retry");
    check(matched.has(id) && count(retry) > 0);
    const success = target === "webhook" ? "acknowledged" : "completed";
    one(stage, ["reserved", "invoked", "failed", success, "confirmed"]);
    const group = target + "/" + delivery;
    /** @type {RetryHistory} */
    const attempts = retries.get(group) ?? new Map();
    retries.set(group, attempts);
    const prev = [...attempts.keys()].at(-1) ?? 0;
    if (!attempts.has(retry)) {
      check(stage === "reserved" && (retry === prev + 1 || h.incomplete && retry > prev) && attempts.get(prev)?.[success] === undefined);
      attempts.set(retry, { route });
    }
    const item = attempts.get(retry);
    check(item && item.route === route && (item[stage] === undefined || item[stage] === time));
    if (stage === "invoked" && item.invoked === undefined) check(item.failed === undefined);
    if (stage === success || stage === "confirmed") check(item.invoked !== undefined);
    if (stage === success) check(item.failed === undefined && retry === prev);
    if (stage === "failed") check(item[success] === undefined);
    item[stage] = time;
  }
  for (const [field, kind] of /** @type {const} */ ([["activation", "replica_activation_mismatch"], ["fingerprint", "replica_drift"]])) {
    if (!Object.hasOwn(doc, field)) continue;
    const record = doc[field];
    keys(record, "index ranks", "origin excluded");
    const finding = summary.payload.findings.find((f) => f.kind === kind && f.basis === "run");
    check(finding && finding.index === record.index);
    check(h.events.some((e) => e.stage === "matched" && e.kind === kind && (field === "activation" || e.comparison)));
    if (field === "fingerprint" || record.origin !== undefined) digest(record.origin);
    if (record.ranks !== null) check(ranks(record.ranks).length >= 2 && record.ranks.length <= 2048 && record.ranks.every((n) => doc.scope.includes(n)));
    if (record.excluded !== undefined) {
      check(field === "activation" && list(record.excluded).length > 0 && record.excluded.length <= 20);
      const seen = new Set();
      for (const row of record.excluded) {
        keys(row, "rank attempt");
        check(record.ranks?.includes(row.rank));
        seen.add(row.rank + "/" + long(row.attempt));
      }
      check(seen.size === record.excluded.length);
    }
    if (!record.ranks) continue;
    for (const event of h.events) {
      if (event.stage !== "matched" || comparisonField(event, summary) !== field) continue;
      check(event.step === finding.step && equal(event.ranks, record.ranks));
      check(!record.excluded?.some((r) => event.attempts_by_rank[r.rank] === r.attempt));
      if (record.origin) {
        // The reader binds each launch comparison to a sorted JSON tuple.
        const attempts = Object.keys(event.attempts_by_rank).sort().map((key) =>
          JSON.stringify(key) + ": " + JSON.stringify(event.attempts_by_rank[key]));
        const tuple = [JSON.stringify(record.origin), JSON.stringify(event.step),
          "[" + event.ranks.join(", ") + "]", "{" + attempts.join(", ") + "}"];
        check(event.comparison === await reference("[" + tuple.join(", ") + "]"));
      } else check(event.comparison === undefined);
    }
  }
  return partial ? "partial" : "supplied";
}

/** @overload @param {unknown} doc @returns {Promise<LocalOperations>} */
/** @param {LocalOperations} doc @returns {Promise<LocalOperations>} */
async function validateOperations(doc) {
  keys(doc, "schema_version scope summary risk omitted observations stops benchmarks history", "activation fingerprint");
  validateReport(doc.summary);
  check(doc.schema_version === 1 && equal(ranks(doc.scope), doc.summary.scope));
  risk(doc);
  observations(doc);
  doc.historyState = await journal(doc);
  return doc;
}

export { validateOperations };
