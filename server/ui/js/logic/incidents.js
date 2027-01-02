/** @import { RunSummary, RunStatus, StatusRank, TrainingRow } from "../../../types/api.js" */
/** @import { BatchReference, ComparisonInput, DisplayBatch, Entity, Incident, IncidentBatch, IncidentClass, IncidentRank, IncidentScalars, IncidentsPage, JoinedRank, Report, WatchdogIncident } from "../../../types/evidence.js" */

/** @typedef {{key: string | null, members: Incident[], label: string | null}} IncidentRow */

import { capital, formatNumber, formatStep, privateField, hasPrivateName, protectedNames, privateReportLabel, joinWords, plural, stepText } from "./words.js";
import { classOf, kindWords, PACKED_KINDS, PLAN_KIND } from "./kinds.js";
import { comparisonRanks, comparisonSettings, comparisonReports, needsPeerReports, currentPlan, currentWeighting, firstStepRank, partsChanged, reportMatchesAttempt, staleComparison } from "./reports.js";
import { attemptWords, neverConnected, stateWords } from "./ranks.js";

/** @param {unknown} step @returns {step is number} */
export function isIncidentStep(step) {
  return typeof step === "number" && Number.isSafeInteger(step) && step >= 0;
}

/** @param {Incident} incident */
export function incidentSpan(incident) {
  const first = incident.step;
  if (!isIncidentStep(first)) return null;
  let last = first;
  for (const key of /** @type {const} */ (["last_step", "confirmed_step", "through_step", "end_step"])) {
    if (isIncidentStep(incident[key])) last = Math.max(last, incident[key]);
  }
  for (const key of /** @type {const} */ (["spike_steps", "steps", "affected_step_list"])) {
    const listed = incident[key];
    if (!Array.isArray(listed)) continue;
    for (const step of listed) if (isIncidentStep(step)) last = Math.max(last, step);
  }
  return { first, last };
}

/** @param {Entity | string} value */
function firstName(value) {
  if (typeof value === "string" && value) return value;
  if (value && typeof value === "object" && !Array.isArray(value)) {
    for (const key of /** @type {const} */ (["name", "module", "router", "parameter", "block"])) {
      if (typeof value[key] === "string" && value[key]) return value[key];
    }
  }
  return null;
}

/** @param {Partial<Incident>} item */
export function probeBlockCount(item) {
  const named = Array.isArray(item.blocks) ? item.blocks.filter(name => typeof name === "string").length : 0;
  const total = item.kind === "replica_activation_mismatch" && isIncidentStep(item.blocks_total) && item.blocks_total >= named
    ? item.blocks_total : named;
  return { named, total };
}

/** @param {Partial<Incident>} incident */
export function locate(incident) {
  for (const key of /** @type {const} */ (["router", "module", "parameter"])) {
    if (typeof incident[key] === "string" && incident[key]) return { name: incident[key], more: 0 };
  }
  for (const key of /** @type {const} */ (["modules", "parameters", "experts", "routers", "layers", "gradients", "blocks"])) {
    const value = incident[key];
    if (Array.isArray(value) && value.length) {
      const names = [...new Set(value.map(firstName).filter((name) => name !== null))];
      if (names.length && key === "blocks" && incident.kind === "replica_activation_mismatch")
        return { name: names[0], more: Math.max(names.length, probeBlockCount(incident).total) - 1 };
      if (names.length) return { name: names[0], more: names.length - 1 };
    } else if (value && typeof value === "object" && !Array.isArray(value)) {
      const names = Object.keys(value);
      if (names.length) return { name: names[0], more: names.length - 1 };
    }
  }
  return null;
}

/** @param {{name: string, more: number} | null} where */
export function locationText(where) {
  if (!where) return "";
  if (privateReportLabel(where.name) || hasPrivateName(where.name)) return "Private detail withheld.";
  return where.more > 0 ? where.name + " and " + plural(where.more, "more", "more") : where.name;
}

export const SENTENCE_CAP = 1000;

/** @param {string} text */
export function capSentence(text) {
  const chars = Array.from(text);
  return chars.length > SENTENCE_CAP ? chars.slice(0, SENTENCE_CAP - 1).join("").trimEnd() + "…" : text;
}

/** @param {Incident} incident */
function incidentStepText(incident) {
  return formatStep(isIncidentStep(incident.step) ? incident.step : null);
}

/** @param {Incident} incident */
export function incidentSentence(incident) {
  const sentence = describeIncident(incident);
  return hasPrivateName(sentence, protectedNames(incident)) ? "Private detail withheld." : capSentence(sentence);
}

/** @param {Incident} incident */
function describeIncident(incident) {
  if (incident.kind === "allocator_retries" && (!isIncidentStep(incident.alloc_retries) || !isIncidentStep(incident.ooms))) {
    const retries = isIncidentStep(incident.alloc_retries) ? incident.alloc_retries : "unavailable";
    const ooms = isIncidentStep(incident.ooms) ? incident.ooms : "unavailable";
    return "Allocator counters at step " + incidentStepText(incident) + " · retries " + retries + " · out-of-memory events " + ooms;
  }
  if (typeof incident.sentence === "string" && incident.sentence.trim()) {
    const sentence = incident.sentence.trim().replace(/\bstep (\d+)\b/g,
      (text, step) => Number(step) === incident.step ? "step " + incidentStepText(incident) : text);
    return sentence;
  }
  if (PACKED_KINDS.includes(incident.kind)) {
    return kindWords(incident.kind) + " on rank " + incident.rank + ", " + attemptWords(incident.attempt) +
      ", step " + incidentStepText(incident) + ", training microbatch " + incident.train_mb + ". " + (incident.reason || "");
  }
  if (incident.kind === "loss_weighting_mismatch") {
    if (incident.observed == null || incident.expected == null || incident.tolerance == null || !incident.objective || !incident.name)
      return "Loss weighting mismatch at step " + incidentStepText(incident) + ".";
    return incident.objective + " at step " + incidentStepText(incident) + " used " + incident.observed +
      ", expected " + incident.expected + " with tolerance " + incident.tolerance + " for " + incident.name;
  }
  if (incident.kind === PLAN_KIND) return planSentence(incident);
  if (incident.kind === "non_finite" && incident.training_loss) {
    const loss = incident.training_loss;
    return "Non-finite training loss " + loss.name + " = " + loss.value + " at step " + incidentStepText(incident) +
      (incident.step_skipped ? " (update skipped)" : "");
  }
  if (LIVENESS_KINDS.includes(incident.kind)) {
    const never = neverConnected(incident);
    if (missingOnly(incident))
      return capital(never.words) + (isIncidentStep(incident.step) ? ". Job step " + incidentStepText(incident) : "") + ".";
    const stops = [stoppedRanks(incident), never.words].filter(Boolean).join("; ");
    if (stops) return kindWords(incident.kind) + " at step " + incidentStepText(incident) + ": " + stops + ".";
  }
  const span = incidentSpan(incident);
  const where = locate(incident);
  const ranks = typeof incident.rank === "number" ? "" : rankText(incident);
  return kindWords(incident.kind) + " at " + stepText(span?.first, span?.last) + (where ? " in " + locationText(where) : "") +
    (ranks ? " on " + ranks : "") + ".";
}

// An update is an attempted one here: whether it was applied is told by the report's own counts, never by this sentence.
/** @param {Incident} incident */
function planSentence(incident) {
  const where = " at step " + incidentStepText(incident) + (typeof incident.rank === "number" ? " on rank " + incident.rank : " across the job");
  const reason = typeof incident.reason === "string" && incident.reason ? " (" + incident.reason + ")" : "";
  const counted = Number.isFinite(incident.planned) && Number.isFinite(incident.observed);
  const least = incident.lower_bound === true ? "at least " : "";
  if (incident.category === "plan_inconsistent") {
    return "Batch plan contradicted" + where + (counted ? ": " + least + formatStep(incident.observed) + " attempted updates before the session, " +
      formatStep(incident.planned) + " planned in all" : "") + reason;
  }
  if (!counted) return kindWords(PLAN_KIND) + where + reason;
  if (incident.category === "total_updates") {
    return "Batch plan, total updates," + where + ": " + least + formatStep(incident.observed) + " attempted updates, " + formatStep(incident.planned) + " planned" + reason;
  }
  return "Batch plan, " + incident.category + "," + where + ": " + formatStep(incident.observed) + " " + incident.unit + " in the update, " +
    formatStep(incident.planned) + " planned" + reason;
}

export const LIVENESS_KINDS = ["job_stalled", "rank_silent"];

/** @param {StatusRank["capture_stopped"]} stopped */
export function captureSignature(stopped) {
  return stopped && [stopped.reason, stopped.step];
}

/** @param {number | StatusRank} rank */
function watchdogRank(rank) {
  if (!rank || typeof rank !== "object") return rank;
  const { seconds_since_progress, heartbeat_age_seconds, phase_seconds, capture_stopped, ...evidence } = rank;
  return [evidence, captureSignature(capture_stopped)];
}

/** @param {Incident & {written_at_ms?: number, capture_stopped?: StatusRank["capture_stopped"],
 *  stuck_at?: { still_seconds?: number, unchanged_seconds?: number }[]}} item */
export function incidentSignature(item) {
  if (!item || !LIVENESS_KINDS.includes(item.kind)) return item;
  const { written_at_ms, capture_stopped, ranks, stuck_at, ...evidence } = item;
  const places = Array.isArray(stuck_at) ? stuck_at.map(place => {
    if (!place || typeof place !== "object") return place;
    const { still_seconds, unchanged_seconds, ...frame } = place;
    return frame;
  }) : stuck_at;
  return [evidence, captureSignature(capture_stopped), Array.isArray(ranks) ? ranks.map(watchdogRank) : ranks, places];
}

/** @param {Incident} incident */
export function stoppedRanks(incident) {
  const ranks = Array.isArray(incident.ranks) ? incident.ranks.filter(/** @returns {rank is IncidentRank} */ (rank) => !!rank && typeof rank === "object" && typeof rank.rank === "number") : [];
  if (!ranks.length) return "";
  const named = ranks.slice(0, 3).map((rank) => "rank " + rank.rank +
    (typeof rank.last_step === "number" ? " stopped at step " + formatStep(rank.last_step) : " reported no step at the time") +
    (rank.state ? " (" + stateWords(rank.state) + ")" : ""));
  if (ranks.length > 3) named.push(plural(ranks.length - 3, "more", "more"));
  return joinWords(named);
}

/** @param {unknown} value */
function scalarText(value) {
  if (typeof value === "number") return formatNumber(value);
  if (value === "nan") return "NaN";
  return typeof value === "boolean" || value === "inf" || value === "-inf" ? String(value) : "Value withheld";
}

// The scalars of an incident's step: the training row's value, where one that is not finite is a text ("nan", "inf", "-inf"),
// else the report's, where it is null.
/** @param {NonNullable<TrainingRow["scalars"]>} logged @param {IncidentScalars} reported */
export function scalarRows(logged, reported) {
  return [...new Set([...Object.keys(logged), ...Object.keys(reported)])].sort().map((name) => {
    if (privateField(name) || hasPrivateName(name)) return { name: "Private scalar", value: "Withheld", before: "" };
    const { value, median_before: before } = reported[name] || {};
    const shown = logged[name] ?? value;
    return { name, value: shown === undefined ? "" : shown === null ? "not finite" : scalarText(shown),
      before: typeof before === "number" ? formatNumber(before) : "" };
  });
}

// Said of the training row alone: a scalar logged at a step of its own (`log` with `step=`) is a record that the rows do not
// give, and the read API lists no names by which to ask for it.
/** @param {Incident["step"]} step @param {number} rank @param {TrainingRow | null} row */
export function noScalarSentence(step, rank, row) {
  const at = "step " + formatStep(step) + " on rank " + rank;
  return row ? "The training record of " + at + " holds no scalar. One logged at that step as a record of its own is not shown here."
    : "The store gives no training record of " + at + ", so no scalar of the step is shown here.";
}

const BATCH_KINDS = ["non_finite", "grad_spike", "activation_spike", "update_spike"];

/** @param {Incident} incident @returns {incident is Incident & {batch: IncidentBatch}} */
function ownsBatch(incident) {
  const b = incident.batch;
  return BATCH_KINDS.includes(incident.kind) && !!b && b.rank === incident.rank && b.step === incident.step;
}

/** @param {Incident} item @param {number | null} [first] @param {number | null} [last] */
export function incidentStepLabel(item, first, last) {
  if (missingOnly(item)) return isIncidentStep(first) ? "job " + stepText(first, last) : "no observed step";
  return stepText(first, last);
}

/** @param {WatchdogIncident} item */
export function missingOnly(item) {
  return LIVENESS_KINDS.includes(item.kind) && Array.isArray(item.ranks) && !item.ranks.length &&
    !!(item.missing_ranks?.length || item.missing_ranks_omitted);
}

/** @param {WatchdogIncident} entry @param {RunStatus} status */
export function watchdogObservation(entry, status) {
  if (!missingOnly(entry)) return entry;
  const peers = (status.ranks ?? []).flatMap(r => r.rank == null ? [] : [{ rank: r.rank, attempt: r.attempt,
    last_step: r.attempt_without_steps ? null : r.last_step, state: r.state }]);
  const undated = entry.step === 0 && !peers.some(r => r.last_step === 0);
  return { ...entry, other_ranks: peers, ...(undated ? { step: null, newest_step: null } : {}) };
}

/** @param {Incident} incident */
function impreciseKey(incident) {
  /** @param {unknown} value */
  const unsafe = (value) => typeof value === "number" && !Number.isSafeInteger(value);
  if (unsafe(incident.rank) || unsafe(incident.step) || unsafe(incident.train_mb)) return true;
  if (ownsBatch(incident) ? impreciseBatchKey(incident) : unsafe(incident.attempt)) return true;
  if (incident.kind === "duplicate_batches") return !Array.isArray(incident.ranks) || incident.ranks.length < 2 ||
    !incident.ranks.every(isIncidentStep) || new Set(incident.ranks).size !== incident.ranks.length;
  if (LIVENESS_KINDS.includes(incident.kind)) {
    if (missingOnly(incident)) {
      const peers = incident.other_ranks;
      const absent = incident.missing_ranks;
      return !!incident.missing_ranks_omitted || !Array.isArray(absent) || !absent.every(isIncidentStep) ||
        !Array.isArray(peers) || !peers.length || new Set(peers.map(p => p?.rank)).size !== peers.length ||
        peers.some(p => !isIncidentStep(p?.rank) || !Number.isSafeInteger(p.attempt) || absent.includes(p.rank));
    }
    return incident.ranks != null && (!Array.isArray(incident.ranks) || incident.ranks.some((entry) =>
      typeof entry === "number" || !Number.isSafeInteger(entry?.rank) || !Number.isSafeInteger(entry?.attempt)));
  }
  const group = incident.group;
  if (Array.isArray(group) && rankNumbers(group).some(unsafe)) return true;
  if (Array.isArray(incident.experts) && incident.experts.some((item) => unsafe(item?.expert))) return true;
  return [Array.isArray(group) ? undefined : group?.id, Array.isArray(group) ? undefined : group?.size, incident.launch, incident.collective, incident.source,
    incident.layer, incident.category, incident.reason, incident.epoch].some(unsafe);
}

/** @param {Incident} incident */
function impreciseBatchKey(incident) {
  const b = incident.batch;
  return ownsBatch(incident) && !!b && ![b.rank, b.attempt, b.step].every(Number.isSafeInteger);
}

const BATCH_FIELDS = ["rank", "attempt", "step", "step_skipped", "microbatches", "train_batches", "batch_hash", "incomplete", "references"];
const WITHHELD = ["unreadable_evidence", "phase_unknown", "non_training_notes", "no_batch_notes"];
const COVERAGE = [...WITHHELD, "invalid_evidence", "microbatches_unknown", "count_mismatch", "hash_unavailable",
  "references_unavailable", "references_partial", "references_limited"];

// At the SDK's string limit the captured identifier might already have been shortened.
const REFERENCE_TEXT_LIMIT = 128;

/** @param {unknown} value */
function referenceText(value) {
  return typeof value === "string" && value.length > 0 && Array.from(value).length <= REFERENCE_TEXT_LIMIT && !/[\ud800-\udfff]/u.test(value);
}

/** @param {BatchReference} entry */
function displayableReference(entry) {
  const ref = entry?.ref;
  if (!ref || Object.keys(entry).length !== 2) return false;
  const key = Array.isArray(ref.indices) ? "indices" : "ids";
  const ids = ref[key];
  if (!Array.isArray(ids) || !ids.length || ids.length > 128 ||
      !ids.every((id) => Number.isInteger(id) || (key === "ids" && referenceText(id)))) return false;
  return Object.entries(ref).every(([name, value]) => {
    if (name === key) return true;
    if (name === key + "_truncated") return typeof value === "number" && Number.isInteger(value) && value > ids.length;
    if (name === "shard" || name === "dataset_revision") {
      return referenceText(value) || (name === "shard" && Number.isInteger(value));
    }
    return (name === "batch_index" || name === "offset") && Number.isInteger(value);
  });
}

// The raw panel also prints this object. Refuse unrecognized payloads and identity
// that the report itself says was withheld. Never infer a replacement from a row.
/** @param {IncidentBatch} b */
function displayableBatch(b) {
  if (Object.keys(b).length !== BATCH_FIELDS.length || !BATCH_FIELDS.every((k) => Object.hasOwn(b, k))) return false;
  const { references, incomplete, microbatches, train_batches, batch_hash, step_skipped } = b;
  if (![microbatches, train_batches].every((n) => n === null || (Number.isInteger(n) && n >= 0)) ||
      (step_skipped !== null && typeof step_skipped !== "boolean") ||
      (batch_hash !== null && !(typeof batch_hash === "string" && /^(?:v[23]:)?[0-9a-fA-F]{16}$/.test(batch_hash))) ||
      !Array.isArray(incomplete) || !incomplete.every((reason) => COVERAGE.includes(reason)) ||
      !Array.isArray(references) || references.length > 16) return false;
  if ((batch_hash || references.length) && (!train_batches || (microbatches !== null && train_batches > microbatches) ||
      incomplete.some((reason) => WITHHELD.includes(reason)))) return false;
  if ((batch_hash && incomplete.includes("hash_unavailable")) ||
      (references.length && incomplete.includes("references_unavailable"))) return false;
  return references.every((entry, i) => Number.isInteger(entry?.mb) && entry.mb >= 0 && entry.mb < Number(train_batches) &&
    (!i || entry.mb > references[i - 1].mb) && displayableReference(entry));
}

// Both views use the incident's own batch, even if the rank has since restarted.
// The rows fetched for charts may now describe a different attempt.
/** @param {Incident} incident @param {JoinedRank[]} [ranks] */
export function batchDisplay(incident, ranks) {
  const { batch: b, ...rest } = incident;
  if (!BATCH_KINDS.includes(incident.kind)) return { record: rest, text: null };
  const rank = ranks?.find((r) => r.rank === incident.rank);
  const stop = rank?.entry?.capture_stopped;
  let coverage = "";
  if (!reportMatchesAttempt(rank) || partsChanged(rank) || rank.report.last_step < Math.max(rank.last_step ?? 0, rank.entry?.last_step ?? 0)) {
    coverage = " This may be an earlier report. Current coverage is unknown.";
  }
  if (stop) {
    const at = Number.isSafeInteger(stop.step) ? " after step " + stop.step : "";
    const attempt = Number.isSafeInteger(rank.entry?.attempt) ? " in " + attemptWords(rank.entry?.attempt) : "";
    const reason = stop.reason && (["sink_error", "writer_behind", "close_timeout", "flush_error", "capture_error", "unknown"].includes(stop.reason)
      ? stop.reason : "reason withheld");
    coverage += " Rank " + rank.rank + " capture stopped" + attempt + at + (reason ? " (" + reason + ")" : "") +
      ". Later updates are unknown.";
  }
  if (impreciseBatchKey(incident)) {
    return { record: rest, text: "Batch attribution unavailable because of numeric precision." + coverage };
  }
  if (!ownsBatch(incident) || !b || !displayableBatch(b)) {
    return { record: rest, text: "Batch attribution unavailable in this report." + coverage };
  }
  // JSON numbers have already been read as doubles. Never print a rounded ID, even in the raw panel.
  let precision = false;
  const safe = JSON.stringify(b, (key, value) => {
    if (typeof value !== "number" || Number.isSafeInteger(value)) return value;
    precision = true;
    return "unavailable (numeric precision)";
  });
  /** @type {DisplayBatch} */
  const batch = precision ? JSON.parse(safe) : b;
  const total = batch.microbatches;
  const n = batch.references.length;
  const skipped = batch.step_skipped ? " (update skipped)" : "";
  const subset = batch.batch_hash && batch.train_batches != null && (total == null || batch.train_batches < total);
  let text = "Batch for rank " + batch.rank + ", " + (typeof batch.attempt === "number" ? attemptWords(batch.attempt) : "attempt " + batch.attempt) + ", step " + batch.step + skipped +
    ". Training notes " + (batch.train_batches ?? "unknown") +
    (subset ? ". Hash of noted subset only " : ". Hash ") + (batch.batch_hash || "unavailable") +
    ". References for " + n + (total == null ? " microbatches (total unknown)" : " of " + total + " microbatches") + ".";
  if (batch.incomplete.length) text += " Incomplete (" + batch.incomplete.join(", ") + ").";
  else if (!batch.batch_hash || !n || n !== total || total !== batch.train_batches || precision) text += " Incomplete.";
  if (precision) text += " Some values are unavailable because of numeric precision.";
  const { references, ...facts } = batch;
  if (n) text += " Sample identifiers withheld.";
  return { record: rest, facts, text: text + coverage };
}

/** @param {Incident} incident */
function rankOf(incident) {
  return typeof incident.rank === "number" ? incident.rank : Number.MAX_SAFE_INTEGER;
}

const CLASS_RANK = { invariant: 0, anomaly: 1, observation: 2, unknown: 3 };

// The summary gives null for a step omitted from a stored incident.
/** @param {Pick<Incident, "step">} left @param {Pick<Incident, "step">} right */
function sameStep(left, right) {
  return (left.step ?? null) === (right.step ?? null);
}

// The list adds the rank to the first record of each kind. A same-step rejudge
// can change any part of that record, including the named entity or later steps.
/** @param {Incident} listed @param {Incident} reported */
export function sameFinding(listed, reported) {
  if (!sameStep(listed, reported) || (reported.rank != null && reported.rank !== listed.rank)) return false;
  return sameEvidence({ ...listed, rank: undefined, step: null }, { ...reported, rank: undefined, step: null });
}

/** @param {unknown} left @param {unknown} right */
export function sameEvidence(left, right) {
  /** @type {[unknown, unknown][]} */
  const pairs = [[left, right]];
  while (pairs.length) {
    const [a, b] = pairs.pop() ?? [];
    if (a === b) continue;
    if (!a || !b || typeof a !== "object" || typeof b !== "object" || Array.isArray(a) !== Array.isArray(b)) return false;
    const keys = Object.keys(a);
    if (keys.length !== Object.keys(b).length) return false;
    for (const key of keys) {
      if (!Object.hasOwn(b, key)) return false;
      pairs.push([Reflect.get(a, key), Reflect.get(b, key)]);
    }
  }
  return true;
}

// The incidents read and each report may have been served at different times.
// A server of an earlier version lists only the first incident of each kind on each rank, so the other categories of a batch
// plan are taken from the rank's own report too, and the two reads do not disagree for it.
/**
 * @param {IncidentsPage | null} listed
 * @param {Pick<RunSummary, "first_incident" | "incidents" | "ranks" | "run_id">} summary
 * @param {RunStatus | null} status
 * @param {Report[]} reports
 * @param {import("../../../types/evidence").Reading | "listing"} [reading]
 */
export function incidentEvidence(listed, summary, status, reports, reading) {
  const run = summary.run_id ?? listed?.run_id ?? status?.run_id;
  const foreign = [listed?.run_id, status?.run_id].some(name => name != null && name !== run);
  if (status?.run_id != null && status.run_id !== run) status = null;
  const rows = (listed?.run_id == null || listed.run_id === run) && Array.isArray(listed?.incidents)
    ? listed.incidents.filter(row => typeof row?.kind === "string") : [];
  /** @param {number} rank @param {Incident} item */
  const key = (rank, { kind, category }) => rank + ":" + kind + (kind === PLAN_KIND && category ? ":" + category : "");
  const byKind = new Map(rows.map((row) => [key(row.rank, row), row]));
  /** @type {Map<number, number>} */
  const counts = new Map();
  for (const row of rows) counts.set(row.rank, (counts.get(row.rank) || 0) + 1);
  const first = summary.first_incident;
  const listedFirst = first && rows.find((row) => row.rank === first.rank && row.kind === first.kind);
  let pending = foreign || Boolean(first && (!listedFirst || !sameStep(listedFirst, first))) ||
    (summary.incidents && Object.values(summary.incidents).reduce((a, b) => a + b, 0) !== rows.length) ||
    (summary.ranks || []).some(({ rank, report }) => Number.isFinite(report?.incidents) && report?.incidents !== (counts.get(rank) || 0));
  // The ranks whose report names an incident that the list does not give at that step: one of the two reads is the older.
  /** @type {Set<number>} */
  const disputed = new Set();
  const offered = new Map(reports.map(report => [report.rank, report]));
  for (const row of rows) {
    const report = offered.get(row.rank);
    if (report && (!Array.isArray(report.incidents) || !report.incidents.some(item => item?.kind === row.kind && sameFinding(row, item)))) disputed.add(row.rank);
  }
  for (const report of reports) {
    if (report.run_id != null && run != null && report.run_id !== run) {
      disputed.add(report.rank);
      continue;
    }
    /** @type {Set<string>} */
    const seen = new Set();
    for (const incident of Array.isArray(report.incidents) ? report.incidents : []) {
      if (typeof incident?.kind !== "string" || (incident.rank ?? report.rank) !== report.rank) continue;
      const own = key(report.rank, incident);
      if (seen.has(own)) continue;
      const later = incident.kind === PLAN_KIND && seen.has(incident.kind);
      seen.add(own).add(incident.kind);
      const found = byKind.get(own);
      if (found ? !sameFinding(found, incident) : !later) disputed.add(report.rank);
      if (!found) rows.push({ ...incident, rank: report.rank });
    }
  }
  if (disputed.size) pending = true;
  const held = (summary.ranks || []).map(({ rank, report }) => ({ ...report, rank }));
  const verify = needsPeerReports(status);
  const deferred = verify && reading === "listing";
  const ready = !verify || reading !== "listing" && !foreign && !reading?.pending && !reading?.failed?.length && !reading?.earlier?.length &&
    status?.replica && comparisonReports(status.replica, reports);
  if (!ready && !deferred) pending = true;
  const incidents = mergeIncidents(rows, status, held, !!ready);
  const reasons = status?.run_state?.reasons;
  if (!pending && Array.isArray(reasons) && reasons.length) {
    // The status can name a kind without a rank or step, including a last known incident.
    const seen = new Set(incidents.map(({ kind }) => kind));
    pending = reasons.some((reason) => ["incidents", "observations", "reports_unavailable"].includes(reason?.code ?? "") &&
      Array.isArray(reason.kinds) && reason.kinds.some((kind) => typeof kind === "string" && !seen.has(kind) &&
        !(deferred && ["duplicate_batches", "replica_drift", "replica_activation_mismatch"].includes(kind))));
  }
  return { incidents, pending, disputed: [...disputed] };
}

/**
 * @param {Incident[]} rankIncidents
 * @param {RunStatus | null} status
 * @param {ComparisonInput[]} [reports]
 * @param {boolean} [verified]
 * @returns {Incident[]}
 */
export function mergeIncidents(rankIncidents, status, reports, verified = true) {
  /** @type {Incident[]} */
  const all = [];
  for (const incident of rankIncidents || []) if (incident && typeof incident === "object") all.push(incident);
  /** @param {WatchdogIncident[] | undefined} list @param {string} kind */
  const more = (list, kind) => {
    if (!Array.isArray(list)) return;
    for (const entry of list) {
      if (!entry || typeof entry !== "object" || typeof entry.step !== "number") continue;
      const item = entry.kind ? entry : Object.assign({ kind }, entry);
      all.push(status ? watchdogObservation(item, status) : item);
    }
  };
  if (status && typeof status === "object") {
    const replica = status.replica;
    const stale = reports ? !comparisonRanks(replica, reports) : staleComparison(replica, reports);
    const versioned = replica?.training_parts !== undefined && (replica.v !== undefined || replica.made_with !== undefined);
    const conflict = new Set(reports?.map(r => r.threshold_group)).size > 1;
    const peers = verified && !stale && !status.cross_rank_unread && !conflict && (!versioned || comparisonSettings(replica));
    const stream = status.incidents;
    more(!peers && Array.isArray(stream) ? stream.filter((entry) => entry?.kind !== "duplicate_batches") : stream, "incident");
    if (!stale && replica && typeof replica === "object") {
      more(currentWeighting(status, reports)?.incidents, "loss_weighting_mismatch");
      more(currentPlan(status, reports)?.incidents, PLAN_KIND);
      if (peers) {
        more(replica.replica_drift, "replica_drift");
        if (replica.probe && typeof replica.probe === "object") more(replica.probe.incidents, "replica_activation_mismatch");
      }
    }
  }
  return all
    .map((incident, at) => ({ incident, at }))
    .sort((a, b) => {
      if (!isIncidentStep(a.incident.step)) return isIncidentStep(b.incident.step) ? 1 : a.at - b.at;
      if (!isIncidentStep(b.incident.step)) return -1;
      return a.incident.step - b.incident.step ||
        CLASS_RANK[classOf(a.incident)] - CLASS_RANK[classOf(b.incident)] ||
        rankOf(a.incident) - rankOf(b.incident) ||
        a.at - b.at;
    })
    .map((entry) => entry.incident);
}

/** @param {unknown} list @returns {number[]} */
function rankNumbers(list) {
  if (!Array.isArray(list)) return [];
  return list.map((item) => (item && typeof item === "object" ? item.rank : item)).filter((value) => typeof value === "number" && Number.isFinite(value));
}

// The ranks whose first stored rows tell where a run begins, as far as a view that does not read every rank can: the lowest numbered,
// that of the run's first incident and that of the incident shown.
/** @param {JoinedRank[]} ranks @param {Incident[]} incidents @param {Incident | null} [shown] */
export function firstStepRanks(ranks, incidents, shown) {
  /** @param {Incident | null | undefined} incident */
  const of = (incident) => rankNumbers([incident?.rank, ...rankNumbers(incident?.group), ...rankNumbers(incident?.ranks)])[0];
  const lowest = firstStepRank(ranks);
  return lowest === null ? [] : [...new Set([lowest, of(incidents[0]), of(shown)])].filter((rank) => rank !== undefined);
}

/** @param {Incident} incident */
function addressKey(incident) {
  const where = typeof incident.rank === "number" ? "rank" + incident.rank : "run";
  if (LIVENESS_KINDS.includes(incident.kind)) {
    return [where, incident.kind, String(incident.assessment || "")].join(":");
  }
  /** @type {Set<string>} */
  const names = new Set();
  for (const key of /** @type {const} */ (["router", "module", "parameter"])) if (typeof incident[key] === "string") names.add(incident[key]);
  for (const key of /** @type {const} */ (["parameters", "modules", "routers", "layers", "gradients", "blocks"])) {
    const value = incident[key];
    if (Array.isArray(value)) {
      for (const item of value) {
        const name = firstName(item);
        if (name) names.add(typeof item === "object" && item && typeof item.stat === "string" ? name + "#" + item.stat : name);
      }
    } else if (value && typeof value === "object") Object.keys(value).forEach((name) => names.add(name));
  }
  if (Array.isArray(incident.experts)) {
    for (const expert of incident.experts) {
      if (expert && typeof expert === "object") names.add(String(expert.router || expert.layer || "") + "#" + String(expert.expert));
    }
  }
  for (const key of /** @type {const} */ (["layer", "category", "reason", "epoch"])) {
    if (typeof incident[key] === "number" || typeof incident[key] === "string") names.add(key + "=" + incident[key]);
  }
  const sorted = [...names].sort();
  const shown = sorted.length > 32 ? sorted.slice(0, 32).concat(["+" + (sorted.length - 32)]) : sorted;
  return [where, incident.kind, String(incident.step), ...shown].join(":");
}

/** @param {Incident} incident @returns {number | null} */
export function ownAttempt(incident) {
  if (ownsBatch(incident)) return Number.isSafeInteger(incident.batch.attempt) ? incident.batch.attempt : null;
  return Number.isSafeInteger(incident.attempt) ? /** @type {number} */ (incident.attempt) : null;
}

/** @param {Incident} incident @param {number} attempt */
function withAttempt(incident, attempt) {
  return ownsBatch(incident) ? { ...incident, batch: { ...incident.batch, attempt } } : { ...incident, attempt };
}

// A stall or a silence is an episode of the ranks it names, each in its attempt: a rank that starts again is in another one.
/** @param {Incident} incident */
function episode(incident) {
  if (missingOnly(incident)) return [
    "missing=" + [...(incident.missing_ranks ?? [])].sort((a, b) => a - b).join("+"),
    ...(incident.other_ranks ?? []).map(r => "peer=" + r.rank + "@" + r.attempt).sort(),
  ];
  return [...new Set(/** @type {IncidentRank[]} */ (incident.ranks || []).map(({ rank, attempt }) => rank + "@" + attempt))].sort();
}

// Same grouping fields as evidence_all_ranks._incident_identity. Rank and attempt
// identify members. Measurements and scalar context do not split the group.
/** @param {Incident} item */
export function detectorIdentity(item) {
  const params = Array.isArray(item.parameters) ? item.parameters : Object.keys(item.parameters ?? {});
  const modules = Array.isArray(item.modules) ? item.modules : [];
  switch (item.kind) {
    case "moe_imbalance": return [item.layer, item.router,
      Array.isArray(item.overloaded) ? [...item.overloaded].sort() : [], Array.isArray(item.dead) ? [...item.dead].sort() : [],
      ...(item.since_start ? [item.reportable_step] : [])];
    case "starved_experts": return Array.isArray(item.experts)
      ? item.experts.map(e => JSON.stringify([e?.layer, e?.router, e?.expert])).sort() : [];
    case "grad_spike": case "update_spike":
      return params.map(p => typeof p === "string" ? p : p?.name).sort();
    case "stalled_weights": return [...params].sort();
    case "duplicate_batches": return rankNumbers(item.ranks).sort((a, b) => a - b);
    case "frozen_weights_changed": return [item.since_step, [...params].sort()];
    case "activation_spike": case "activation_drift": case "dead_activations":
      return modules.map(m => typeof m === "string" ? m : [m?.module, m?.stat]);
    case "attention_collapse": case "attention_uniform": case "attention_logit_growth":
      return [item.confirmed_step, modules.map(m => typeof m === "string" ? m : m?.module)];
    case "routing_entropy_collapse": return [item.confirmed_step,
      Array.isArray(item.routers) ? item.routers.map(r => typeof r === "string" ? r : r?.router) : []];
    case "loss_weighting_mismatch": return [item.name, item.objective, item.rank_reduction];
    case "batch_plan_mismatch": return [item.category, item.unit];
    case "non_finite": return [Array.isArray(item.layers) ? item.layers : Object.keys(item.layers ?? {}),
      Array.isArray(item.gradients) ? item.gradients : Object.keys(item.gradients ?? {}), item.training_loss?.name];
    case "loss_scale_trouble": return [item.reason];
    case "replica_drift": return item.source == null ? [...params].sort() : [[...params].sort(), item.source, item.launch, item.group];
    case "data_stalled": {
      const { no_batch, same_batch } = item.by_reason ?? {};
      return [item.reason, Number.isInteger(no_batch) && Number.isInteger(same_batch) &&
        no_batch && same_batch && no_batch > 0 && same_batch > 0 && no_batch + same_batch === 3 ? "mixed" : null];
    }
    case "epoch_order_repeated": return [item.epoch];
    case "loss_mask_empty": return [item.scope, item.label_convention];
    case "reply_terminator_masked": return [item.policy, item.boundary];
    case "packed_position_mismatch": return [item.position_policy];
    case "packed_first_token_supervised": case "packed_padding_supervised": return [item.alignment];
    // The producer records an empty array for ECC alone. Missing Xid data cannot name that event.
    case "hardware_errors": return Array.isArray(item.xid) ? [...item.xid].sort() : [null];
    case "gpu_throttled": return Array.isArray(item.reasons) ? [...item.reasons].sort() : [];
    case "input_starvation": return [item.rule];
    default: return [];
  }
}

/** @param {Incident} incident */
function ownParts(incident, legacy = false) {
  const parts = [];
  if (ownAttempt(incident) !== null) parts.push("attempt=" + ownAttempt(incident));
  if (!legacy) {
    const identity = detectorIdentity(incident);
    const singleName = ["grad_spike", "update_spike", "stalled_weights"].includes(incident.kind) &&
      identity.length === 1 && typeof identity[0] === "string" && !/[:~]/.test(identity[0]);
    const namedRouter = incident.kind === "moe_imbalance" && !incident.overloaded?.length && !incident.dead?.length && !incident.since_start;
    const namedExpert = incident.kind === "starved_experts" && Array.isArray(incident.experts) &&
      incident.experts.length === 1 && incident.experts[0]?.layer == null;
    const empty = identity.flat().every(part => part == null);
    if (!singleName && !namedRouter && !namedExpert && (!empty || ["hardware_errors", "gpu_throttled"].includes(incident.kind))) {
      parts.push("event=" + JSON.stringify(identity));
    }
  }
  if (!legacy && isIncidentStep(incident.train_mb)) parts.push("train_mb=" + incident.train_mb);
  if (!legacy && typeof incident.window_id === "string") parts.push("window=" + JSON.stringify(incident.window_id));
  if (!legacy && typeof incident.training_loss?.name === "string") parts.push("loss=" + JSON.stringify(incident.training_loss.name));
  for (const key of /** @type {const} */ (["collective", "launch", "source"])) {
    if (typeof incident[key] === "number" || typeof incident[key] === "string") parts.push(key + "=" + (legacy ? incident[key] : JSON.stringify([incident[key]])));
  }
  const group = incident.group;
  if (Array.isArray(group)) parts.push("group=" + rankNumbers(group).join(","));
  else if (group && typeof group === "object") parts.push("group=" + [group.id, group.desc, group.size].map((part) => (part === undefined || part === null ? "" : String(part))).join("/"));
  if (Array.isArray(incident.violations)) {
    const names = [...new Set(incident.violations.filter((item) => item && typeof item === "object").map((item) => String(item.display_name)))].sort();
    parts.push("violations=" + names.join(","));
  }
  return parts.sort();
}

/** @param {Incident} incident */
export function incidentKey(incident) {
  if (impreciseKey(incident)) return null;
  const ranks = LIVENESS_KINDS.includes(incident.kind) ? episode(incident) : [];
  const own = LIVENESS_KINDS.includes(incident.kind) ? (ranks.length ? ["ranks=" + ranks.join(",")] : []) : ownParts(incident);
  return own.length ? addressKey(incident) + "~" + own.join(":") : addressKey(incident);
}

// The same episode: every rank the address named is still in it, in the attempt it named.
/** @param {Incident} incident @param {string} key */
function sameEpisode(incident, key) {
  const lead = addressKey(incident) + "~ranks=";
  if (!LIVENESS_KINDS.includes(incident.kind) || impreciseKey(incident) || !key.startsWith(lead)) return false;
  if (missingOnly(incident)) return false;
  const now = new Set(episode(incident));
  return key.slice(lead.length).split(",").every((pair) => now.has(pair));
}

/** @param {Incident[]} incidents @param {string} key */
function episodesNamed(incidents, key) {
  /** @type {number[]} */
  const named = [];
  incidents.forEach((incident, at) => sameEpisode(incident, key) && named.push(at));
  return named;
}

/** @param {Incident[]} incidents */
export function incidentKeys(incidents) {
  return incidents.map(incidentKey);
}

// The address an incident had before its attempt was part of its identity: before Dec 10, 2026, with no part after `~`;
// before Dec 25, 2026, without the attempt of an incident that does not own its batch.
/** @param {Incident[]} incidents @param {string} key */
function legacyMatches(incidents, key) {
  /** @type {number[]} */
  const named = [];
  incidents.forEach((incident, at) => {
    if (impreciseKey(incident)) return;
    const dated = !ownsBatch(incident) && ownAttempt(incident) !== null;
    const parts = ownParts(incident, true).join(":");
    if (parts && !LIVENESS_KINDS.includes(incident.kind) && addressKey(incident) + "~" + parts === key ||
        !ownsBatch(incident) && (addressKey(incident) === key || (dated && incidentKey({ ...incident, attempt: undefined }) === key))) named.push(at);
  });
  return named;
}

// An incident is found by its identity, never by its place in the list. An address made before that identity held the
// attempt opens the one incident that has it now and nothing when several do; after a rollback that one can be the
// incident written again at the same step, since nothing in such an address tells the attempt it was made for.
/** @param {Incident[]} incidents @param {string | null | undefined} key */
export function findIncident(incidents, key, allowLegacy = true) {
  if (!key) return -1;
  let exact = -1;
  for (const [index, incident] of incidents.entries()) {
    if (incidentKey(incident) !== key) continue;
    if (exact < 0) exact = index;
    else if (!sameFinding(incidents[exact], incident)) return -1;
  }
  if (exact >= 0 || /~\d+$/.test(key)) return exact;
  const episodes = episodesNamed(incidents, key);
  if (episodes.length) return episodes.length === 1 ? episodes[0] : -1;
  if (!allowLegacy) return -1;
  const named = legacyMatches(incidents, key);
  return named.length === 1 ? named[0] : -1;
}

// Why an address opens no incident (`findIncident` gave -1), in a sentence: `replaced` when the finding it named was of an attempt
// that a later one replaced at the same step, or on its rank as `ranks` (the ranks read) give it, `ambiguous` when it names a place in an
// earlier list or several incidents, else `gone`.
/** @param {Incident[]} incidents @param {string} key @param {JoinedRank[]} [ranks] */
export function unopenedAddress(incidents, key, ranks) {
  const none = " This page shows no other incident in its place.";
  if (incidents.filter(item => incidentKey(item) === key).length > 1) {
    return { reason: "ambiguous", sentence: "More than one finding has this identity." + none };
  }
  if (/~\d+$/.test(key)) {
    return { reason: "ambiguous", sentence: "The address ends in a place in an earlier list of incidents, not in an incident's identity, so it names none of them." + none };
  }
  const episodes = episodesNamed(incidents, key);
  if (episodes.length > 1) {
    return { reason: "ambiguous", sentence: "The ranks it named, each in its attempt, are in " + formatStep(episodes.length) + " " +
      (incidents[episodes[0]].kind === "job_stalled" ? "stalls" : "silences") + " of its kind now, so it names none of them." + none };
  }
  const named = legacyMatches(incidents, key);
  if (named.length > 1) {
    return { reason: "ambiguous", sentence: "The address was made before incidents carried their own identity, and " + formatStep(named.length) +
      " incidents have it now, so it names none of them." + none };
  }
  for (const [, given] of key.matchAll(/attempt=(\d+)/g)) {
    const was = Number(given);
    const now = incidents.find((incident) => ownAttempt(incident) !== null && Number(ownAttempt(incident)) > was && !impreciseKey(incident) &&
      incidentKey(withAttempt(incident, was)) === key);
    if (now) {
      return { reason: "replaced", sentence: "It named a finding of " + attemptWords(was) + ", which was replaced: step " + formatStep(now.step) +
        (typeof now.rank === "number" ? " of rank " + now.rank : "") + " now belongs to " + attemptWords(ownAttempt(now)) + "." + none };
    }
    const rank = /^rank(\d+):/.exec(key);
    const then = rank && (ranks || []).find((entry) => entry && entry.rank === Number(rank[1]) && Number.isSafeInteger(entry.attempt) && Number(entry.attempt) > was);
    if (then) {
      // Of the later attempt only its number is known here: the list holds a rank's first finding of each kind, and the attempt
      // may not have reached the step.
      return { reason: "replaced", sentence: "It named a finding of " + attemptWords(was) + ", which was replaced: rank " + then.rank + " is now in " +
        attemptWords(then.attempt) + "." + none };
    }
  }
  for (const incident of incidents) {
    const lead = addressKey(incident) + "~ranks=";
    if (!LIVENESS_KINDS.includes(incident.kind) || impreciseKey(incident) || !key.startsWith(lead)) continue;
    const now = new Map(episode(incident).map((pair) => /** @type {[string, string]} */ (pair.split("@"))));
    const moved = key.slice(lead.length).split(",").filter((pair) => /^\d+@\d+$/.test(pair)).map((pair) => pair.split("@"))
      .find(([rank, was]) => now.has(rank) && now.get(rank) !== was);
    if (moved) {
      return { reason: "replaced", sentence: "It named the " + (incident.kind === "job_stalled" ? "stall" : "silence") + " of rank " + moved[0] + " in " + attemptWords(Number(moved[1])) +
        ". That episode has ended: rank " + moved[0] + " is now in " + attemptWords(Number(now.get(moved[0]))) + "." + none };
    }
  }
  return { reason: "gone", sentence: "The run's reports may have changed since this address was made; this page shows no other incident in its place." };
}

// Missing references can limit a whole-update hash's explanation without limiting its scope.
/** @param {Incident} incident */
function supportingBatch(incident) {
  const b = incident.batch;
  if (!ownsBatch(incident) || !b || !displayableBatch(b) || incident.class !== classOf({ kind: incident.kind }) ||
      Object.hasOwn(incident, "severity") || (Object.hasOwn(incident, "attempt") && incident.attempt !== b.attempt) ||
      (Object.hasOwn(incident, "step_skipped") && incident.step_skipped !== b.step_skipped) ||
      !b.batch_hash || !/^(?:v[23]:)?[0-9a-fA-F]{16}$/.test(b.batch_hash) ||
      !Number.isSafeInteger(b.microbatches) || b.microbatches !== b.train_batches) return null;

  const reasons = [];
  if (!b.references.length) reasons.push("references_unavailable");
  else if (b.references.length < Number(b.microbatches)) reasons.push("references_partial");
  const limited = b.incomplete.includes("references_limited");
  const refs = [];
  for (const { mb, ref } of b.references) {
    const fields = Object.entries(ref).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0);
    for (const [name, value] of fields) {
      if (name.endsWith("_truncated") && !limited) return null;
      for (const item of Array.isArray(value) ? value : [value]) {
        if (typeof item === "number" && !Number.isSafeInteger(item)) return null;
        if (typeof item === "string" && Array.from(item).length === REFERENCE_TEXT_LIMIT && !limited) return null;
      }
    }
    refs.push([mb, fields]);
  }
  if (limited) reasons.push("references_limited");
  if (JSON.stringify(reasons) !== JSON.stringify(b.incomplete)) return null;
  return JSON.stringify([b.batch_hash, b.microbatches, b.step_skipped, refs, reasons]);
}

// A repeated writing has no occurrence ID. Only the first twenty repeated steps are listed.
/** @param {Incident} repeat @param {Incident["step"]} step */
function ambiguousStep(repeat, step) {
  const list = repeat.steps;
  return !Array.isArray(list) || !list.length || list[0] !== repeat.step || list.length !== repeat.repeated ||
    !list.every((n, i) => Number.isSafeInteger(n) && n >= 0 && (!i || n > list[i - 1])) || (step != null && list.includes(step));
}

/**
 * @param {string} run
 * @param {Incident[]} incidents
 * @param {Incident[]} [visible = incidents]
 * @returns {IncidentRow[]}
 */
export function incidentRows(run, incidents, visible = incidents) {
  const included = new Set(visible);
  /** @type {Map<number | undefined, Incident[]>} */
  const repeats = new Map();
  /** @type {Map<string, Incident[]>} */
  const updates = new Map();
  /** @type {Map<string | null, number>} */
  const keyCounts = new Map();
  for (const incident of incidents) {
    const key = incidentKey(incident);
    keyCounts.set(key, (keyCounts.get(key) || 0) + 1);
    if (incident.kind === "repeated_steps") {
      if (!repeats.has(incident.rank)) repeats.set(incident.rank, []);
      repeats.get(incident.rank)?.push(incident);
    }
    if (!BATCH_KINDS.includes(incident.kind)) continue;
    const coordinate = [incident.rank, incident.batch?.attempt, incident.step];
    if (!coordinate.every((n) => Number.isSafeInteger(n) && Number(n) >= 0)) continue;
    const id = JSON.stringify(coordinate);
    if (!updates.has(id)) updates.set(id, []);
    updates.get(id)?.push(incident);
  }

  /** @type {Map<Incident, IncidentRow | null>} */
  const grouped = new Map();
  for (const members of updates.values()) {
    if (members.length < 2 || new Set(members.map((item) => item.kind)).size !== members.length) continue;
    if (members.some((item) => keyCounts.get(incidentKey(item)) !== 1)) continue;
    const first = members[0];
    if (repeats.get(first.rank)?.some((repeat) => ambiguousStep(repeat, first.step))) continue;
    const support = new Set(members.map(supportingBatch));
    if (support.size !== 1 || support.has(null)) continue;
    const shown = members.filter((item) => included.has(item));
    if (shown.length < 2) continue;
    const b = /** @type {IncidentBatch} */ (first.batch);
    const key = JSON.stringify([run, b.rank, b.attempt, b.step, b.batch_hash, b.microbatches]);
    const label = shown.length + " findings share this update and batch hash. Cause unknown.";
    const position = shown[0];
    for (const other of shown.slice(1)) grouped.set(other, null);
    shown.sort((a, b) => CLASS_RANK[/** @type {IncidentClass} */ (a.class)] - CLASS_RANK[/** @type {IncidentClass} */ (b.class)] || (a.kind < b.kind ? -1 : 1));
    grouped.set(position, { key, members: shown, label });
  }
  return visible.map((item) => grouped.has(item) ? grouped.get(item) : { key: null, members: [item], label: null }).filter((item) => item != null);
}

/** @param {unknown} value */
export function members(value) {
  return Array.isArray(value) && value.every(isIncidentStep) && new Set(value).size === value.length ? value : [];
}

/** @param {Incident} item */
export function probeParticipants(item) {
  if (!item.numbers || typeof item.numbers !== "object" || Array.isArray(item.numbers)) return [];
  const group = members(item.group);
  const observed = Object.values(item.numbers).flatMap(block => {
    if (!block || typeof block !== "object" || Array.isArray(block)) return [];
    return group.filter(rank => block[rank] && typeof block[rank] === "object");
  });
  return [...new Set(observed)].sort((a, b) => a - b);
}

/** @param {Incident} incident */
export function rankText(incident) {
  if (typeof incident.rank === "number") return "rank " + incident.rank;
  const ranks = incident.kind === "replica_activation_mismatch" ? probeParticipants(incident) :
    rankNumbers(incident.group).length ? rankNumbers(incident.group) : rankNumbers(incident.ranks);
  if (ranks.length) return (ranks.length === 1 ? "rank " : "ranks ") + ranks.join(", ");
  return "";
}
