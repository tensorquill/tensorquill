import { formatNumber, formatStep, joinWords, plural, stepText } from "./words.js";
import { classOf, kindWords, PACKED_KINDS, PLAN_KIND } from "./kinds.js";
import { currentPlan, currentWeighting, firstStepRank, partsChanged, reportMatchesAttempt, staleComparison } from "./reports.js";
import { attemptWords, neverConnected, stateWords } from "./ranks.js";

function numbers(values) {
  return Array.isArray(values) ? values.filter((value) => typeof value === "number" && Number.isFinite(value)) : [];
}

export function incidentSpan(incident) {
  const first = typeof incident.step === "number" ? incident.step : 0;
  let last = first;
  for (const key of ["last_step", "confirmed_step", "through_step", "end_step"]) {
    if (typeof incident[key] === "number" && Number.isFinite(incident[key])) last = Math.max(last, incident[key]);
  }
  for (const key of ["spike_steps", "steps", "affected_step_list"]) {
    const listed = numbers(incident[key]);
    if (listed.length) last = Math.max(last, ...listed);
  }
  return { first, last };
}

function firstName(value) {
  if (typeof value === "string" && value) return value;
  if (value && typeof value === "object" && !Array.isArray(value)) {
    for (const key of ["name", "module", "router", "parameter", "block"]) {
      if (typeof value[key] === "string" && value[key]) return value[key];
    }
  }
  return null;
}

export function locate(incident) {
  for (const key of ["router", "module", "parameter"]) {
    if (typeof incident[key] === "string" && incident[key]) return { name: incident[key], more: 0 };
  }
  for (const key of ["modules", "parameters", "experts", "routers", "layers", "gradients", "blocks"]) {
    const value = incident[key];
    if (Array.isArray(value) && value.length) {
      const names = [...new Set(value.map(firstName).filter(Boolean))];
      if (names.length) return { name: names[0], more: names.length - 1 };
    } else if (value && typeof value === "object" && !Array.isArray(value)) {
      const names = Object.keys(value);
      if (names.length) return { name: names[0], more: names.length - 1 };
    }
  }
  return null;
}

export function locationText(where) {
  if (!where) return "";
  return where.more > 0 ? where.name + " and " + plural(where.more, "more", "more") : where.name;
}

export const SENTENCE_CAP = 1000;

export function capSentence(text) {
  const chars = Array.from(text);
  return chars.length > SENTENCE_CAP ? chars.slice(0, SENTENCE_CAP - 1).join("").trimEnd() + "…" : text;
}

export function incidentSentence(incident) {
  if (typeof incident.sentence === "string" && incident.sentence.trim()) {
    const sentence = incident.sentence.trim().replace(/\bstep (\d+)\b/g,
      (text, step) => Number(step) === incident.step ? "step " + formatStep(incident.step) : text);
    return capSentence(sentence);
  }
  if (PACKED_KINDS.includes(incident.kind)) {
    return capSentence(kindWords(incident.kind) + " on rank " + incident.rank + ", " + attemptWords(incident.attempt) +
      ", step " + formatStep(incident.step) + ", training microbatch " + incident.train_mb + ". " + (incident.reason || ""));
  }
  if (incident.kind === "loss_weighting_mismatch") {
    return capSentence(incident.objective + " at step " + formatStep(incident.step) + " used " + incident.observed +
      ", expected " + incident.expected + " with tolerance " + incident.tolerance + " for " + incident.name);
  }
  if (incident.kind === PLAN_KIND) return capSentence(planSentence(incident));
  if (incident.kind === "non_finite" && incident.training_loss) {
    const loss = incident.training_loss;
    return capSentence("Non-finite training loss " + loss.name + " = " + loss.value + " at step " + formatStep(incident.step) +
      (incident.step_skipped ? " (update skipped)" : ""));
  }
  if (LIVENESS_KINDS.includes(incident.kind)) {
    const stops = [stoppedRanks(incident), neverConnected(incident).words].filter(Boolean).join("; ");
    if (stops) return kindWords(incident.kind) + " at step " + formatStep(incident.step) + ": " + stops + ".";
  }
  const span = incidentSpan(incident);
  const where = locate(incident);
  const ranks = typeof incident.rank === "number" ? "" : rankText(incident);
  return kindWords(incident.kind) + " at " + stepText(span.first, span.last) + (where ? " in " + locationText(where) : "") +
    (ranks ? " on " + ranks : "") + ".";
}

// An update is an attempted one here: whether it was applied is told by the report's own counts, never by this sentence.
function planSentence(incident) {
  const where = " at step " + formatStep(incident.step) + (typeof incident.rank === "number" ? " on rank " + incident.rank : " across the job");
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

export function stoppedRanks(incident) {
  const ranks = Array.isArray(incident.ranks) ? incident.ranks.filter((rank) => rank && typeof rank === "object" && typeof rank.rank === "number") : [];
  if (!ranks.length) return "";
  const named = ranks.slice(0, 3).map((rank) => "rank " + rank.rank +
    (typeof rank.last_step === "number" ? " stopped at step " + formatStep(rank.last_step) : " reported no step at the time") +
    (rank.state ? " (" + stateWords(rank.state) + ")" : ""));
  if (ranks.length > 3) named.push(plural(ranks.length - 3, "more", "more"));
  return joinWords(named);
}

function scalarText(value) {
  if (typeof value === "number") return formatNumber(value);
  if (value === "nan") return "NaN";
  return typeof value === "string" ? value : JSON.stringify(value);
}

// The scalars of an incident's step: the training row's value, where one that is not finite is a text ("nan", "inf", "-inf"),
// else the report's, where it is null.
export function scalarRows(logged, reported) {
  return [...new Set([...Object.keys(logged), ...Object.keys(reported)])].sort().map((name) => {
    const { value, median_before: before } = reported[name] || {};
    const shown = logged[name] ?? value;
    return { name, value: shown === undefined ? "" : shown === null ? "not finite" : scalarText(shown),
      before: typeof before === "number" ? formatNumber(before) : "" };
  });
}

// Said of the training row alone: a scalar logged at a step of its own (`log` with `step=`) is a record that the rows do not
// give, and the read API lists no names by which to ask for it.
export function noScalarSentence(step, rank, row) {
  const at = "step " + formatStep(step) + " on rank " + rank;
  return row ? "The training record of " + at + " holds no scalar. One logged at that step as a record of its own is not shown here."
    : "The store gives no training record of " + at + ", so no scalar of the step is shown here.";
}

const BATCH_KINDS = ["non_finite", "grad_spike", "activation_spike", "update_spike"];

function ownsBatch(incident) {
  const b = incident.batch;
  return BATCH_KINDS.includes(incident.kind) && b && b.rank === incident.rank && b.step === incident.step;
}

function impreciseKey(incident) {
  const unsafe = (value) => typeof value === "number" && !Number.isSafeInteger(value);
  if (unsafe(incident.rank) || unsafe(incident.step)) return true;
  if (ownsBatch(incident) ? impreciseBatchKey(incident) : unsafe(incident.attempt)) return true;
  if (LIVENESS_KINDS.includes(incident.kind)) {
    return incident.ranks != null && (!Array.isArray(incident.ranks) || incident.ranks.some((entry) =>
      !Number.isSafeInteger(entry?.rank) || !Number.isSafeInteger(entry?.attempt)));
  }
  const group = incident.group;
  if (Array.isArray(group) && rankNumbers(group).some(unsafe)) return true;
  if (Array.isArray(incident.experts) && incident.experts.some((item) => unsafe(item?.expert))) return true;
  return [group?.id, group?.size, incident.launch, incident.collective, incident.source,
    incident.layer, incident.category, incident.reason, incident.epoch].some(unsafe);
}

function impreciseBatchKey(incident) {
  const b = incident.batch;
  return ownsBatch(incident) && ![b.rank, b.attempt, b.step].every(Number.isSafeInteger);
}

const BATCH_FIELDS = ["rank", "attempt", "step", "step_skipped", "microbatches", "train_batches", "batch_hash", "incomplete", "references"];
const WITHHELD = ["unreadable_evidence", "phase_unknown", "non_training_notes", "no_batch_notes"];
const COVERAGE = [...WITHHELD, "invalid_evidence", "microbatches_unknown", "count_mismatch", "hash_unavailable",
  "references_unavailable", "references_partial", "references_limited"];

// At the SDK's string limit the captured identifier might already have been shortened.
const REFERENCE_TEXT_LIMIT = 128;

function referenceText(value) {
  return typeof value === "string" && value.length > 0 && Array.from(value).length <= REFERENCE_TEXT_LIMIT && !/[\ud800-\udfff]/u.test(value);
}

function displayableReference(entry) {
  const ref = entry?.ref;
  if (!ref || Object.keys(entry).length !== 2) return false;
  const key = Array.isArray(ref.indices) ? "indices" : "ids";
  const ids = ref[key];
  if (!Array.isArray(ids) || !ids.length || ids.length > 128 ||
      !ids.every((id) => Number.isInteger(id) || (key === "ids" && referenceText(id)))) return false;
  return Object.entries(ref).every(([name, value]) => {
    if (name === key) return true;
    if (name === key + "_truncated") return Number.isInteger(value) && value > ids.length;
    if (name === "shard" || name === "dataset_revision") {
      return referenceText(value) || (name === "shard" && Number.isInteger(value));
    }
    return (name === "batch_index" || name === "offset") && Number.isInteger(value);
  });
}

// The raw panel also prints this object. Refuse unrecognized payloads and identity
// that the report itself says was withheld. Never infer a replacement from a row.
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
  return references.every((entry, i) => Number.isInteger(entry?.mb) && entry.mb >= 0 && entry.mb < train_batches &&
    (!i || entry.mb > references[i - 1].mb) && displayableReference(entry));
}

// Both views use the incident's own batch, even if the rank has since restarted.
// The rows fetched for charts may now describe a different attempt.
export function batchDisplay(incident, ranks) {
  if (!BATCH_KINDS.includes(incident.kind)) return { record: incident, text: null };
  const rank = ranks?.find((r) => r.rank === incident.rank);
  const stop = rank?.entry?.capture_stopped;
  let coverage = "";
  if (!reportMatchesAttempt(rank) || partsChanged(rank) || rank.report.last_step < Math.max(rank.last_step ?? 0, rank.entry?.last_step ?? 0)) {
    coverage = " This may be an earlier report. Current coverage is unknown.";
  }
  if (stop) {
    const at = Number.isSafeInteger(stop.step) ? " after step " + stop.step : "";
    const attempt = Number.isSafeInteger(rank.entry.attempt) ? " in " + attemptWords(rank.entry.attempt) : "";
    coverage += " Rank " + rank.rank + " capture stopped" + attempt + at + (stop.reason ? " (" + stop.reason + ")" : "") +
      ". Later updates are unknown.";
  }
  const { batch: b, ...rest } = incident;
  if (impreciseBatchKey(incident)) {
    return { record: rest, text: "Batch attribution unavailable because of numeric precision." + coverage };
  }
  if (!ownsBatch(incident) || !displayableBatch(b)) {
    return { record: rest, text: "Batch attribution unavailable in this report." + coverage };
  }
  // JSON numbers have already been read as doubles. Never print a rounded ID, even in the raw panel.
  let precision = false;
  const safe = JSON.stringify(b, (key, value) => {
    if (typeof value !== "number" || Number.isSafeInteger(value)) return value;
    precision = true;
    return "unavailable (numeric precision)";
  });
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
  return { record: precision ? { ...rest, batch } : incident, text: text + coverage,
    references: n ? JSON.stringify(batch.references) : null };
}

function rankOf(incident) {
  return typeof incident.rank === "number" ? incident.rank : Number.MAX_SAFE_INTEGER;
}

const CLASS_RANK = { invariant: 0, anomaly: 1, observation: 2, unknown: 3 };

// The incidents read and each report may have been served at different times.
// A server of an earlier version lists only the first incident of each kind on each rank, so the other categories of a batch
// plan are taken from the rank's own report too, and the two reads do not disagree for it.
export function incidentEvidence(listed, summary, status, reports) {
  const rows = Array.isArray(listed?.incidents) ? listed.incidents.slice() : [];
  const key = (rank, { kind, category }) => rank + ":" + kind + (kind === PLAN_KIND && category ? ":" + category : "");
  const byKind = new Map(rows.map((row) => [key(row.rank, row), row]));
  const counts = new Map();
  for (const row of rows) counts.set(row.rank, (counts.get(row.rank) || 0) + 1);
  const first = summary.first_incident;
  let pending = Boolean(first && rows.find((row) => row.rank === first.rank && row.kind === first.kind)?.step !== first.step) ||
    (summary.incidents && Object.values(summary.incidents).reduce((a, b) => a + b, 0) !== rows.length) ||
    (summary.ranks || []).some(({ rank, report }) => Number.isFinite(report?.incidents) && report.incidents !== (counts.get(rank) || 0));
  // The ranks whose report names an incident that the list does not give at that step: one of the two reads is the older.
  const disputed = new Set();
  for (const report of reports) {
    const seen = new Set();
    for (const incident of Array.isArray(report.incidents) ? report.incidents : []) {
      if (typeof incident?.kind !== "string" || (incident.rank ?? report.rank) !== report.rank) continue;
      const own = key(report.rank, incident);
      if (seen.has(own)) continue;
      const later = incident.kind === PLAN_KIND && seen.has(incident.kind);
      seen.add(own).add(incident.kind);
      const found = byKind.get(own);
      if (found ? found.step !== incident.step : !later) disputed.add(report.rank);
      if (!found) rows.push({ ...incident, rank: report.rank });
    }
  }
  if (disputed.size) pending = true;
  const held = (summary.ranks || []).map(({ rank, report }) => ({ ...report, rank }));
  const incidents = mergeIncidents(rows, status, held);
  const reasons = status?.run_state?.reasons;
  if (!pending && Array.isArray(reasons) && reasons.length) {
    // The status can name a kind without a rank or step, including a last known incident.
    const seen = new Set(incidents.map(({ kind }) => kind));
    pending = reasons.some((reason) => ["incidents", "observations", "reports_unavailable"].includes(reason?.code) &&
      Array.isArray(reason.kinds) && reason.kinds.some((kind) => typeof kind === "string" && !seen.has(kind)));
  }
  return { incidents, pending, disputed: [...disputed] };
}

export function mergeIncidents(rankIncidents, status, reports) {
  const all = [];
  for (const incident of rankIncidents || []) if (incident && typeof incident === "object") all.push(incident);
  const more = (list, kind) => {
    if (!Array.isArray(list)) return;
    for (const entry of list) {
      if (!entry || typeof entry !== "object" || typeof entry.step !== "number") continue;
      all.push(entry.kind ? entry : Object.assign({ kind }, entry));
    }
  };
  if (status && typeof status === "object") {
    const replica = status.replica;
    const stale = staleComparison(replica, reports);
    const stream = status.incidents;
    more(stale && Array.isArray(stream) ? stream.filter((entry) => entry?.kind !== "duplicate_batches") : stream, "incident");
    if (!stale && replica && typeof replica === "object") {
      more(currentWeighting(status, reports)?.incidents, "loss_weighting_mismatch");
      more(currentPlan(status, reports)?.incidents, PLAN_KIND);
      more(replica.replica_drift, "replica_drift");
      if (replica.probe && typeof replica.probe === "object") more(replica.probe.incidents, "replica_activation_mismatch");
    }
  }
  return all
    .map((incident, at) => ({ incident, at }))
    .sort((a, b) =>
      a.incident.step - b.incident.step ||
      CLASS_RANK[classOf(a.incident)] - CLASS_RANK[classOf(b.incident)] ||
      rankOf(a.incident) - rankOf(b.incident) ||
      a.at - b.at)
    .map((entry) => entry.incident);
}

function rankNumbers(list) {
  if (!Array.isArray(list)) return [];
  return list.map((item) => (item && typeof item === "object" ? item.rank : item)).filter((value) => typeof value === "number" && Number.isFinite(value));
}

// The ranks whose first stored rows tell where a run begins, as far as a view that does not read every rank can: the lowest numbered,
// that of the run's first incident and that of the incident shown.
export function firstStepRanks(ranks, incidents, shown) {
  const of = (incident) => rankNumbers([incident?.rank, ...rankNumbers(incident?.group), ...rankNumbers(incident?.ranks)])[0];
  const lowest = firstStepRank(ranks);
  return lowest === null ? [] : [...new Set([lowest, of(incidents[0]), of(shown)])].filter((rank) => rank !== undefined);
}

function addressKey(incident) {
  const where = typeof incident.rank === "number" ? "rank" + incident.rank : "run";
  if (LIVENESS_KINDS.includes(incident.kind)) {
    return [where, incident.kind, String(incident.assessment || "")].join(":");
  }
  const names = new Set();
  for (const key of ["router", "module", "parameter"]) if (typeof incident[key] === "string") names.add(incident[key]);
  for (const key of ["parameters", "modules", "routers", "layers", "gradients", "blocks"]) {
    const value = incident[key];
    if (Array.isArray(value)) {
      for (const item of value) {
        const name = firstName(item);
        if (name) names.add(item && typeof item.stat === "string" ? name + "#" + item.stat : name);
      }
    } else if (value && typeof value === "object") Object.keys(value).forEach((name) => names.add(name));
  }
  if (Array.isArray(incident.experts)) {
    for (const expert of incident.experts) {
      if (expert && typeof expert === "object") names.add(String(expert.router || expert.layer || "") + "#" + String(expert.expert));
    }
  }
  for (const key of ["layer", "category", "reason", "epoch"]) {
    if (typeof incident[key] === "number" || typeof incident[key] === "string") names.add(key + "=" + incident[key]);
  }
  const sorted = [...names].sort();
  const shown = sorted.length > 32 ? sorted.slice(0, 32).concat(["+" + (sorted.length - 32)]) : sorted;
  return [where, incident.kind, String(incident.step), ...shown].join(":");
}

export function ownAttempt(incident) {
  if (ownsBatch(incident)) return Number.isSafeInteger(incident.batch.attempt) ? incident.batch.attempt : null;
  return Number.isSafeInteger(incident.attempt) ? incident.attempt : null;
}

function withAttempt(incident, attempt) {
  return ownsBatch(incident) ? { ...incident, batch: { ...incident.batch, attempt } } : { ...incident, attempt };
}

// A stall or a silence is an episode of the ranks it names, each in its attempt: a rank that starts again is in another one.
function episode(incident) {
  return [...new Set((incident.ranks || []).map(({ rank, attempt }) => rank + "@" + attempt))].sort();
}

function ownParts(incident) {
  const parts = [];
  if (ownAttempt(incident) !== null) parts.push("attempt=" + ownAttempt(incident));
  for (const key of ["collective", "launch", "source"]) {
    if (typeof incident[key] === "number" || typeof incident[key] === "string") parts.push(key + "=" + incident[key]);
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

export function incidentKey(incident) {
  if (impreciseKey(incident)) return null;
  const ranks = LIVENESS_KINDS.includes(incident.kind) ? episode(incident) : [];
  const own = LIVENESS_KINDS.includes(incident.kind) ? (ranks.length ? ["ranks=" + ranks.join(",")] : []) : ownParts(incident);
  return own.length ? addressKey(incident) + "~" + own.join(":") : addressKey(incident);
}

// The same episode: every rank the address named is still in it, in the attempt it named.
function sameEpisode(incident, key) {
  const lead = addressKey(incident) + "~ranks=";
  if (!LIVENESS_KINDS.includes(incident.kind) || impreciseKey(incident) || !key.startsWith(lead)) return false;
  const now = new Set(episode(incident));
  return key.slice(lead.length).split(",").every((pair) => now.has(pair));
}

function episodesNamed(incidents, key) {
  const named = [];
  incidents.forEach((incident, at) => sameEpisode(incident, key) && named.push(at));
  return named;
}

export function incidentKeys(incidents) {
  return incidents.map(incidentKey);
}

// The address an incident had before its attempt was part of its identity: before Dec 10, 2026, with no part after `~`;
// before Dec 25, 2026, without the attempt of an incident that does not own its batch.
function legacyMatches(incidents, key) {
  const named = [];
  incidents.forEach((incident, at) => {
    if (impreciseKey(incident)) return;
    const dated = !ownsBatch(incident) && ownAttempt(incident) !== null;
    if (!ownsBatch(incident) && (addressKey(incident) === key || (dated && incidentKey({ ...incident, attempt: undefined }) === key))) named.push(at);
  });
  return named;
}

// An incident is found by its identity, never by its place in the list. An address made before that identity held the
// attempt opens the one incident that has it now and nothing when several do; after a rollback that one can be the
// incident written again at the same step, since nothing in such an address tells the attempt it was made for.
export function findIncident(incidents, key, allowLegacy = true) {
  if (!key) return -1;
  const exact = incidents.findIndex((incident) => incidentKey(incident) === key);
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
export function unopenedAddress(incidents, key, ranks) {
  const none = " This page shows no other incident in its place.";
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
    const now = incidents.find((incident) => ownAttempt(incident) !== null && ownAttempt(incident) > was && !impreciseKey(incident) &&
      incidentKey(withAttempt(incident, was)) === key);
    if (now) {
      return { reason: "replaced", sentence: "It named a finding of " + attemptWords(was) + ", which was replaced: step " + formatStep(now.step) +
        (typeof now.rank === "number" ? " of rank " + now.rank : "") + " now belongs to " + attemptWords(ownAttempt(now)) + "." + none };
    }
    const rank = /^rank(\d+):/.exec(key);
    const then = rank && (ranks || []).find((entry) => entry && entry.rank === Number(rank[1]) && Number.isSafeInteger(entry.attempt) && entry.attempt > was);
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
    const now = new Map(episode(incident).map((pair) => pair.split("@")));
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
function supportingBatch(incident) {
  const b = incident.batch;
  if (!ownsBatch(incident) || !displayableBatch(b) || incident.class !== classOf({ kind: incident.kind }) ||
      Object.hasOwn(incident, "severity") || (Object.hasOwn(incident, "attempt") && incident.attempt !== b.attempt) ||
      (Object.hasOwn(incident, "step_skipped") && incident.step_skipped !== b.step_skipped) ||
      !b.batch_hash || !/^(?:v[23]:)?[0-9a-fA-F]{16}$/.test(b.batch_hash) ||
      !Number.isSafeInteger(b.microbatches) || b.microbatches !== b.train_batches) return null;

  const reasons = [];
  if (!b.references.length) reasons.push("references_unavailable");
  else if (b.references.length < b.microbatches) reasons.push("references_partial");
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
function ambiguousStep(repeat, step) {
  const list = repeat.steps;
  return !Array.isArray(list) || !list.length || list[0] !== repeat.step || list.length !== repeat.repeated ||
    !list.every((n, i) => Number.isSafeInteger(n) && n >= 0 && (!i || n > list[i - 1])) || list.includes(step);
}

export function incidentRows(run, incidents, visible = incidents) {
  const included = new Set(visible);
  const repeats = new Map();
  const updates = new Map();
  const keyCounts = new Map();
  for (const incident of incidents) {
    const key = incidentKey(incident);
    keyCounts.set(key, (keyCounts.get(key) || 0) + 1);
    if (incident.kind === "repeated_steps") {
      if (!repeats.has(incident.rank)) repeats.set(incident.rank, []);
      repeats.get(incident.rank).push(incident);
    }
    if (!BATCH_KINDS.includes(incident.kind)) continue;
    const coordinate = [incident.rank, incident.batch?.attempt, incident.step];
    if (!coordinate.every((n) => Number.isSafeInteger(n) && n >= 0)) continue;
    const id = JSON.stringify(coordinate);
    if (!updates.has(id)) updates.set(id, []);
    updates.get(id).push(incident);
  }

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
    const b = first.batch;
    const key = JSON.stringify([run, b.rank, b.attempt, b.step, b.batch_hash, b.microbatches]);
    const label = shown.length + " findings share this update and batch hash. Cause unknown.";
    const position = shown[0];
    for (const other of shown.slice(1)) grouped.set(other, null);
    shown.sort((a, b) => CLASS_RANK[a.class] - CLASS_RANK[b.class] || (a.kind < b.kind ? -1 : 1));
    grouped.set(position, { key, members: shown, label });
  }
  return visible.map((item) => grouped.has(item) ? grouped.get(item) : { key: null, members: [item], label: null }).filter(Boolean);
}

export function rankText(incident) {
  if (typeof incident.rank === "number") return "rank " + incident.rank;
  const ranks = rankNumbers(incident.group).length ? rankNumbers(incident.group) : rankNumbers(incident.ranks);
  if (ranks.length) return (ranks.length === 1 ? "rank " : "ranks ") + ranks.join(", ");
  return "";
}
