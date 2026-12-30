/** @import { Incident } from "../../../types/evidence" */
/** @import { RunBase, SavedFinding } from "../../../types/app" */
/** @import { AllAttemptsSeriesPage, Rank, RowsPage } from "../../../types/api" */
/** @import { Descriptor, Measurement, SamplePage } from "../../../types/measurements" */
/** @import { InspectionBasis, InspectionPoint, Peer, Sample, Selection, SelectionAction, StepRange, StepReading } from "../../../types/selection" */
/** @import { ChartPoint, SeriesSpec } from "../../../types/chart" */

import { findIncident, isIncidentStep } from "./incidents.js";
import { partsChanged } from "./reports.js";
import { formatNumber, utcText } from "./words.js";

/**
 * Only a missing watcher permits a stored rank tip in place of a status owner.
 * @param {Pick<RunBase, "statusMissing" | "ranks" | "starts">} data
 * @param {number} rank
 */
export function storedTip(data, rank) {
  if (!data.statusMissing) return null;
  const row = data.ranks.find((item) => item.rank === rank);
  if (!row || row.attempt !== null || row.last_step !== null) return null;
  const start = data.starts.find((item) => item?.rank === rank);
  const attempt = start?.storedAttempt;
  const step = start?.through;
  if (attempt == null || step == null || !Number.isSafeInteger(attempt) || !Number.isSafeInteger(step) ||
      !Number.isSafeInteger(start?.step) || start?.step == null || step < start.step) return null;
  return { first: start.step, attempt, step };
}

/** @param {readonly Rank[] | undefined} ranks @param {number} rank @param {ReturnType<typeof storedTip>} [stored] */
export function inspectionBasis(ranks, rank, stored) {
  const row = ranks?.find((item) => item.rank === rank);
  if (!row) return null;
  return { stored: !!stored, attempt: stored?.attempt ?? row.attempt, last: stored?.step ?? row.last_step, judged: row.report?.last_step, parts: row.report?.training_parts,
    rebuilt: row.report?.rebuilds, changed: partsChanged(row) };
}

// Preserve relational comparisons for null (zero) and absent (NaN) rank fields.
/** @param {number | null | undefined} value */
function comparableStep(value) {
  return value == null ? Number(value) : value;
}

/** @param {InspectionBasis | null | undefined} previous @param {InspectionBasis | null} next */
export function displacedBasis(previous, next) {
  if (!previous) return false;
  if (!next || previous.attempt !== next.attempt || next.changed) return true;
  const last = comparableStep(previous.last);
  const current = comparableStep(next.last);
  if (current < last) return true;
  return previous.rebuilt !== next.rebuilt || previous.parts !== next.parts &&
    !((current > last || comparableStep(next.judged) >= last && comparableStep(previous.judged) < last) &&
      previous.parts !== undefined && next.parts === previous.parts + 1);
}

/** @param {Selection} state */
export function inspectionLabel({ pin, preview, following }) {
  const point = pin ?? (following && preview);
  if (!point) return "";
  const when = point.stale && point.at != null ? " · Read " + utcText(point.at) : "";
  const where = point.sample.seq == null ? "" : " · Seq " + point.sample.seq;
  const state = point.removed ? "Occurrence unavailable" : point.pending ? "Checking" : point.stale ? "Previous selection" : point.displaced ? "Displaced" : following ? "Following" : "Pinned";
  const scope = point.members ? "Ranks " + point.members.map((item) => item.rank).join(", ") + " · Attempts " : "Rank " + point.rank + " · Attempt ";
  return state + " · " + scope + point.sample.attempt + " · Step " + point.sample.step + where + when;
}

/** @param {InspectionPoint | null | undefined} point @param {SavedFinding | null | undefined} finding */
export function matchesFinding(point, finding) {
  return !!point?.occurrence && !!finding && !finding.lost &&
    (finding.rank == null || point.rank === finding.rank) &&
    (point.occurrence === finding.key || point.occurrence === finding.address);
}

/** @param {InspectionPoint | null | undefined} point @param {Incident[] | undefined} incidents */
export function removedOccurrence(point, incidents) {
  if (!point?.finding || !point.occurrence || !incidents) return false;
  const item = incidents[findIncident(incidents, point.occurrence, false)];
  return !item || String(item.step) !== point.sample.step && !secondarySpike(item, point.sample.step);
}

// A finding address and a zoom range belong to the view. Inspection belongs to the run.
/**
 * @param {Selection} state
 * @param {SelectionAction} action
 * @param {InspectionPoint} [point]
 * @returns {Selection}
 */
export function selectUpdate(state, action, point) {
  const { pin = null, preview } = state;
  if (action === "invalidate") {
    const previous = state.previous ?? pin;
    return { pin: previous && { ...previous, pending: false, stale: true }, preview: null, following: false };
  }
  if (action === "follow" && !state.following) return state;
  if (action === "live" || action === "follow") return { pin: null, preview: point, following: true };
  if (action === "preview" && pin) return state;
  if (action === "dismiss") return { pin: null, preview: null, following: false };
  if (action === "escape") return { pin: preview ? pin : null, preview: null, following: false };
  if (action === "pin") return { pin: point, preview: null, following: false };
  return { pin, preview: point, following: false };
}

/** @param {number} x @param {StepRange} range */
export function cursorStep(x, range) {
  const n = Math.floor(x);
  return n >= range.first && n <= range.last && !Number.isInteger(n + 0.5) ? String(n) : null;
}

/** @param {string | null | undefined} step @param {StepRange} range */
export function cursorCenter(step, range) {
  const n = Number(step);
  return step != null && cursorStep(n, range) === step ? n + 0.5 : null;
}

// A table occurrence fixes even a missing selector. A coordinate can acquire its unique identity.
/** @param {Sample} sample @param {Sample} row */
export function matchesSample(sample, row) {
  return sample.step === row.step && (sample.attempt == null || sample.attempt === row.attempt) &&
    (/** @type {const} */ (["seq", "ordinal"])).every((k) => (!sample.occurrence && sample[k] == null) || (sample[k] ?? null) === (row[k] ?? null));
}

// One descriptor and history at a time. A thinned or unfinished page cannot prove absence.
/**
 * @template {Sample & Partial<Measurement>} T
 * @param {readonly T[]} rows
 * @param {Sample} sample
 * @param {boolean} complete
 * @returns {StepReading<T>}
 */
export function stepReading(rows, sample, complete) {
  const step = BigInt(sample.step);
  let before = null;
  let after = null;
  /** @type {T | null} */
  let item = null;
  for (const row of rows) {
    const n = BigInt(row.step);
    if (n === step) {
      if (!matchesSample(sample, row)) continue;
      if (item) return { status: "ambiguous" };
      item = row;
    } else if (!row.status || row.status === "available") {
      if (n < step && (before == null || n > BigInt(before))) before = row.step;
      if (n > step && (after == null || n < BigInt(after))) after = row.step;
    }
  }
  if (item && (complete || sample.occurrence)) return { status: item.status ?? "available", item };
  return { status: complete ? "no_sample" : "unknown", before, after };
}

/** @param {InspectionPoint} a @param {InspectionPoint} b */
function sameScope(a, b) {
  return (/** @type {const} */ (["run", "rank", "launch", "group", "generation", "revision"])).every((key) => a[key] === b[key]);
}

/** @param {Incident} incident */
export function spikeOccurrences(incident) {
  if (!["grad_spike", "update_spike"].includes(incident.kind) || !isIncidentStep(incident.rank) ||
      !isIncidentStep(incident.step) || !Number.isSafeInteger(incident.step + 1)) return [];
  const steps = Array.isArray(incident.spike_steps) ? incident.spike_steps : [];
  return [...new Set([incident.step, ...steps.filter(n => isIncidentStep(n) && Number.isSafeInteger(n + 1))])].map(String);
}

/** @param {Incident} incident @param {string} step */
export function secondarySpike(incident, step) {
  return String(incident.step) !== step && spikeOccurrences(incident).includes(step);
}

/** @param {Incident} incident @param {string} run @param {number} rank @param {string} key
 * @param {string} step @param {number|null|undefined} attempt @returns {InspectionPoint} */
export function incidentPoint(incident, run, rank, key, step, attempt) {
  const resolveAttempt = secondarySpike(incident, step);
  return { run, rank, launch: incident.launch, group: Array.isArray(incident.group) ? JSON.stringify(incident.group) : undefined,
    ...(resolveAttempt || String(incident.step) === step ? { occurrence: key, finding: true } : {}), resolveAttempt,
    sample: { step, attempt: resolveAttempt || attempt == null ? null : String(attempt) } };
}

/** @param {InspectionPoint} a @param {InspectionPoint} b */
export function answersObservation(a, b) {
  if (a.resolveAttempt && a.sample.attempt == null && a.occurrence && b.sample.attempt != null) {
    a = { ...a, sample: { ...a.sample, attempt: b.sample.attempt } };
  }
  return sameScope(a, b) && (/** @type {const} */ (["occurrence", "id", "entity", "series", "history"])).every((key) => a[key] === b[key]) &&
    a.sample.attempt === b.sample.attempt && matchesSample(a.sample, b.sample) &&
    (matchesSample(b.sample, a.sample) || Boolean(b.item && matchesSample({ ...b.sample, occurrence: true }, b.item)));
}

/** @param {InspectionPoint} a @param {InspectionPoint} b */
export function sameObservation(a, b) {
  return answersObservation(a, b) && answersObservation(b, a);
}

/** @param {readonly InspectionPoint[]} updates @param {InspectionPoint} origin @param {number} direction */
export function adjacentUpdate(updates, origin, direction) {
  const step = BigInt(origin.sample.step);
  let best = null;
  for (const update of updates) {
    if (update.sample.seq != null || update.sample.attempt !== origin.sample.attempt ||
        !sameScope(update, origin)) continue;
    const n = BigInt(update.sample.step);
    if (direction < 0 ? n < step && (!best || n > BigInt(best.sample.step)) :
        n > step && (!best || n < BigInt(best.sample.step))) best = update;
  }
  return best;
}

/** @param {string} value @param {StepRange} range */
export function stepInput(value, range) {
  const text = value.trim();
  return /^-?\d{1,16}$/.test(text) ? cursorStep(Number(text), range) : null;
}

/**
 * @param {RowsPage | null} page
 * @param {string} run
 * @param {number} rank
 * @param {number | null} attempt
 * @param {number | null} step
 */
export function incidentRow(page, run, rank, attempt, step) {
  const row = page?.rows?.[0];
  if (page?.rows?.length !== 1 || page.next_page_token || !Number.isSafeInteger(step) || row?.step !== step ||
      row.run_id != null && row.run_id !== run || row.rank != null && row.rank !== rank ||
      attempt != null && attempt !== row.attempt) return null;
  return row;
}

/** @param {Pick<RowsPage, "rows" | "next_page_token"> | null} page @param {InspectionPoint} point */
export function trainingRow(page, point) {
  if (page?.rows?.length !== 1 || page.next_page_token) return null;
  const row = page.rows[0];
  return row?.run_id === point.run && row.rank === point.rank && Number.isSafeInteger(row.attempt) &&
    Number.isSafeInteger(row.step) && String(row.step) === point.sample.step &&
    (point.sample.attempt == null || String(row.attempt) === point.sample.attempt) ? row : null;
}

// A resolved trend omits attempt. Only the scoped series can supply the exact value,
// and the final resolved row must still identify that same training update.
/**
 * @param {InspectionPoint} point
 * @param {NonNullable<SeriesSpec["kind"]>} kind
 * @param {RowsPage} page
 * @param {AllAttemptsSeriesPage | undefined} series
 * @param {number} at
 * @returns {InspectionPoint | null}
 */
export function incidentReading(point, kind, page, series, at) {
  const row = trainingRow(page, point);
  if (row && point.resolveAttempt && point.occurrence && point.sample.attempt == null) {
    point = { ...point, resolveAttempt: false, sample: { ...point.sample, attempt: String(row.attempt) } };
  }
  if (!row || point.sample.attempt == null || point.latest &&
      (page.stored_through?.step !== row.step || page.stored_through.attempt !== row.attempt)) return null;
  let reading;
  if (kind === "grad_norm" || kind === "clip_grad_norm") reading = row[kind];
  else {
    if (!Array.isArray(series?.points) || series.downsampled ||
        series.stored_through?.attempt !== page.stored_through?.attempt ||
        series.stored_through?.step !== page.stored_through?.step) return null;
    const hits = series.points.filter(([attempt, step]) => attempt === row.attempt && step === row.step);
    if (hits.length > 1 || series.points.length && !hits.length) return null;
    reading = hits[0]?.[2];
  }
  return { ...point, reading: reading ?? null, status: reading == null ? "no_sample" : "available", at };
}

// Cross-rank membership is supplied by the launch reader, never inferred from attempt numbers.
/**
 * @param {Selection} state
 * @param {InspectionPoint} scope
 * @param {{ from: InspectionPoint, to: InspectionPoint }} [mapping]
 * @returns {InspectionPoint | null}
 */
export function inspectedHere(state, scope, mapping) {
  const point = state.preview ?? state.pin;
  if (!point || point.run !== scope.run || point.launch !== scope.launch || point.group !== scope.group ||
      point.generation != null && scope.generation != null && point.generation !== scope.generation ||
      (point.history ?? "resolved") !== (scope.history ?? "resolved") ||
      point.sample.attempt == null || scope.sample.attempt == null) return null;
  if (point.displaced && (point.history !== "historical" || !point.id || point.id !== scope.id ||
      point.generation !== scope.generation)) return null;
  if (point.rank === scope.rank) return point.sample.attempt === scope.sample.attempt ? point : null;
  /** @param {InspectionPoint | undefined} proof @param {InspectionPoint} target */
  const confirms = (proof, target) => proof?.sample && !proof.stale && sameScope(proof, target) &&
    proof.sample.attempt === target.sample.attempt && proof.sample.step === point.sample.step;
  if (!point.launch || point.stale || point.pending || point.displaced || !confirms(mapping?.from, point) ||
      !confirms(mapping?.to, scope)) return null;
  return { run: scope.run, rank: scope.rank, launch: scope.launch, group: scope.group, history: scope.history,
    generation: scope.generation, sample: { attempt: scope.sample.attempt, step: point.sample.step }, origin: point };
}

/** @param {InspectionPoint} point @param {string} series */
export function selectedReading(point, series) {
  return point.at != null && point.series === series ? point.reading : undefined;
}

/**
 * @param {InspectionPoint | null} point
 * @param {readonly Measurement[]} rows
 * @param {boolean} complete
 * @param {string} series
 */
export function seriesReadout(point, rows, complete, series) {
  if (!point) return { text: "Point or use ← → to inspect" };
  const prefix = "Step " + point.sample.step + " · ";
  const prior = selectedReading(point, series);
  if (point.stale && (prior == null || point.at == null)) return { text: prefix + "Unavailable" };
  const reading = stepReading(rows, { step: point.sample.step }, complete);
  const value = prior !== undefined ? prior : reading.item?.value;
  if (value != null) {
    const compact = typeof value === "number" ? formatNumber(value) : String(value);
    const age = point.stale && point.at != null ? " · Read " + utcText(point.at) : "";
    return { text: prefix + compact + age, exact: compact === String(value) ? undefined : String(value) };
  }
  const before = reading.before == null ? "" : " · Earlier " + reading.before;
  const after = reading.after == null ? "" : " · Later " + reading.after;
  const gap = prior !== undefined || reading.status === "no_sample" ? "No sample" :
    reading.status === "unknown" ? "Checking…" : "Unavailable";
  return { text: prefix + gap + before + after };
}

// Probe records are attached to training rows independently of their observed update.
/** @param {Descriptor | undefined} descriptor */
export function isProbeRecord(descriptor) {
  return descriptor?.family === "measurement" && descriptor.source === "probe";
}

/** @param {SamplePage & { pages?: string[] }} page @returns {Peer | null} */
export function comparisonSeries(page) {
  if (isProbeRecord(page.descriptor)) return null;
  const { rank, attempt, id, attachment, status, kind } = page.descriptor;
  if (page.history !== "resolved" || attachment !== "training" || status !== "available" ||
      !["scalar", "sample"].includes(kind) || !page.items.some((item) => item.status === "available" && Number.isFinite(item.value))) return null;
  const steps = new Set();
  for (const row of page.items) {
    if (row.seq != null || row.ordinal != null || row.displaced || steps.has(row.step) || !Number.isSafeInteger(Number(row.step))) return null;
    steps.add(row.step);
  }
  return { rank, attempt, id, generation: page.generation, token: page.pages?.at(-1) };
}

/** @param {Peer} peer @param {InspectionPoint} scope */
export function compatiblePeer(peer, scope) {
  return peer.rank === scope.rank && peer.attempt === scope.sample.attempt &&
    peer.launch === scope.launch && peer.group === scope.group;
}

/** @param {SamplePage} page @param {StepRange} range @returns {ChartPoint<unknown>[]} */
export function comparisonPoints(page, range) {
  return page.items.filter(({ step }) => Number(step) >= range.first && Number(step) <= range.last)
    .map(/** @returns {ChartPoint<unknown>} */ (row) => [Number(row.step), row.status === "available" ? row.value : null])
    .sort((a, b) => a[0] - b[0]);
}

/** @typedef {Pick<Measurement, "step" | "observed_at" | "window">} TimedSample */
/** @typedef {Partial<Pick<Descriptor, "clock" | "population">>} ClockSource */

/** @param {TimedSample | undefined} row @param {ClockSource} descriptor @param {number} now */
export function observationTime(row, descriptor, now) {
  const observed = row?.observed_at;
  if (!row || observed == null || !Number.isFinite(observed)) return null;
  const elapsed = now / 1000 - observed;
  return { observed, age: descriptor.clock === "unix_seconds" && elapsed >= 0 ? elapsed : null,
    attachment: row.step, window: row.window ?? null, shared: descriptor.population === "shared" };
}

/** @param {TimedSample | undefined} row @param {ClockSource} descriptor @param {number} now */
export function timingNote(row, descriptor, now) {
  const time = observationTime(row, descriptor, now);
  if (!time) return "";
  const age = time.age == null ? "age unknown" : time.age.toFixed(2) + " s old at read";
  const window = time.window == null ? "window unknown" : "window " + time.window;
  return (time.shared ? "Shared · " : "") + "Observed " + time.observed + " s · " + age + " · " + window + " · Attached at " + time.attachment;
}

/** @param {number} x @param {number} left @param {number} right @param {StepRange} range */
export function stepAtPixel(x, left, right, range) {
  return cursorStep(range.first + (x - left) / (right - left) * (range.last + 1 - range.first), range);
}

/** @param {StepRange} extent @param {StepRange} range @param {number} step @param {boolean} closer */
export function inspectionZoom(extent, range, step, closer) {
  const span = range.last - range.first + 1;
  const width = closer ? Math.ceil(span / 2) : span * 2;
  if (width >= extent.last - extent.first + 1) return null;
  const from = Math.max(extent.first, Math.min(extent.last + 1 - width, step - Math.floor(width / 2)));
  return { from, to: from + width - 1 };
}
