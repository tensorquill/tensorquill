/** @import { ActivityField, CallFacts, CallReading, ClipCall, DeviceSample, UpdateReading, Zoom } from "../../../types/investigation" */
/** @import { Count, SamplePage } from "../../../types/measurements" */
/** @import { ChartPoint } from "../../../types/chart" */
/** @import { RowsPage, SeriesPoint } from "../../../types/api" */
/** @import { Incident, JoinedRank, Report } from "../../../types/evidence" */
/** @import { InspectionPoint, StepRange } from "../../../types/selection" */
import { incidentKey } from "./incidents.js";
import { hasCurrentReport, partsChanged, reportMatches } from "./reports.js";
import { trainingRow } from "./selection.js";

// Match evidence_clipping._torch_factors. The producer does not identify the
// arithmetic backend. A calculation must agree across its possible roundings.
/** @param {number} n */
function bfloat(n) {
  const f = new Float32Array([n]);
  const bits = new Uint32Array(f.buffer);
  bits[0] = (bits[0] + 0x7fff + ((bits[0] >>> 16) & 1)) & 0xffff0000;
  return f[0];
}

/** @type {Record<NonNullable<ClipCall["dtype"]>, (n: number) => number>} */
const cast = { float32: Math.fround, float64: Number, bfloat16: bfloat, float16: Math.f16round && ((n) => Math.f16round(Math.fround(n))) };
const releases = /^2\.(?:(?:[6-9]|1[0-6])\.0|(?:7|9|12|14)\.1)$/;

/** @param {{ norm:number, limit:number, dtype:keyof typeof cast }} inputs */
function factors({ norm, limit, dtype }) {
  const round = cast[dtype];
  const small = dtype === "float64" ? 2 ** -1022 : 2 ** -126;
  const eps = [round(1e-6)];
  if (dtype === "float16" || dtype === "bfloat16") eps.push(Math.fround(1e-6));
  return new Set(eps.map((epsilon) => {
    const reciprocal = 1 / round(norm + epsilon);
    const product = round(reciprocal) * (dtype === "float64" ? limit : Math.fround(limit));
    if ([limit, reciprocal, product].some((n) => n > 0 && n < small)) return null;
    return Math.min(round(product), 1);
  }));
}

/** @param {unknown} n @returns {n is number} */
const valid = (n) => typeof n === "number" && Number.isFinite(n) && n >= 0;

/** @param {ClipCall} call @returns {CallReading} */
export function clippingCall(call, withheld = false) {
  const { norm, limit, dtype, coefficient, algorithm, source, source_version: version } = call;
  const threshold = algorithm === "norm" && ["rank", "whole"].includes(call.scope ?? "") && valid(norm) && valid(limit)
    ? norm === limit ? "equal" : norm > limit ? "above" : "below" : null;
  /** @type {CallFacts & {factor:null}} */
  const result = { ...call, threshold, factor: null, changed: null };
  if (call.outcome !== "completed") return { ...result, reason: call.outcome ?? "invalid" };
  if (!["rank", "whole"].includes(call.scope ?? "")) return { ...result, reason: "scope" };
  if (call.gradients !== "present") return { ...result, reason: "gradients" };
  if (!["torch", "explicit", "custom", "accelerate"].includes(source ?? "") || call.parameters?.length === 0) return { ...result, reason: "invalid" };
  if (["sample", "all"].includes(call.comparison ?? "") && typeof call.changed === "boolean") result.changed = call.changed;
  if (algorithm === "value") return { ...result, reason: "value" };
  if (typeof norm === "string" || typeof limit === "string") return { ...result, reason: "nonfinite" };
  if (withheld || !["norm", "custom"].includes(algorithm ?? "") || call.norm_type === "nan" ||
      (/** @type {const} */ (["norm", "limit"])).some((key) => Object.hasOwn(call, key) && !valid(call[key])) ||
      Object.hasOwn(call, "coefficient") && (!valid(coefficient) || coefficient > 1)) return { ...result, reason: "invalid" };
  const observed = typeof coefficient === "number" ? /** @type {const} */ ({ ...result, factor: coefficient, origin: "observed" }) : null;
  if (source === "torch" && algorithm === "norm" && releases.test(version ?? "") && dtype != null && Object.hasOwn(cast, dtype) && cast[dtype] &&
      valid(norm) && valid(limit) && call.norm_type != null) {
    if (cast[dtype](norm) !== norm) return { ...result, reason: "inputs" };
    const values = factors({ norm, limit, dtype });
    if (values.has(null)) return observed ?? { ...result, reason: "inputs" };
    if (values.has(NaN)) return { ...result, reason: "nonfinite" };
    if (observed) return values.has(observed.factor) ? observed : { ...result, reason: "conflict" };
    return values.size === 1 ? { ...result, factor: /** @type {number} */ ([...values][0]), origin: "calculated" } : { ...result, reason: "inputs" };
  }
  return observed ?? { ...result, reason: "unsupported" };
}

/** @param {UpdateReading | null | undefined} item
 * @returns {{ application: "unknown"|"applied"|"skipped"|"partial", reporter?: string, skipped?: number, of?: number }} */
export function optimizerOutcome(item) {
  const unknown = /** @type {const} */ ({ application: "unknown" });
  const update = item?.update;
  if (!update || update.unreadable || typeof item.value !== "boolean") return unknown;
  const { step_skipped_from: from, step_skipped_by: by, step_skipped_part: part, scaler_applied: applied } = update;
  if (from != null && from !== "optimizer") return unknown;
  if (!item.value) return by || part || applied || update.step_skipped_not_read ? unknown : { application: "applied", reporter: from };
  const reporter = by ?? "scaler";
  if (!["caller", "scaler", "both", "optimizer"].includes(reporter) || from && reporter !== "optimizer" ||
      applied && ["scaler", "both"].includes(reporter)) return unknown;
  if (!part) return { application: update.step_skipped_not_read ? "unknown" : "skipped", reporter };
  const { skipped, of } = part;
  if (reporter === "caller" || typeof skipped !== "number" || typeof of !== "number" ||
      !Number.isSafeInteger(skipped) || !Number.isSafeInteger(of) || skipped <= 0 || skipped >= of) {
    return { ...unknown, reporter };
  }
  return update.step_skipped_not_read ? { ...unknown, reporter, of } : { application: "partial", reporter, skipped, of };
}

/** @param {unknown} value @returns {value is Count} */
function clipIndex(value) {
  return typeof value === "number" ? Number.isSafeInteger(value) && value >= 0 :
    typeof value === "string" && /^[1-9]\d{15,18}$/.test(value) &&
      BigInt(value) > Number.MAX_SAFE_INTEGER && BigInt(value) <= 9223372036854775807n;
}

// The projection permits wide parameter slots, but optimizer and group are 31-bit indices.
/** @param {import("../../../types/api").JsonValue} value @returns {value is ClipCall} */
function clipIdentity(value) {
  if (!value || typeof value !== "object" || Array.isArray(value) || !clipIndex(value.ordinal) || value.ordinal === 0) return false;
  for (const index of [value.optimizer, value.group]) {
    if (index !== undefined && (typeof index !== "number" || !Number.isInteger(index) || index < 0 || index >= 2 ** 31)) return false;
  }
  return value.parameters === undefined || Array.isArray(value.parameters) && value.parameters.length <= 64 &&
    value.parameters.every(clipIndex);
}

/** @param {readonly SamplePage[]} pages */
export function investigationEvidence(pages, complete = true) {
  /** @type {CallReading[]} */
  const calls = [];
  /** @type {Count | null} */
  let omitted = 0;
  let aggregate = null, skip, empty = false;
  /** @typedef {"partial" | "ambiguous" | "unavailable" | "unreadable" | null} Gap */
  /** @type {Gap} */
  let deviceGap = complete ? null : "partial";
  /** @type {Gap} */
  let clipGap = deviceGap;
  for (const { descriptor, items, complete: read, status, next_page_token: next } of pages) {
    const { family, name } = descriptor;
    // A refused descriptor can span steps on which it has no occurrence.
    const gap = status === "ambiguous" ? "ambiguous" : next ? "partial" :
      !items.length && descriptor.status === "available" && !descriptor.reason && read === false && status !== "no_sample" ? "unavailable" : null;
    if (family === "column" && (items.length || gap)) {
      if (name === "system_json") deviceGap = "unreadable";
      if (name === "extra_json") clipGap = "unreadable";
    }
    if (gap && family === "system") deviceGap = gap;
    if (gap && family === "clipping") clipGap = gap;
    for (const item of items) {
      if (descriptor.family === "training" && item.status === "available") {
        if (descriptor.name === "clip_grad_norm") aggregate = item.value;
        if (descriptor.name === "step_skipped") skip = item;
      }
      if (descriptor.family !== "clipping") continue;
      if (item.omitted == null) omitted = null;
      else if (omitted !== null) omitted = item.omitted;
      if (descriptor.reason || item.omitted !== 0) complete = false;
      if (descriptor.name === "no_call" && descriptor.version === 1 && item.status === "available" && item.value === true) {
        empty = true;
        continue;
      }
      if (descriptor.version !== 1 || item.status !== "available" ||
          item.ordinal == null || !clipIdentity(item.value) || item.ordinal !== String(item.value.ordinal)) {
        complete = false;
        continue;
      }
      calls.push(clippingCall(item.value, item.factor_inputs_invalid ?? item.projection_omitted));
    }
  }
  if (clipGap) complete = false;
  if (clipGap === "unreadable") {
    calls.length = 0;
    skip = null;
  }
  calls.sort((a, b) => a.ordinal === b.ordinal ? 0 : BigInt(a.ordinal) < BigInt(b.ordinal) ? -1 : 1);
  if (calls.some((c, i) => c.ordinal !== i + 1)) complete = false;
  if (calls.some((c, i) => i && c.ordinal === calls[i - 1].ordinal)) {
    complete = false;
    calls.length = 0;
  }
  const known = calls.filter((c) => c.factor !== null).length;
  const reduced = calls.filter((c) => c.factor !== null && c.factor < 1).length;
  /** @type {"reduced"|"one"|"no_call"|"unknown"} */
  const result = reduced ? "reduced" : complete && empty && !calls.length && aggregate == null ? "no_call" :
    complete && !empty && known && known === calls.length ? "one" : "unknown";
  return { ...optimizerOutcome(skip), deviceGap, clipGap, samples: deviceSamples(pages), calls, known, reduced, result, aggregate, omitted, complete };
}

// Never combine two observers just because they attach at the same step.
/** @param {readonly SamplePage[]} pages */
export function deviceSamples(pages) {
  /** @type {Map<string, DeviceSample>} */
  const samples = new Map();
  for (const { descriptor: d, items } of pages) {
    if (d.family !== "system") continue;
    for (const item of items) {
      const { step, observed_at: observed, sample_ref: ref, step_ts: ts, window } = item;
      const clock = d.clock === "unix_seconds" && observed != null && Number.isFinite(observed);
      const key = JSON.stringify([d.rank, d.entity, d.clock, item.attempt, step, observed, ts, ref, window, ref ? null : d.name]);
      const age = clock && ts != null && Number.isFinite(ts) ? ts - observed : null;
      /** @type {DeviceSample} */
      const sample = samples.get(key) ?? { step, observed, age, stale: age != null && age >= 2, window, rank: d.rank };
      const value = item.status !== "available" ? item.reason ?? item.status :
        d.source === "nvml" && d.version === 1 && d.population === "shared" && d.units === "%" && clock &&
          d.entity && ref && Number.isInteger(item.value) && valid(item.value) && item.value <= 100 ? item.value : "unknown";
      const field = /** @type {ActivityField} */ (d.name);
      sample[field] = Object.hasOwn(sample, field) && sample[field] !== value ? "conflict" : value;
      samples.set(key, sample);
    }
  }
  return [...samples.values()];
}

/** @param {Incident} incident */
export function spikeOccurrences(incident) {
  if (incident.kind !== "grad_spike" || !Number.isSafeInteger(incident.rank)) return [];
  const steps = Array.isArray(incident.spike_steps) ? incident.spike_steps : [];
  return [...new Set([incident.step, ...steps].filter((n) => typeof n === "number" && Number.isSafeInteger(n) && n >= 0 && Number.isSafeInteger(n + 1)))].map(String);
}

/** @typedef {ReturnType<typeof import("./selection.js").storedTip>} StoredTip */
/** @typedef {{rank?:JoinedRank, stored?:StoredTip, report:Report & {run_id:string}}} SpikeProof */

// Missing status cannot make the report current. The rank's stored tip can still prove a manual read.
/** @param {JoinedRank | undefined} rank @param {StoredTip} [stored] */
export function canInspectSpike(rank, stored) {
  return hasCurrentReport(rank) || !!(stored && rank?.attempt === null && rank.last_step === null &&
    rank.report?.attempt === stored.attempt && rank.report.last_step === stored.step && !partsChanged(rank));
}

/**
 * Recheck both a retained finding and a removal against the rank report.
 * @param {string} run @param {string|null} key @param {Incident | undefined} incident
 * @param {SpikeProof} proof
 * @returns {"valid" | "unavailable" | "obsolete"}
 */
export function spikeReport(run, key, incident, { rank, stored, report }) {
  const summary = rank?.report;
  if (!key || !rank || !summary || !report || report.rank !== rank.rank || report.run_id !== run) return "unavailable";
  if ([report.history_changed, report.behind].some((mark) => mark !== undefined && typeof mark !== "boolean")) return "unavailable";
  if (report.history_changed || report.behind && !summary.behind) return "obsolete";
  for (const field of /** @type {const} */ (["attempt", "last_step", "training_parts", "rebuilds", "steps"])) {
    const expected = summary[field], actual = report[field];
    if (Number.isSafeInteger(expected) && Number.isSafeInteger(actual) && expected !== actual) return "obsolete";
  }
  if (!canInspectSpike(rank, stored) || !reportMatches(report, summary, rank.rank, stored?.step ?? rank.last_step) ||
      !Array.isArray(report.incidents)) return "unavailable";
  const found = report.incidents.find((i) => incidentKey({ rank: report.rank, ...i }) === key);
  if (!incident || !found) return incident || found ? "obsolete" : "valid";
  const group = spikeOccurrences({ rank: report.rank, ...found });
  const shown = spikeOccurrences(incident);
  return shown.length === group.length && shown.every((step, i) => step === group[i]) ? "valid" : "obsolete";
}

/**
 * The report groups steps, but only its lead names an attempt.
 * @param {InspectionPoint} point
 * @param {RowsPage} page
 * @param {number} at
 * @param {SpikeProof & {incident:Incident}} proof
 * @returns {{state:"valid", point:InspectionPoint} | {state:"unavailable"|"obsolete"}}
 */
export function occurrenceReading(point, page, at, proof) {
  const { rank, incident, stored } = proof;
  const state = spikeReport(point.run, incidentKey(incident), incident, proof);
  if (state !== "valid") return { state };
  const row = trainingRow(page, point);
  if (!row || !rank || rank.rank !== point.rank || !spikeOccurrences(incident).includes(point.sample.step) ||
      page.stored_through?.attempt !== (stored?.attempt ?? rank.attempt) ||
      page.stored_through?.step !== (stored?.step ?? rank.last_step)) return { state: "unavailable" };
  return { state, point: { ...point, sample: { ...point.sample, attempt: String(row.attempt) }, status: "available", at } };
}

/** @param {InspectionPoint | null | undefined} point */
export function inspectionStatus(point) {
  if (!point) return "idle";
  const historical = point.history === "historical" &&
    (point.id && point.generation || !point.id && point.basis && point.status === "available");
  if (point.stale || point.basis?.changed || point.displaced && !historical) return "previous";
  if (point.pending) return "pending";
  if (point.sample.attempt == null || point.at == null) return "unavailable";
  return "ready";
}

/** @param {DeviceSample} sample */
function deviceReading(sample) {
  if (sample.activity || sample.nvml) return { note: "Device activity · " + (sample.activity ?? sample.nvml) };
  /** @param {string | number | undefined} n */
  const percent = (n) => typeof n === "number" ? n + "%" : n ?? null;
  const age = sample.age == null ? "Age unknown" : sample.age < 0 ?
    "Observed " + (-sample.age).toFixed(2) + " s after step time" :
    (sample.stale ? "Stale · " : "") + sample.age.toFixed(2) + " s old at step time";
  const context = ["Shared device", "NVML", "Observer rank " + sample.rank, "Attached at step " + sample.step,
    sample.observed != null && "Observed at Unix time " + sample.observed + " s", age, "Driver window unknown"];
  return {
    busy: percent(sample.gpu_busy_pct), memory: percent(sample.memory_activity_pct),
    note: context.filter(Boolean).join(" · "),
  };
}

/** @param {ReturnType<typeof investigationEvidence> & {systemDisabled?:boolean}} evidence */
export function investigationDisplay(evidence) {
  const { calls, known, reduced, result, complete, aggregate, omitted, application, skipped, of, reporter } = evidence;
  const outcome = application === "partial" ? "Partly skipped · " + skipped + " of " + of + " optimizers skipped" :
    { applied: "Applied", skipped: "Skipped", unknown: "Unknown" }[application];
  const summary = { reduced: "Factor reduced", one: "All factors one", no_call: "No clipping calls", unknown: "Reduction unknown" }[result];
  const gap = evidence.clipGap ? "Call evidence " + evidence.clipGap :
    !complete && (omitted ? omitted + " calls omitted" : "Incomplete evidence");
  const unavailable = evidence.systemDisabled ? "The run manifest lists system sampling as disabled." :
    "No device activity recorded for this update.";
  const rows = calls.map((c) => {
    const identity = ["Call " + c.ordinal, c.optimizer != null && "Optimizer " + c.optimizer, c.group != null && "Group " + c.group,
      c.optimizer == null && c.group == null && c.parameters?.length && "Parameter slots " + c.parameters.join(", ")];
    const order = c.algorithm === "norm" && c.norm_type != null ? "L" + c.norm_type : c.algorithm;
    const unscale = c.unscale && { before: "before unscale", after: "after unscale", not_scaled: "unscaled input" }[c.unscale];
    const source = [c.source, c.source_version, order, c.dtype, c.scope === "whole" ? "job" : c.scope, unscale];
    const changed = c.changed === null ? "Unknown" : (c.changed ? "Changed" : "Unchanged") + " · " + c.comparison;
    return { identity: identity.filter(Boolean).join(" · "), source: source.filter(Boolean).join(" · "),
      outcome: c.outcome?.replaceAll("_", " ") ?? "Unknown", norm: c.norm ?? "Unknown",
      limit: c.limit ?? "Unknown", threshold: c.threshold ?? "Unknown", factor: c.factor ?? "Unknown",
      origin: c.origin ?? c.reason?.replaceAll("_", " "), changed };
  });
  return { rows, unavailable: evidence.deviceGap ? "Device evidence " + evidence.deviceGap : unavailable,
    deviceGap: evidence.deviceGap, noCall: result === "no_call", samples: evidence.samples.map(deviceReading),
    optimizer: [outcome, reporter, application === "unknown" && of && "Reported set of " + of + " optimizers"].filter(Boolean).join(" · "),
    summary: [summary, known > 1 && reduced + " of " + known + " known factors below one",
      calls.length > known && "Unknown factors " + (calls.length - known),
      aggregate != null && "Aggregate norm " + aggregate, gap].filter(Boolean).join(" · ") };
}

/** @typedef {{first:number|null, last:number|null}} Extent */

/**
 * A run without status borrows the lowest rank's tip for listing progress only.
 * @param {Pick<import("../../../types/app").RunData, "first" | "last" | "status" | "statusMissing">} data
 * @param {StoredTip} stored
 * @returns {Extent | null}
 */
export function incidentExtent(data, stored) {
  if (data.statusMissing) return stored && { first: stored.first, last: stored.step };
  return data.status ? { first: data.first, last: data.last } : null;
}

/** @param {StepRange | null} extent @param {Zoom} zoom */
export function retainedZoom(extent, zoom) {
  return zoom && extent && zoom.from >= extent.first && zoom.to <= extent.last ? zoom : null;
}

/** @overload @param {Extent} extent @returns {extent is StepRange} */
/** @overload @param {Extent} extent @param {SeriesPoint[]} points @returns {points is ChartPoint[]} */
/** @param {Extent} extent @param {SeriesPoint[]} [points] */
export function preciseExtent({ first, last }, points = []) {
  /** @param {unknown} step */
  const centered = (step) => typeof step === "number" && Number.isSafeInteger(step) && Math.abs(step) < 2 ** 52;
  return centered(first) && centered(last) && points.every(([step]) => centered(step));
}
