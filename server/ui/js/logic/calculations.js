/** @import { Calculation, CalculationPage } from "../../../types/calculations" */
import { count, object } from "./training-inputs.js";

/** @param {unknown} value */
const decimal = value => typeof value === "string" && count(value);

/** @param {unknown} value */
const amount = value => typeof value === "string" && /^(0|[1-9][0-9]{0,38})$/.test(value);

/** @param {unknown} value */
const rank = value => typeof value === "number" && count(value) && value < 100000;

/** @param {unknown} value */
const optional = value => value === null || Number.isFinite(value);

/** @param {unknown} value */
function summary(value) {
  if (!object(value) || (value.scope !== "job" && value.scope !== "rank") || !Array.isArray(value.attempts) ||
      !value.attempts.every(a => object(a) && rank(a.rank) && decimal(a.attempt)) ||
      !Array.isArray(value.rates) || !Array.isArray(value.spread) || !object(value.if_pauses_confirmed)) return false;
  const { timing, untimed_counts, if_pauses_confirmed: active } = value;
  if (!(value.world_size === null || typeof value.world_size === "number" && count(value.world_size) && value.world_size > 0) ||
      typeof value.count !== "number" || !count(value.count) || value.count > 100 ||
      ![value.elapsed_ns, value.between_ns, active.active_ns, active.paused_ns].every(n => n === null || amount(n)) ||
      untimed_counts != null && (!object(untimed_counts) || !Object.values(untimed_counts).every(amount))) return false;
  return value.rates.every(r => object(r) && typeof r.unit === "string" && (r.total === null || amount(r.total)) &&
    optional(r.elapsed_per_second) && optional(r.active_per_second_if_confirmed)) &&
    value.spread.every(s => object(s) && decimal(s.step) && Array.isArray(s.ranks) && s.ranks.every(rank) &&
      optional(s.min_ms) && optional(s.max_ms) && optional(s.percent)) &&
    (timing === null || object(timing) && (timing.source === "span" || timing.source === "step_time") &&
      count(timing.count) && Number.isFinite(timing.p50_ms) && Number.isFinite(timing.p95_ms));
}

const modelTypes = {
  model: ["layer", "parameter", "optimizer_parameter"],
  probes: ["map", "attention", "head", "histogram", "distribution", "residual", "normalization"],
  experts: ["expert_column", "expert_window", "pooled_column", "pooled_window"],
  replicas: ["rank_progress", "replica_comparison"],
};

/** @param {Calculation} family @param {unknown} item */
function accepts(family, item) {
  if (!object(item) || item.kind !== "derived" || !rank(item.rank) || !decimal(item.attempt) || !decimal(item.step) ||
      (item.status !== "available" && item.status !== "partial" && item.status !== "unavailable") ||
      (item.reason !== null && typeof item.reason !== "string")) return false;
  if (item.type === "gap") return item.status === "unavailable" && item.value === null;
  if (family === "model" || family === "probes" || family === "experts" || family === "replicas") {
    if (!Array.isArray(item.inputs) || !item.inputs.length || !item.inputs.every(ref => object(ref) &&
        typeof ref.id === "string" && /^[0-9a-f]{64}$/.test(ref.id) && rank(ref.rank) && decimal(ref.attempt) &&
        decimal(ref.step) && (ref.ordinal === null || decimal(ref.ordinal)) && (ref.seq === null || decimal(ref.seq)))) return false;
    if (item.status === "unavailable" && item.value === null) return true;
    return typeof item.type === "string" && modelTypes[family].includes(item.type) && object(item.value);
  }
  if (!object(item.value)) return false;
  const { type, value } = item;
  if (family === "optimizer") return type === "optimizer" && validOutcome(value);
  if (family === "work_rates") {
    if (type === "work_rates") return summary(value);
    return type === "work_step" && decimal(value.start_ns) && decimal(value.end_ns) && object(value.counts) &&
      Object.values(value.counts).every(v => v === null || amount(v));
  }
  if (family === "batches") return type === "batch_total" && count(value.group) && count(value.microbatches) &&
    optional(value.supervised_percent) && (value.observed == null || object(value.observed) &&
      Object.values(value.observed).every(v => object(v) && amount(v.total) && count(v.count) && Number(v.count) > 0 &&
        Number(v.count) < Number(value.microbatches))) && ["slots","padding","non_padding","eligible","supervised","rows","examples",
      "min_supervised","max_supervised"].every(k => value[k] === null || amount(value[k]));
  if (item.rank !== value.rank || item.attempt !== value.attempt) return false;
  if (family === "device") return type === "device" && item.step === value.step && object(value.values) &&
    Object.values(value.values).every(optional) && object(value.reasons) && typeof value.stale === "boolean" &&
    Object.values(value.reasons).every(v => typeof v === "string") && (value.status === null || typeof value.status === "string") &&
    [value.flags, value.xid].every(v => v === null || Array.isArray(v) && v.every(s => typeof s === "string")) &&
    [value.age, value.observed, value.start].every(optional) &&
    (value.group === "allocator" ? value.source === "cuda" && value.scope === "process" :
      (value.group === "activity" || value.group === "health" || value.group === "counters") &&
      value.source === "nvml" && value.scope === "shared");
  if (!Array.isArray(value.attachments) || !value.attachments.length || !value.attachments.every(decimal)) return false;
  if (family === "host") return value.attachments.includes(item.step) && (type === "duration" ?
    value.step === item.step && Number.isFinite(value.ms) && (value.name === "step_time" || value.name === "data_wait") :
    type === "sample" && decimal(value.host) && decimal(value.observed_ns) && (value.origin === "linux" || value.origin === "supplied") &&
    (value.name === "host_cpu" || value.name === "process" || value.name === "device_io" || value.name === "filesystem"));
  if (type === "loader") return value.attachments.includes(item.step) && decimal(value.operation) && optional(value.worker_ms);
  const active = value.if_pauses_confirmed;
  return type === "span" && decimal(value.process) && typeof value.phase === "string" &&
    optional(value.elapsed_ms) && optional(value.covered_ms) &&
    (active == null || object(active) && (active.status === "available" || active.status === "partial" || active.status === "unavailable") &&
      optional(active.active_ms) && optional(active.wait_ms) && optional(active.wait_percent)) &&
    (value.start_ns === null || decimal(value.start_ns)) && (value.end_ns === null || decimal(value.end_ns)) &&
    (value.observed_step == null ? value.attachments.includes(item.step) : value.observed_step === item.step);
}

/** @param {unknown} page @param {Calculation} family @param {string} generation
 * @param {{rank?:string,attempt?:string}} [scope]
 * @returns {page is CalculationPage} */
export function calculationMatches(page, family, generation, scope) {
  if (!object(page) || page.generation !== generation || page.calculation !== family || page.history !== (scope?.attempt ? "historical" : "resolved") ||
      page.rank !== (scope?.rank == null ? null : Number(scope.rank)) || page.attempt !== (scope?.attempt ?? null) || typeof page.complete !== "boolean" ||
      (page.reason !== null && typeof page.reason !== "string") || !Array.isArray(page.missing_ranges) ||
      !page.missing_ranges.every(r => object(r) && typeof r.reason === "string") ||
      !count(page.missing_omitted) || !Array.isArray(page.items) ||
      page.items.length > 256 || !page.items.every(item => accepts(family, item) &&
        (scope?.rank == null || item.rank === Number(scope.rank)) && (!scope?.attempt || item.attempt === scope.attempt))) return false;
  const next = page.next_page_token;
  if (next !== null && (typeof next !== "string" || !/^[!-~]{1,256}$/.test(next) || page.complete)) return false;
  if (page.status === "scanning") return !!next && !page.items.length;
  return page.status === "available" || page.status === "no_sample" || page.status === "unavailable";
}

/** @param {CalculationPage} page @param {string} label */
function calculationGaps(page, label) {
  const gaps = new Set();
  if (page.next_page_token) gaps.add(label + " · More observations available");
  if (page.missing_omitted) gaps.add(label + " · " + page.missing_omitted + " missing ranges omitted");
  for (const range of page.missing_ranges) {
    const owner = range.rank == null ? "Run" : "Rank " + range.rank + (range.attempt ? " · Attempt " + range.attempt : "");
    const limits = range.first == null ? "" : " " + range.first + "–" + range.last;
    gaps.add(owner + " · " + range.domain + limits + " · " + range.reason.replaceAll("_", " "));
  }
  if (page.status === "unavailable" || page.status !== "no_sample" && page.reason || !page.complete && !gaps.size &&
      !page.items.some(item => item.status !== "available")) {
    gaps.add(label + " · " + (page.reason ?? "partial history").replaceAll("_", " "));
  }
  for (const item of page.items) {
    // Expected field-level limits are already labelled in the exact tables.
    if (item.status === "partial" && (item.type === "sample" && Object.entries(item.value).some(
      ([name, reason]) => (name === "reason" || name.endsWith("_reason")) && item.reason === reason) ||
        item.type === "span" && item.reason === "unknown_pauses" ||
        item.type === "device" && item.reason === item.value.status)) continue;
    if (item.status !== "available")
      gaps.add(label + " · Rank " + item.rank + " · Attempt " + item.attempt + " · " + (item.reason ?? item.status).replaceAll("_", " "));
  }
  return [...gaps];
}

/** @param {import("../../../types/calculations").HostCalculations} pages @param {boolean} confirmed
 * @returns {import("../../../types/host").HostEvidence} */
export function calculatedHost({ host, phases }, confirmed) {
  /** @type {import("../../../types/host").HostEvidence} */
  const data = { training: [], spans: [], batches: [], samples: [], canConfirm: false,
    gaps: [...new Set([...calculationGaps(host, "Host"), ...calculationGaps(phases, "Phases")])] };
  for (const item of host.items) {
    if (item.type === "duration") data.training.push(item.value);
    if (item.type === "sample") data.samples.push(item.value);
  }
  data.training.sort((a,b) => a.rank - b.rank || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  for (const item of phases.items) {
    if (item.type === "loader") data.batches.push(item.value);
    if (item.type !== "span") continue;
    const { if_pauses_confirmed: conditional, ...span } = item.value;
    if (span.phase === "step") {
      span.active_ms = span.wait_ms = span.wait_percent = null;
      if (conditional && item.status !== "unavailable" && span.reason !== "unreadable") {
        data.canConfirm = true;
        if (confirmed) {
          span.reason = conditional.reason;
          if (conditional.status !== "unavailable") {
            span.active_ms = conditional.active_ms;
            span.wait_ms = conditional.wait_ms;
            span.wait_percent = conditional.wait_percent;
          }
        }
      }
    }
    data.spans.push(span);
  }
  return data;
}

/** @param {import("../../../types/measurements").SamplePage} page */
export function derivedMatches(page) {
  const { family, name } = page.descriptor;
  return page.items.every(({status, ordinal, derived: d}) => {
    if (status !== "available") return true;
    if (!d || typeof d !== "object") return false;
    if ("application" in d) return family === "training" && name === "step_skipped" && validOutcome(d);
    return family === "clipping" && name === "calls" && String(d.ordinal) === ordinal &&
      (d.changed === null || typeof d.changed === "boolean") &&
      (d.threshold === null || ["above","below","equal"].includes(d.threshold)) &&
      (d.factor === null ? typeof d.reason === "string" :
        (d.origin === "observed" || d.origin === "calculated") && Number.isFinite(d.factor) && d.factor >= 0 && d.factor <= 1);
  });
}

/** @param {CalculationPage} page @param {number[]|null} expected @param {boolean} resumed */
export function calculatedDevices(page, expected, resumed) {
  const rows = page.items.flatMap(item => item.type === "device" ? [item.value] : []);
  const gaps = calculationGaps(page, "Device");
  const ranks = new Set(rows.map(row => row.rank));
  const complete = !resumed && !gaps.length && !!expected?.every(rank => ranks.has(rank));
  const readings = rows.map(row => {
    if (complete || row.group !== "counters" || row.start == null) return row;
    const values = {...row.values}, reasons = {...row.reasons};
    for (const field of Object.keys(values)) {
      if (field === "memory_clock_mhz" || values[field] == null) continue;
      values[field] = null;
      reasons[field] = "partial";
    }
    return {...row, values, reasons, start: null};
  });
  return { readings, complete, gaps };
}

/** @param {CalculationPage} page */
export function calculatedBatches(page) {
  /** @type {Map<string, import("../../../types/calculations").BatchTotal | null>} */
  const totals = new Map();
  if (page.status === "available") for (const item of page.items) {
    if (item.type !== "batch_total") continue;
    const id = [item.rank, item.attempt, item.step, item.value.group].join("/");
    totals.set(id, totals.has(id) || item.status === "unavailable" ? null : item.value);
  }
  return totals;
}

/** @param {Record<string, unknown>} d */
function validOutcome(d) {
  return (d.application === "applied" || d.application === "skipped" || d.application === "partial" || d.application === "unknown") &&
    (d.reporter == null || d.reporter === "optimizer" || d.reporter === "caller" || d.reporter === "scaler" || d.reporter === "both") &&
    (d.application !== "partial" || typeof d.skipped === "number" && typeof d.of === "number" &&
      count(d.skipped) && count(d.of) && d.skipped > 0 && d.skipped < d.of);
}

/** @param {CalculationPage} page @returns {import("../../../types/calculations").OptimizerOutcomes} */
export function calculatedOutcomes(page) {
  /** @type {import("../../../types/calculations").OptimizerOutcomes} */
  const decisions = new Map();
  if (page.status === "available") for (const item of page.items) {
    const key = [item.rank, item.attempt, item.step].join("/");
    decisions.set(key, item.type === "optimizer" && !decisions.has(key) && item.status !== "unavailable"
      ? item.value : {application:"unknown"});
  }
  return decisions;
}
