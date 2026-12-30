/** @import { Descriptor, RecordDescriptor, SamplePage, MeasurementGap } from "../../../types/measurements.js" */
/** @import { HostEvidence, HostScope, HostSpan, LoaderBatch } from "../../../types/host.js" */
/** @typedef {{span:HostSpan, steps:Set<string>}} Operation */
/** @import { Fields } from "../../../types/training.js" */
import { hostSample } from "./host-samples.js";
import { count, object, requireFact, validate } from "./training-inputs.js";

/** @param {RecordDescriptor} d */
function hostSource(d) {
  const unnamed = d.kind === "omission" && d.source === "record";
  return (d.source === "phases" || unnamed) && (d.name === "phase" || d.name === "loader") ||
    (d.source === "host" || unnamed) && ["host_cpu","device_io","process","filesystem"].includes(d.name ?? "") ||
    d.source === "record" && d.name === "measurements" && d.status !== "available";
}

/** @param {Descriptor} d @returns {d is RecordDescriptor} */
export function hostDescriptor(d) {
  return d.reader === "record" && d.attachment === "training" && (
    d.family === "training" && (d.name === "step_time" || d.name === "data_wait") ||
    d.family === "measurement" && (hostSource(d) || d.kind === "omission") ||
    d.family === "column" && d.name === "extra_json" && d.status !== "available");
}

/** @param {RecordDescriptor} d */
function plainEntry(d) {
  return d.version === 1 && !d.label_omitted && d.entity == null && d.dimensions == null &&
    d.units == null && d.population == null && d.reduction == null && d.cadence == null;
}

/** @param {unknown} reason */
function why(reason) {
  return typeof reason === "string" && ["unavailable","unreadable","invalid","pending","inapplicable","disabled",
    "denied","stale","unsupported","array_limit","call_limit","bin_limit","byte_limit","buffer_limit","unsafe_name",
    "invalid_step","unsupported_version","omitted","limit","ambiguous","refused","awaiting_sample","no_sample"]
    .includes(reason) ? reason.replaceAll("_"," ") : "unreadable";
}

/** Only the named phase reader may narrow a refusal to one process.
 * @param {RecordDescriptor} d @param {import("../../../types/measurements.js").Measurement} [item] */
function affectedClock(d, item) {
  if (d.name !== "phase" || d.source !== "phases" || !plainEntry(d)) return "*";
  if (!item) return count(d.process) ? String(d.process) : "*";
  const f = item.value;
  return item.metadata === undefined && object(f) && Object.keys(f).length <= 10 && f.rank === d.rank && count(f.process) &&
    (d.process == null || d.process === f.process) ? String(f.process) : "*";
}

/** @param {number} rank @param {string} attempt */
const observer = (rank,attempt) => "Rank " + rank + " · Attempt " + attempt;

/** @param {RecordDescriptor[]} descriptors @param {SamplePage[]} pages @param {string} generation
 * @param {boolean} complete @param {boolean} [pausesKnown] @param {MeasurementGap[]} [catalogGaps] @returns {HostEvidence} */
export function hostEvidence(descriptors, pages, generation, complete, pausesKnown = false, catalogGaps = []) {
  /** @type {HostEvidence} */
  const result = { training: [], spans: [], batches: [], samples: [], gaps: [], canConfirm: false };
  /** @type {Map<string,Operation>} */
  const spans = new Map();
  /** @type {Map<string,LoaderBatch>} */
  const draws = new Map();
  const aliases = new Map();
  /** @type {Set<string>} */
  const gaps = new Set();
  const missing = new Set();
  const finished = new Set();
  /** @type {Map<string,{message:string, total:bigint, withheld:boolean}>} */
  const refusals = new Map();
  /** @param {RecordDescriptor} d @param {string} reason @param {string} [clock] @param {bigint|null} [records] */
  function gap(d, reason, clock = affectedClock(d), records) {
    const source = d.source === "host" || d.source === "phases" ? d.source : "record";
    const name = ["step_time","data_wait","phase","loader","process","host_cpu","filesystem","device_io","extra_json"]
      .find(key => key === d.name) ?? "measurements";
    const timing = d.family === "column" || d.family === "measurement" && (d.name === "measurements" || d.name === "phase");
    const where = timing && clock !== "*" ? " · Clock " + clock : "";
    const label = source + " · " + (name === "phase" ? "operation" : name.replaceAll("_"," "));
    const prefix = observer(d.rank, d.attempt) + where + " · " + label;
    if (records == null) gaps.add(prefix + " · " + reason + (records === null ? " · record count unknown" : ""));
    else {
      const key = JSON.stringify([d.rank,d.attempt,clock,source,name,reason]);
      const total = (refusals.get(key)?.total ?? 0n) + records;
      const withheld = reason === "withheld";
      refusals.set(key, { message: withheld ? prefix : prefix + " · " + reason, total, withheld });
    }
    if (timing) missing.add([d.rank, d.attempt, clock].join("/"));
  }
  /** @param {MeasurementGap[]} ranges */
  function rangeGaps(ranges) {
    for (const g of ranges) {
      const rank = count(g.rank) ? g.rank : "*";
      const attempt = count(g.attempt) ? g.attempt : "*";
      const domain = g.domain === "seq" ? "scalar" : g.domain === "manifest" ? "setup" :
        g.domain === "attempts" ? "attempts" : "training";
      const limits = count(g.first) && count(g.last) ? " " + g.first + "–" + g.last : "";
      const scope = (rank === "*" ? "Run" : "Rank " + rank) + (attempt === "*" ? "" : " · Attempt " + attempt);
      gaps.add(scope + " · " + domain + limits + " · " + why(g.reason));
      if (domain === "training" && !g.indexed_columns || domain === "attempts") missing.add([rank,attempt,"*"].join("/"));
    }
  }
  if (!complete) gaps.add("Partial history");
  rangeGaps(catalogGaps);
  /** @type {Map<string,number>} */
  const projected = new Map();
  const selected = new Map(descriptors.filter(hostDescriptor).map(d => [d.id, d]));
  const accounted = new Set();
  for (const d of selected.values()) {
    const overflow = d.name === "measurements" && d.reason === "omitted";
    if (d.kind === "omission" || overflow) accounted.add(observer(d.rank,d.attempt));
    if (d.kind === "omission" && !hostSource(d)) continue;
    if (d.status !== "available" || !d.complete && !catalogGaps.length) {
      const reason = overflow ? (count(d.omitted) ? d.omitted : "unknown") + " omitted" : why(d.reason ?? d.status);
      gap(d, reason, affectedClock(d), count(d.count) ? BigInt(d.count) : null);
    }
  }
  // The projection repeats the whole attachment's loss on every entry. Prefer
  // the original named omissions and overflow descriptor from the catalog.
  /** @param {RecordDescriptor} d @param {unknown} n @param {string} [step] */
  function omission(d, n, step) {
    const scope = observer(d.rank,d.attempt);
    if (accounted.has(scope) || n === 0 || n === "0") return;
    const where = step != null && count(step) ? " · Step " + step : "";
    gaps.add(scope + where + " · measurements · " + (count(n) ? n : "unknown") + " omitted");
    missing.add([d.rank,d.attempt,"*"].join("/"));
  }
  for (const page of pages) {
    const d = selected.get(page.id);
    if (!d || !Number.isSafeInteger(d.rank) || d.rank < 0 || !count(d.attempt) || page.generation !== generation || page.rank !== d.rank || page.descriptor.id !== d.id ||
        page.descriptor.attempt !== d.attempt || page.descriptor.rank !== d.rank || page.descriptor.name !== d.name ||
        page.descriptor.family !== d.family || page.descriptor.attachment !== d.attachment ||
        page.descriptor.source !== d.source || page.descriptor.kind !== d.kind || page.descriptor.version !== d.version ||
        page.mode !== "rows" || page.history !== "resolved" ||
        page.resolution !== "exact" || page.thinned) {
      if (d) gap(d, "Unmatched history");
      else {
        complete = false;
        gaps.add("Unmatched history");
      }
      continue;
    }
    if (d.source === "phases" && d.kind !== "omission") {
      projected.set(d.id, (projected.get(d.id) ?? 0) + page.items.length);
    }
    if (d.status !== "available") continue;
    if (!page.next_page_token) finished.add(d.id);
    rangeGaps(page.missing_ranges);
    if (page.missing_omitted) {
      complete = false;
      gaps.add(page.missing_omitted + " unlisted ranges");
    }
    if (d.family === "measurement" && (!plainEntry(d) || !plainEntry(page.descriptor))) {
      gap(d, "unreadable", "*");
      continue;
    }
    if (page.projection_omitted) {
      gap(d, "withheld", affectedClock(d), count(page.projection_omitted) ? BigInt(page.projection_omitted) : null);
    }
    if (page.status && page.status !== "available") {
      gap(d, why(page.status));
      continue;
    }
    if (!page.items.some(i => i.omitted !== undefined && i.omitted !== 0 && i.omitted !== "0")) {
      omission(d, page.omitted);
    }
    if (!page.complete && !page.next_page_token && !page.missing_ranges.length && !page.missing_omitted &&
        !page.projection_omitted && (page.omitted === 0 || page.omitted === "0")) gap(d, "Partial read");
    for (const item of page.items) {
      try {
        requireFact(item.status === "available" && count(item.step) &&
          item.attempt === d.attempt && !item.displaced && item.seq == null && !item.projection_omitted);
        if (d.family === "measurement") {
          const value = item.value;
          requireFact(object(value) && count(item.ordinal) && item.metadata === undefined);
          for (const field of /** @type {const} */ (["start_ns","end_ns","at_ns","observed_ns"])) {
            if (item[field] != null) requireFact(String(value[field]) === item[field]);
          }
          for (const [key, expected] of Object.entries(page.descriptor)) {
            if (["phase","process","origin","host_id","device_id","mount_id","mount_slot","process_id"].includes(key)) {
              requireFact(value[key] === expected);
            }
          }
          if (item.omitted !== undefined) omission(d, item.omitted, item.step);
        }
        const scope = { rank: d.rank, attempt: d.attempt, attachments: [item.step] };
        const { name } = d;
        if (d.family === "training") {
          requireFact((name === "step_time" || name === "data_wait") && d.kind === "scalar" && d.units === "s" &&
            d.source === "record" && typeof item.value === "number" && item.value >= 0 && Number.isFinite(item.value * 1000));
          result.training.push({ ...scope, name, step: item.step, ms: item.value * 1000 });
        } else if (d.source === "phases" && name === "phase") {
          requireFact(object(item.value));
          phaseSpan(spans, scope, d, item.value);
        } else if (d.source === "phases" && name === "loader") {
          requireFact(d.kind === "event" && object(item.value));
          loader(draws, scope, item.value);
        } else if (d.source === "host") {
          requireFact(d.kind === "sample" && object(item.value));
          result.samples.push(hostSample(scope, name, item.value, aliases));
        } else requireFact(false);
      } catch {
        gap(d, why(item.reason ?? item.status), affectedClock(d, item), 1n);
      }
    }
  }
  // read_phases bounds the selected input before validation. Refused
  // descriptors may have no projected rows, and one descriptor can span pages.
  /** @type {Map<string,bigint>} */
  const sizes = new Map();
  for (const d of selected.values()) {
    if (d.status === "available" && !finished.has(d.id)) gap(d, "More records needed");
    if (d.source !== "phases" || d.kind === "omission") continue;
    const scope = observer(d.rank,d.attempt);
    const rows = BigInt(projected.get(d.id) ?? 0);
    const total = count(d.count) ? BigInt(d.count) : null;
    if (total == null && !finished.has(d.id)) {
      gaps.add(scope + " · Phase and loader count unknown");
      missing.add([d.rank,d.attempt,"*"].join("/"));
    }
    sizes.set(scope, (sizes.get(scope) ?? 0n) + (total != null && total > rows ? total : rows));
  }
  for (const [scope,size] of sizes) {
    if (size > 4096n) gaps.add(scope + " · " + size + " phase and loader entries · Limit 4096");
  }
  /** @param {HostScope} row */
  const withinLimit = row => (sizes.get(observer(row.rank,row.attempt)) ?? 0n) <= 4096n;
  result.batches = [...draws.values()].filter(withinLimit);
  for (const batch of result.batches) {
    attachments(batch);
    finishBatch(batch);
  }
  for (const { span, steps } of spans.values()) {
    if (!withinLimit(span)) continue;
    result.spans.push(span);
    if (steps.size > 1) conflict(span);
    if (steps.size === 1) span.observed_step = [...steps][0];
    attachments(span);
    if (span.reason === "conflict") continue;
    if (span.start_ns == null || span.end_ns == null) span.reason = "incomplete";
    else if (BigInt(span.end_ns) < BigInt(span.start_ns)) conflict(span);
    else span.elapsed_ms = milliseconds(BigInt(span.end_ns) - BigInt(span.start_ns));
  }
  result.spans.sort((a,b) => a.rank - b.rank || Number(BigInt(a.attempt) - BigInt(b.attempt)) ||
    Number(BigInt(a.process) - BigInt(b.process)) ||
    Number(BigInt(a.start_ns ?? a.end_ns ?? -1) - BigInt(b.start_ns ?? b.end_ns ?? -1)) ||
    Number(b.phase === "step") - Number(a.phase === "step"));
  const clocks = Map.groupBy(result.spans, s => [s.rank,s.attempt,s.process].join("/"));
  for (const [clock, group] of clocks) {
    const others = group.filter(s => s.phase !== "step").map(s => ({
      phase: s.phase, a: s.start_ns == null ? null : BigInt(s.start_ns), b: s.end_ns == null ? null : BigInt(s.end_ns),
    }));
    const {rank,attempt} = group[0];
    const unreadable = !complete || missing.has(clock) || missing.has([rank,attempt,"*"].join("/")) ||
      missing.has([rank,"*","*"].join("/")) || missing.has(["*",attempt,"*"].join("/")) ||
      missing.has(["*","*","*"].join("/"));
    for (const span of group) {
      if (span.phase !== "step" || span.elapsed_ms == null) continue;
      if (unreadable) span.reason = "unreadable";
      else {
        result.canConfirm = true;
        timing(span, others, pausesKnown === true);
      }
    }
  }
  result.gaps = [...gaps];
  for (const {message,total,withheld} of refusals.values()) {
    result.gaps.push(message + " · " + total + (withheld ? " withheld" : total === 1n ? " record" : " records"));
  }
  return result;
}

/** @param {HostScope} row */
function attachments(row) {
  row.attachments = [...new Set(row.attachments)].sort((a,b) => Number(BigInt(a) - BigInt(b)));
}

/** @param {bigint} ns */
const milliseconds = ns => Number(ns) / 1e6;

/** @param {HostSpan} span */
function conflict(span) {
  span.start_ns = span.end_ns = null;
  span.reason = "conflict";
}

/** @param {Map<string,Operation>} spans @param {HostScope} scope @param {RecordDescriptor} d @param {Fields} fields */
function phaseSpan(spans, scope, d, fields) {
  const { phase, ...f } = fields;
  requireFact(typeof phase === "string" && ["step","pause","wait","forward","backward","optimizer",
    "evaluation","save_submit","save_complete"].includes(phase));
  validate(f, "rank process operation", "observed_step batch checkpoint start_ns end_ns");
  const checkpoint = f.checkpoint != null;
  requireFact(f.rank === scope.rank && checkpoint !== (f.batch != null) &&
    (phase === "evaluation" || checkpoint === phase.startsWith("save_")) &&
    (f.start_ns != null || f.end_ns != null) &&
    (f.start_ns != null && f.end_ns != null ? d.kind === "span" && BigInt(String(f.start_ns)) <= BigInt(String(f.end_ns)) : d.kind === "event"));
  const key = [scope.rank, scope.attempt, f.process, phase, f.operation, f.batch, f.checkpoint].join("/");
  let operation = spans.get(key);
  if (!operation) {
    const span = { ...scope, process: String(f.process), phase, operation: String(f.operation),
      batch: checkpoint ? null : String(f.batch), checkpoint: checkpoint ? String(f.checkpoint) : null,
      observed_step: null, start_ns: null, end_ns: null, elapsed_ms: null, active_ms: null,
      wait_ms: null, wait_percent: null, covered_ms: null, reason: null };
    operation = { span, steps: new Set() };
    spans.set(key, operation);
  } else operation.span.attachments.push(...scope.attachments);
  const { span, steps } = operation;
  if (f.observed_step != null) steps.add(String(f.observed_step));
  if (span.reason) return;
  for (const field of /** @type {const} */ (["start_ns","end_ns"])) {
    if (f[field] == null) continue;
    const value = String(f[field]);
    if (span[field] !== null && span[field] !== value) {
      return conflict(span);
    }
    span[field] = value;
  }
}

/** @typedef {[bigint,bigint]} Interval */
/** @param {Interval[]} intervals */
export function union(intervals) {
  let total = 0n, end = 0n;
  for (const [left,right] of intervals.sort(([a],[b]) => Number(a-b))) {
    if (right <= end) continue;
    total += right - (left > end ? left : end);
    end = right;
  }
  return total;
}

/** Clip and combine on one monotonic clock before converting units.
 * @param {HostSpan} step @param {{phase:string, a:bigint|null, b:bigint|null}[]} spans @param {boolean} known */
function timing(step, spans, known) {
  if (step.start_ns == null || step.end_ns == null) return;
  const left = BigInt(step.start_ns), right = BigInt(step.end_ns);
  /** @type {Interval[]} */
  const pauses = [];
  /** @type {Interval[]} */
  const waits = [];
  /** @type {Interval[]} */
  const work = [];
  let incomplete = false;
  for (const {phase, a, b} of spans) {
    if (a != null && a >= right || b != null && (b < left || b === left && a !== left)) continue;
    if (a == null || b == null) {
      if (phase === "pause") known = false;
      if (phase === "wait") incomplete = true;
      continue;
    }
    const group = phase === "pause" ? pauses : phase === "wait" ? waits : work;
    group.push([a < left ? left : a, b > right ? right : b]);
  }
  if (work.length) step.covered_ms = milliseconds(union(work));
  if (!known) { step.reason = "unknown_pauses"; return; }
  const paused = union(pauses), active = right - left - paused;
  step.active_ms = milliseconds(active);
  if (!active) step.reason = "no_active_time";
  else if (incomplete || !waits.length) step.reason = incomplete ? "incomplete" : "missing_wait";
  if (!incomplete && waits.length) {
    const wait = union([...pauses, ...waits]) - paused;
    step.wait_ms = milliseconds(wait);
    if (active) step.wait_percent = Number(wait) / Number(active) * 100;
  }
}

/** @param {Map<string,LoaderBatch>} draws @param {HostScope} scope @param {Fields} fields */
function loader(draws, scope, fields) {
  const { action, purpose, ...f } = fields;
  validate(f, "rank process operation batch origin_pass at_ns", action === "consume" ? "group" : "");
  requireFact(f.rank === scope.rank);
  if (action === "consume") {
    requireFact(typeof purpose === "string" && ["training","warmup","evaluation","probe"].includes(purpose) &&
      (purpose !== "training" || f.group != null));
  } else requireFact((action === "start" || action === "ready" || action === "discard") && purpose === undefined);
  const key = [scope.rank, scope.attempt, f.operation, f.batch, f.origin_pass].join("/");
  let batch = draws.get(key);
  if (!batch) {
    batch = { ...scope, operation: String(f.operation), batch: String(f.batch), origin_pass: String(f.origin_pass),
      worker_process: null, start_ns: null, ready_ns: null, worker_ms: null,
      process: null, action: null, at_ns: null, purpose: null, group: null, reason: null };
    draws.set(key, batch);
  } else batch.attachments.push(...scope.attachments);
  const process = String(f.process), at = String(f.at_ns);
  if (action === "start" || action === "ready") {
    const field = action === "start" ? "start_ns" : "ready_ns";
    if (batch.worker_process != null && batch.worker_process !== process ||
        batch[field] != null && batch[field] !== at) batch.reason = "conflict";
    batch.worker_process = process;
    batch[field] = at;
  } else {
    const group = f.group == null ? null : String(f.group);
    if (batch.action && (batch.action !== action || batch.process !== process || batch.at_ns !== at ||
        batch.purpose !== (purpose ?? null) || batch.group !== group)) batch.reason = "conflict";
    batch.action = action;
    batch.at_ns = at;
    batch.process = process;
    batch.purpose = purpose ?? null;
    batch.group = group;
  }
}

/** @param {LoaderBatch} b */
function finishBatch(b) {
  const { start_ns: a, ready_ns: r, at_ns: end } = b;
  if (b.reason || a != null && r != null && BigInt(a) > BigInt(r) ||
      b.action === "consume" && b.process === b.worker_process &&
      [a,r].some(t => t != null && end != null && BigInt(t) > BigInt(end))) {
    b.reason = "conflict";
    b.worker_process = b.start_ns = b.ready_ns = b.process = b.action = b.at_ns = b.purpose = b.group = null;
    return;
  }
  if (a != null && r != null) b.worker_ms = milliseconds(BigInt(r) - BigInt(a));
  if (b.action == null) b.reason = "incomplete";
  else if (b.worker_ms == null) b.reason = "missing_worker";
}
