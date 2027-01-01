/** @import { ProbeDescriptor, ProbeInput, ProbeCarry, ProbeEvidence, ProbeSample, ProbeFacts, ProbeMetadata, ProbeDimensions, ProbeScope, ProbeSettings, ProbeSummary,
 * ProbeRow, Observation, Decoded, ProbeSelection, ProbeTable, ProbeSeries, ProbeMap, LegacySummary,
 * LayerKey, Distribution, Group, StructuredRow, NumericBranch, Moments } from "../../../types/probes.js" */
/** @import { LocalDocument, LocalTable, LocalNumber } from "../../../types/local" */
/** @import { Descriptor, Measurement, Count } from "../../../types/measurements" */
import { metricEntry, metricLabel, sampleRows } from "./catalog.js";
import { object } from "./training-inputs.js";
import { histogram, histogramHeights } from "./grid.js";
import { isProbeRecord, stepReading } from "./selection.js";
import { attentionScale } from "./local-research.js";

const types = ["float16", "bfloat16", "float32", "float64"];
const stages = ["activation", "gradient_before_clip", "gradient_after_clip", "logits", "supervised_loss",
  "residual", "normalization", "attention", "head"];
const stats = { mean: "Mean", std: "Standard deviation", abs_max: "Absolute maximum", rms: "RMS",
  p01: "p01", p50: "p50", p99: "p99", zeros: "Exact zeros", zero_fraction: "Zero share" };

/** @param {Descriptor} item @returns {item is ProbeDescriptor} */
export function probeDescriptor(item) {
  return item.reader === "record" && item.attachment !== "scalar" && (isProbeRecord(item) ||
    item.status !== "available" && (item.family === "measurement" && (!item.source || item.source === "record") ||
      item.family === "column" && ["probe_json", "extra_json"].includes(item.name ?? "")) ||
    item.family === "probe" && (["head", "attention", "map", "histogram"].includes(item.name ?? "") || item.status !== "available") ||
    item.family === "layer" && ["mean", "std", "abs_max", "zero_frac", "layers"].includes(item.name ?? ""));
}

/** @param {unknown} valid @returns {asserts valid} */
function requireFact(valid) {
  if (!valid) throw new Error("Unreadable probe");
}

/** @param {unknown} v */
const index = (v) => Number.isSafeInteger(v) && /** @type {number} */ (v) >= 0 || typeof v === "string" &&
  /^[1-9]\d{15,18}$/.test(v) && BigInt(v) > Number.MAX_SAFE_INTEGER && BigInt(v) < 2n ** 63n;
/** @param {unknown} v @returns {v is number} */
const count = (v) => Number.isSafeInteger(v) && /** @type {number} */ (v) >= 0;
/** @param {unknown} v @returns {v is Count} */
const real = (v) => Number.isFinite(v) || index(v) || typeof v === "string" && v.startsWith("-") && index(v.slice(1));
/** @typedef {string|number|null|undefined} ProbeCell */
/** @overload @param {ProbeCell} v @returns {string|number} */
/** @overload @param {ProbeCell|LocalNumber} v @returns {string|number|Number} */
/** @param {ProbeCell|LocalNumber} v */
function text(v) {
  return v == null ? "Unavailable" : typeof v === "bigint" ? String(v) : v;
}
/** @param {string} v */
const words = (v) => v.replaceAll("_", " ");

/** @param {ProbeDescriptor} item @param {ProbeMetadata} meta @returns {ProbeSettings} */
function settings(item, meta) {
  const d = /** @type {ProbeDimensions} */ (item.dimensions);
  /** @type {Count[]} */
  const shape = [];
  while (shape.length < 6 && Object.hasOwn(d, "d" + shape.length)) shape.push(d["d" + shape.length]);
  const size = shape.reduce((n, v) => n * BigInt(v), 1n);
  requireFact(shape.every(index) && size < 2n ** 63n && Object.keys(d).length === shape.length + 9 &&
    (shape.length ? count(d.axis) && d.axis < shape.length : d.axis === -1));
  const dtype = types[d.dtype], device = ["cpu", "cuda", "mps"][d.device], mode = ["eval", "train"][d.mode];
  requireFact([d.dtype, d.mode, d.device, d.mapping, d.reader, d.reader_version, d.sampling, meta.fingerprint, meta.mask_id].every(index)
    && dtype && device && mode && item.reduction !== null && types.includes(item.reduction) && Number(d.reader_version) > 0 && [0, 1].includes(d.replay)
    && (d.reader || d.reader_version === 1 && d.replay === 1 && !d.device && !d.sampling && item.reduction === "float64"));
  /** @type {ProbeSettings} */
  const config = { ...d, shape, dtype, device, mode, reduction: item.reduction,
    fingerprint: meta.fingerprint, mask_id: meta.mask_id };
  if (Object.hasOwn(meta, "cohort")) {
    requireFact(index(meta.cohort));
    config.cohort = meta.cohort;
  }
  return config;
}

/** @param {ProbeDescriptor} item @param {ProbeSample<Distribution>} row @param {ProbeSettings} config */
function distribution(item, row, config) {
  const { sampled, masked, zeros, mask_digest, ...moments } = row.metadata;
  const d = row.value, plot = histogram(row);
  requireFact(plot && item.kind === "distribution" && ["value", "exponent"].includes(item.units ?? "") &&
    count(sampled) && count(masked) && count(zeros) && [d.finite, d.nan, d.posinf, d.neginf].every(count));
  const budget = shapeSize(config.shape);
  requireFact(sampled <= budget && masked <= sampled);
  if (!config.reader) {
    requireFact(index(mask_digest) && sampled === budget);
    config.mask_digest = mask_digest;
  }
  config.exponent = item.units === "exponent";
  const finite = d.finite + (config.exponent ? zeros : 0);
  requireFact(zeros <= finite && finite + d.nan + d.posinf + d.neginf === sampled - masked);
  /** @type {ProbeSummary} */
  const summary = { sampled, masked, zeros, zero_fraction: row.calculated === undefined ?
    finite ? zeros / finite : null : fraction(row.calculated?.zero_fraction), distribution: d };
  for (const k of ["mean", "std", "rms", "abs_max", "p01", "p50", "p99"]) if (k in moments) summary[k] = moments[k];
  checkMoments(/** @type {Moments} */ ({ ...summary, finite }), config, config.dtype, d);
  if (finite && !config.exponent && summary.p01 === undefined) {
    const mass = [d.underflow, ...d.counts, d.overflow];
    const intervals = ["Below " + d.edges[0], ...plot.bins.map(([range]) => range), "Above " + d.edges.at(-1)];
    for (const p of [1, 50, 99]) {
      let toGo = Math.ceil(p * finite / 100);
      summary["p" + String(p).padStart(2, "0")] = intervals[mass.findIndex((n) => (toGo -= n) <= 0)];
    }
  }
  return { summary, support: [sampled, masked], histogram: { ...plot, sample: row } };
}

/** @param {unknown} value */
const fraction = value => typeof value === "number" && Number.isFinite(value) ? value : null;

/** @param {ProbeFacts} a @param {ProbeSettings} d @param {Measurement["calculated"]} calculated */
function headSummary(a, d, calculated) {
  const total = a.positions + a.overflow_positions + a.nonfinite_positions;
  requireFact([a.positions, a.nonfinite_positions, a.overflow_positions, a.reference].every(count) &&
    index(a.calls) && a.calls > 0 && index(a.vocab) && a.vocab === d.shape.at(-1) && a.vocab > 0 &&
    total <= shapeSize(d.shape.slice(0, -1)) && (a.reference === 3 && d.dtype !== "float64" ||
      a.reference === 2 && ["float16", "bfloat16"].includes(d.dtype)));
  d.reference = types[a.reference];
  /** @type {ProbeSummary} */
  const summary = { ...a };
  const values = ["norm", "mean", "log_z", "gap", "reference_rms"];
  requireFact(values.every((k) => a.positions ? real(a[k]) : !(k in a)));
  if (a.positions) {
    requireFact(Math.min(a.norm, a.gap, a.reference_rms) >= 0);
    summary.gap_relative = calculated === undefined ? ratio(a.gap, a.reference_rms) : fraction(calculated?.gap_relative);
  }
  return { summary, support: [a.calls, total] };
}

const counts = { finite: "Finite", nan: "NaN", posinf: "+∞", neginf: "−∞" };

/** @param {ProbeDescriptor} item @param {ProbeSample<ProbeFacts[]>} row @param {ProbeSettings} d */
function paired(item, row, d) {
  const { sampled, masked, input_dtype, epsilon, mask_digest } = row.metadata;
  requireFact(row.value.length === 2 && item.kind === "calls" && count(sampled) && count(masked));
  const n = sampled - masked;
  requireFact(sampled <= shapeSize(d.shape) && n >= 0 && count(input_dtype) && types[input_dtype]);
  d.input_dtype = types[input_dtype];
  if (!d.reader) {
    requireFact(sampled === shapeSize(d.shape) && index(mask_digest));
    d.mask_digest = mask_digest;
  }
  const [input, output] = row.value.map((s, i) => {
    requireFact(Object.values(s).every(real) && Object.keys(counts).every((key) => count(s[key])) &&
      s.finite + s.nan + s.posinf + s.neginf === n && count(s.zeros) && s.zeros <= s.finite);
    if (s.finite) requireFact(["mean", "std", "rms", "abs_max"].every((k) => real(s[k])) && Math.min(s.std, s.rms, s.abs_max) >= 0);
    requireFact(Object.keys(s).every((k) => k !== "zero_fraction" && (Object.hasOwn(stats, k) || Object.hasOwn(counts, k))));
    checkMoments(/** @type {Moments} */ (s), d, i ? d.dtype : /** @type {string} */ (d.input_dtype));
    const branch = row.calculated?.[i ? "output" : "input"];
    const zero_fraction = row.calculated === undefined ? s.finite ? s.zeros / s.finite : null :
      object(branch) ? fraction(branch.zero_fraction) : null;
    return /** @type {NumericBranch} */ ({ ...s, zero_fraction });
  });
  /** @type {ProbeSummary} */
  const summary = { sampled, masked, input, output };
  if (item.name === "normalization") {
    requireFact(real(epsilon) && epsilon >= 0);
    d.epsilon = epsilon;
  } else {
    summary.rms_ratio = null;
    if (input.finite === n && output.finite === n && n && input.rms > 0) {
      const tiny = 2 ** [-14, -126, -126, -1022][types.indexOf(d.reduction)];
      if (output.zeros === n) summary.rms_ratio = row.calculated === undefined || row.calculated?.rms_ratio === 0 ? 0 : null;
      else if (output.rms > 0 && (n === 1 || Math.min(input.rms, output.rms) >= tiny)) {
        summary.rms_ratio = row.calculated === undefined ? ratio(output.rms, input.rms) : fraction(row.calculated?.rms_ratio);
      }
    }
  }
  return { summary, support: [sampled, masked] };
}

/** @param {ProbeDescriptor} item @param {ProbeSample} row @param {Observation} result */
function decode(item, row, result) {
  const [a] = /** @type {ProbeFacts[]} */ (Array.isArray(row.value) ? row.value : []);
  if (!item.dimensions) {
    const status = ["Refused", "Skipped", "Incompatible"][a.outcome];
    const cause = ["fused", "device", "not called", "unsupported", "unavailable", "mask", "dtype", "limit", "invalid"][a.cause];
    requireFact(item.kind === "calls" && Array.isArray(row.value) && row.value.length === 1 && count(a.outcome) && count(a.cause) &&
      status && cause && Object.keys(a).length === 2 && Object.keys(row.metadata).length === 2);
    result.status = status + " · " + cause;
    return;
  }
  const d = settings(item, row.metadata);
  const numeric = item.name !== "attention" && item.name !== "head";
  const extra = !numeric ? [] : ["sampled", "masked", ...(!d.reader ? ["mask_digest"] : []),
    ...(item.name === "normalization" ? ["input_dtype", "epsilon"] : item.name === "residual" ? ["input_dtype"] :
      ["zeros", "mean", "std", "rms", "abs_max", "p01", "p50", "p99"])];
  const allowed = ["observed_step", "order", "fingerprint", "mask_id", "cohort", ...extra];
  requireFact(Object.keys(row.metadata).every((k) => allowed.includes(k)));
  result.settings = d;
  result.source = d.reader ? "Supplied" : "CPU replay";
  if (item.name === "attention" || item.name === "head") {
    requireFact(d.reader && item.kind === "calls" && Array.isArray(row.value) && row.value.length === 1 && Object.values(a).every(real));
    const keys = item.name === "head" ? [...Object.keys(head), "reference"] : [...Object.keys(attention), "q_stage", "k_stage", "scale", "head_dim"];
    requireFact(Object.keys(a).every((k) => keys.includes(k) && k !== "gap_relative" && k !== "estimated_scale"));
    Object.assign(result, item.name === "attention" ? attentionSummary(a, d, row.calculated) : headSummary(a, d, row.calculated));
  } else if (item.name === "normalization" || item.name === "residual") {
    Object.assign(result, paired(item, /** @type {ProbeSample<ProbeFacts[]>} */ (row), d));
  } else Object.assign(result, distribution(item, /** @type {ProbeSample<Distribution>} */ (row), d));
}

/** @param {ProbeDescriptor} item @param {Measurement} row @returns {Decoded} */
function record(item, row) {
  const { observed, order } = sampleRows([row], item)[0].probe ?? {};
  requireFact(observed != null && order != null && item.version === 1 && item.name !== null && stages.includes(item.name));
  requireFact(item.population == null && item.cadence == null && item.attachment === "training" &&
    (item.kind === "distribution" || item.units == null) && (item.dimensions || item.reduction == null));
  const layer = metricEntry(item).entity;
  requireFact(layer && !item.label_omitted && row.status === "available" && !row.projection_omitted);
  const result = { stage: item.name, rank: item.rank, attempt: item.attempt, layer, step: observed, order,
    attachment: row.step, ordinal: row.ordinal, status: "available" };
  decode(item, /** @type {ProbeSample} */ (row), result);
  return result;
}

/** @param {ProbeDescriptor} item */
function competes(item) {
  return item.family === "measurement" || item.family === "column" && item.name === "extra_json";
}

/** @param {ProbeDescriptor} item */
function probeScope(item) {
  return item.rank + "/" + item.attempt;
}

/**
 * The display window can turn over before a delayed retry arrives. Retain
 * only competing chains, scoped to this read. A broken or over-budget
 * chain must never let a later suffix stand in for a pinned occurrence.
 * @param {ProbeInput} input
 * @param {ProbeCarry} [previous]
 */
export function probeWindow(input, previous) {
  const { run, generation, history = "resolved", catalog } = input;
  const prior = previous?.run === run && previous.generation === generation && previous.history === history ? previous : null;
  const items = new Map(prior?.items.map((item) => [item.id, item]));
  let pages = [...prior?.pages ?? []];
  const withheld = new Set(prior?.withheld);
  const incomplete = new Set(input.incompleteIds);
  let bytes = prior?.bytes ?? 0, rows = prior?.rows ?? 0;
  /** @param {ProbeDescriptor} item */
  function blocked(item) {
    return withheld.has("*") || withheld.has(probeScope(item));
  }
  /** @param {ProbeDescriptor} item */
  function withhold(item) {
    withheld.add(withheld.size < 512 ? probeScope(item) : "*");
    // Release this attempt's budget for independent ranks. Remember the
    // refusal so a later suffix cannot silently restart the dropped chain.
    for (const [id, descriptor] of items) if (blocked(descriptor)) {
      bytes -= JSON.stringify(descriptor).length * 2;
      items.delete(id);
    }
    pages = pages.filter((page) => {
      if (!blocked(page.descriptor)) return true;
      rows -= page.items.length;
      bytes -= JSON.stringify(page).length * 2;
      return false;
    });
  }
  for (const item of catalog.items) {
    if (!competes(item) || !probeDescriptor(item) || blocked(item) || items.has(item.id)) continue;
    const size = JSON.stringify(item).length * 2;
    if (items.size >= 512 || bytes + size > 8 * 1024 ** 2) withhold(item);
    else {
      items.set(item.id, item);
      bytes += size;
    }
  }
  for (const page of input.pages) {
    const item = items.get(page.id);
    if (!item) continue;
    const chain = pages.filter((p) => p.id === item.id);
    const token = page.request_token ?? null;
    const old = chain.find((p) => (p.request_token ?? null) === token);
    if (old) {
      if (!same(old, page)) withhold(item);
      continue;
    }
    const size = JSON.stringify(page).length * 2;
    if (page.generation !== generation || page.history !== history || page.rank !== item.rank ||
        page.descriptor.attempt !== item.attempt || page.mode !== "rows" || page.resolution !== "exact" ||
        token !== (chain.at(-1)?.next_page_token ?? null) ||
        pages.length >= 128 || rows + page.items.length > 4096 || bytes + size > 8 * 1024 ** 2) {
      withhold(item);
      continue;
    }
    pages.push(page);
    rows += page.items.length;
    bytes += size;
  }
  // Only a previously retained prefix can close a suffix in this window.
  for (const page of prior?.pages ?? []) {
    if (!pages.findLast((p) => p.id === page.id)?.next_page_token) incomplete.delete(page.id);
  }
  const limited = withheld.size > 0;
  const carry = items.size || limited ? { run, generation, history, bytes, rows, pages,
    items: [...items.values()], withheld: [...withheld] } : undefined;
  return { carry, limited, partial: limited || Boolean(input.partial), incompleteIds: [...incomplete],
    catalog: { ...catalog, items: [...items.values(), ...catalog.items.filter((item) => !competes(item))] },
    pages: [...pages, ...input.pages.filter((p) => !competes(p.descriptor))] };
}

/** @param {ProbeInput} input @returns {ProbeEvidence} */
export function probeEvidence({ run, generation, history = "resolved", catalog, pages, reports = [], incompleteIds = [], partial = false }) {
  /** @type {ProbeRow[]} */
  const rows = [];
  /** @type {ProbeTable[]} */
  const tables = [];
  /** @type {Map<string, ProbeRow>} */
  const found = new Map();
  /** @type {ProbeTable["rows"]} */
  const gaps = [];
  const scope = { run, generation, history };
  if (catalog.generation !== generation) return { ...scope, rows, tables, complete: false };
  const unresolved = new Set();
  const pending = !catalog.scan_complete || (catalog.probePending ?? Boolean(catalog.next_page_token));
  let complete = !partial && !pending && !catalog.next_page_token;
  const items = [...new Map(catalog.items.filter(probeDescriptor).map((d) => [d.id, d])).values()];
  const omissions = items.filter((d) => d.family === "measurement" && d.status !== "available");
  const shared = new Set();
  // Validate a pooled map against its recorded support in either catalog order.
  items.sort((a, b) => Number(a.name === "map") - Number(b.name === "map"));
  for (const item of items) {
    function missing() {
      complete = false;
      if (competes(item)) unresolved.add(probeScope(item));
    }
    /** @param {string} reason @param {string} [step] */
    function gap(reason, step) {
      missing();
      const { source, name, entity } = metricEntry(item);
      const count = item.reason === "omitted" ? item.omitted : item.count;
      const position = item.family === "measurement" || item.family === "column" ? "Attached" : "Recorded";
      gaps.push([item.rank, item.attempt, source, name, entity ?? "—", step ?? item.first?.step ?? "—",
        step ?? item.last?.step ?? "—", step == null ? count ?? "Unknown" : 1, position, reason]);
    }
    const parts = pages.filter((p) => p.id === item.id && p.rank === item.rank && p.descriptor.attempt === item.attempt &&
      p.generation === generation && p.history === history && p.mode === "rows" && p.resolution === "exact");
    if (item.status !== "available") {
      gap(metricEntry(item).status);
      continue;
    }
    const samples = parts.flatMap((p) => p.items);
    // A consumed continuation is incomplete only because the next page exists.
    if (incompleteIds.includes(item.id) || samples.length !== item.count || parts.at(-1)?.next_page_token ||
        parts.some((p) => p.complete === false && !p.next_page_token || p.missing_ranges?.length ||
          p.missing_omitted || p.projection_omitted || p.omitted || p.omitted === null)) missing();
    for (const row of samples) {
      if (row.calculated === null) gap("Calculation unavailable", row.step);
      if (isProbeRecord(item) && (row.omitted || row.omitted === null)) {
        missing();
        // Every entry repeats its attachment's omission count. Prefer the
        // descriptor breakdown, otherwise report that shared count once.
        const key = [item.rank, item.attempt, row.step].join("/");
        if (!shared.has(key) && !omissions.some((d) => d.rank === item.rank && d.attempt === item.attempt &&
            (!d.first || !d.last || BigInt(d.first.step) <= BigInt(row.step) && BigInt(row.step) <= BigInt(d.last.step)))) {
          shared.add(key);
          gaps.push([item.rank, item.attempt, "Unknown", "measurements", "—", row.step, row.step,
            row.omitted ?? "Unknown", "Attached", "Omitted"]);
        }
      }
      if (row.seq != null || row.attempt !== item.attempt || row.displaced && history !== "historical") {
        missing();
        continue;
      }
      try {
        if (!isProbeRecord(item)) {
          recorded(item, row, scope, found);
          continue;
        }
        const entry = record(item, row);
        const key = "probe/" + [entry.rank, entry.attempt, entry.step, entry.order].join("/");
        const old = found.get(key);
        if (old) {
          if (!same([old.layer, old.stage, old.settings, old.summary, old.status],
            [entry.layer, entry.stage, entry.settings, entry.summary, entry.status])) {
            const conflict = `${key}/conflict`;
            Object.assign(old, { key: conflict, target: { ...old.target, occurrence: conflict },
              layer: "—", stage: "Conflict", settings: null, summary: null, histogram: null,
              attachment: "—", ordinal: null, status: "Incompatible · conflict", label: "Step " + old.step +
              " · Rank " + old.rank + " · Order " + old.order + " · Conflicting probes" });
          }
          continue;
        }
        const target = { ...scope, rank: item.rank, occurrence: key, sample: { attempt: item.attempt, step: entry.step } };
        const label = "Step " + entry.step + " · Rank " + item.rank + " · " + entry.layer + " · " + words(entry.stage) + " · Order " + entry.order;
        found.set(key, { ...entry, key, target, label });
      } catch {
        gap("Unreadable", row.step);
      }
    }
  }
  if (gaps.length) tables.push({ title: "Coverage gaps", columns: ["Rank", "Attempt", "Source", "Stage or field", "Layer",
    "First step", "Last step", "Count", "Step basis", "Status"], rows: gaps });
  for (const row of found.values()) {
    row.checked = !pending && !unresolved.has(row.rank + "/" + row.attempt);
    rows.push(row);
  }
  const overflow = [];
  for (const report of reports) {
    for (const gap of Array.isArray(report?.not_checked) ? report.not_checked : []) {
      if (gap?.check !== "layer_overflow") continue;
      for (const [entity, first] of Object.entries(gap.overflowed ?? {})) {
        const layer = metricLabel(entity);
        const affected = Array.isArray(first?.stats) ? first.stats.filter((n) => n === "mean" || n === "std") : [];
        if (affected.length && count(first.step) && real(first.abs_max)) overflow.push([report.rank, report.attempt, layer ?? "Withheld",
          first.step, affected.join(", "), first.abs_max]);
      }
    }
  }
  if (overflow.length) tables.push({ title: "Partial drift coverage · reduction overflow on finite values",
    columns: ["Rank", "Report attempt", "Layer", "First step", "Excluded", "Absolute maximum"], rows: overflow });
  /** @param {ProbeRow} r */
  const order = (r) => r.order === "—" ? -1n : BigInt(r.order);
  rows.sort((a, b) => Number(BigInt(a.step) - BigInt(b.step)) || a.rank - b.rank || Number(order(a) - order(b)));
  return { ...scope, rows, tables, complete };
}

/** @param {unknown} a @param {unknown} b @returns {boolean} */
function same(a, b) {
  if (a === b) return true;
  if (!a || !b || typeof a !== "object" || typeof b !== "object") return false;
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every((k) => Object.hasOwn(b, k) &&
    same(/** @type {Record<string, unknown>} */ (a)[k], /** @type {Record<string, unknown>} */ (b)[k]));
}

/** @param {StructuredRow} a @param {StructuredRow} b @param {boolean|undefined} complete */
function mismatch(a, b, complete) {
  if (!complete) return "Partial coverage";
  if (!a.settings || !b.settings) return "Comparison settings unavailable";
  if (a.rank === b.rank ? a.attempt !== b.attempt : a.step !== b.step || a.settings.cohort == null) {
    return "Different attempt or unconfirmed peer";
  }
  if (a.stage !== b.stage || a.layer !== b.layer || a.order !== b.order) return "Different stage, layer or order";
  if (!same(a.settings, b.settings)) return "Different input, mask or probe settings";
  if (!same(a.support, b.support)) return "Different sample support";
  if (!same(a.summary.distribution?.edges, b.summary.distribution?.edges)) return "Different bin edges";
  return "";
}

/** @param {string} stage */
function fields(stage) {
  return stage === "attention" ? attention : stage === "head" ? head : stats;
}

/** @param {ProbeRow|null|undefined} chosen @param {ProbeRow[]} rows */
function comparisons(chosen, rows) {
  if (!chosen?.settings) return [];
  return /** @type {StructuredRow[]} */ (rows.filter((b) => b !== chosen && b.settings)).map((b) => {
    const reason = mismatch(chosen, b, chosen.checked && b.checked);
    const values = [];
    if (!reason) {
      if (chosen.summary.input) {
        for (const side of ["input", "output"]) {
          for (const [key, label] of Object.entries({ ...stats, ...counts })) {
            values.push([side + " " + label,
              text(/** @type {NumericBranch} */ (chosen.summary[side])[key]),
              text(/** @type {NumericBranch} */ (b.summary[side])[key])]);
          }
        }
        if (chosen.stage === "residual") values.push(["Output / input RMS", text(chosen.summary.rms_ratio), text(b.summary.rms_ratio)]);
      } else {
        for (const [key, label] of Object.entries(fields(chosen.stage))) {
          if (chosen.summary[key] != null || b.summary[key] != null) values.push([label,
            text(/** @type {ProbeCell} */ (chosen.summary[key])), text(/** @type {ProbeCell} */ (b.summary[key]))]);
        }
      }
    }
    let table = null;
    if (!reason && chosen.histogram && b.histogram) {
      const right = [...b.histogram.bins, ...b.histogram.tails];
      table = { title: "Matched histograms", columns: ["Range", "Selected", "Comparison"],
        rows: [...chosen.histogram.bins, ...chosen.histogram.tails].map(([range, n], i) => [range, n, right[i][1]]) };
    }
    return { key: b.key, label: b.label, eligible: !reason, reason: reason || "Matched input and support",
      values, table, histogram: reason ? null : b.histogram };
  });
}

/** @param {ProbeRow} row */
function details(row) {
  if (row.source === "Recorded") return recordedDetails(row);
  if (!row.summary) return { key: row.key, title: row.label, context: row.status, target: row.target,
    facts: [], tables: [], histogram: null, map: null };
  const { summary: s, settings: d } = /** @type {StructuredRow} */ (row);
  const tables = [];
  /** @type {ProbeTable["rows"]} */
  const facts = [["Shape", d.shape.join(" × ") || "Scalar"], ["Feature axis", d.axis], ["Sampling rule", d.sampling]];
  if (s.sampled != null) facts.push(["Sampled", s.sampled], ["Masked", s.masked]);
  if (s.distribution) facts.push(["Bins", d.exponent ? "Floor log₂ of nonzero magnitude" : "Values"],
    ["Finite in bins and tails", s.distribution.finite], ["Percentile basis", "Finite sample including zeros"]);
  if (s.input) {
    tables.push({ title: "Paired moments", columns: ["Measure", "Input (" + d.input_dtype + ")", "Output (" + d.dtype + ")"],
      rows: Object.entries({ ...stats, ...counts }).map(([k, label]) => [label, text(/** @type {NumericBranch} */ (s.input)[k]), text(/** @type {NumericBranch} */ (s.output)[k])]) });
    facts.push(d.epsilon != null ? ["Epsilon", d.epsilon] : ["Output / input RMS", text(s.rms_ratio)]);
  }
  if (d.reference) facts.push(["Reference precision", d.reference]);
  if (d.scale != null) facts.push(["Q stage", d.q_stage], ["K stage", d.k_stage], ["Head dimension", d.head_dim], ["Scale factor", d.scale]);
  if (!s.input) for (const [k, label] of Object.entries(fields(row.stage))) facts.push([label, text(/** @type {ProbeCell} */ (s[k]))]);
  const context = [row.source, "Reader " + d.reader + " v" + d.reader_version, d.replay ? "Replay" : "Training", d.dtype, d.device, d.mode, d.reduction + " reduction", "Attached at " + row.attachment].join(" · ");
  return { key: row.key, title: row.label, target: row.target, context, facts, tables, histogram: row.histogram, map: null };
}

/** @param {ProbeEvidence} evidence @param {ProbeSelection} [selection] @param {string} [focus] */
export function probePanel(evidence, selection = {}, focus) {
  const { rows, tables, complete } = evidence;
  const point = selection.preview ?? selection.pin;
  const held = point && (point.stale || point.pending || point.displaced || point.run !== evidence.run ||
    (point.history ?? "resolved") !== evidence.history || point.generation && point.generation !== evidence.generation);
  const at = point ? rows.filter((r) => !held && point.rank === r.rank &&
    r.attempt === point.sample.attempt && r.step === point.sample.step) : rows;
  const gap = point?.occurrence === "probe-gap";
  const conflict = point?.occurrence && at.some((r) => r.stage === "Conflict" && r.key === `${point.occurrence}/conflict`);
  const chosen = at.find((r) => r.key === (point?.occurrence ?? focus)) ??
    (!point ? at.at(-1) : at.length === 1 && !point.occurrence && complete ? at[0] : null);
  const anchor = gap ? rows.find((r) => r.key === point.series) : chosen ?? rows.find((r) => r.key === focus) ??
    rows.find((r) => r.stage === "layer" || r.stage === "activation");
  const lines = anchor ? series(rows, anchor) : [];
  let status = held ? "Selection unavailable in this snapshot" : !rows.length ? "No probe observations" :
    conflict ? "Conflicting probes for this occurrence" : chosen ? chosen.label :
      at.length && !gap ? "Choose an occurrence" : "No sample at this step";
  if (point && !held && !chosen && (!at.length || gap)) {
    const adjacent = gap && lines.length ? lines[0].items : rows.filter((r) => r.rank === point.rank && r.attempt === point.sample.attempt);
    const { before, after } = stepReading(adjacent.map((r) => ({
      step: r.step, attempt: "attempt" in r ? r.attempt : undefined, ordinal: "ordinal" in r ? r.ordinal : undefined,
      status: r.status === "available" ? "available" : "unavailable",
    })), point.sample, complete);
    if (!complete) status = "No match in loaded rows";
    if (before != null) status += " · Earlier " + before;
    if (after != null) status += " · Later " + after;
  }
  const reading = held || conflict || chosen && chosen.status !== "available" ? "unavailable" :
    chosen ? "available" : !complete ? "unknown" : at.length && !gap ? "multiple" : "no_sample";
  if (reading === "unknown" && !rows.length) status = "Probe coverage unknown";
  if (!complete) status = "Partial evidence · " + status;
  return { status, reading, choices: rows.map(({ key, label }) => ({ key, label })), rows, tables,
    detail: chosen ? details(chosen) : null, comparisons: comparisons(chosen, rows), series: lines };
}

/** @type {Record<string, string>} */
const attention = { head: "Head", rows: "Rows", query_len: "Query length", key_len: "Key length",
  masked_rows: "Masked rows", invalid_rows: "Invalid rows", valid_rows: "Valid rows", rich_rows: "Rows with multiple keys",
  entropy: "Entropy (nats per valid row)", entropy_share: "Normalized entropy (multi-key rows)", max_logit: "Maximum logit",
  q_rms: "Q RMS", k_rms: "K RMS", estimated_scale: "Estimated Q/K scale" };
const head = { calls: "Calls", vocab: "Vocabulary", positions: "Valid positions", overflow_positions: "Overflow positions",
  nonfinite_positions: "Nonfinite positions", norm: "Mean L2 norm", mean: "Signed mean", log_z: "Log normalizer",
  gap: "Absolute gap", reference_rms: "Reference RMS", gap_relative: "Relative gap" };

/** @param {number} a @param {number} b */
function ratio(a, b) {
  const value = a / b;
  return Number.isFinite(value) && (value || !Number(a)) ? value : null;
}

/** @param {Count[]} shape */
function shapeSize(shape) {
  return Math.min(4096, shape.reduce(/** @param {number} n */ (n, x) => n * Number(x), 1));
}

/** @param {ProbeFacts} a @param {ProbeSettings} d @param {Measurement["calculated"]} calculated */
function attentionSummary(a, d, calculated) {
  const valid = a.valid_rows, rich = a.rich_rows;
  requireFact([a.head, a.query_len, a.key_len].every(index) && [a.rows, a.masked_rows, a.invalid_rows, valid, rich].every(count) &&
    a.query_len === d.shape.at(-2) && a.key_len === d.shape.at(-1) && a.rows <= shapeSize(d.shape.slice(0, -1)) &&
    valid + a.masked_rows + a.invalid_rows === a.rows && rich <= valid && (!valid || a.key_len > 0) && (!rich || a.key_len > 1));
  requireFact((valid ? real(a.entropy) && a.entropy >= 0 : a.entropy == null && a.max_logit == null) &&
    (rich ? real(a.entropy_share) && a.entropy_share >= 0 : a.entropy_share == null && !a.entropy));
  if (rich) {
    const limit = Math.log(a.key_len) * rich / valid;
    const tolerance = rounding(d.reduction, a.entropy, valid) + limit * rounding(d.reduction, a.entropy_share, rich);
    requireFact(a.entropy_share <= 1 + rounding(d.reduction, 1, rich) && a.entropy <= limit + rounding(d.reduction, limit, valid) &&
      a.entropy >= Math.log(2) * rich / valid * a.entropy_share - tolerance && a.entropy <= limit * a.entropy_share + tolerance);
  }
  d.head = a.head;
  /** @type {ProbeSummary} */
  const summary = { ...a };
  if (["scale", "q_stage", "k_stage", "head_dim", "q_rms", "k_rms"].some((k) => k in a)) {
    requireFact([a.q_stage, a.k_stage, a.head_dim].every(index) && a.head_dim > 0 && real(a.scale));
    for (const k of ["scale", "q_stage", "k_stage", "head_dim"]) d[k] = a[k];
    if (a.q_rms != null || a.k_rms != null) {
      requireFact([a.q_rms, a.k_rms].every((n) => real(n) && n >= 0));
      try {
        summary.estimated_scale = calculated !== undefined ? fraction(calculated?.estimated_scale) : attentionScale(exact(a.scale), exact(a.q_rms), exact(a.k_rms), Number(a.head_dim));
      } catch {
        summary.estimated_scale = null;
      }
    }
  }
  return { summary, support: [a.rows, a.masked_rows, valid, rich] };
}

/** @type {Record<string, [LayerKey, string]>} */
const layerStats = { mean: ["mean", "Mean"], std: ["std", "Standard deviation"], abs_max: ["max", "Absolute maximum"],
  zero_frac: ["zeros", "Zero share (%)"] };

/**
 * @param {ProbeDescriptor} item
 * @param {Measurement} sample
 * @param {ProbeScope} scope
 * @param {Map<string,ProbeRow>} found
 */
function recorded(item, sample, scope, found) {
  const entity = metricEntry(item).entity;
  const { rank, attempt, name } = item;
  const { step } = sample;
  requireFact(name !== null && sample.status === "available" && !sample.projection_omitted);
  const stage = item.family === "layer" ? "layer" : name === "map" ? "attention" : name;
  const layer = entity ?? "Withheld · " + item.id.slice(0, 12);
  const key = ["record", rank, attempt, stage, entity ?? item.id, item.version, step].join("/");
  let entry = found.get(key);
  if (!entry) {
    const target = { ...scope, rank, occurrence: key, sample: { step, attempt } };
    const label = "Step " + step + " · Rank " + rank + " · " + layer + " · " + words(stage);
    entry = { key, target, rank, attempt, layer, step, stage, order: "—", attachment: step, label,
      source: "Recorded", status: "available", summary: {} };
  }
  const s = /** @type {ProbeSummary} */ (entry.summary);
  if (stage === "layer") {
    const value = sample.calculated ? sample.calculated[name] : sample.value;
    requireFact(Object.hasOwn(layerStats, name) && (real(value) || ["inf", "-inf", "nan"].includes(/** @type {string} */ (value))));
    s[name] = value;
  } else if (name === "histogram") {
    const value = /** @type {{lo:number, hi:number, counts:Count[], nonfinite:Count, finite?:Count, edges?:unknown}} */ (sample.value);
    const bins = histogram(sample);
    const { lo, hi, counts, nonfinite } = value;
    requireFact(!value.edges && Array.isArray(counts) && counts.length && counts.length <= 128);
    const mass = counts.reduce((sum, n) => sum + BigInt(n), 0n);
    requireFact(value.finite === undefined || mass === BigInt(value.finite));
    if (bins) entry.histogram = { ...bins, sample };
    else {
      // A constant float32 sample can have too few distinct binary64
      // boundaries to reconstruct bins around its half-unit offsets.
      const constant = Math.fround(lo), middle = counts[Math.floor(counts.length / 2)];
      requireFact(Number.isFinite(constant) && constant - .5 === lo && constant + .5 === hi &&
        index(nonfinite) && counts.every(index) && mass > 0n && mass === BigInt(middle));
      Object.assign(s, { constant, finite: middle, nonfinite });
    }
  } else if (name === "map") {
    const [height, width] = item.shape ?? [];
    const value = /** @type {number[][]} */ (sample.value);
    requireFact(height > 0 && width > 0 && height <= 128 && width <= 256 && value.length === height &&
      value.every((r) => r.length === width && r.every((n) => Number.isFinite(n) && n >= 0 && n <= 1.00001)));
    const map = sample.calculated === undefined ? value.map((r) => r.some(Boolean) ? r : r.map(() => null)) :
      sample.calculated?.matrix;
    requireFact(Array.isArray(map) && map.length === height && map.every((line, i) => {
      const visible = value[i].some(Boolean);
      return Array.isArray(line) && line.length === width && line.every((x, j) => x === (visible ? value[i][j] : null));
    }));
    requireFact(mapSupported(s, map));
    entry.map = map;
  } else {
    const value = /** @type {LegacySummary} */ (sample.value);
    requireFact(value && typeof value === "object" && !Array.isArray(value));
    if (stage === "attention") {
      const { rows, invalid_rows, masked_rows, entropy, entropy_share, max_logit } = value;
      const support = [rows, invalid_rows, masked_rows, value.query_len, value.key_len];
      const excluded = (invalid_rows ?? 0) + (masked_rows ?? 0);
      requireFact(support.every((n) => n === undefined || count(n)) && (rows === undefined || excluded <= rows));
      const vectors = [entropy, entropy_share, max_logit].filter((v) => v !== undefined);
      requireFact(vectors.length || support.some((n) => n != null));
      for (const v of vectors) {
        requireFact(Array.isArray(v) && v.length > 0 && v.length <= 4096 && v.length === vectors[0].length &&
          v.every((x) => x === "nan" || v === max_logit && x === "-inf" ||
            typeof x === "number" && Number.isFinite(x) && (v === max_logit
              ? rows !== (masked_rows ?? 0)
              : rows !== excluded && x >= 0 && (v !== entropy_share || x <= 1.00001))));
      }
      if (rows != null && invalid_rows != null && masked_rows != null) {
        const valid = sample.calculated === undefined ? rows - excluded : sample.calculated?.valid_rows;
        if (count(valid) && valid + excluded === rows) s.valid_rows = valid;
      }
    } else {
      const measures = [value.mean, value.norm, value.log_z, value.gap, value.gap_relative ?? undefined].filter((n) => n !== undefined);
      const support = [value.positions, value.nonfinite_positions, value.overflow_positions, value.vocab, value.calls];
      requireFact((measures.length || support.some((n) => n != null) || value.not_read === true) &&
        support.every((n) => n === undefined || count(n)) && value.calls !== 0 && value.vocab !== 0 &&
        [value.input_dtype, value.weight_dtype].every((k) => k === undefined || types.includes(k)) &&
        [value.norm, value.gap, value.gap_relative].every((n) => n == null || n >= 0) &&
        measures.every((n) => real(n) && !value.not_read && value.positions !== 0));
      if (value.not_read) {
        requireFact(value.not_read === true && !value.positions);
        entry.status = "Not read";
      }
    }
    Object.assign(s, value);
  }
  found.set(key, entry);
}

/** @param {LegacySummary} s @param {ProbeMap} map */
function mapSupported(s, map) {
  return (s.query_len == null || map.length <= s.query_len) && (s.key_len == null || map[0].length <= s.key_len) &&
    (s.rows == null || s.rows > (s.masked_rows ?? 0) + (s.invalid_rows ?? 0) || map.every((r) => r[0] == null));
}

/** @param {ProbeRow} row */
function recordedDetails(row) {
  /** @type {ProbeTable["rows"]} */
  const facts = [];
  const tables = [], s = /** @type {ProbeSummary & LegacySummary} */ (row.summary);
  let matrix = null;
  let context = "Recorded probe · Fixed input identity unavailable for comparison";
  if (row.stage === "layer") {
    context = "Training layer · Statistics at the recorded step";
    for (const [field, [, label]] of Object.entries(layerStats)) {
      const value = /** @type {ProbeCell} */ (s[field]);
      facts.push([label, text(field === "zero_frac" && typeof value === "number" && Number.isFinite(value) ? value * 100 : value)]);
    }
  } else if (row.stage === "histogram" && s.constant != null) {
    context = "Constant sample · Bin boundaries are indistinguishable at this precision";
    facts.push(["Constant value", s.constant], ["Finite count", s.finite], ["Nonfinite count", s.nonfinite]);
  } else if (row.stage === "head") {
    context = "Recorded BF16 vs FP32 · Relative gap uses FP32 vocabulary spread · " + row.status;
    for (const [field, label] of Object.entries(head)) {
      if (field !== "reference_rms") facts.push([label, text(/** @type {ProbeCell} */ (s[field]) ?? (field === "overflow_positions" && s.positions != null ? 0 : null))]);
    }
    facts.push(["Input precision", text(s.input_dtype)], ["Weight precision", text(s.weight_dtype)]);
  } else if (row.stage === "attention") {
    const scope = s.map_scope === "packed" ? "Packed sequence" : "First sample";
    context = "Recorded attention · Entropy over rows with multiple visible keys · " + scope;
    for (const field of ["rows", "masked_rows", "invalid_rows", "valid_rows", "query_len", "key_len"]) {
      facts.push([attention[field], text(/** @type {ProbeCell} */ (s[field]))]);
    }
    const arrays = [s.entropy, s.entropy_share, s.max_logit];
    const n = Math.max(...arrays.map((a) => a?.length ?? 0));
    if (n) tables.push({ title: "Attention by head", columns: ["Head", "Entropy (nats)", "Normalized share", "Maximum logit"],
      rows: Array.from({ length: n }, (_, i) => [i, ...arrays.map((a) => text(a?.[i]))]) });
    if (row.map) {
      const value = row.map.flat();
      matrix = { item: { shape: [row.map.length, row.map[0].length] }, sample: { value, mask: value.map((x) => x != null) } };
      tables.push({ title: "Exact pooled map", columns: ["Query bin", ...row.map[0].map((_, i) => "Key " + (i + 1))],
        rows: row.map.map((r, i) => [i + 1, ...r.map(text)]) });
    }
  }
  return { key: row.key, title: row.label, target: row.target, context, facts, tables, histogram: row.histogram, map: row.map, matrix };
}

/** @param {ProbeRow[]} rows @param {ProbeRow} anchor @returns {ProbeSeries[]} */
function series(rows, anchor) {
  const layer = anchor?.stage === "layer";
  const points = /** @type {(ProbeRow & {summary: Record<string, number|string|null|undefined>})[]} */ (rows.filter((r) => r.rank === anchor.rank && r.attempt === anchor.attempt && r.layer === anchor.layer &&
    (layer ? r.stage === "layer" : anchor.stage === "activation" && r.stage === "activation" && r.order === anchor.order &&
      r.settings && same(anchor.settings, r.settings) && same(anchor.support, r.support))));
  if (!points.length) return [];
  return Object.entries(layerStats).map(([field, [key, label]]) => {
    const k = !layer && field === "zero_frac" ? "zero_fraction" : field;
    return { key, label: anchor.layer + " · " + label, rank: anchor.rank, attempt: anchor.attempt,
      items: points.map(/** @returns {ProbeSeries["items"][number]} */ (r) => ({ step: r.step, target: r.target, value: r.summary[k], status: r.summary[k] == null ? "unavailable" : "available" })) };
  }).filter((line) => line.items.some((item) => item.status === "available"));
}

// Consume only admitted local summaries. The table number links rows within
// this document, never to a live step or another import.
/** @param {LocalDocument} subject @returns {LocalTable[]} */
export function localProbeTables(subject) {
  /** @type {Map<string, LocalTable>} */
  const tables = new Map();
  if (!subject || !("source_kind" in subject) || subject.source_kind !== "research" && subject.source_kind !== "traces") return [];
  for (const [i, row] of subject.payload.entries()) {
    /** @param {string} title @param {string[]} columns @param {...(string|LocalNumber|null|undefined)} cells */
    function add(title, columns, ...cells) {
      if (!tables.has(title)) tables.set(title, { title, columns: ["Local row", "Rank", "Step", ...columns], rows: [] });
      /** @type {LocalTable} */ (tables.get(title)).rows.push([i + 1, row.rank, row.step, ...cells.map(text)]);
    }
    if ("family" in row) {
      if (row.family !== "attention" && row.family !== "representation" && row.family !== "inactivity" && row.family !== "recurrent") continue;
      const { family, data: d, result: r } = row;
      const p = d?.probe;
      add("Supplied probe support", ["Measure", "Status", "From step", "Mode", "Precision", "Sample", "Shape", "Valid rows"],
        family, d && "reason" in d ? d.reason ?? row.outcome : row.outcome, p?.first_step, p?.mode, p?.dtype, p && p.rows + " × " + p.features,
        p?.shape.join(" × "), p?.valid);
      if (!r) continue;
      if (family === "representation") {
        add("Embedding geometry", ["Mean L2", "Centered effective rank", "Population variance", "Nonzero rows", "Pairs", "Mean cosine"],
          d.mean_l2, r.effective_rank, r.variance, d.nonzero, r.pairs, d.mean_cosine);
      } else if (family === "attention") {
        add("Estimated attention scale", ["Q RMS", "K RMS", "α", "Dimension", "Stages", "Estimate"],
          d.q_rms, d.k_rms, d.alpha, d.dimension, d.q_stage && d.k_stage ? "Known" : "Unknown", r.estimated_scale);
      } else if (family === "inactivity") {
        add("Inactive units", ["Always zero", "Sampled units", "Share"], d.always_zero, d.probe.features, r.inactive_share);
      } else {
        add("Recurrent state", ["Index", "State RMS", "Change RMS", "Support"], d.index, d.state_rms, r.change_rms,
          r.change_rms != null ? "Consecutive" : !d.previous_segment ? "No predecessor" :
            d.previous_segment !== d.segment ? "Reset" : BigInt(/** @type {string} */ (d.previous_index)) + 1n !== BigInt(d.index) ? "Gap" : "No change reading");
      }
      continue;
    }
    if (row.kind !== "operations" && row.kind !== "cast" && row.kind !== "rounding" && row.kind !== "comparison") continue;
    add("Supplied diagnostic windows", ["Attempt", "Kind", "Cycle", "Backend", "Version", "Device", "Window", "Gaps"],
      row.attempt, row.kind, row.cycle, row.backend, row.version, row.device + " " + row.device_index,
      "[" + row.start + ", " + row.end + ") " + row.unit, row.result.gaps.map(words).join(", ") || "None reported");
    if (row.state === "unavailable") continue;
    const { kind, data: d, result: r } = row;
    const c = d.context;
    add("Replay support", ["Layer", "Stage", "Mode", "Precision", "Reference", "Shape", "Sampled"],
      c.layer, words(c.stage), c.mode, c.dtype, "reference" in d ? d.reference?.dtype : undefined, c.shape.join(" × ") || "Scalar", c.sampled);
    if (kind === "cast") {
      add("Cast outcomes", ["Paired", "Nonzero to zero", "Finite to infinity", "Clipped", "Subnormal", "Zero", "NaN", "+∞", "−∞"],
        r.paired, r.zeroed, r.overflow, r.clipped, r.subnormal, r.zero, r.nan, r.positive_inf, r.negative_inf);
      const title = "Exponent bins · finite nonzero magnitudes";
      /** @param {string} label @param {number} n */
      const bin = (label, n) => add(title, ["Exponent", "Count"], label, n);
      bin("Below " + d.edges[0], r.under);
      r.bins.forEach((n, j) => bin("[" + d.edges[j] + ", " + d.edges[j + 1] + (j === r.bins.length - 1 ? "]" : ")"), n));
      bin("Above " + d.edges.at(-1), r.over);
      const value = { edges: d.edges, counts: r.bins, finite: r.bins.reduce((n, x) => n + x, r.under + r.over),
        underflow: r.under, overflow: r.over, nan: r.nan, posinf: r.positive_inf, neginf: r.negative_inf };
      const label = "Local row " + (i + 1) + " · Rank " + row.rank + " · Step " + row.step + " · Cycle " + row.cycle;
      (/** @type {LocalTable} */ (tables.get(title)).histograms ??= []).push({ label, sample: { value } });
    } else if (kind === "rounding") {
      const x = d.direct_nonzero;
      add("Direct nonzero updates", ["Policy", "Rounding", "Denominator", "Below spacing", "Below half", "Ties", "Rounded away", "%", "Spacing"],
        words(d.master_policy), d.rounding && words(d.rounding), x.denominator, x.below_spacing, x.below_half, x.ties, x.rounded_away,
        r.rounded_away_percent, d.spacing?.join(" – "));
      add("Update outcomes", ["Skipped", "Untouched", "Zero rate", "Zero intent", "Rounded away", "Changed", "Master only", "Unavailable"],
        ...(/** @type {const} */ (["skipped", "untouched", "zero_lr", "zero_intent", "rounded_away", "changed", "master_only", "unavailable"])).map((k) => d.counts[k]));
      add("Recorded changes", ["From start", "Start support", "From previous", "Previous support"],
        r.start_changed, d.start.denominator, r.previous_changed, d.previous.denominator);
    } else if (kind === "comparison") {
      add("Eager vs compiled", ["Absolute tolerance", "Relative tolerance", "Compared", "First differing block", "First differing row"],
        d.atol, d.rtol, r.compared, r.first_difference, r.first_different_row);
      for (const x of [...d.comparisons].sort((a, b) => a.order - b.order)) add("Paired differences", ["Order", "Kind", "Layer", "Elements", "Max absolute", "Max relative", "Outside", "Status"],
        x.order, words(x.kind), x.layer, x.elements, x.max_abs, x.max_rel, x.outside, x.reason ? words(x.reason) : "Compared");
    } else {
      add("Nonfinite output within trace", ["First observed operation", "Order", "Time", "Finite-to-nonfinite transition"],
        r.first_nonfinite?.operation, r.first_nonfinite?.order, r.first_nonfinite && r.first_nonfinite.at + " " + row.unit, r.transition?.operation);
      for (const x of [...d.operations].sort((a, b) => a.order - b.order)) add("Recorded operations", ["Order", "Operation", "Time", "Input", "Output", "Fused"],
        x.order, x.operation, x.at + " " + row.unit, x.input, x.output, x.fused ? "Yes" : "No");
    }
  }
  return [...tables.values()];
}

// ProbeInputs admits summaries only when the reported order statistics,
// extrema and moments can share the same bounded sample.
/** @type {Record<string, number[]>} */
const precision = { float16: [10, -24, 15], bfloat16: [7, -133, 127], float32: [23, -149, 127], float64: [52, -1074, 1023] };
/** @param {number|string} v */
const exact = (v) => typeof v === "string" ? BigInt(v) : v;

/** @param {string} dtype @param {number} scale @param {number} n */
function rounding(dtype, scale, n) {
  const [bits, tiny] = precision[dtype];
  return scale * (4 * 2 ** -bits + n * 2 ** -Math.max(23, bits)) + 4 * 2 ** tiny;
}

/** @param {number} x @param {number} direction */
function neighbor(x, direction) {
  if (!x) return direction * Number.MIN_VALUE;
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, x);
  view.setBigUint64(0, view.getBigUint64(0) + BigInt(Math.sign(x) * direction));
  return view.getFloat64(0);
}

/**
 * @param {string} dtype
 * @param {Distribution|undefined} bins
 * @param {number} zeros
 * @param {number} finite
 * @param {boolean|undefined} powers
 * @returns {Group[]}
 */
function cells(dtype, bins, zeros, finite, powers) {
  const [bits, low, high] = precision[dtype];
  const tiny = 2 ** low, peak = (2 - 2 ** -bits) * 2 ** high;
  const support = [[-peak, -tiny], [tiny, peak]];
  /** @type {Group[]} */
  const groups = zeros ? [[zeros, [[0, 0]]]] : [];
  if (!bins) {
    if (finite > zeros) groups.push([finite - zeros, support]);
    return groups;
  }
  const edges = bins.edges.map(exact), mass = [bins.underflow, ...bins.counts, bins.overflow];
  if (!powers) {
    const slot = edges.findIndex((x) => x > 0);
    const key = slot >= 0 ? slot : edges.length - Number(edges.at(-1) === 0 || edges.at(-1) === 0n);
    requireFact(mass[key] >= zeros);
    mass[key] -= zeros;
  }
  mass.forEach((n, i) => {
    if (!n) return;
    let lo = i ? Number(edges[i - 1]) : -Infinity;
    let hi = i < edges.length ? Number(edges[i]) : Infinity;
    // The final bin includes its right edge. Rounded integer edges can move either endpoint.
    if (i && (i === edges.length ? lo <= edges[i - 1] : lo < edges[i - 1])) lo = neighbor(lo, 1);
    if (i < edges.length && (i === edges.length - 1 ? hi > edges[i] : hi >= edges[i])) hi = neighbor(hi, -1);
    requireFact(lo <= hi);
    let ranges;
    if (powers) {
      lo = Math.ceil(Math.max(lo, low));
      hi = Math.floor(Math.min(hi, high));
      requireFact(lo <= hi);
      const lower = 2 ** lo, upper = hi === high ? peak : neighbor(2 ** (hi + 1), -1);
      ranges = [[-upper, -lower], [lower, upper]];
    } else {
      ranges = support.filter(([a, b]) => a <= hi && b >= lo).map(([a, b]) => [Math.max(a, lo), Math.min(b, hi)]);
      requireFact(ranges.length);
    }
    groups.push([n, ranges]);
  });
  return groups;
}

/** @param {Moments} s @param {Group[]} groups @param {number} tolerance */
function within(s, groups, tolerance) {
  const peak = s.abs_max;
  let lo = 0, hi = 0, lowSquares = 0, highSquares = 0;
  for (const [n, intervals] of groups) {
    const left = Math.min(...intervals.map(([a]) => a)) / peak;
    const right = Math.max(...intervals.map(([, b]) => b)) / peak;
    const near = Math.min(...intervals.map(([a, b]) => Math.max(0, a, -b))) / peak;
    lo += n * left;
    hi += n * right;
    lowSquares += n * near ** 2;
    highSquares += n * Math.max(Math.abs(left), Math.abs(right)) ** 2;
  }
  return s.mean / peak >= lo / s.finite - tolerance && s.mean / peak <= hi / s.finite + tolerance &&
    s.rms / peak >= Math.sqrt(lowSquares / s.finite) - tolerance && s.rms / peak <= Math.sqrt(highSquares / s.finite) + tolerance;
}

/** @param {Moments} s @param {Group[]} data @param {Map<number,number|bigint>} points @param {number} tolerance */
function fits(s, data, points, tolerance) {
  const peak = s.abs_max ?? Infinity, left = data.map(([n]) => n);
  /** @type {Group[]} */
  const fixed = [];
  /** @type {number[][]} */
  const gaps = [];
  let next = 0;
  /** @type {number|bigint} */
  let lo = -peak;
  for (const [position, v] of [...points].sort(([a], [b]) => a - b)) {
    if (lo > v || v > peak) return false;
    const i = data.findIndex(([, ranges], k) => left[k] && ranges.some(([a,b]) => a <= v && v <= b));
    if (i < 0) return false;
    left[i]--;
    fixed.push([1, [[Number(v), Number(v)]]]);
    if (position > next) gaps.push([position - next, Number(lo), Number(v)]);
    next = position + 1;
    lo = v;
  }
  if (next < s.finite) gaps.push([s.finite - next, Number(lo), Number(peak)]);
  // At most five gaps remain between fixed ranks. For each subset the
  // measurements confined to it must fit its total number of places.
  const balance = Array(1 << gaps.length).fill(0);
  /** @type {Group[]} */
  const byGap = gaps.map(([n]) => [n, []]);
  /** @type {Group[]} */
  const byCell = [];
  gaps.forEach(([n], j) => balance[1 << j] -= n);
  data.forEach(([, ranges], i) => {
    if (!left[i]) return;
    /** @type {number[][]} */
    const usable = [];
    let options = 0;
    gaps.forEach(([, a, b], j) => {
      for (const [x, y] of ranges) {
        if (x > b || y < a) continue;
        options |= 1 << j;
        const interval = [Math.max(a, x), Math.min(b, y)];
        usable.push(interval);
        byGap[j][1].push(interval);
      }
    });
    balance[options] += left[i];
    byCell.push([left[i], usable]);
  });
  for (let bit = 1; bit < balance.length; bit *= 2) {
    for (let i = 0; i < balance.length; i++) if (i & bit) balance[i] += balance[i ^ bit];
  }
  return Math.max(...balance) <= 0 && (!s.abs_max || within(s, fixed.concat(byCell), tolerance) &&
    within(s, fixed.concat(byGap), tolerance));
}

/** @param {Moments} s @param {ProbeSettings} d @param {string} dtype @param {Distribution} [bins] */
function checkMoments(s, d, dtype, bins) {
  const n = s.finite;
  const moments = ["mean", "std", "abs_max", "rms"], quantiles = ["p01", "p50", "p99"];
  for (const group of [moments, quantiles]) {
    if (n && !d.reader || group.some((k) => k in s)) requireFact(n && group.every((k) => real(s[k])));
  }
  if (!n) return;
  const data = cells(dtype, bins, s.zeros, n, d.exponent);
  /** @type {Map<number,number|bigint>} */
  const points = new Map();
  if ("p01" in s) {
    for (const p of [1, 50, 99]) {
      const rank = Math.ceil(p * n / 100) - 1, value = exact(/** @type {number|string} */ (s[p === 1 ? "p01" : "p" + p]));
      requireFact(!points.has(rank) || points.get(rank) === value);
      points.set(rank, value);
    }
  }
  const peak = s.abs_max;
  if (peak != null) {
    requireFact(peak >= 0 && s.std >= 0 && s.rms >= 0 && (n > 1 || !s.std) && (!peak === (s.zeros === n)));
    if (!peak) requireFact(!s.std && !s.rms && !s.mean);
  }
  if (!peak) return requireFact(fits(s, data, points, 0));
  const slack = rounding(d.reduction, peak, n), tolerance = slack / peak;
  const [mean, std, rms] = [s.mean, s.std, s.rms].map((x) => x / peak);
  const share = (n - s.zeros) / n;
  requireFact(Math.max(s.std, s.rms, Math.abs(s.mean)) - peak <= slack &&
    (s.rms || peak / Math.sqrt(n) <= 2 ** (precision[d.reduction][1] - 1)) &&
    Math.abs(Math.hypot(mean, std) - rms) <= tolerance &&
    rms >= 1 / Math.sqrt(n) - tolerance && rms <= Math.sqrt(share) + tolerance &&
    Math.abs(mean) <= rms * Math.sqrt(share) + tolerance && Math.abs(mean) + Math.sqrt(n - 1) * std + tolerance >= 1);
  requireFact(/** @type {[number, number|bigint][]} */ ([[0, -exact(peak)], [n - 1, exact(peak)]]).some(([rank, value]) =>
    (!points.has(rank) || points.get(rank) === value) && fits(s, data, new Map(points).set(rank, value), tolerance)));
}

/** @param {Pick<import("../../../types/probes.js").ProbeHistogram,"bins"|"tails">} selected
 * @param {Pick<import("../../../types/probes.js").ProbeHistogram,"bins"|"tails">} comparison */
export function matchedCounts(selected, comparison) {
  const bins = [...selected.bins, ...selected.tails];
  const other = [...comparison.bins, ...comparison.tails];
  const sizes = histogramHeights([...bins, ...other]);
  return bins.map(([label, n], i) => ({ label, selected: n, comparison: other[i][1],
    left: sizes[i], right: sizes[i + bins.length], firstTail: i === selected.bins.length }));
}
