/** @import { Rank, RowsPage } from "../../../types/api" */
/** @import { RunData } from "../../../types/app" */
/** @import { ChartKey, DisplayMark, ProbeMark, ExpertColumn, MatrixDisplay, RankDot, TraceMark } from "../../../types/chart" */
/** @import { Bucket, CatalogPage, CatalogQuery, ChartSlot, Count, Descriptor, DiscoveryPage, DiscoveryQuery, Extremum, GridTraining, GridTrainingResult, Measurement, MeasurementPage, MeasurementQuery, MeasurementRange, MetricEntry, PanelItem, PanelPage, PanelReading, ReadableEntry, RecordDescriptor, SamplePage, TilePage } from "../../../types/measurements" */
/** @import { InspectionPoint, StepRange } from "../../../types/selection" */
/** @import { ProbeSeries } from "../../../types/probes" */
/** @typedef {Pick<PanelItem, "value" | "mask">} DisplaySample */
/** @typedef {Pick<Descriptor, "shape">} DisplayShape */
/** @typedef {[string, Count]} Bin */

import { partsChanged } from "./reports.js";
import { niceTicks } from "./ribbon.js";
import { formatNumber, plural, utcText } from "./words.js";
import { isProbeRecord, inspectionBasis, storedTip, matchesSample, observationTime, trainingRow, inspectedHere, stepReading, inspectionZoom, timingNote } from "./selection.js";
import { measurementMatches, metricEntry, sampleRows } from "./catalog.js";

/** @type {[string, [ChartKey, string, string, string, string][]][]} */
const groups = [
  ["Training", [
    ["loss", "Training loss", "", "backward.*", "Record the backward objective"],
    ["gradient", "Gradient norm", "L2", "training.grad_norm training.clip_grad_norm parameter.grad_norms", "Record gradients or a pre-clip norm"],
    ["lr", "Learning rate", "", "training.lr", "Record a learning rate by group"],
    ["throughput", "Throughput", "tokens/s", "", "Needs matching token totals and positive elapsed time"],
    ["logged", "Logged metrics", "", "scalar.* measurement.scalar", "Log a scalar"],
  ]],
  ["Optimization", [
    ["weight", "Weight norm", "L2", "parameter.weight_norms", "Enable parameter weight checks"],
    ["update", "Update magnitude", "RMS", "parameter.update_rms", "Record parameter updates"],
    ["clip", "Gradient clipping", "", "clipping.calls", "Record individual clipping calls"],
    ["scale", "Loss scale", "×", "training.grad_scale", "Record the gradient scaler"],
  ]],
  ["Activations", [
    ["mean", "Activation mean", "", "layer.mean", "Watch a module"],
    ["std", "Standard deviation", "", "layer.std", "Watch a module"],
    ["max", "Maximum magnitude", "", "layer.abs_max", "Watch a module"],
    ["zeros", "Zero activations", "%", "layer.zero_frac", "Watch a module"],
    ["distribution", "Distributions", "", "probe.histogram measurement.distribution", "Record a histogram"],
    ["matrix", "Matrices", "", "measurement.matrix", "Record a matrix"],
  ]],
  ["GPU", [
    ["memory", "GPU memory", "GiB", "system.allocated system.reserved system.peak_allocated system.total", "Enable CUDA allocator sampling"],
    ["busy", "GPU utilization", "%", "system.gpu_busy_pct system.memory_activity_pct system.activity", "Enable device activity sampling"],
    ["temperature", "Temperature", "°C", "system.temperature_c", "Requires a device temperature sample"],
    ["power", "Power", "W", "system.power_w system.power_limit_w", "Requires a device power sample"],
  ]],
  ["Distributed", [
    ["progress", "Rank progress", "step", "", "Needs a stored training step"],
    ["duration", "Step duration", "ms", "training.step_time", "Record host step timing"],
    ["spread", "Rank timing imbalance", "%", "", "Needs positive durations from matched peers"],
  ]],
  ["MoE", [
    ["experts", "Expert utilization", "assignments", "router.counts", "Record router counts"],
    ["entropy", "Routing entropy", "nats", "router.entropy router.token_entropy", "Record router or token entropy"],
    ["imbalance", "Expert imbalance", "peak / mean", "router.counts", "Requires complete router counts and traffic"],
  ]],
];

/** @param {readonly Descriptor[]} items */
export function chartGroups(items) {
  const entries = items.filter((item) => !isProbeRecord(item)).map(metricEntry).filter(/** @returns {entry is ReadableEntry} */ (entry) => entry.readable);
  return groups.map(([title, definitions]) => ({
    title,
    slots: definitions.map(([key, name, unit, sources, needs]) => {
      const options = sources.split(" ").flatMap((source) => entries.filter(({ item }) =>
        source === item.family + "." + (item.family === "measurement" ? item.kind : item.name) ||
        source === item.family + ".*"));
      const choices = options.filter(({ item }) => item.status === "available");
      const refusal = [...new Set(options.filter(({ item }) => item.status !== "available")
        .map((e) => e.status + (e.item.first?.step != null ? " at step " + e.item.first.step : "")))];
      const refused = options.filter(({ item }) => item.status !== "available").map((entry) => entry.item);
      return { key, name, unit, choices, refused, reason: choices.length ? "" : refusal.join(" · ") || needs };
    }),
  }));
}

/** @param {CatalogPage} page @param {CatalogQuery} query @param {boolean} [overview] */
export function gridPage(page, query, overview = false) {
  const filtered = query.q || query.attempt || query.rank != null;
  const partial = !page.scan_complete || page.missing_ranges?.length || page.missing_omitted;
  const limited = filtered || partial || query.page_token || page.next_page_token;
  const source = overview ? page.items.filter(item => item.family === "backward" ||
    item.family === "training" && item.name === "grad_norm") : page.items;
  const groups = chartGroups(source).map(({ title, slots }) => {
    const outside = !overview && limited ? slots.filter((slot) =>
      !slot.choices.length && !slot.refused.length && !(slot.key === "progress" && query.attempt == null)) : [];
    const shown = slots.filter((slot) => overview
      ? (slot.key === "loss" || slot.key === "gradient") && slot.choices.length
      : !outside.includes(slot));
    return { title, slots: shown, outside };
  }).filter((group) => !overview || group.slots.length);
  const notice = join(!overview && filtered && "Filtered measurements",
    (query.page_token || page.next_page_token) && "More measurements in the catalog", partial && "Partial scan");
  return { groups, notice };
}

/** @param {ChartSlot} slot @param {RecordDescriptor} item */
export function refusalSources(slot, item) {
  if (item.family !== "system") return [];
  return slot.refused.filter((other) => other.rank === item.rank && other.attempt === item.attempt && (
    slot.key === "busy" && other.name === "activity" && other.source === "record" && other.entity == null ||
    (/** @type {const} */ (["name", "entity", "population", "source", "clock", "attachment", "cadence", "process", "version"])).every((k) => other[k] === item[k])));
}

/** @type {Partial<Record<ChartKey, number>>} */
const conversion = { zeros: 100, memory: 1 / 1073741824, duration: 1000 };

/** @param {unknown} value @returns {value is `${bigint}`} */
const integer = (value) => typeof value === "string" && /^-?\d{1,4300}$/.test(value);

/** @template T @param {T} value */
export function compactNumber(value) {
  if (!integer(value) || value.length <= 32) return value;
  const digits = value.length - Number(value.startsWith("-"));
  return value.slice(0, 10) + "… (" + digits + " digits)";
}

/** @param {ChartKey} key @param {PanelItem | Extremum | ProbeMark["sample"]} sample */
function reading(key, sample) {
  if (sample.status && sample.status !== "available") return { y: null, flag: sample.status };
  const raw = sample.value;
  const value = key === "clip" && typeof raw === "object" ? (Array.isArray(raw) ? undefined : raw?.norm) : raw;
  const number = finiteValue(value) * (conversion[key] || 1);
  if (Number.isFinite(number)) return { y: number, text: integer(value) && !conversion[key] ? value : String(number) };
  if (integer(value)) return { y: null, flag: "Outside scale", text: value };
  return { y: null, flag: typeof value === "string" && ["nan", "inf", "-inf"].includes(value) ? value : "unavailable" };
}

/** @param {ChartKey} key @param {Bucket} bucket @returns {TraceMark} */
function bucketMark(key, bucket) {
  const { range, min, max, count, nan, posinf, neginf, masked } = bucket;
  if (count === 1 && min) return { step: min.step, ...reading(key, min), sample: min };
  const lower = min && reading(key, min);
  const upper = max && reading(key, max);
  const flags = [[nan, "nan"], [posinf, "+inf"], [neginf, "−inf"], [masked, "masked"]]
    .filter(([n]) => n).map(([n, label]) => n + " " + label);
  if (lower?.flag === "Outside scale" || upper?.flag === "Outside scale") flags.push("Outside scale");
  return { step: range.from_step, range, count, actual: bucket.actual, flag: flags.join(", "), y: null,
    low: lower?.y, high: upper?.y };
}

/** @param {ChartKey} key @param {RecordDescriptor} item @param {PanelItem | undefined} sample */
export function selectedAmount(key, item, sample) {
  if (!sample || key === "experts") return null;
  return key === "imbalance" ? expertColumn(item, sample).peak : reading(key, sample).y;
}

/** @overload @param {ChartKey} key @param {MeasurementPage} page @returns {TraceMark[]} */
/** @overload @param {ProbeSeries["key"]} key @param {ProbeSeries} page @returns {ProbeMark[]} */
/** @param {ChartKey} key @param {MeasurementPage | (ProbeSeries & {mode?:never})} page @returns {DisplayMark[]} */
export function traceMarks(key, page) {
  /** @type {DisplayMark[]} */
  const marks = key === "imbalance" && page.mode !== "overview" ? expertColumns(/** @type {SamplePage | TilePage} */ (page)).map(({ step, sample, peak, idle }) =>
    ({ step, sample, y: peak, flag: idle ? "No traffic" : peak == null && page.mode !== "tile" ? "Incomplete population" : "" }))
    : page.mode === "overview" ? page.items.map((bucket) => bucketMark(key, bucket))
    : page.items.map((sample) => ({ step: sample.step, sample, ...reading(key, sample) }));
  marks.sort((a, b) => Number(BigInt(a.step) - BigInt(b.step)));
  const continuous = !["busy", "power", "temperature", "memory", "logged", "clip", "lr", "loss"].includes(key);
  for (const [i, mark] of marks.entries()) {
    const prev = marks[i - 1];
    mark.join = continuous && mark.y != null && prev?.y != null && BigInt(mark.step) === BigInt(prev.step) + 1n &&
      marks[i - 2]?.step !== prev.step && marks[i + 1]?.step !== mark.step &&
      prev.sample.displaced === mark.sample.displaced;
  }
  return marks;
}

/** @param {unknown} value */
function finiteValue(value) {
  return integer(value) || Number.isFinite(value) ? Number(value) : NaN;
}

/** @param {number | string} value */
function edge(value) {
  return integer(value) ? BigInt(value) : value;
}

/** @param {unknown} value @returns {value is Count} */
function count(value) {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 || typeof value === "string" && /^\d+$/.test(value);
}

/** @param {Count} value @param {number} limit */
function exceeds(value, limit) {
  return typeof value === "number" ? value > limit : integer(value) && BigInt(value) > limit;
}

/** @param {Count | bigint} value @param {Count | bigint} total */
export function countRatio(value, total) {
  if (!Number(total)) return 0;
  if (Number.isFinite(Number(value)) && Number.isFinite(Number(total))) return Number(value) / Number(total);
  const scale = 10n ** 16n;
  return Number(BigInt(value) * scale / BigInt(total)) / Number(scale);
}

/** @param {Bin[]} bins */
export function histogramHeights(bins) {
  const high = bins.reduce((max, [, n]) => BigInt(n) > BigInt(max) ? n : max, /** @type {Count} */ (1));
  return bins.map(([, n]) => countRatio(n, high));
}

/** @param {DisplaySample | undefined} sample @returns {{ bins: Bin[], tails: Bin[] } | null} */
export function histogram(sample) {
  const value = sample?.value;
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const counts = value.counts;
  if (!Array.isArray(counts) || !counts.length || counts.length > 128 || !counts.every(count)) return null;
  /** @type {Count[]} */
  let edges;
  /** @type {Bin[]} */
  let tails;
  if (Array.isArray(value.edges)) {
    if (!value.edges.every((n) => integer(n) || typeof n === "number")) return null;
    edges = value.edges;
    if (!count(value.underflow) || !count(value.overflow) || !count(value.nan) ||
        !count(value.posinf) || !count(value.neginf)) return null;
    tails = [["Below", value.underflow], ["Above", value.overflow], ["NaN", value.nan], ["+∞", value.posinf], ["−∞", value.neginf]];
    if (!count(value.finite) ||
        counts.reduce((n, c) => n + BigInt(c), BigInt(value.underflow) + BigInt(value.overflow)) !== BigInt(value.finite)) return null;
  } else {
    const { lo, hi, nonfinite } = value;
    if (!count(nonfinite) || typeof lo !== "number" || typeof hi !== "number" || !Number.isFinite(lo) || !Number.isFinite(hi)) return null;
    tails = [["Nonfinite", nonfinite]];
    if (hi === lo && counts.every((c) => c === 0)) return { bins: [], tails };
    edges = counts.map((_, i) => lo + (hi - lo) * i / counts.length).concat(hi);
  }
  if (edges.length !== counts.length + 1 || !edges.every((x, i) => (integer(x) || Number.isFinite(x)) && (!i || edge(x) > edge(edges[i - 1])))) return null;
  /** @type {Bin[]} */
  const bins = counts.map((n, i) => ["[" + edges[i] + ", " + edges[i + 1] + (i === counts.length - 1 ? "]" : ")"), n]);
  return { bins, tails };
}

/**
 * @template {PanelItem} T
 * @param {Descriptor | undefined} item
 * @param {T} sample
 * @returns {Omit<ExpertColumn, "sample"> & { sample: T }}
 */
export function expertColumn(item, sample) {
  const values = sample.status === "available" && Array.isArray(sample.value)
    ? sample.value.map((n, i) => count(n) && sample.mask?.[i] !== false ? n : null) : [];
  const complete = values.length && values.length === item?.shape?.[0] && values.every((n) => n != null) &&
    !sample.projection_omitted && sample.omitted !== null && !sample.omitted;
  const total = complete ? values.reduce((sum, n) => sum + BigInt(n), 0n) : null;
  const max = values.reduce(/** @param {Count} peak */ (peak, n) =>
    n != null && BigInt(n) > BigInt(peak) ? n : peak, 0);
  const peak = total ? countRatio(BigInt(max) * BigInt(values.length), total) : null;
  return { sample, step: sample.step, values, peak, idle: total === 0n, max };
}

/** @param {SamplePage | TilePage} page @returns {ExpertColumn[]} */
export function expertColumns(page) {
  return page.items.map((sample) => expertColumn(page.descriptor, sample))
    .sort((a, b) => Number(BigInt(a.step) - BigInt(b.step)));
}

/** @param {readonly ExpertColumn[]} columns @returns {Count} */
export function expertScale(columns) {
  return columns.reduce((high, column) => BigInt(column.max) > BigInt(high) ? column.max : high, /** @type {Count} */ (0));
}

/** @param {DisplayShape | undefined} item @param {DisplaySample | undefined} sample */
export function matrixCells(item, sample) {
  if (!item?.shape || !Array.isArray(sample?.value)) return null;
  const [height, width] = item.shape;
  const { value, mask } = sample;
  if (value.length !== height * width || mask?.length !== height * width) return null;
  return Array.from({ length: height }, (_, row) =>
    Array.from({ length: width }, (_, col) => {
      const i = row * width + col;
      return mask[i] ? value[i] : "masked";
    }));
}

/** @param {DisplayShape} item @param {DisplaySample | undefined} sample @returns {MatrixDisplay | null} */
export function matrixDisplay(item, sample) {
  const rows = matrixCells(item, sample);
  if (!rows || !item.shape) return null;
  const cells = rows.slice(0, 128).map((row) => row.slice(0, 256).map((value) => {
    const y = finiteValue(value);
    return { value, y, outside: integer(value) && !Number.isFinite(y) };
  }));
  const high = Math.max(1, ...cells.flatMap((row) => row.map(({ y }) => Number.isFinite(y) ? Math.abs(y) : 0)));
  const clipped = item.shape[0] > cells.length || item.shape[1] > cells[0].length;
  return { cells, high, clipped, outside: cells.some((row) => row.some((cell) => cell.outside)) };
}

/**
 * @param {ChartSlot} slot
 * @param {RecordDescriptor} item
 * @param {string} generation
 * @param {string} [attempt]
 * @param {boolean} [exact]
 * @returns {MeasurementQuery}
 */
export function chartQuery(slot, item, generation, attempt, exact = false) {
  /** @type {Pick<MeasurementQuery, "id" | "rank" | "generation" | "attempt"> & { field?: string }} */
  const query = { id: item.id, rank: item.rank, generation };
  if (attempt != null) query.attempt = attempt;
  if (slot.key === "experts" || slot.key === "imbalance") {
    if (!item.shape) throw new TypeError();
    if (item.shape[0] > 128) return { ...query, mode: "tile", limit: 256 };
  } else if (!exact && exceeds(item.count, 256) && !["distribution", "matrix"].includes(slot.key)) {
    if (slot.key === "clip") query.field = "norm";
    return { ...query, mode: "overview" };
  }
  return { ...query, mode: "rows", limit: 256 };
}

/** @param {unknown} n @returns {n is string} */
const coordinate = (n) => typeof n === "string" && /^-?\d{1,20}$/.test(n);
/** @param {MeasurementRange} range @param {unknown} step */
function contains(range, step) {
  return coordinate(step) && coordinate(range?.from_step) && coordinate(range?.to_step) &&
    BigInt(range.from_step) <= BigInt(step) && BigInt(step) < BigInt(range.to_step);
}

/** @param {DiscoveryQuery} query @param {DiscoveryPage} page */
export function chartMatches(query, page) {
  if (query.generation !== page.generation) return false;
  if (query.mode !== "overview") {
    if (!measurementMatches(query, page)) return false;
    return query.mode !== "tile" || page.mode === "tile" && page.expert_from >= 0 && page.expert_to > page.expert_from &&
      page.expert_to <= page.total_experts && page.expert_to - page.expert_from <= 128 &&
      page.total_experts === page.descriptor.shape?.[0];
  }
  if (page.mode !== query.mode) return false;
  const { descriptor, items } = page;
  if (page.id !== query.id || descriptor?.id !== query.id ||
      page.rank !== query.rank || descriptor.rank !== query.rank || page.resolution !== "exact" ||
      page.history !== (query.attempt == null ? "resolved" : "historical") ||
      query.attempt != null && query.attempt !== descriptor.attempt || !Array.isArray(items)) return false;
  if (page.status === "scanning") return items.length === 0;
  return page.effective_buckets != null && items.length <= page.effective_buckets && page.effective_buckets <= page.requested_buckets &&
    page.requested_buckets <= 1024 && items.every(({ range, actual, min, max, count }) =>
      exceeds(count, 0) && contains(range, actual?.from_step) && coordinate(actual.to_step) &&
      BigInt(actual.to_step) <= BigInt(range.to_step) && BigInt(actual.from_step) < BigInt(actual.to_step) &&
      [min, max].every((point) => point == null || contains(actual, point.step)));
}

/**
 * @param {string} run
 * @param {RunData} data
 * @param {CatalogQuery | undefined} query
 * @param {number} rank
 * @returns {GridTraining | null}
 */
export function gridTraining(run, data, query, rank) {
  if (!query || data.old || data.stepsChanged) return null;
  const source = data.ranks.find((entry) => entry.rank === rank);
  const stored = storedTip(data, rank);
  if (!source || partsChanged(source) || data.statusMissing && !stored || !stored && (!Number.isSafeInteger(source.attempt) || !Number.isSafeInteger(source.last_step))) return null;
  const historical = query.attempt != null;
  const attempt = historical ? query.attempt : String(stored?.attempt ?? source.attempt);
  const first = historical ? Number.MIN_SAFE_INTEGER : stored?.first ?? data.first;
  const last = historical ? Number.MAX_SAFE_INTEGER : stored?.step ?? data.last;
  if (first == null || last == null) return null;
  /** @type {GridTraining["target"]} */
  const target = (step) => ({ run, rank, history: historical ? "historical" : "resolved", sample: { step, attempt } });
  const basis = inspectionBasis(data.ranks, rank, stored);
  return { first, last, rank, attempt: query.attempt, latest: historical ? null : source.last_step, basis, target,
    coordinate: (step) => historical ? { ...target(step), basis } : { run, rank, history: "resolved", sample: { step }, basis } };
}

// A resolved coordinate spans attempts, including a retained prefix after a restart.
/** @param {string} run @param {GridTraining | null} scope @param {InspectionPoint | null | undefined} point */
export function gridCoordinate(run, scope, point) {
  if (!scope || !point || point.stale || point.run !== run || point.rank !== scope.rank ||
      point.launch != null || point.group != null || point.sample.attempt == null) return "";
  const attempt = point.history === "historical" ? point.sample.attempt : undefined;
  return attempt === scope.attempt ? point.sample.step : "";
}

// The historical page alone cannot establish which attempt currently wins.
/**
 * @param {RowsPage} page
 * @param {InspectionPoint} point
 * @param {number} at
 * @param {RowsPage | null} [resolved]
 * @returns {GridTrainingResult | null}
 */
export function gridTrainingRow(page, point, at, resolved) {
  const { basis, history, sample } = point;
  const latest = page?.stored_through;
  if (!Array.isArray(page?.rows) || !latest || !Number.isSafeInteger(latest.step) || !Number.isSafeInteger(latest.attempt)) return null;
  if (basis && (latest.attempt !== basis.attempt || (basis.stored ? latest.step !== basis.last : latest.step < (basis.last ?? 0)))) return null;
  let rows = page.rows;
  if (history === "historical") {
    const coordinate = { ...point, sample: { step: sample.step } };
    if (point.latest || sample.attempt == null || rows.some((row) => !trainingRow({ rows: [row] }, coordinate))) return null;
    rows = rows.filter((row) => String(row.attempt) === sample.attempt);
    if (!rows.length && page.next_page_token) return { status: "more", token: page.next_page_token };
  } else if (page.next_page_token || history !== "resolved" || sample.attempt == null && !basis) return null;
  if (!rows.length && !point.latest && basis) return { status: "no_sample" };
  const row = trainingRow({ rows }, point);
  if (!row || point.latest && (sample.attempt == null || latest.step !== row.step || latest.attempt !== row.attempt)) return null;
  /** @type {GridTrainingResult} */
  const selected = { ...point, sample: { ...sample, attempt: String(row.attempt) }, status: "available", at };
  if (history === "historical" && resolved !== undefined) {
    if (resolved?.stored_through?.step !== latest.step || resolved.stored_through.attempt !== latest.attempt ||
        !Array.isArray(resolved.rows) || resolved.next_page_token) return null;
    const winner = trainingRow(resolved, { ...point, sample: { step: sample.step } });
    if (resolved.rows.length && !winner) return null;
    return { ...selected, displaced: winner?.attempt !== row.attempt };
  }
  return selected;
}

/** @param {string} run @param {MeasurementPage} page @param {string} step @param {Measurement | InspectionPoint} [origin] */
export function gridTarget(run, page, step, origin) {
  const { id, rank, generation, history, descriptor } = page;
  /** @type {InspectionPoint["sample"] & { attempt: string }} */
  const sample = { step, attempt: descriptor.attempt };
  const row = origin && "sample" in origin ? origin.id === id && (origin.item ?? origin.sample) : origin;
  if (row && ("status" in row || row.occurrence || row.seq != null || row.ordinal != null)) {
    Object.assign(sample, { seq: row.seq, ordinal: row.ordinal, occurrence: true });
  }
  return { run, rank, id, entity: descriptor.entity, generation, history, sample };
}

/** @param {RecordDescriptor} source @param {SamplePage | null} page */
export function refusalCoverage(source, page) {
  if (!page || page.descriptor.attempt !== source.attempt || page.descriptor.entity !== source.entity) {
    return { rows: [], partial: true };
  }
  const rows = page.items;
  const partial = !!page.next_page_token || !page.complete &&
    (page.omitted !== 0 || rows.length !== source.count || !!page.support_gap);
  return { rows, partial };
}

/** @param {readonly (SamplePage | null)[]} answers @returns {PanelReading} */
export function refusalResult(answers) {
  const refusals = answers.flatMap((page) => page?.items || []);
  if (refusals.length) return { status: "refused", refusals };
  return { status: answers.every((page) => page?.status === "no_sample") ? "no_sample" : "unknown" };
}

/** @param {PanelPage} page @param {InspectionPoint} point @returns {PanelReading} */
export function panelReading(page, point) {
  const result = resolveReading(page, point);
  if (page.refusals?.length && ["unknown", "no_sample"].includes(result.status)) {
    const matches = page.refusals.filter((row) => row.step === point.sample.step && row.attempt === point.sample.attempt);
    if (matches.length) return { status: "refused", refusals: matches };
  }
  if (result.status === "no_sample" && page.unreadRefusals?.length) {
    return { status: "unknown", sources: page.unreadRefusals };
  }
  return result;
}

/** @param {PanelPage} page @param {InspectionPoint} point @returns {PanelReading} */
function resolveReading(page, point) {
  const scope = gridTarget(point.run, page, point.sample.step);
  if (!inspectedHere({ pin: point }, scope)) return { status: "unavailable" };
  const own = point.id === page.id;
  if (point.stale) {
    const previous = own && point.item && Number.isFinite(point.at) && point.generation === page.generation &&
      matchesSample({ ...point.sample, occurrence: true }, point.item);
    return previous ? { status: "unavailable", previous: point.item } : { status: "unavailable" };
  }
  const sample = own ? point.sample : { step: point.sample.step };
  if (own && point.status) {
    if (!point.item) return { status: point.status };
    if (matchesSample({ ...sample, occurrence: true }, point.item)) {
      return { status: point.status, item: point.item };
    }
  }
  const complete = page.complete && !page.next_page_token && !page.page_token;
  if (page.mode !== "overview") return stepReading(page.items, sample, complete);
  const bucket = page.items.find(({ range }) => contains(range, sample.step));
  if (bucket && (exceeds(bucket.count, 1) || !bucket.min || page.descriptor.family === "clipping")) return { status: "bucket", range: bucket.range };
  const singles = page.items.flatMap((b) => b.count === 1 && b.min ? [{ ...b.min, attempt: page.descriptor.attempt }] : []);
  return stepReading(singles, sample, complete && !page.thinned);
}

/** @param {readonly DisplayMark[]} marks @param {StepRange} range */
export function visibleTrace(marks, range) {
  return marks.filter((mark) => mark.range
    ? Number(mark.actual.from_step) >= range.first && Number(mark.actual.to_step) <= range.last + 1
    : Number(mark.step) >= range.first && Number(mark.step) <= range.last);
}

/**
 * @param {ChartKey} key
 * @param {readonly DisplayMark[]} marks
 * @param {StepRange} range
 * @param {number} width
 * @param {number | null} [population]
 * @param {number} [spacing]
 */
export function plotAxes(key, marks, range, width, population, spacing = 84) {
  const { first, last } = range;
  const values = marks.flatMap((m) => [m.low, m.high, m.y]).filter(/** @returns {value is number} */ (value) => Number.isFinite(value));
  if (population) values.push(0, population);
  if (key === "mean" || key === "zeros" || key === "busy") values.push(0);
  if (key === "zeros" || key === "busy") values.push(100);
  let low = values.length ? Math.min(...values) : 0;
  let high = values.length ? Math.max(...values) : 1;
  if (low !== high && new Set([low, low / 2 + high / 2, high].map(formatNumber)).size < 3) {
    low = Math.min(0, low);
    high = Math.max(0, high);
  }
  const scale = Math.max(Math.abs(low), Math.abs(high)) || 1;
  /** @param {number} value */
  const y = (value) => low === high ? 0.5 : (high / scale - value / scale) / (high / scale - low / scale);
  const mid = low < 0 && high > 0 ? 0 : low / 2 + high / 2;
  const position = y(mid);
  // One eighth of the 144px scale leaves 18px between 12px labels.
  const levels = high === low ? [low] : Math.min(position, 1 - position) < 1 / 8 ? [low, high] : [low, mid, high];
  const gap = Math.max(spacing, Math.max(String(first).length, String(last).length) * 10);
  return { low, high, x: /** @param {number} step */ (step) => (step - first + 0.5) / (last - first + 1), y, levels,
    ticks: niceTicks(first, last, Math.max(1, Math.floor(width / gap))) };
}

/**
 * @param {StepRange} range
 * @param {string | null | undefined} step
 * @param {number} direction
 * @param {StepRange} [extent]
 */
export function zoomRange(range, step, direction, extent = range) {
  const center = step == null ? Math.floor((range.first + range.last) / 2) : Number(step);
  const zoom = inspectionZoom(extent, range, center, direction > 0);
  return zoom ? { first: zoom.from, last: zoom.to } : extent;
}

/** @param {Pick<RunData,"first"|"last">} data @param {Partial<Pick<Descriptor,"first"|"last">>} item */
export function plotExtent(data, item) {
  const starts = [data.first, item.first?.step].filter((n) => n != null).map(Number);
  const ends = [data.last, item.last?.step].filter((n) => n != null).map(Number);
  const first = Math.min(...starts);
  const last = Math.max(...ends);
  if (!Number.isSafeInteger(first) || !Number.isSafeInteger(last) || first > last ||
      Number.isInteger(first + 0.5) || Number.isInteger(last + 0.5)) return null;
  return { first, last };
}

/** @param {...unknown} parts */
const join = (...parts) => parts.filter(Boolean).join(" · ");

/** @param {ChartSlot} slot @param {PanelItem} row */
function compactTime(slot, row) {
  const clock = observationTime(row, slot.item || {}, slot.at ?? NaN);
  if (!clock) return "";
  const age = clock.age == null ? "age unknown" : clock.age < 86400 ? clock.age.toFixed(2) + " s old" :
    Math.floor(clock.age / 86400) + " d old";
  return join("Observed " + clock.observed + " s", age, "window " + (clock.window ?? "unknown"));
}

/** @param {ChartSlot} slot @param {PanelItem} row */
function refusalLabel(slot, row) {
  return join(row.status === "awaiting_sample" && "Observer activity", row.reason || row.status,
    compactTime(slot, row) || "Age unknown · window unknown");
}

/**
 * @param {ChartSlot} slot
 * @param {PanelReading | { item: PanelItem, status?: never, refusals?: never, before?: never, after?: never }} result
 * @param {boolean} [details]
 * @param {boolean} [full]
 */
export function panelValue(slot, result, details = true, full = details) {
  if (result.refusals) return result.refusals.map((row) => refusalLabel(slot, row)).join(" · ");
  if (result.item?.reason) return refusalLabel(slot, result.item);
  if (result.status === "bucket") return "Bucket [" + result.range.from_step + ", " + result.range.to_step + ")";
  if (!result.item) return join(result.status === "no_sample" ? "No sample" : result.status,
    result.before && "Previous " + result.before, result.after && "Next " + result.after);
  const item = result.item;
  const [{ value, context: detail }] = sampleRows([item]);
  const context = details ? join(detail, timingNote(item, slot.item || {}, slot.at ?? NaN)) : compactTime(slot, item);
  if (slot.key === "distribution") {
    const data = histogram(item);
    if (!data) return "Unsupported distribution";
    return join(data.bins.length + " bins", details && [...data.bins, ...data.tails].map(([label, n]) => label + " " + n).join(", "), context);
  }
  if (slot.key === "matrix") {
    const cells = matrixCells(slot.item, item);
    return cells ? join(slot.item?.shape?.join(" × "), details && cells.map((row) => row.join(", ")).join(" / "), context) : "Unavailable";
  }
  if (slot.key === "experts" || slot.key === "imbalance") {
    const { idle, peak, values } = expertColumn(slot.item, item);
    const full = slot.page?.mode === "tile" && values.length === slot.item?.shape?.[0];
    const scope = full && "All " + values.length + " experts";
    if (slot.key === "imbalance") {
      const band = slot.page?.mode === "tile" && !full;
      return join(scope, band ? "Partial band" : peak ?? (idle ? "No traffic" : "Incomplete population"), context);
    }
    if (!values.length) return "Unavailable";
    return join(scope, full && peak != null && "Peak / mean " + peak, idle ? "No traffic" : !full && plural(values.length, "expert", "experts"),
      (details || values.length <= 8) && values.map((n) => n == null ? "masked" : details ? n : compactNumber(n)).join(", "), context);
  }
  const { text: exact, flag, y } = reading(slot.key, item);
  const text = full ? exact : y != null && typeof item.value === "number" ? formatNumber(y) : compactNumber(exact);
  const limit = item.value && typeof item.value === "object" && !Array.isArray(item.value) ? item.value.limit : null;
  const label = slot.key === "clip" ? "Norm " + (text ?? flag) + " · limit " + (limit ?? "unknown") : null;
  const amount = text == null ? flag || value : text + (slot.unit ? " " + slot.unit : "");
  return join(label || amount, !details && text && flag, context);
}

/** @param {ChartSlot} slot @param {InspectionPoint} point @param {PanelReading} result @param {boolean} [full] */
export function gridLabel(slot, point, result, full = false) {
  if (result.previous && point.at != null) {
    return join("Step " + point.sample.step, "Last known", panelValue(slot, { item: result.previous }, false, full), "Read " + utcText(point.at));
  }
  const { item } = result;
  return join("Step " + point.sample.step, item?.seq != null && "Seq " + item.seq,
    item?.ordinal != null && "Ordinal " + item.ordinal, item?.displaced && "Displaced", panelValue(slot, result, false, full));
}

/** @param {ChartSlot} slot @param {PanelPage} page */
export function panelNote(slot, page) {
  const wide = page.items.some((row) => {
    if ("range" in row) return integer(row.min?.value) || integer(row.max?.value);
    const value = row.value;
    if (Array.isArray(value)) return value.some(integer);
    if (!value || typeof value !== "object") return integer(value);
    return Array.isArray(value.counts) && value.counts.some(integer) || Array.isArray(value.edges) && value.edges.some(integer);
  });
  const counts = page.mode === "overview" ? plural(page.items.length, "bucket", "buckets") : plural(page.items.length, "row", "rows");
  const refusals = (page.refusals || []).slice(0, 4).map((row) =>
    (row.status === "awaiting_sample" ? "Observer " : "") + (row.reason || row.status) + " at " + row.step);
  return join(counts, ...refusals, page.unreadRefusals?.length && "Partial activity records", wide && "Approximate scale · exact table", page.mode === "tile" && "Experts " + (page.expert_from + 1) + "–" + page.expert_to + " of " + page.total_experts,
    page.history === "historical" && "Historical", page.thinned && "Extrema only", page.next_page_token && "More pages",
    !page.complete && "Partial", page.omitted == null ? "Unknown omissions" : page.omitted && page.omitted + " omitted",
    page.projection_omitted && page.projection_omitted + " withheld", page.support_gap && "Gap at " + page.support_gap.step,
    page.status !== "available" && page.status, slot.reason);
}

/** @param {readonly RankDot[]} dots */
export function rankPositions(dots) {
  const first = Math.min(0, ...dots.map((d) => d.step));
  const span = Math.max(1, Math.max(...dots.map((d) => d.step)) - first);
  return dots.map((dot) => ({ ...dot, x: (dot.step - first) / span }));
}

/** @param {readonly Rank[]} ranks @returns {RankDot[]} */
export function rankDots(ranks) {
  return ranks.slice(0, 100).flatMap((peer) => peer.last_step != null && Number.isSafeInteger(peer.last_step)
    ? [{ rank: peer.rank, step: peer.last_step }] : []);
}

/** @param {RunData} data @param {RecordDescriptor} item @param {CatalogQuery} query @returns {StepRange[]} */
export function gridSpans(data, item, query) {
  if (query.attempt != null || data.stepsChanged || data.old) return [];
  const rank = data.ranks.find((peer) => peer.rank === item.rank);
  if (!rank || partsChanged(rank) || !Number.isSafeInteger(rank.attempt) || String(rank.attempt) !== item.attempt) return [];
  return data.incidents.filter(/** @returns {event is typeof event & { step: number }} */ (event) => event.rank === item.rank && Number.isSafeInteger(event.step) &&
    Number.isSafeInteger(event.attempt) && String(event.attempt) === item.attempt)
    .flatMap((event) => Array.isArray(event.spike_steps) && event.spike_steps.length
      ? event.spike_steps.filter(Number.isSafeInteger).map((step) => ({ first: step, last: step }))
      : [{ first: event.step, last: event.last_step ?? event.step }]);
}

/** @param {Descriptor} item @param {readonly Descriptor[]} items */
export function gradientTiming(item, items) {
  /** @param {Descriptor} d */
  const total = (d) => d.reader === "record" && d.family === "training" && d.kind === "scalar" &&
    d.attachment === "training" && d.source === "record" && d.version === 1 && d.entity == null && d.status === "available";
  if (!total(item)) return null;
  if (item.name === "clip_grad_norm") return "pre";
  if (item.name !== "grad_norm") return null;
  return item.complete && items.some(d => total(d) && d.complete && exceeds(d.count, 0) &&
    d.name === "clip_grad_norm" && d.rank === item.rank && d.attempt === item.attempt) ? "default" : "observed";
}

/** @param {ReadableEntry} entry @param {ChartSlot} slot @param {readonly Descriptor[]} items */
export function gridCaption(entry, slot, items) {
  const timing = gradientTiming(entry.item, items);
  const name = timing === "pre" ? "Pre-clip total" : timing === "default" ? "Observed total · post-clip by default" :
    timing === "observed" ? "Observed total" : entry.name;
  const entity = entry.entity && (slot.key === "lr" ? "Rate index " + entry.entity : entry.entity);
  return join(name, entity, slot.unit || entry.units);
}

/** @param {MetricEntry} entry @param {ChartSlot} slot */
export function gridSource(entry, slot) {
  const { item } = entry;
  const label = item.family === "system" || item.family === "measurement" ? entry.source : entry.family;
  const scope = item.population && ["job", "rank", "all", "process", "shared", "device", "whole", "shard", "group", "local", "global"]
    .includes(item.population) && "Population " + item.population;
  const cadence = typeof item.cadence === "string" && ["poll", "call", "flush"].includes(item.cadence) && item.cadence;
  const entity = entry.entity && (slot.key === "lr" ? "Rate index " + entry.entity : entry.entity);
  return join(entry.name, entity, "Observer " + item.rank, label, slot.key === "loss" && "Contribution counts unverified", scope, item.process != null && "Process " + item.process,
    Array.isArray(item.group) && "Group " + item.group.join(", "), cadence, slot.unit || entry.units,
    gradientTiming(item, []) === "observed" && "Automatic capture reads gradients before the optimizer step. Manual capture can run before clipping.");
}
