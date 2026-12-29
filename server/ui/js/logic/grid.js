import { partsChanged } from "./reports.js";
import { niceTicks } from "./ribbon.js";
import { formatNumber, plural } from "./words.js";
import { isProbeRecord, inspectionBasis, matchesSample, observationTime, trainingRow, inspectedHere, stepReading, inspectionZoom, timingNote } from "./selection.js";
import { measurementMatches, metricEntry, sampleRows } from "./catalog.js";

const groups = [
  ["Training", [
    ["gradient", "Gradient norm", "L2", "training.grad_norm training.clip_grad_norm parameter.grad_norms", "Record gradients or a pre-clip norm"],
    ["loss", "Training loss", "", "backward.*", "Record the backward objective"],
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

export function chartGroups(items) {
  const entries = items.filter((item) => !isProbeRecord(item)).map(metricEntry).filter((entry) => entry.readable);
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

export function refusalSources(slot, item) {
  if (item.family !== "system") return [];
  return slot.refused.filter((other) => other.rank === item.rank && other.attempt === item.attempt && (
    slot.key === "busy" && other.name === "activity" && other.source === "record" && other.entity == null ||
    ["name", "entity", "population", "source", "clock", "attachment", "cadence", "process", "version"].every((k) => other[k] === item[k])));
}

const conversion = { zeros: 100, memory: 1 / 1073741824, duration: 1000 };

const integer = (value) => typeof value === "string" && /^-?\d{1,4300}$/.test(value);

export function compactNumber(value) {
  if (!integer(value) || value.length <= 32) return value;
  const digits = value.length - Number(value.startsWith("-"));
  return value.slice(0, 10) + "… (" + digits + " digits)";
}

function reading(key, sample) {
  if (sample.status && sample.status !== "available") return { y: null, flag: sample.status };
  const value = key === "clip" && typeof sample.value === "object" ? sample.value?.norm : sample.value;
  const number = finiteValue(value) * (conversion[key] || 1);
  if (Number.isFinite(number)) return { y: number, text: integer(value) && !conversion[key] ? value : String(number) };
  if (integer(value)) return { y: null, flag: "Outside scale", text: value };
  return { y: null, flag: ["nan", "inf", "-inf"].includes(value) ? value : "unavailable" };
}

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

export function selectedAmount(key, item, sample) {
  if (!sample || key === "experts") return null;
  return key === "imbalance" ? expertColumn(item, sample).peak : reading(key, sample).y;
}

export function traceMarks(key, page) {
  const marks = key === "imbalance" ? expertColumns(page).map(({ step, sample, peak, idle }) =>
    ({ step, sample, y: peak, flag: idle ? "No traffic" : peak == null && page.mode !== "tile" ? "Incomplete population" : "" }))
    : page.mode === "overview" ? page.items.map((bucket) => bucketMark(key, bucket))
    : page.items.map((sample) => ({ step: sample.step, sample, ...reading(key, sample) }));
  marks.sort((a, b) => Number(BigInt(a.step) - BigInt(b.step)));
  const continuous = !["busy", "power", "temperature", "memory", "logged", "clip"].includes(key);
  for (const [i, mark] of marks.entries()) {
    const prev = marks[i - 1];
    mark.join = continuous && mark.y != null && prev?.y != null && BigInt(mark.step) === BigInt(prev.step) + 1n &&
      marks[i - 2]?.step !== prev.step && marks[i + 1]?.step !== mark.step &&
      prev.sample.displaced === mark.sample.displaced;
  }
  return marks;
}

function finiteValue(value) {
  return integer(value) || Number.isFinite(value) ? Number(value) : NaN;
}

function edge(value) {
  return integer(value) ? BigInt(value) : value;
}

function count(value) {
  return Number.isSafeInteger(value) && value >= 0 || typeof value === "string" && /^\d+$/.test(value);
}

export function countRatio(value, total) {
  if (!Number(total)) return 0;
  if (Number.isFinite(Number(value)) && Number.isFinite(Number(total))) return Number(value) / Number(total);
  const scale = 10n ** 16n;
  return Number(BigInt(value) * scale / BigInt(total)) / Number(scale);
}

export function histogramHeights(bins) {
  const high = bins.reduce((max, [, n]) => BigInt(n) > BigInt(max) ? n : max, 1);
  return bins.map(([, n]) => countRatio(n, high));
}

export function histogram(sample) {
  const value = sample?.value;
  const counts = value?.counts;
  if (!Array.isArray(counts) || !counts.length || counts.length > 128 || !counts.every(count)) return null;
  let edges = value.edges;
  let tails;
  if (Array.isArray(edges)) {
    tails = [["Below", value.underflow], ["Above", value.overflow], ["NaN", value.nan], ["+∞", value.posinf], ["−∞", value.neginf]];
    if (!tails.every(([, n]) => count(n)) || !count(value.finite) ||
        counts.reduce((n, c) => n + BigInt(c), BigInt(value.underflow) + BigInt(value.overflow)) !== BigInt(value.finite)) return null;
  } else {
    const { lo, hi, nonfinite } = value;
    if (!count(nonfinite) || !Number.isFinite(lo) || !Number.isFinite(hi)) return null;
    tails = [["Nonfinite", nonfinite]];
    if (hi === lo && counts.every((c) => c === 0)) return { bins: [], tails };
    edges = counts.map((_, i) => lo + (hi - lo) * i / counts.length).concat(hi);
  }
  if (edges.length !== counts.length + 1 || !edges.every((x, i) => (integer(x) || Number.isFinite(x)) && (!i || edge(x) > edge(edges[i - 1])))) return null;
  const bins = counts.map((n, i) => ["[" + edges[i] + ", " + edges[i + 1] + (i === counts.length - 1 ? "]" : ")"), n]);
  return { bins, tails };
}

export function expertColumn(item, sample) {
  const values = sample.status === "available" && Array.isArray(sample.value)
    ? sample.value.map((n, i) => count(n) && sample.mask?.[i] !== false ? n : null) : [];
  const complete = values.length && values.length === item?.shape?.[0] && !values.includes(null) &&
    !sample.projection_omitted && sample.omitted !== null && !sample.omitted;
  const total = complete ? values.reduce((sum, n) => sum + BigInt(n), 0n) : null;
  const max = values.reduce((peak, n) => n != null && BigInt(n) > BigInt(peak) ? n : peak, 0);
  const peak = total ? countRatio(BigInt(max) * BigInt(values.length), total) : null;
  return { sample, step: sample.step, values, peak, idle: total === 0n, max };
}

export function expertColumns(page) {
  return page.items.map((sample) => expertColumn(page.descriptor, sample))
    .sort((a, b) => Number(BigInt(a.step) - BigInt(b.step)));
}

export function expertScale(columns) {
  return columns.reduce((high, column) => BigInt(column.max) > BigInt(high) ? column.max : high, 0);
}

export function matrixCells(item, sample) {
  const [height, width] = item.shape;
  if (sample?.value?.length !== height * width || sample.mask?.length !== height * width) return null;
  return Array.from({ length: height }, (_, row) =>
    Array.from({ length: width }, (_, col) => {
      const i = row * width + col;
      return sample.mask[i] ? sample.value[i] : "masked";
    }));
}

export function matrixDisplay(item, sample) {
  const rows = matrixCells(item, sample);
  if (!rows) return null;
  const cells = rows.slice(0, 128).map((row) => row.slice(0, 256).map((value) => {
    const y = finiteValue(value);
    return { value, y, outside: integer(value) && !Number.isFinite(y) };
  }));
  const high = Math.max(1, ...cells.flatMap((row) => row.map(({ y }) => Number.isFinite(y) ? Math.abs(y) : 0)));
  const clipped = item.shape[0] > cells.length || item.shape[1] > cells[0].length;
  return { cells, high, clipped, outside: cells.some((row) => row.some((cell) => cell.outside)) };
}

export function chartQuery(slot, item, generation, attempt, exact = false) {
  const query = { id: item.id, rank: item.rank, generation };
  if (attempt != null) query.attempt = attempt;
  if (slot.key === "experts" || slot.key === "imbalance") {
    if (item.shape[0] > 128) return { ...query, mode: "tile", limit: 256 };
  } else if (!exact && item.count > 256 && !["distribution", "matrix"].includes(slot.key)) {
    if (slot.key === "clip") query.field = "norm";
    return { ...query, mode: "overview" };
  }
  return { ...query, mode: "rows", limit: 256 };
}

const coordinate = (n) => typeof n === "string" && /^-?\d{1,20}$/.test(n);
function contains(range, step) {
  return coordinate(step) && coordinate(range?.from_step) && coordinate(range?.to_step) &&
    BigInt(range.from_step) <= BigInt(step) && BigInt(step) < BigInt(range.to_step);
}

export function chartMatches(query, page) {
  if (query.generation !== page.generation) return false;
  if (query.mode !== "overview") {
    if (!measurementMatches(query, page)) return false;
    return query.mode !== "tile" || page.expert_from >= 0 && page.expert_to > page.expert_from &&
      page.expert_to <= page.total_experts && page.expert_to - page.expert_from <= 128 &&
      page.total_experts === page.descriptor.shape[0];
  }
  const { descriptor, items } = page;
  if (page.mode !== query.mode || page.id !== query.id || descriptor?.id !== query.id ||
      page.rank !== query.rank || descriptor.rank !== query.rank || page.resolution !== "exact" ||
      page.history !== (query.attempt == null ? "resolved" : "historical") ||
      query.attempt != null && query.attempt !== descriptor.attempt || !Array.isArray(items)) return false;
  if (page.status === "scanning") return items.length === 0;
  return items.length <= page.effective_buckets && page.effective_buckets <= page.requested_buckets &&
    page.requested_buckets <= 1024 && items.every(({ range, actual, min, max, count }) =>
      count > 0 && contains(range, actual?.from_step) && coordinate(actual.to_step) &&
      BigInt(actual.to_step) <= BigInt(range.to_step) && BigInt(actual.from_step) < BigInt(actual.to_step) &&
      [min, max].every((point) => point == null || contains(actual, point.step)));
}

export function gridTraining(run, data, query, rank) {
  if (!query || data.old || data.stepsChanged) return null;
  const source = data.ranks.find((entry) => entry.rank === rank);
  if (!source || !Number.isSafeInteger(source.attempt) || !Number.isSafeInteger(source.last_step)) return null;
  const historical = query.attempt != null;
  const attempt = historical ? query.attempt : String(source.attempt);
  const first = historical ? Number.MIN_SAFE_INTEGER : data.first;
  const last = historical ? Number.MAX_SAFE_INTEGER : data.last;
  const target = (step) => ({ run, rank, history: historical ? "historical" : "resolved", sample: { step, attempt } });
  const basis = inspectionBasis(data.ranks, rank);
  return { first, last, rank, attempt: query.attempt, latest: historical ? null : source.last_step, basis, target,
    coordinate: (step) => historical ? { ...target(step), basis } : { run, rank, history: "resolved", sample: { step }, basis } };
}

export function gridTrainingRow(page, point, at) {
  const { basis, history, sample } = point;
  const latest = page?.stored_through;
  if (!Array.isArray(page?.rows) || !Number.isSafeInteger(latest?.step) || !Number.isSafeInteger(latest.attempt)) return null;
  if (basis && (latest.attempt !== basis.attempt || latest.step < basis.last)) return null;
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
  return { ...point, sample: { ...sample, attempt: String(row.attempt) }, status: "available", at };
}

export function gridTarget(run, page, step, row) {
  const { id, rank, generation, history, descriptor } = page;
  const sample = { step, attempt: descriptor.attempt };
  if (row) Object.assign(sample, { seq: row.seq, ordinal: row.ordinal, occurrence: true });
  return { run, rank, id, entity: descriptor.entity, generation, history, sample };
}

export function refusalCoverage(source, page) {
  if (!page || page.descriptor.attempt !== source.attempt || page.descriptor.entity !== source.entity) {
    return { rows: [], partial: true };
  }
  const rows = page.items;
  const partial = !!page.next_page_token || !page.complete &&
    (page.omitted !== 0 || rows.length !== source.count || !!page.support_gap);
  return { rows, partial };
}

export function refusalResult(answers) {
  const refusals = answers.flatMap((page) => page?.items || []);
  if (refusals.length) return { status: "refused", refusals };
  return { status: answers.every((page) => page?.status === "no_sample") ? "no_sample" : "unknown" };
}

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

function resolveReading(page, point) {
  const scope = gridTarget(point.run, page, point.sample.step);
  if (point.stale || !inspectedHere({ pin: point }, scope)) return { status: "unavailable" };
  const own = point.id === page.id;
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
  if (bucket && (bucket.count > 1 || !bucket.min || page.descriptor.family === "clipping")) return { status: "bucket", range: bucket.range };
  const singles = page.items.filter((b) => b.count === 1 && b.min).map((b) => ({ ...b.min, attempt: page.descriptor.attempt }));
  return stepReading(singles, sample, complete && !page.thinned);
}

export function visibleTrace(marks, range) {
  return marks.filter((mark) => mark.range
    ? Number(mark.actual.from_step) >= range.first && Number(mark.actual.to_step) <= range.last + 1
    : Number(mark.step) >= range.first && Number(mark.step) <= range.last);
}

export function plotAxes(key, marks, range, width, population) {
  const { first, last } = range;
  const values = marks.flatMap((m) => [m.low, m.high, m.y]).filter(Number.isFinite);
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
  const y = (value) => low === high ? 0.5 : (high / scale - value / scale) / (high / scale - low / scale);
  const mid = low / 2 + high / 2;
  const levels = high === low ? [low] : [low, low < 0 && high > 0 ? 0 : mid, high];
  const gap = Math.max(84, Math.max(String(first).length, String(last).length) * 10);
  return { low, high, x: (step) => (step - first + 0.5) / (last - first + 1), y, levels,
    ticks: niceTicks(first, last, Math.max(1, Math.floor(width / gap))) };
}

export function zoomRange(range, step, direction, extent = range) {
  const center = step == null ? Math.floor((range.first + range.last) / 2) : Number(step);
  const zoom = inspectionZoom(extent, range, center, direction > 0);
  return zoom ? { first: zoom.from, last: zoom.to } : extent;
}

export function plotExtent(data, item) {
  const starts = [data.first, item.first?.step].filter((n) => n != null).map(Number);
  const ends = [data.last, item.last?.step].filter((n) => n != null).map(Number);
  const first = Math.min(...starts);
  const last = Math.max(...ends);
  if (!Number.isSafeInteger(first) || !Number.isSafeInteger(last) || first > last ||
      Number.isInteger(first + 0.5) || Number.isInteger(last + 0.5)) return null;
  return { first, last };
}

const join = (...parts) => parts.filter(Boolean).join(" · ");

function compactTime(slot, row) {
  const clock = observationTime(row, slot.item || {}, slot.at);
  if (!clock) return "";
  const age = clock.age == null ? "age unknown" : clock.age < 86400 ? clock.age.toFixed(2) + " s old" :
    Math.floor(clock.age / 86400) + " d old";
  return join("Observed " + clock.observed + " s", age, "window " + (clock.window ?? "unknown"));
}

function refusalLabel(slot, row) {
  return join(row.status === "awaiting_sample" && "Observer activity", row.reason || row.status,
    compactTime(slot, row) || "Age unknown · window unknown");
}

export function panelValue(slot, result, details = true) {
  if (result.refusals) return result.refusals.map((row) => refusalLabel(slot, row)).join(" · ");
  if (result.item?.reason) return refusalLabel(slot, result.item);
  if (result.status === "bucket") return "Bucket [" + result.range.from_step + ", " + result.range.to_step + ")";
  if (!result.item) return join(result.status === "no_sample" ? "No sample" : result.status,
    result.before && "Previous " + result.before, result.after && "Next " + result.after);
  const item = result.item;
  const [{ value, context: detail }] = sampleRows([item]);
  const context = details ? join(detail, timingNote(item, slot.item || {}, slot.at)) : compactTime(slot, item);
  if (slot.key === "distribution") {
    const data = histogram(item);
    if (!data) return "Unsupported distribution";
    return join(data.bins.length + " bins", details && [...data.bins, ...data.tails].map(([label, n]) => label + " " + n).join(", "), context);
  }
  if (slot.key === "matrix") {
    const cells = matrixCells(slot.item, item);
    return cells ? join(slot.item.shape.join(" × "), details && cells.map((row) => row.join(", ")).join(" / "), context) : "Unavailable";
  }
  if (slot.key === "experts" || slot.key === "imbalance") {
    const { idle, peak, values } = expertColumn(slot.item, item);
    const full = slot.page?.mode === "tile" && values.length === slot.item.shape[0];
    const scope = full && "All " + values.length + " experts";
    if (slot.key === "imbalance") {
      const band = slot.page?.mode === "tile" && !full;
      return join(scope, band ? "Partial band" : peak ?? (idle ? "No traffic" : "Incomplete population"), context);
    }
    if (!values.length) return "Unavailable";
    return join(scope, full && peak != null && "Peak / mean " + peak, idle ? "No traffic" : !full && plural(values.length, "expert", "experts"),
      (details || values.length <= 8) && values.map((n) => n == null ? "masked" : details ? n : compactNumber(n)).join(", "), context);
  }
  const { text: exact, flag } = reading(slot.key, item);
  const text = details ? exact : compactNumber(exact);
  const label = slot.key === "clip" ? "Norm " + (text ?? flag) + " · limit " + (item.value?.limit ?? "unknown") : null;
  const amount = text == null ? flag || value : text + (slot.unit ? " " + slot.unit : "");
  return join(label || amount, !details && text && flag, context);
}

export function gridLabel(slot, point, result) {
  const { item } = result;
  return join("Step " + point.sample.step, item?.seq != null && "Seq " + item.seq,
    item?.ordinal != null && "Ordinal " + item.ordinal, item?.displaced && "Displaced", panelValue(slot, result, false));
}

export function panelNote(slot, page) {
  const wide = page.items.some((row) => integer(row.value) || integer(row.min?.value) || integer(row.max?.value) ||
    Array.isArray(row.value) && row.value.some(integer) || row.value?.counts?.some(integer) || row.value?.edges?.some(integer));
  const counts = page.mode === "overview" ? plural(page.items.length, "bucket", "buckets") : plural(page.items.length, "row", "rows");
  const refusals = (page.refusals || []).slice(0, 4).map((row) =>
    (row.status === "awaiting_sample" ? "Observer " : "") + (row.reason || row.status) + " at " + row.step);
  return join(counts, ...refusals, page.unreadRefusals?.length && "Partial activity records", wide && "Approximate scale · exact table", page.mode === "tile" && "Experts " + (page.expert_from + 1) + "–" + page.expert_to + " of " + page.total_experts,
    page.history === "historical" && "Historical", page.thinned && "Extrema only", page.next_page_token && "More pages",
    !page.complete && "Partial", page.omitted == null ? "Unknown omissions" : page.omitted && page.omitted + " omitted",
    page.projection_omitted && page.projection_omitted + " withheld", page.support_gap && "Gap at " + page.support_gap.step,
    page.status !== "available" && page.status, slot.reason);
}

export function rankPositions(dots) {
  const first = Math.min(0, ...dots.map((d) => d.step));
  const span = Math.max(1, Math.max(...dots.map((d) => d.step)) - first);
  return dots.map((dot) => ({ ...dot, x: (dot.step - first) / span }));
}

export function rankDots(ranks) {
  return ranks.slice(0, 100).filter((peer) => Number.isSafeInteger(peer.last_step))
    .map((peer) => ({ rank: peer.rank, step: peer.last_step }));
}

export function gridSpans(data, item, query) {
  if (query.attempt != null || data.stepsChanged || data.old) return [];
  const rank = data.ranks.find((peer) => peer.rank === item.rank);
  if (!rank || partsChanged(rank) || !Number.isSafeInteger(rank.attempt) || String(rank.attempt) !== item.attempt) return [];
  return data.incidents.filter((event) => event.rank === item.rank && Number.isSafeInteger(event.step) &&
    Number.isSafeInteger(event.attempt) && String(event.attempt) === item.attempt)
    .flatMap((event) => Array.isArray(event.spike_steps) && event.spike_steps.length
      ? event.spike_steps.filter(Number.isSafeInteger).map((step) => ({ first: step, last: step }))
      : [{ first: event.step, last: event.last_step ?? event.step }]);
}

export function gridSource(entry, slot) {
  const { item } = entry;
  const label = item.family === "system" || item.family === "measurement" ? entry.source : entry.family;
  const scope = ["job", "rank", "all", "process", "shared", "device", "whole", "shard", "group", "local", "global"]
    .includes(item.population) && "Population " + item.population;
  const cadence = ["poll", "call", "flush"].includes(item.cadence) && item.cadence;
  const entity = entry.entity && (slot.key === "lr" ? "Group " + entry.entity : entry.entity);
  return join(entry.name, entity, "Observer " + item.rank, label, scope, item.process != null && "Process " + item.process,
    Array.isArray(item.group) && "Group " + item.group.join(", "), cadence, slot.unit || entry.units);
}
