import { reportName, finite, formatNumber, formatStep, stepText, trimZeros } from "./words.js";
import { KIND_CLASS, kindWords, PACKED_KINDS, PLAN_KIND } from "./kinds.js";
import { intersects } from "./ribbon.js";
import { locate } from "./incidents.js";

/** @import { SeriesQuery, TrainingRow } from "../../../types/api" */
/** @import { ChartData, ChartPoint, ChartQuery, SeriesSource, SeriesSpec, SystemSeries } from "../../../types/chart" */
/** @import { Entity, Incident } from "../../../types/evidence" */
/** @import { StepRange } from "../../../types/selection" */

const NOT_A_SERIES = {
  attention: "The report names no attention module, so no module's series can be read.",
  liveness: "Liveness is judged from what the server receives, not from a stored series.",
  data: "This comparison uses the reported records. There is no corresponding curve.",
  collective: "This kind is read from PyTorch's Flight Recorder dumps or TrainCheck's results, which the server does not store.",
  probe: "This kind compares the ranks' probe outputs, which are not a series.",
  token_entropy: "The report names no router, so no router's token entropy can be read.",
};

/** @param {Incident} incident */
function param(incident) {
  const where = locate({ parameters: incident.parameters });
  return where ? where.name : null;
}

/**
 * @param {Incident} incident
 * @param {string} fallbackStat
 */
function moduleStat(incident, fallbackStat) {
  const first = Array.isArray(incident.modules) ? incident.modules[0] : null;
  if (!first || typeof first !== "object" || typeof first.module !== "string") return null;
  const stat = typeof first.stat === "string" ? first.stat : fallbackStat;
  return { module: first.module, stat, baseline: first.baseline };
}

/**
 * @param {Incident} incident
 * @param {TrainingRow | null} [stepRow]
 * @returns {SeriesSpec}
 */
function totalGradientSeries(incident, stepRow) {
  const rule = incident.baseline != null && finite(incident.baseline) ? { value: incident.baseline, label: "baseline" } : null;
  /** @type {SeriesSpec} */
  const before = { kind: "clip_grad_norm", label: "Total gradient norm before clipping", rule };
  /** @type {SeriesSpec} */
  const after = { kind: "grad_norm", label: "Total gradient norm", rule };
  const pre = stepRow && finite(stepRow.clip_grad_norm) ? stepRow.clip_grad_norm : null;
  if (pre === null) return after;
  const post = stepRow && finite(stepRow.grad_norm) ? stepRow.grad_norm : null;
  if (post === null || pre === post) return before;
  const reported = finite(incident.grad_norm) ? incident.grad_norm : null;
  if (reported !== null && reported === post) return after;
  return before;
}

/**
 * @param {Incident} incident
 * @param {TrainingRow | null} [stepRow]
 * @returns {SeriesSpec}
 */
export function seriesFor(incident, stepRow) {
  const spec = reportedSeries(incident, stepRow);
  return "name" in spec && spec.name && !reportName(spec.name) ? { none: "Series label withheld." } : spec;
}

/** @param {Incident} incident @param {TrainingRow | null} [stepRow] @returns {SeriesSpec} */
function reportedSeries(incident, stepRow) {
  const kind = incident.kind;
  if (!Object.hasOwn(KIND_CLASS, kind)) return { none: "No series is registered for this detector." };
  if (kind === "grad_spike") {
    const first = Array.isArray(incident.parameters) ? incident.parameters.find(
      /** @returns {p is Entity & {name: string}} */ (p) => !!p && typeof p === "object" && typeof p.name === "string") : null;
    if (first && (incident.ratio == null || first.ratio == null || !finite(incident.ratio) || !finite(first.ratio) || first.ratio > incident.ratio)) {
      return { kind: "param_grad", name: first.name, label: "Gradient norm of " + first.name,
        rule: first.baseline != null && finite(first.baseline) ? { value: first.baseline, label: "baseline" } : null };
    }
    return totalGradientSeries(incident, stepRow);
  }
  if (kind === "update_spike") {
    const name = param(incident);
    if (name) {
      return { kind: "param_update", name, label: "Update size (RMS) of " + name,
        rule: null };
    }
    return { none: "The report names no parameter for an update series." };
  }
  if (kind === "stalled_weights" || kind === "replica_drift") {
    const name = param(incident);
    if (name) return { kind: "param_weight", name, label: "Weight norm of " + name, rule: null };
    return { kind: "weight_norm", label: "Total weight norm", rule: null };
  }
  if (kind === "moe_imbalance" || kind === "starved_experts") {
    const where = locate(incident);
    const router = typeof incident.router === "string" ? incident.router : where && where.name;
    if (router) {
      return { kind: "moe", name: router + ".diversity", label: "Expert diversity of " + router,
        rule: kind === "moe_imbalance" && incident.diversity != null && finite(incident.diversity) ? { value: incident.diversity, label: "diversity at the incident" } : null };
    }
  }
  if (kind === "activation_spike" || kind === "activation_drift") {
    const found = moduleStat(incident, "abs_max");
    if (found?.stat === "abs_max/std") return { none: "No series is stored for this kind." };
    if (found) {
      return { kind: "layer", name: found.module + "." + found.stat, label: kindWords(found.stat) + " of " + found.module,
        rule: found.baseline != null && finite(found.baseline) ? { value: found.baseline, label: "baseline" } : null };
    }
  }
  if (kind === "dead_activations") {
    const found = moduleStat(incident, "zero_frac");
    if (found) return { kind: "layer", name: found.module + ".zero_frac", label: "Share of zero activations of " + found.module, rule: null };
  }
  if (kind === "loss_weighting_mismatch") return { none: "The comparison uses the declared objective and independent totals." };
  if (kind === PLAN_KIND) return { none: "This kind compares the declared batch plan with the training batches counted, not a series of numbers." };
  if (kind === "non_finite") {
    const gradient = Array.isArray(incident.gradients) && typeof incident.gradients[0] === "string" ? incident.gradients[0] : null;
    if (gradient === "<total>") return { kind: "grad_norm", label: "Total gradient norm", rule: null };
    if (gradient === "<total before clipping>") return { kind: "clip_grad_norm", label: "Total gradient norm before clipping", rule: null };
    if (gradient) return { kind: "param_grad", name: gradient, label: "Gradient norm of " + gradient, rule: null };
    const layer = Array.isArray(incident.layers) && typeof incident.layers[0] === "string" ? incident.layers[0] : null;
    if (layer) return { kind: "layer", name: layer + ".abs_max", label: "Largest activation of " + layer, rule: null };
    if (incident.training_loss) return { none: "The identified backward loss is separate from logged scalar series." };
    return { kind: "grad_norm", label: "Context only · Total gradient norm", rule: null };
  }
  if (kind === "loss_scale_trouble") return { kind: "grad_scale", label: "Loss scale", rule: null };
  if (kind === "data_stalled" || kind === "input_starvation") return { kind: "data_wait", label: "Time waiting for data (s)", rule: null };
  if (kind === "resume_lr_change") return { kind: "lr", label: "Learning rate", rule: null };
  if (kind === "routing_entropy_collapse" || (kind && kind.startsWith("attention_")) || SYSTEM_SERIES[kind]) {
    const read = readingSeries(incident);
    if (read) return read;
  }
  if (kind === "routing_entropy_collapse") return { none: NOT_A_SERIES.token_entropy };
  if (kind && kind.startsWith("attention_")) return { none: NOT_A_SERIES.attention };
  if (["job_stalled", "rank_silent"].includes(kind)) return { none: NOT_A_SERIES.liveness };
  if (PACKED_KINDS.includes(kind) || ["repeated_steps", "epoch_order_repeated", "loss_mask_empty", "reply_terminator_masked", "duplicate_batches", "resume_data_mismatch", "resume_incomplete", "resume_config_mismatch"].includes(kind)) {
    return { none: NOT_A_SERIES.data };
  }
  if (["collective_hang", "collective_desync", "traincheck_violation"].includes(kind)) return { none: NOT_A_SERIES.collective };
  if (kind === "replica_activation_mismatch") return { none: NOT_A_SERIES.probe };
  return { none: "No series is stored for this kind." };
}

// Eight characters of a label take the 50 pixels that a narrow page's gutter leaves beside the chart; a longer one is cut off at its
// first digits.
/** @param {string} label */
const fits = (label) => label.length <= 8;

// Each line's own number, told from the next line's. uPlot steps an axis by 1, 2, 2.5 or 5 times a power of ten.
/** @param {readonly number[]} splits */
export function tickLabels(splits) {
  if (splits.length < 2) return splits.map((value) => formatNumber(value));
  const spacing = Math.abs(splits[1] - splits[0]).toExponential(1);
  const decimals = (spacing.includes(".0e") ? 0 : 1) - Number(spacing.split("e")[1]);
  const labels = lineNumbers(splits, decimals);
  if (labels.every(fits)) return labels;
  // The lines stand too close for that: the roundest has its number, and the others how far they are from it, as …+5e5 and …-5e5.
  const round = labels.reduce((best, label, at) => (label.length < labels[best].length ? at : best), 0);
  const away = lineNumbers(splits.map((_, at) => (at - round) * Number(spacing)), decimals);
  return away.map((label, at) => (at === round ? labels[at] : "…" + (at > round ? "+" : "") + label));
}

// `values` to their `decimals`-th decimal: all in one plain form where that fits, else each in its shorter form, 4.001e10 or 0.0012.
/**
 * @param {readonly number[]} values
 * @param {number} decimals
 */
function lineNumbers(values, decimals) {
  if (decimals > 100) return values.map(String);
  /** @param {number} value */
  const fixed = (value) => value.toFixed(Math.max(0, decimals));
  const plain = values.map((value) => (decimals <= 0 && Math.abs(value) >= 1000 ? formatStep(value) : fixed(value)));
  if (plain.every(fits) && values.some((value) => Math.abs(value) >= 1e-3)) return plain;
  return values.map((value) => {
    const size = Number(value.toExponential().split("e")[1]);
    const [mantissa, exponent] = value.toExponential(Math.min(100, Math.max(0, decimals + size))).split("e");
    const power = trimZeros(mantissa) + "e" + Number(exponent);
    // From 1e21 on toFixed writes a power itself.
    return size < 9 && trimZeros(fixed(value)).length <= power.length ? trimZeros(fixed(value)) : power;
  });
}

/**
 * @param {SeriesSource} spec
 * @param {ChartQuery | null} [range]
 */
export function seriesQuery(spec, range) {
  const pairs = [["kind", spec.kind]];
  if (spec.name) pairs.push(["name", spec.name]);
  if (range && range.from != null && finite(range.from)) pairs.push(["from_step", String(Math.floor(range.from))]);
  if (range && range.to != null && finite(range.to)) pairs.push(["to_step", String(Math.ceil(range.to))]);
  pairs.push(["points", String(range && range.points ? Math.min(range.points, 1024) : 1000)]);
  return /** @type {SeriesQuery} */ (pairs.map(([key, value]) => encodeURIComponent(key) + "=" + encodeURIComponent(value)).join("&"));
}

/**
 * @param {StepRange} span
 * @param {StepRange} extent
 * @param {StepRange} [range]
 */
export function bandDrawn(span, extent, range = extent) {
  const run = extent.last - extent.first + 1;
  if (!(run > 0) || !intersects(span, range.first, range.last)) return false;
  return (span.last - span.first + 1) / run <= 0.9;
}

/** @param {StepRange} span @param {StepRange} extent @param {StepRange} range */
export function incidentMarks(span, extent, range) {
  const steps = stepText(span.first, span.last);
  const lead = formatStep(span.first);
  let band;
  if (bandDrawn(span, extent, range)) {
    if (span.first === span.last) return "The shaded band and marker show " + steps + ".";
    band = span.first < range.first || span.last > range.last
      ? "The shaded band shows part of the incident (" + steps + ")."
      : "The shaded band is the incident's " + steps + ".";
  } else if (intersects(span, range.first, range.last)) {
    band = "The incident covers most of the run (" + steps + "), so no band is drawn.";
  } else {
    band = "The incident covers " + steps + ".";
  }
  return band + (span.first >= range.first && span.first <= range.last
    ? " The mark at the top is step " + lead + "."
    : " The lead at step " + lead + " is outside this view.");
}

/** @type {Partial<Record<string, SystemSeries & {label: string}>>} */
const SYSTEM_SERIES = {
  memory_growth: { kind: "memory", name: "allocated", label: "Allocated CUDA memory (bytes)" },
  memory_imbalance: { kind: "memory", name: "allocated", label: "Allocated CUDA memory (bytes)" },
  memory_pressure: { kind: "memory", name: "reserved", label: "Reserved CUDA memory (bytes)" },
  allocator_retries: { kind: "memory", name: "alloc_retries", label: "Allocator retries since the start" },
  gpu_throttled: { kind: "gpu", name: "sm_clock_mhz", label: "SM clock (MHz)" },
  hardware_errors: { kind: "gpu", name: "ecc_uncorrected", label: "Uncorrected ECC errors" },
};

/**
 * @param {Incident} incident
 * @returns {SeriesSpec | null}
 */
function readingSeries(incident) {
  const kind = incident.kind;
  if (kind === "routing_entropy_collapse") {
    if (typeof incident.router !== "string" || !incident.router) return null;
    const experts = incident.n_experts;
    const rule = incident.baseline != null && finite(incident.baseline) && experts != null && finite(experts) && experts >= 2
      ? { value: incident.baseline * Math.log(experts), label: "baseline" } : null;
    return { kind: "token_entropy", name: incident.router, label: "Mean token entropy of " + incident.router + " (nats)", rule };
  }
  if (kind.startsWith("attention_")) {
    const first = Array.isArray(incident.modules) ? incident.modules.find(
      /** @returns {m is Entity & {module: string}} */ (m) => !!m && typeof m === "object" && typeof m.module === "string") : null;
    if (!first) return null;
    const stat = kind === "attention_logit_growth" ? "max_logit" : "entropy_share";
    const label = (stat === "max_logit" ? "Largest attention logit of " : "Attention entropy share (mean over heads) of ") + first.module;
    return { kind: "attention", name: first.module + "." + stat, label,
      rule: first.baseline != null && finite(first.baseline) ? { value: first.baseline, label: "baseline" } : null };
  }
  if (kind === "hardware_errors" && !(incident.ecc_uncorrected != null && finite(incident.ecc_uncorrected) && incident.ecc_uncorrected_at_start != null && finite(incident.ecc_uncorrected_at_start) &&
    incident.ecc_uncorrected > incident.ecc_uncorrected_at_start)) {
    return { none: Array.isArray(incident.xid) && incident.xid.length
      ? "Xid events are listed separately. No increase in uncorrected ECC errors is available to chart."
      : "No increase in uncorrected ECC errors is available to chart." };
  }
  if (kind === "allocator_retries" && !(incident.alloc_retries != null && incident.alloc_retries > 0) && incident.ooms != null && incident.ooms > 0) {
    return { kind: "memory", name: "ooms", label: "Out-of-memory errors since the start", rule: null };
  }
  const found = SYSTEM_SERIES[kind];
  if (!found) return null;
  const rule = kind === "memory_pressure" && incident.total != null && finite(incident.total) ? { value: incident.total, label: "device memory" } : null;
  return /** @type {typeof found & {rule: typeof rule}} */ ({ kind: found.kind, name: found.name, label: found.label, rule });
}

// The points the chart marks, by position in `chartData`'s values: every one under 60 points; past that, each finite value
// with no finite value beside it, which no stroke shows.
/** @param {readonly (number | null)[]} ys */
export function markedPoints(ys) {
  /** @param {number} at */
  const lone = (at) => (at === 0 || ys[at - 1] === null) && (at === ys.length - 1 || ys[at + 1] === null);
  return ys.flatMap((value, at) => (value !== null && (ys.length < 60 || lone(at)) ? [at] : []));
}

/** @param {unknown} value */
export function seriesValue(value) {
  if (value === null) return "No sample";
  if (Number.isFinite(value) || value === "nan" || value === "inf" || value === "-inf") return String(value);
  return typeof value === "string" && /^-?\d+$/.test(value) ? value : "Unreadable";
}

/**
 * @param {readonly ChartPoint<unknown>[]} points
 * @returns {ChartData}
 */
export function chartData(points) {
  /** @type {number[]} */
  const xs = [];
  /** @type {(number | null)[]} */
  const ys = [];
  for (const [step, value] of points) {
    // A thinned response can establish extrema, never the intervening trajectory.
    if (xs.length && step + 0.5 - xs[xs.length - 1] > 1) {
      xs.push(xs[xs.length - 1] + 1);
      ys.push(null);
    }
    xs.push(step + 0.5);
    ys.push(typeof value === "number" && Number.isFinite(value) ? value : null);
  }
  return [xs, ys];
}
