/** @import { Incident, Entity } from "../../../types/evidence" */
/** @import { RunData } from "../../../types/app" */
/** @typedef {{ heading: string, facts: [string,string][], note: string, links?: {label:string,href:string}[] }} Detail */
/** @typedef {{ since?:number, positions_changed?:number, positions_compared?:number, norm_changed?:boolean }} Sample */
/** @typedef {Incident & {
 * training_loss?:{contributions?:number},
 * trigger?:string, update_rms?:number, previous?:number, change?:number, grad_norm_before?:number, lr?:number[],
 * consecutive?:number, with_gradients?:number, weight_dtypes?:Record<string,number>, below_precision_count?:number,
 * classed_at?:Record<string,number>, optimizer?:{state?:string, held_count?:number, not_held_count?:number},
 * changed?:number, positions_compared?:number, evidence?:Record<string,Sample>,
 * consecutive_skips?:number, skipped_steps?:number, recorded_steps?:number, grad_scale?:number,
 * first_step?:number, allocated_first?:number, allocated?:number, readings?:number, bytes_per_step?:number,
 * reserved?:number, fraction?:number, sm_clock_mhz?:number, power_w?:number, power_limit_w?:number,
 * temperature_c?:number, median_share?:number, baseline_share?:number, window?:number,
 * median_data_wait?:number, median_step_time?:number
 * }} Finding */
import { formatStep, formatNumber, stepText } from "./words.js";
import { routeHash, rankLocator, runLocator } from "./routes.js";
import { modelDetail } from "./model-detail.js";
import { distributedDetail } from "./distributed-detail.js";
import { relatedDetail } from "./related.js";

const missing = "Unavailable";

/** @param {unknown} value */
function reading(value) {
  if (typeof value === "number" && Number.isFinite(value)) return Number.isInteger(value) ? String(value) : formatNumber(value);
  return typeof value === "string" && value ? value : missing;
}

/** @param {unknown} values */
function names(values) {
  return Array.isArray(values) && values.filter(v => typeof v === "string").join(", ") || missing;
}

/** @param {Finding} item The safe projection from findingProof. @param {RunData} data @param {string|null} [batch] @param {import("../../../types/evidence").Report} [report] @returns {Detail | null} */
export function familyDetail(item, data, batch, report) {
  const run = data.runId;
  /** @type {Detail["facts"]} */
  const facts = [];
  /** @param {string} name @param {unknown} value */
  const add = (name, value) => facts.push([name, reading(value)]);
  const links = runLocator(run) ? [{ label: "Browse objectives and optimizer updates", href: routeHash({ view: "curves", run }) }] : [];
  if (runLocator(run) && ["grad_spike", "update_spike", "stalled_weights", "frozen_weights_changed", "non_finite"].includes(item.kind))
    links.push({ label: "Browse parameters and layers", href: routeHash({ view: "model", run }) });
  if (item.kind === "grad_spike" || item.kind === "update_spike") {
    const gradient = item.kind === "grad_spike";
    if (gradient) {
      add("Total norm", item.grad_norm);
      add("Total baseline", item.baseline);
      add("Total ratio", item.ratio);
      if (item.trigger) add("Trigger", item.trigger);
    } else {
      add("Largest update RMS", reading(item.previous) + " → " + reading(item.update_rms));
      add("Absolute change", item.change?.toString());
      add("Change baseline", item.baseline);
      add("Change threshold", item.threshold?.toString());
      add("Gradient norm", reading(item.grad_norm_before) + " → " + reading(item.grad_norm));
      add("Learning rates", Array.isArray(item.lr) ? item.lr.join(", ") : null);
    }
    if (Array.isArray(item.parameters)) for (const parameter of item.parameters.slice(0, 3)) {
      if (!parameter || typeof parameter !== "object" || !parameter.name) continue;
      /** @type {Entity & {grad_norm?:number, previous?:number, update_rms?:number}} */
      const entry = parameter;
      add(parameter.name, gradient ? reading(entry.grad_norm) + " · baseline " + reading(parameter.baseline) + " · ratio " + reading(parameter.ratio)
        : reading(entry.previous) + " → " + reading(entry.update_rms));
    }
    add("Batch", batch);
    const heading = (gradient ? "Gradient norms" : "Update RMS before and after") + " · Lead step " + formatStep(item.step);
    const count = Array.isArray(item.parameters) ? item.parameters.length : 0;
    const shown = count > 3 ? " Showing 3 of " + count + " listed parameters." : count ? "" : " No parameters listed.";
    const note = gradient ? "With clipping, the total is measured before clipping and parameter norms afterward. Each parameter has its own baseline."
      : "The threshold applies to the change in the largest update RMS. The chart follows one parameter.";
    return { heading, facts, links, note: note + shown };
  }
  if (item.kind === "stalled_weights") {
    add("Parameters", names(item.parameters));
    add("Consecutive checks", item.consecutive);
    add("With gradients", item.with_gradients);
    const types = item.weight_dtypes;
    add("Trainable parameters by dtype", types && typeof types === "object"
      ? Object.entries(types).map(([name, count]) => name + " × " + count).join(", ") : null);
    if (item.classed_at) add("Classified at step", Object.entries(item.classed_at).map(([name, step]) => name + " · " + step).join(", "));
    add("Held by a stepping optimizer", item.optimizer?.state === "known" ? item.optimizer.held_count : null);
    add("Outside stepping optimizers", item.optimizer?.state === "known" ? item.optimizer.not_held_count : null);
    if (item.below_precision_count != null) add("Below precision", item.below_precision_count);
    return { heading: "Unchanged weight norms", facts, links,
      note: "Matching norms can hide changes in individual values. Skipped updates do not count toward the streak. Small updates can round away at the stored precision." };
  }
  if (item.kind === "frozen_weights_changed") {
    add("Baseline step", item.since_step);
    add("Changed parameters", item.changed);
    add("Positions compared", item.positions_compared);
    if (item.evidence && typeof item.evidence === "object" && !Array.isArray(item.evidence)) for (const [name, entry] of Object.entries(item.evidence)) {
      if (!entry || typeof entry !== "object") continue;
      const norm = entry.norm_changed === true ? "norm changed" : entry.norm_changed === false ? "norm unchanged" : "norm change unavailable";
      add(name, "Step " + reading(entry.since) + " · " + reading(entry.positions_changed) + " of " + reading(entry.positions_compared) + " positions changed · " + norm);
    }
    return { heading: "Frozen sample comparison", facts, links,
      note: "The comparison covers the sampled positions and reported norms. The time of the change within the interval is unknown." };
  }
  if (item.kind === "loss_scale_trouble") {
    add("Trigger", item.reason);
    add("Consecutive skips", item.consecutive_skips);
    add("Scaler skips", item.skipped_steps);
    add("Updates with scaler evidence", item.recorded_steps);
    add("Loss scale", item.grad_scale);
    return { heading: "Loss scale and skipped updates", facts, links,
      note: "Check reporting sources in the supporting measurements. A skipped update alone does not identify a scale change." };
  }
  if (item.kind === "non_finite") {
    const loss = item.training_loss;
    if (loss) {
      add("Backward objective", loss.name);
      add("Reported value", loss.value);
      add("Contributions", loss.contributions);
      add("Update skipped", typeof item.step_skipped === "boolean" ? item.step_skipped ? "Yes" : "No" : null);
    }
    const gradients = Array.isArray(item.gradients) && item.gradients.length;
    const layers = Array.isArray(item.layers) && item.layers.length;
    if (gradients) add("Gradients", names(item.gradients));
    if (layers) add("Layers", names(item.layers));
    if (!facts.length) add("Affected values", missing);
    const note = gradients || layers ? "The report names affected gradients or layers without distinguishing NaN from infinity." : "";
    return { heading: "Non-finite values", facts, note, links };
  }
  let heading;
  let note = "The step marks the flush that carried the reading. Measurement time is separate.";
  switch (item.kind) {
    case "memory_growth":
      note = "Steps identify allocator flushes. No separate measurement time was reported.";
      heading = "Allocation across flushes";
      add("First flush step", item.first_step);
      add("Initial bytes", item.allocated_first);
      add("Allocated bytes", item.allocated);
      add("Readings", item.readings);
      add("Bytes per step", item.bytes_per_step);
      break;
    case "memory_pressure":
      note = "The step identifies the allocator flush. No separate measurement time was reported.";
      heading = "Reserved memory";
      add("Reserved bytes", item.reserved);
      add("Total bytes", item.total);
      add("Reserved fraction", item.fraction);
      add("Allocated bytes", item.allocated);
      break;
    case "allocator_retries":
      heading = "Cumulative allocator counters";
      add("Allocator retries", item.alloc_retries);
      add("Out-of-memory events", item.ooms);
      note = "The step identifies the allocator flush. Compare deltas only within one counter lifetime.";
      break;
    case "hardware_errors": {
      heading = "Device events and counters";
      const gaps = report?.not_checked;
      const missingXid = Array.isArray(gaps) && gaps.some(gap => gap?.check === "nvml" &&
        (!("metric" in gap) || gap.metric === "xid") && (!Array.isArray(gap.kinds) || gap.kinds.includes("hardware_errors")));
      const events = item.xid?.every(code => Number.isSafeInteger(code) && code >= 0) ? item.xid.join(", ") : null;
      add("Xid events", events === "" && !missingXid ? "None listed · availability unconfirmed" : events);
      add("Initial uncorrected ECC", item.ecc_uncorrected_at_start);
      add("Uncorrected ECC", item.ecc_uncorrected);
      if (item.xid?.length) note += " An Xid event alone does not establish a hardware cause.";
      break;
    }
    case "gpu_throttled":
      heading = "Throttle flags at the reading";
      add("Flags", names(item.reasons));
      add("SM clock (MHz)", item.sm_clock_mhz);
      add("Power (W)", item.power_w);
      add("Power limit (W)", item.power_limit_w);
      add("Temperature (°C)", item.temperature_c);
      note += " Each flag describes a snapshot.";
      break;
    case "input_starvation":
      heading = "Consumer wait as a share of step time";
      add("Median wait share", item.median_share);
      add("Baseline share", item.baseline_share);
      add("Window (steps)", item.window);
      add("Median wait (s)", item.median_data_wait);
      add("Median step time (s)", item.median_step_time);
      add("Rule", item.rule);
      note = "The curve shows wait time in seconds. Consumer wait does not identify a slow worker.";
      break;
    default:
      return distributedDetail(item, data) ?? relatedDetail(item, data) ?? modelDetail(item, data, report);
  }
  const rank = item.rank;
  return { heading, facts, note, links: runLocator(run) && rank != null && rankLocator(rank)
    ? [{ label: "Inspect rank " + rank + " measurements", href: routeHash({ view: "ranks", run, rank }) }] : [] };
}

/** @param {Incident} item @param {import("../../../types/chart").ChartPoint[]} points
 * @param {import("../../../types/selection").StepRange} range @param {number} rank */
export function seriesGap(item, points, range, rank) {
  if (points.length && item.kind !== "hardware_errors") return null;
  const counts = points.filter(([, count]) => typeof count === "number" && Number.isSafeInteger(count) && count >= 0);
  if (!counts.length) return "No chart readings returned for " + stepText(range.first, range.last) + " on rank " + rank + ".";
  if (counts.length === 1) return "Only one ECC reading in this range, at step " + formatStep(counts[0][0]) + " · " + counts[0][1] + ".";
  return null;
}
