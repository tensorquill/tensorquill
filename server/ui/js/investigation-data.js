/** @import { CatalogPage, MeasurementGap, MeasurementRequest, SamplePage } from "../../types/measurements" */
import { read, ReadFailure } from "./api.js";
import { metricReader } from "./catalog-data.js";
import { sampleQuery } from "./logic/catalog.js";
import { calculatedOutcomes } from "./logic/calculations.js";
import { investigationEvidence } from "./logic/investigation.js";

const fields = new Set(["clipping.calls", "clipping.no_call", "training.clip_grad_norm", "training.step_skipped",
  "column.extra_json", "column.system_json", "system.gpu_busy_pct", "system.memory_activity_pct", "system.activity", "system.nvml"]);

/**
 * Read one pinned update. The record can contain multiple calls or unread columns.
 * @param {import("../../types/selection").InspectionPoint} point
 * @param {AbortSignal} signal
 * @param {MeasurementRequest} [request]
 */
export async function loadInvestigation(point, signal, request = read) {
  const { rank, sample: { attempt, step } } = point;
  if (attempt == null) throw new ReadFailure("measurements", 409);
  const historical = point.history === "historical" ? attempt : null;
  const scope = historical == null ? {} : { rank, attempt };
  /** @param {{missing_ranges:MeasurementGap[], missing_omitted:number}} page */
  const outside = (page) => !page.missing_omitted && page.missing_ranges.length > 0 &&
    page.missing_ranges.every((gap) => gap.domain === "seq" || gap.rank != null && gap.rank !== rank ||
      gap.domain === "step" && gap.first != null && gap.last != null &&
        (BigInt(step) < BigInt(gap.first) || BigInt(step) > BigInt(gap.last)));
  const reader = metricReader(point.run, (path, options) => request(path, { ...options, signal, inspection: true }));
  const changed = () => { throw new ReadFailure("measurements", 409); };
  let generation = point.generation, complete = true, systemDisabled = false, calculations = false;
  /** @type {string | null | undefined} */
  let token;
  const descriptors = [];
  do {
    signal.throwIfAborted();
    /** @type {CatalogPage | undefined} */
    const page = await reader.load({ ...scope, limit: 100, ...(token && { page_token: token }) });
    signal.throwIfAborted();
    if (!page || page.restarted || generation && generation !== page.generation) return changed();
    generation = page.generation;
    calculations ||= page.calculation_reads === true;
    complete &&= page.scan_complete || outside(page);
    for (const d of page.items) {
      if (d.reader === "manifest" && d.family === "request" && d.name === "system" && d.requested === false &&
          d.reason === "disabled") systemDisabled = true;
      if (d.reader !== "record" || d.attachment === "scalar" || d.rank !== rank || d.attempt !== attempt ||
          !fields.has(d.family + "." + d.name)) continue;
      if (d.first && d.last && (BigInt(step) < BigInt(d.first.step) || BigInt(step) > BigInt(d.last.step))) continue;
      if (descriptors.length === 100) { complete = false; break; }
      descriptors.push(d);
    }
    if (token && token === page.next_page_token) changed();
    token = page.next_page_token;
  } while (token && descriptors.length < 100);

  const pages = [];
  for (const d of descriptors) {
    const calls = d.family === "clipping" && d.name === "calls" || d.family === "column";
    const query = sampleQuery(d, generation, historical, calls ? null : { step });
    const range = calls && { from_step: step, ...(step !== "9223372036854775807" && { to_step: String(BigInt(step) + 1n) }) };
    /** @type {SamplePage | undefined} */
    const page = await reader.load({ ...query, ...range,
      ...(calculations && (d.name === "calls" || d.name === "step_skipped") && { derived: true }) });
    signal.throwIfAborted();
    if (!page || page.descriptor.attempt !== attempt || page.descriptor.family !== d.family || page.descriptor.name !== d.name ||
        page.items.some((item) => item.step !== step || item.seq != null || item.displaced && !historical)) return changed();
    if (!page.items.length && page.status === "unavailable" && page.missing_ranges && outside(page)) continue;
    pages.push(page);
  }
  let outcome;
  if (calculations && generation) {
    const range = { rank: String(rank), ...(historical && {attempt: historical}), from_step: step,
      ...(step !== "9223372036854775807" && { to_step: String(BigInt(step) + 1n) }) };
    const result = await reader.calculate("optimizer", generation, undefined, range);
    signal.throwIfAborted();
    if (!result) return changed();
    outcome = calculatedOutcomes(result).get([rank,attempt,step].join("/")) ?? null;
  }
  return { ...investigationEvidence(pages, complete && !token, outcome), systemDisabled, generation };
}
