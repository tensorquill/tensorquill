/** @import { Incident } from "../../../types/evidence" */
/** @import { CatalogPage, Descriptor, RecordDescriptor, Measurement, SamplePage } from "../../../types/measurements" */
/** @import { DeviceReading } from "../../../types/devices" */
import { deviceReadings } from "./devices.js";
import { isIncidentStep } from "./incidents.js";
import { formatNumber, utcText } from "./words.js";

/** @param {Incident} item */
export function deviceScope(item) {
  const { rank, step, attempt } = item;
  if (!isIncidentStep(rank) || rank >= 100000 || !isIncidentStep(attempt) || !attempt || !isIncidentStep(step)) return null;
  return { rank, attempt: String(attempt), from_step: String(item.kind === "allocator_retries" ? Math.max(0, step - 3071) : step),
    to_step: String(BigInt(step) + 1n) };
}

/** @param {Incident} item @param {Descriptor} d @returns {d is RecordDescriptor} */
function snapshot(item, d) {
  return d.reader === "record" && d.source === "record" && d.attachment === "training" && d.family === "system" &&
    d.name === "device_snapshot" && d.kind === "summary" && d.version === 1 && d.entity === null &&
    d.rank === item.rank && d.attempt === String(item.attempt);
}

/** @param {RecordDescriptor} d */
const available = d => d.status === "available" && d.complete && (d.omitted === 0 || d.omitted === "0");

/** @param {Incident} item @param {CatalogPage} page @param {CatalogPage|null} [prior] */
export function deviceCatalog(item, page, prior = null) {
  if (!page.scan_complete || page.missing_ranges.length || page.missing_omitted || page.restarted ||
      prior && (page.generation !== prior.generation || !prior.next_page_token ||
        prior.next_page_token === page.next_page_token)) return null;
  const items = [...(prior?.items ?? []), ...page.items.filter(/** @returns {d is RecordDescriptor} */ d => snapshot(item, d))];
  if (items.length > 1 || items.length && (items[0].reader !== "record" || !available(items[0]))) return null;
  return { ...page, items };
}

/** @param {Incident} item @param {CatalogPage} catalog */
export function deviceSource(item, catalog) {
  const result = deviceCatalog(item, catalog);
  const source = result?.items[0];
  return deviceScope(item) && !result?.next_page_token && source?.reader === "record" ? source : null;
}

/** @param {Measurement | undefined} sample */
function counters(sample) {
  const value = sample?.value;
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const cuda = value.cuda;
  if (!cuda || typeof cuda !== "object" || Array.isArray(cuda) || cuda.status != null) return null;
  const { device, backend, total, alloc_retries, ooms, unavailable } = cuda;
  if (!isIncidentStep(device) || !isIncidentStep(alloc_retries) || !isIncidentStep(ooms) ||
      total !== undefined && !isIncidentStep(total) ||
      backend !== undefined && backend !== "native" && backend !== "cudaMallocAsync" ||
      unavailable !== undefined && (!unavailable || typeof unavailable !== "object" || Array.isArray(unavailable) ||
        "device" in unavailable || "alloc_retries" in unavailable || "ooms" in unavailable)) return null;
  return { device, backend, total, retries: alloc_retries, ooms };
}

/** @param {Incident & {temperature_c?:number, sm_clock_mhz?:number, power_w?:number, power_limit_w?:number}} item
 * @param {DeviceReading} row */
function matchesHealth(item, row) {
  if (item.kind === "hardware_errors") {
    const codes = item.xid;
    return Array.isArray(codes) && (codes.length > 0 || isIncidentStep(item.ecc_uncorrected)) &&
      (item.ecc_uncorrected ?? null) === row.values.ecc_uncorrected && codes.length === (row.xid?.length ?? 0) &&
      codes.every((code, i) => isIncidentStep(code) && String(code) === row.xid?.[i]);
  }
  return item.kind === "gpu_throttled" && Array.isArray(item.reasons) && item.reasons.length > 0 &&
    item.reasons.length === row.flags?.length && item.reasons.every((flag, i) => flag === row.flags?.[i]) &&
    /** @type {const} */ (["temperature_c", "sm_clock_mhz", "power_w", "power_limit_w"])
      .every(key => (item[key] ?? null) === row.values[key]);
}

/** @param {Incident} item @param {CatalogPage} catalog @param {SamplePage[]} pages */
export function deviceRows(item, catalog, pages) {
  const source = deviceSource(item, catalog);
  const scope = deviceScope(item);
  if (!source || !scope || !pages.length) return false;
  let last = -1;
  for (const [index, page] of pages.entries()) {
    if (page.generation !== catalog.generation || page.rank !== item.rank || page.id !== source.id ||
        page.descriptor.id !== source.id || !snapshot(item, page.descriptor) || !available(page.descriptor) ||
        page.mode !== "rows" ||
        page.requested?.from_step !== scope.from_step || page.requested.to_step !== scope.to_step ||
        page.history !== "resolved" || page.resolution !== "exact" || page.status !== "available" ||
        (!page.next_page_token && (!page.complete || index !== pages.length - 1)) ||
        page.thinned || page.missing_ranges.length || page.missing_omitted || page.projection_omitted ||
        !(page.omitted === 0 || page.omitted === "0")) return false;
    for (const sample of page.items) {
      const step = Number(sample.step);
      if (!isIncidentStep(step) || String(step) !== sample.step || step < Number(scope.from_step) || step <= last ||
          sample.attempt !== source.attempt || sample.status !== "available" || sample.displaced || sample.seq != null || sample.ordinal != null ||
          sample.projection_omitted || sample.omitted != null && sample.omitted !== 0 && sample.omitted !== "0") return false;
      last = step;
    }
  }
  return pages.at(-1)?.next_page_token ? last < Number(item.step) : last === item.step;
}

/** @param {Incident} item @param {CatalogPage} catalog @param {SamplePage[]} pages */
export function deviceEvidence(item, catalog, pages) {
  if (pages.at(-1)?.next_page_token || !deviceRows(item, catalog, pages)) return null;
  if (item.kind === "allocator_retries") {
    const samples = pages.flatMap(p => p.items);
    const previous = samples.at(-2), a = counters(previous), b = counters(samples.at(-1));
    if (!previous || !a || !b || a.device !== b.device || a.backend !== b.backend || a.total !== b.total ||
        b.retries !== item.alloc_retries || b.ooms !== item.ooms || b.retries < a.retries || b.ooms < a.ooms) return null;
    return { device: String(b.device), from: previous.step, step: String(item.step),
      retries: b.retries - a.retries, ooms: b.ooms - a.ooms };
  }
  const row = deviceReadings(pages, true).find(r => r.group === "health" && r.step === String(item.step));
  if (!row || row.observed === null || !matchesHealth(item, row)) return null;
  return { step: row.step, observed: row.observed, age: row.age };
}

/** @param {NonNullable<ReturnType<typeof deviceEvidence>>} reading @param {string} kind */
function describe(reading, kind) {
  if ("retries" in reading) {
    return "CUDA slot " + reading.device + " · Steps " + reading.from + "–" + reading.step +
      " · Retries +" + reading.retries + " · OOMs +" + reading.ooms +
      ". Changes between recorded flushes. A reset between readings may go unobserved.";
  }
  const age = reading.age;
  const offset = age === null ? "Step time unavailable" : age === 0 ? "At step time" :
    formatNumber(Math.abs(age)) + (age < 0 ? " s after step time" : " s before step time");
  return "Shared NVML reading · " + reading.observed + " Unix s · Attached to step " + reading.step +
    " · " + offset + (kind === "hardware_errors" ? ". Event time unknown." : ". Flag duration unknown.");
}

/** @param {Incident} item */
export function deviceDetail(item) {
  if (!["allocator_retries", "hardware_errors", "gpu_throttled"].includes(item.kind)) return null;
  const missing = item.kind === "allocator_retries" ?
    "Counter changes unavailable. Two comparable allocator flushes are required." :
    "NVML observation time unavailable for this finding.";
  return { scope: deviceScope(item), missing,
    /** @param {NonNullable<ReturnType<typeof deviceEvidence>>} reading */
    describe: reading => describe(reading, item.kind) };
}

/** @param {{text:string,at:number}|null} last @param {boolean} checking */
export function deviceStatus(last, checking) {
  if (last) return "Stale · Last verified " + utcText(last.at) + " · " + last.text;
  return checking ? "Checking device readings…" : "Device readings unavailable. Waiting for a current read.";
}
