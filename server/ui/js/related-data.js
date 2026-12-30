/** @import { Incident } from "../../types/evidence" */
/** @import { MeasurementGap, MeasurementRequest, SamplePage } from "../../types/measurements" */
import { metricReader, observeGeneration } from "./catalog-data.js";
import { recoveryReader } from "./recovery-data.js";
import { recoveryEvidence } from "./logic/recovery.js";
import { batchContext, batchStartKnown, loads, relatedSource } from "./logic/related.js";
import { count } from "./logic/training-inputs.js";
import { isIncidentStep } from "./logic/incidents.js";

/** @param {string} run @param {Incident} item @param {MeasurementRequest} request
 * @param {AbortSignal} signal @param {(generation:string)=>void} observed
 * @returns {Promise<[string,string][]|undefined>} */
export async function readRelated(run, item, request, signal, observed) {
  const source = relatedSource(item);
  if (!source || signal.aborted) return;
  const checked = observeGeneration(request, observed, signal);
  if (source.reader === "recovery") {
    const reader = recoveryReader(run, checked);
    signal.addEventListener("abort", reader.cancel, { once:true });
    const result = await reader.load();
    if (!signal.aborted && result && !("unchanged" in result)) return loads(item, recoveryEvidence(result));
    return;
  }

  /** @type {[string,string][]} */
  const incomplete = [["Batch detail", "Incomplete boundary history for this finding"]];
  const { rank, step } = item;
  const last = source.attachment ? step : item.through_step;
  if (!isIncidentStep(rank) || !isIncidentStep(item.attempt) || !isIncidentStep(step) ||
      !isIncidentStep(last) || last < step) return incomplete;
  const reader = metricReader(run, checked);
  signal.addEventListener("abort", reader.cancel, { once:true });
  const attempt = String(item.attempt);
  const query = { training:true, q:"boundary", rank, attempt, limit:100 };
  let catalog = await reader.load(query);
  if (!catalog || signal.aborted) return;
  const { generation } = catalog;
  const candidates = [];
  /** @type {MeasurementGap[]} */
  const gaps = [];
  // Inventory gaps include other ranks, scalar sequences and unrelated steps.
  /** @param {MeasurementGap} gap @param {number} first */
  function overlaps(gap, first) {
    if (gap.domain === "seq" || gap.domain === "manifest" || gap.rank != null && gap.rank !== rank) return false;
    if (gap.domain !== "step" || !count(gap.first) || !count(gap.last) || BigInt(gap.first) > BigInt(gap.last)) return true;
    return BigInt(gap.first) <= BigInt(end - 1) && BigInt(gap.last) >= BigInt(first);
  }
  let end = last + 1, bytes = 0;
  for (let n = 0; ; n++) {
    if (catalog.generation !== generation || catalog.restarted || catalog.missing_omitted ||
        !catalog.scan_complete && !catalog.missing_ranges.length) return incomplete;
    gaps.push(...catalog.missing_ranges);
    for (const d of catalog.items) {
      if (d.reader === "record" && d.family === "training" && d.name === "boundary") candidates.push(d);
    }
    if (!catalog.next_page_token) break;
    if (n >= 3) return incomplete;
    catalog = await reader.load({ ...query, page_token:catalog.next_page_token });
    if (!catalog || signal.aborted) return;
  }
  if (!candidates.length && gaps.length) return incomplete;
  if (!candidates.length) return [["Batch detail", "No boundary recorded for this rank and attempt"]];
  const [descriptor] = candidates;
  if (candidates.length !== 1 || descriptor.status !== "available" || descriptor.kind !== "summary" ||
      descriptor.source !== "record" || descriptor.attachment !== "training" || descriptor.version !== 1) return incomplete;

  const epoch = item.kind === "epoch_order_repeated";
  const first = descriptor.first?.step;
  const floor = count(first) && Number.isSafeInteger(Number(first)) && !gaps.some(gap => overlaps(gap, 0)) ? Number(first) : 0;
  if (floor > step) return incomplete;
  /** @type {SamplePage[]} */
  const pages = [];
  const tokens = new Set();
  while (true) {
    const start = epoch ? Math.max(floor, end - 256) : step;
    if (gaps.some(gap => overlaps(gap, start))) return incomplete;
    const range = { from_step:String(start), to_step:String(end) };
    /** @type {string | undefined} */
    let page_token;
    do {
      if (pages.length >= 64) return incomplete;
      /** @type {SamplePage | undefined} */
      const page = await reader.load({ id:descriptor.id, rank, generation, mode:"rows", limit:256,
        ...range, ...(page_token && { page_token }) });
      if (!page || signal.aborted) return;
      const d = page.descriptor;
      if (d.attempt !== attempt || d.family !== descriptor.family || d.name !== descriptor.name ||
          d.source !== descriptor.source || d.reader !== descriptor.reader || d.attachment !== descriptor.attachment ||
          d.version !== descriptor.version || d.kind !== descriptor.kind || d.status !== "available" ||
          page.requested?.from_step !== range.from_step || page.requested.to_step !== range.to_step ||
          page.thinned || page.missing_omitted || !Array.isArray(page.missing_ranges) ||
          page.missing_ranges.some(gap => overlaps(gap, start)) || page.projection_omitted || d.reason ||
          page.omitted != null && String(page.omitted) !== "0" ||
          !page.next_page_token && !page.complete && !page.missing_ranges.length || page.items.some(row => row.displaced || row.projection_omitted ||
            row.status !== "available" || BigInt(row.step) < BigInt(start) || BigInt(row.step) >= BigInt(end))) return incomplete;
      bytes += JSON.stringify(page.items).length * 2;
      if (bytes > 12 * 2 ** 20) return incomplete;
      pages.push(page);
      page_token = page.next_page_token ?? undefined;
      if (page_token && tokens.has(page_token)) return incomplete;
      if (page_token) tokens.add(page_token);
    } while (page_token);
    if (!epoch || start === floor || batchStartKnown(item, pages)) break;
    end = start;
  }
  return batchContext(item, { run, generation, history:"resolved", pages, descriptors:[descriptor],
    complete:false, rangeComplete:true, catalogComplete:true });
}
