import { metricReader } from "./catalog-data.js";
import { chartQueue } from "./grid-data.js";
import { ReadFailure } from "./api.js";
import { hostDescriptor } from "./logic/host.js";
import { trainingReadPlan, trainingContinuation } from "./logic/training-window.js";

/** @import { RecordDescriptor, RowsQuery, SamplePage, MeasurementGap } from "../../types/measurements" */
/** @typedef {{generation:string, token?:string|null, pending:RowsQuery[], descriptors:RecordDescriptor[],
 * pages:SamplePage[], catalogGaps:MeasurementGap[], intact:boolean, limited:boolean}} Cursor */

/** @param {string} run @param {import("../../types/measurements").MeasurementRequest} [request] */
export function hostReader(run, request = chartQueue()) {
  const reader = metricReader(run, request);
  /** @param {Cursor|null} cursor @param {string} [previous] */
  async function load(cursor, previous) {
    let { generation, token, catalogGaps = [], intact = true, limited = false } = cursor ?? {};
    const pending = cursor?.pending.slice() ?? [];
    /** @type {RecordDescriptor[]} */
    let descriptors = [];
    if (!pending.length) {
      const seen = new Set();
      // Scan unfiltered so that damaged columns and source omissions are counted too.
      do {
        const page = await reader.load({ limit: 100, ...(token && { page_token: token }) });
        if (!page) return;
        if (generation && (page.restarted || generation !== page.generation || seen.has(token)))
          throw new ReadFailure("measurements", 409);
        if (!cursor && previous === page.generation) return { unchanged: true };
        seen.add(token);
        generation = page.generation;
        token = page.next_page_token;
        // Catalog gaps describe the whole revision on every result page.
        catalogGaps = page.missing_ranges;
        intact &&= !page.missing_omitted && (page.scan_complete || catalogGaps.length > 0);
        descriptors.push(...page.items.filter(hostDescriptor));
      } while (token && seen.size < 32 && JSON.stringify(descriptors).length < 2 ** 20);
      if (!generation) return;
      pending.push(...trainingReadPlan(descriptors, generation));
      const combined = [...(cursor?.descriptors ?? []), ...descriptors];
      if (combined.length <= 6400 && JSON.stringify(combined).length <= 3 * 2 ** 20) descriptors = combined;
      else limited = true;
    } else {
      const probe = await reader.load({ limit: 1 });
      if (!probe) return;
      if (probe.generation !== generation) throw new ReadFailure("measurements", 409);
      descriptors = cursor?.descriptors ?? [];
    }
    if (!generation) return;
    const owners = new Map(descriptors.map(d => [d.id, d]));
    /** @type {SamplePage[]} */
    const chunk = [];
    while (trainingContinuation(chunk, pending)) {
      const query = pending[0];
      const page = await reader.load(query);
      if (!page) return;
      if (!hostDescriptor(page.descriptor) || owners.get(page.id)?.attempt !== page.descriptor.attempt ||
          page.next_page_token && page.next_page_token === query.page_token) throw new ReadFailure("measurements", 409);
      pending.shift();
      if (page.next_page_token) pending.push({ ...query, page_token: page.next_page_token });
      chunk.push(page);
    }
    let pages = [...(cursor?.pages.filter(p => owners.has(p.id)) ?? []), ...chunk];
    if (pages.length > 128 || JSON.stringify(pages).length > 6 * 2 ** 20) {
      limited = true;
      pages = chunk;
    }
    const next = pending.length || token ? { generation, token, descriptors, pages, pending, catalogGaps, intact, limited } : null;
    return { descriptors, pages, generation, catalogGaps, next, limited, complete: intact && !limited && !next };
  }
  return { load, cancel: reader.cancel };
}

/** @typedef {Exclude<Awaited<ReturnType<ReturnType<typeof hostReader>["load"]>>,undefined|{unchanged:boolean}>} Window */
