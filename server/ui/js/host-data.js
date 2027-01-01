import { metricReader } from "./catalog-data.js";
import { chartQueue } from "./grid-data.js";
import { ReadFailure } from "./api.js";
import { hostDescriptor, hostEvidence } from "./logic/host.js";
import { workChannel, workSlices } from "./logic/work-rates.js";
import { trainingReadPlan, trainingContinuation } from "./logic/training-window.js";

/** @import { RecordDescriptor, RowsQuery, SamplePage, MeasurementGap } from "../../types/measurements" */
/** @typedef {ReturnType<typeof workSlices>[number]} Slice */
/** @import { HostCalculations } from "../../types/calculations" */
/** @typedef {{generation:string, calculations:HostCalculations}} CalculationCursor */
/** @typedef {{recent:Slice[]|null, rankPages:SamplePage[], generation:string, token?:string|null, boundaries:boolean, pending:RowsQuery[], descriptors:RecordDescriptor[],
 * pages:SamplePage[], catalogGaps:MeasurementGap[], intact:boolean, limited:boolean}} Cursor */

/** @param {import("../../types/measurements").Descriptor} d @returns {d is RecordDescriptor} */
function relevant(d) {
  return d.reader === "record" && !!workChannel(d) || hostDescriptor(d);
}

/** @param {string} run @param {import("../../types/measurements").MeasurementRequest} [request] */
export function hostReader(run, request = chartQueue()) {
  const reader = metricReader(run, request);
  /** @param {string} generation @param {HostCalculations} [prior] */
  async function shared(generation, prior) {
    const host = prior && !prior.host.next_page_token ? prior.host :
      await reader.calculate("host", generation, prior?.host.next_page_token);
    if (!host) return;
    const phases = prior && !prior.phases.next_page_token ? prior.phases :
      await reader.calculate("phases", generation, prior?.phases.next_page_token);
    if (!phases) return;
    const work = prior?.work ?? await reader.calculate("work_rates", generation);
    if (!work) return;
    const calculations = { host, phases, work };
    const next = host.next_page_token || phases.next_page_token ? { generation, calculations } : null;
    return { generation, calculations, next, complete: !next && !prior, limited: !!prior };
  }

  /** @param {Cursor|CalculationCursor|null} cursor @param {string} [previous] */
  async function load(cursor, previous) {
    if (cursor && "calculations" in cursor) return shared(cursor.generation, cursor.calculations);
    let { generation, token, boundaries = false, catalogGaps = [], intact = true, limited = false } = cursor ?? {};
    const pending = cursor?.pending.slice() ?? [];
    let recent = cursor?.recent === null ? null : cursor?.recent.slice() ?? [];
    const rankPages = cursor?.rankPages.slice() ?? [];
    /** @type {RecordDescriptor[]} */
    let descriptors = [];
    if (!pending.length) {
      const seen = new Set();
      // Scan unfiltered so that damaged columns and source omissions are counted too.
      do {
        const key = JSON.stringify([boundaries, token]);
        const page = await reader.load({ ...(boundaries && { training: true, q: "boundary" }), limit: 100, ...(token && { page_token: token }) });
        if (!page) return;
        if (generation && (page.restarted || generation !== page.generation || seen.has(key)))
          throw new ReadFailure("measurements", 409);
        if (!cursor && previous === page.generation) return { unchanged: true };
        if (!cursor && !seen.size && page.calculation_reads) return shared(page.generation);
        seen.add(key);
        generation = page.generation;
        token = page.next_page_token ?? null;
        // Catalog gaps describe the whole revision on every result page.
        catalogGaps = page.missing_ranges;
        intact &&= !page.missing_omitted && (page.scan_complete || catalogGaps.length > 0);
        descriptors.push(...page.items.filter(relevant).filter(d => !boundaries || workChannel(d) === "boundary"));
        if (!token && !boundaries) {
          // The ordinary catalog hides synthetic update boundaries.
          const found = [...(cursor?.descriptors ?? []), ...descriptors];
          if (!found.some(d => workChannel(d) === "boundary") &&
              (found.some(d => workChannel(d) || d.source === "phases" && d.name === "phase") ||
               found.filter(d => d.family === "training" && d.name === "step_time").length > 1)) {
            boundaries = true;
            token = undefined;
          }
        }
      } while ((token || boundaries && token === undefined) && seen.size < 32 && JSON.stringify(descriptors).length < 2 ** 20);
      if (!generation) return;
      const added = descriptors;
      const combined = [...(cursor?.descriptors ?? []), ...descriptors];
      if (combined.length <= 6400 && JSON.stringify(combined).length <= 3 * 2 ** 20) descriptors = combined;
      else {
        limited = true;
        recent = null;
      }
      if (token === null || !recent) {
        const plan = trainingReadPlan(recent ? descriptors : added, generation);
        pending.push(...plan.sort((a,b) => a.rank-b.rank));
      }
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
      const expected = owners.get(page.id);
      const d = page.descriptor;
      if (!expected || !relevant(d) || expected.attempt !== d.attempt || expected.family !== d.family ||
          expected.name !== d.name || expected.kind !== d.kind || expected.source !== d.source || expected.version !== d.version ||
          page.next_page_token && page.next_page_token === query.page_token) throw new ReadFailure("measurements", 409);
      pending.shift();
      if (page.next_page_token) pending.unshift({ ...query, page_token: page.next_page_token });
      chunk.push(page);
      if (recent && intact) {
        // Verify one rank at a time. A late attachment or an early launch
        // stamp can qualify any of the final hundred observed updates.
        rankPages.push(page);
        if (rankPages.length > 128) recent = null;
        if (pending[0]?.rank !== query.rank) {
          if (JSON.stringify(rankPages).length > 5 * 2 ** 20) recent = null;
          if (recent) {
            const group = descriptors.filter(item => item.rank === query.rank);
            const host = hostEvidence(group, rankPages.filter(p=>hostDescriptor(p.descriptor)), generation, true, false, catalogGaps);
            recent.push(...workSlices(run, {descriptors:group, pages:rankPages, generation, catalogGaps}, host));
            if (JSON.stringify(recent, serialized).length > 2 * 2 ** 20) recent = null;
          }
          rankPages.length = 0;
        }
      }
    }
    if (!recent || JSON.stringify(rankPages).length > 5 * 2 ** 20) {
      recent = null;
      rankPages.length = 0;
    }
    let pages = [...(cursor?.pages.filter(p => owners.has(p.id)) ?? []), ...chunk];
    if (pages.length > 128 || JSON.stringify(pages).length > 6 * 2 ** 20) {
      limited = true;
      pages = chunk;
    }
    const next = pending.length || token !== null ? { generation, token, boundaries, descriptors, pages, pending,
      catalogGaps, intact, limited, recent, rankPages } : null;
    return { descriptors, pages, generation, catalogGaps, next, limited, recent:intact && !next ? recent : undefined, complete: intact && !limited && !next };
  }
  return { load, cancel: reader.cancel };
}

/** @typedef {Exclude<Awaited<ReturnType<ReturnType<typeof hostReader>["load"]>>,undefined|{unchanged:boolean}>} Window */


/** @param {string} _key @param {unknown} value */
function serialized(_key,value) {
  return value instanceof Map ? [...value] : typeof value === "bigint" ? String(value) : value;
}
