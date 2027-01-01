import { metricReader } from "./catalog-data.js";
import { calculatedBatches, calculatedOutcomes } from "./logic/calculations.js";
import { chartQueue } from "./grid-data.js";
import { ReadFailure } from "./api.js";
import { trainingDescriptors } from "./logic/training.js";
import { trainingReadPlan, trainingContinuation, trainingBoundaryQueries } from "./logic/training-window.js";

/** @import { CatalogPage, RowsQuery, SamplePage } from "../../types/measurements.js" */
/** @typedef {{catalog:CatalogPage, catalogEvicted:boolean, pending:RowsQuery[], lookups:RowsQuery[], checked:Set<string>,
 * outcomes?:import("../../types/calculations").OptimizerOutcomes, batchTotals?:import("../../types/training").TrainingInput["batchTotals"], retained:SamplePage[], related:SamplePage[], limited:boolean, attachment?:string}} Cursor */

const PAGE_LIMIT = 128;
const ROW_LIMIT = 16384;

/** @param {SamplePage[]} pages */
function retain(pages) {
  return pages.length <= PAGE_LIMIT && pages.reduce((n, page) => n + page.items.length, 0) <= ROW_LIMIT &&
    JSON.stringify(pages).length * 2 <= 12 * 2 ** 20;
}

/** @param {string} run */
export function trainingReader(run, request = chartQueue()) {
  // The grid can reset its filters without invalidating this reader's scope.
  const reader = metricReader(run, request.bind(null));
  /** @param {Cursor|null} cursor @param {string|null} current @param {string} [attachment] */
  async function load(cursor, current, attachment = cursor?.attachment) {
    let catalog = cursor?.catalog;
    let pending = cursor?.pending ?? [];
    const backlog = cursor?.lookups;
    let limited = cursor?.limited ?? false;
    let catalogEvicted = cursor?.catalogEvicted ?? false;
    if (!pending.length && !backlog?.length) {
      /** @type {CatalogPage["items"]} */
      const items = [];
      const seen = new Set();
      let bytes = 0, complete = catalog?.scan_complete ?? true;
      do {
        const token = catalog?.next_page_token;
        const query = { training: true, limit: 100, ...(token && { page_token: token }) };
        /** @type {CatalogPage | undefined} */
        const page = await reader.load(query);
        if (!page) return;
        if (catalog && (page.restarted || page.generation !== catalog.generation || seen.has(token))) {
          throw new ReadFailure("measurements", 409);
        }
        if (current === page.generation) return { unchanged: true };
        seen.add(token);
        complete &&= page.scan_complete;
        bytes += JSON.stringify(page.items).length * 2;
        items.push(...page.items);
        catalog = page;
      } while (catalog.next_page_token && seen.size < 32 && bytes < 4 * 2 ** 20);
      const found = trainingDescriptors(items);
      const together = [...(cursor?.catalog.items ?? []), ...found];
      const within = together.length <= 6400 && JSON.stringify(together).length * 2 <= 6 * 2 ** 20;
      catalogEvicted ||= !within;
      limited ||= catalogEvicted;
      catalog = { ...catalog, items: within ? together : found, scan_complete: complete };
      pending = trainingReadPlan(found, catalog.generation, attachment);
    }
    if (!catalog) return;
    // Exact reads, including empty ones, satisfy a lookup only in this generation.
    const checked = new Set(cursor?.checked);
    const attempts = new Map(catalog.items.map((item) => [item.id, item.attempt]));
    /** @type {SamplePage[]} */
    const chunk = [];
    // Leave room for up to twelve observed boundaries outside the attachment window.
    while (!backlog?.length && chunk.length < 20 && trainingContinuation(chunk, pending)) {
      const [query, ...rest] = pending;
      /** @type {SamplePage | undefined} */
      const page = await reader.load(query);
      if (!page) return;
      if (page.descriptor.attempt !== attempts.get(query.id) ||
          attachment != null && page.items.some((item) => item.step !== attachment)) throw new ReadFailure("measurements", 409);
      if (attachment != null && page.descriptor.family === "training" && page.descriptor.name === "boundary" &&
          !page.next_page_token && checked.size < ROW_LIMIT) checked.add(query.id + "/" + attachment);
      pending = rest;
      if (page.next_page_token) {
        if (page.next_page_token === query.page_token) throw new ReadFailure("measurements", 409);
        pending.push({ ...query, page_token: page.next_page_token });
      }
      chunk.push(page);
    }
    const descriptors = trainingDescriptors(catalog.items);
    let related = cursor?.related.slice() ?? [];
    const prior = cursor?.retained ?? [];
    let pages = [...prior, ...chunk];
    // A sparse observation may precede thousands of densely recorded boundaries.
    if (!retain([...pages, ...related])) {
      limited = true;
      pages = [...prior.filter((p) => p.descriptor.source === "training"), ...chunk];
      if (!retain([...pages, ...related])) {
        pages = chunk.slice();
        related = [];
      }
    }
    const atLimit = () => pages.length + related.length >= PAGE_LIMIT || checked.size >= ROW_LIMIT;
    const missing = () => trainingBoundaryQueries(descriptors, [...pages, ...related], catalog.generation, checked);
    const queries = backlog?.length ? backlog : missing();
    let full = false;
    for (const query of queries) {
      if (atLimit() || !trainingContinuation(chunk, queries, 1)) break;
      /** @type {SamplePage | undefined} */
      const page = await reader.load(query);
      if (!page) return;
      if (page.descriptor.family !== "training" || page.descriptor.name !== "boundary" ||
          page.descriptor.attempt !== attempts.get(query.id) || page.items.length > 1 ||
          page.next_page_token || page.items.some((item) => item.step !== query.from_step)) {
        throw new ReadFailure("measurements", 409);
      }
      chunk.push(page);
      checked.add(query.id + "/" + query.from_step);
      if (!page.items.length) continue;
      if (!retain([...pages, ...related, page])) {
        full = true;
        break;
      }
      related.push(page);
    }
    const lookups = full ? [] : missing();
    if (lookups.length && atLimit()) {
      full = true;
      lookups.length = 0;
    }
    limited ||= full;
    let outcomes = cursor?.outcomes;
    if (!outcomes && catalog.calculation_reads && descriptors.some(d => d.name === "boundary")) {
      const result = await reader.calculate("optimizer", catalog.generation);
      if (!result) return;
      outcomes = calculatedOutcomes(result);
    }
    let batchTotals = cursor?.batchTotals;
    if (!batchTotals && catalog.calculation_reads && pages.some(p => p.descriptor.name === "microbatch" || p.descriptor.name === "coverage")) {
      const batch = await reader.calculate("batches", catalog.generation);
      if (!batch) return;
      batchTotals = calculatedBatches(batch);
    }
    const next = pending.length || lookups.length || catalog.next_page_token
      ? { catalog, catalogEvicted, pending, lookups, checked, retained: pages, related, limited, outcomes, batchTotals, attachment } : null;
    const catalogExhausted = !catalogEvicted && !catalog.next_page_token && !catalog.scan_in_progress;
    const catalogComplete = catalogExhausted && catalog.scan_complete;
    const rangeComplete = !limited && !next && catalogComplete;
    const partial = !rangeComplete || attachment != null;
    const complete = !partial && descriptors.every((item) => item.status === "available");
    return { generation: catalog.generation, complete, pages, related, descriptors, next, partial, limited, rangeComplete, attachment, outcomes, batchTotals,
      catalogComplete, catalogExhausted, catalogGaps: catalog.missing_ranges, catalogOmitted: catalog.missing_omitted };
  }
  return { load, cancel: reader.cancel };
}
