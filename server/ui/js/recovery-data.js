import { metricReader } from "./catalog-data.js";
import { chartQueue } from "./grid-data.js";
import { measurementMatches } from "./logic/catalog.js";
import { ReadFailure } from "./api.js";

/** @import { CatalogPage, Descriptor, DiscoveryPage, MeasurementRequest, RecordDescriptor } from "../../types/measurements" */
/** @import { RecoveryCatalog, RecoveryCursor, RecoveryPage, RecoveryResult } from "../../types/recovery-data" */

/** @param {Descriptor} item @returns {item is RecordDescriptor} */
function recoveryItem(item) {
  return item.reader === "record" && item.attachment === "training" && typeof item.id === "string" &&
    item.rank >= 0 && item.rank < 2 ** 31 &&
    ["available", "disabled", "inapplicable", "awaiting_sample", "unreadable", "unavailable"].includes(item.status) &&
    (item.family === "training" && (item.name === "checkpoint" || item.name === "resume_position") ||
      item.family === "column" && (item.name === "extra_json" || item.name === "checkpoint_json") ||
      item.family === "measurement" && (item.source === "continuity" &&
        (item.status !== "available" || item.kind === "calls" && item.version === 1) ||
        item.source === "record" && item.status !== "available"));
}

/** @param {CatalogPage} page @returns {page is CatalogPage & RecoveryCatalog} */
function firstPage(page) {
  return "run_id" in page && typeof page.run_id === "string" && page.items.every(recoveryItem) &&
    "spans" in page && Array.isArray(page.spans) && page.spans.length <= 1024 &&
    "spans_omitted" in page && typeof page.spans_omitted === "number" &&
    Number.isSafeInteger(page.spans_omitted) && page.spans_omitted >= 0 &&
    "setup" in page && "setup_state" in page &&
    (page.setup_state === "available" ? !!page.setup && typeof page.setup === "object" && !Array.isArray(page.setup) &&
      (!("run_id" in page.setup) || page.setup.run_id === page.run_id) :
      (page.setup_state === "not_checked" || page.setup_state === "read_error") && page.setup === null);
}

/** @param {string} run @param {MeasurementRequest} [request] */
export function recoveryReader(run, request = chartQueue()) {
  const reader = metricReader(run, request, (query, page) => {
    if (!Array.isArray(page.items) || !page.items.every(item => item && typeof item === "object") ||
        typeof page.generation !== "string" || !measurementMatches(query, page)) return false;
    if (!Number.isSafeInteger(page.missing_omitted) || page.missing_omitted < 0) return false;
    if ("run_id" in page ? page.run_id !== run : !query.mode) return false;
    if (!page.mode && new Set(page.items.map(item => item.id)).size !== page.items.length) return false;
    const token = page.next_page_token;
    return token === null || typeof token === "string" &&
      (query.mode ? /^[0-9a-f]{66,512}$/ : /^[0-9a-f]{72}$/).test(token);
  });
  let revision = 0;
  function cancel() {
    revision++;
    reader.cancel();
  }
  /**
   * @param {RecoveryCursor|null} cursor
   * @param {string|null} current
   * @param {boolean} setupOnly
   * @returns {Promise<RecoveryResult|undefined>}
   */
  async function read(cursor, current, setupOnly) {
    const mine = ++revision;
    const signal = request.generation?.signal;
    const obsolete = () => revision !== mine || signal?.aborted;
    /** @param {unknown} error */
    function failed(error) {
      if (!obsolete()) throw error;
    }
    const tokens = new Set([cursor?.token, cursor?.catalog.next_page_token]);
    /** @param {DiscoveryPage} page */
    function advance(page) {
      const token = page.next_page_token;
      if (!token) return;
      if (tokens.has(token)) throw new ReadFailure("measurements", 409);
      tokens.add(token);
    }
    const query = { recovery: true, limit: 100 };
    const first = await reader.load(query, advance).catch(failed);
    if (!first || obsolete()) return;
    if (!firstPage(first)) throw new ReadFailure("measurements", 409);
    const { generation } = first;
    if (cursor && (cursor.run !== run || cursor.catalog.generation !== generation)) throw new ReadFailure("measurements", 409);
    if (!cursor && generation === current) return { unchanged: true };
    if (setupOnly) return { run, generation, catalog: first, pages: [], next: null };

    // Revalidate the generation before resuming, even for cached projections.
    const resume = cursor && cursor.offset < cursor.catalog.items.length;
    /** @type {RecoveryCatalog} */
    const catalog = cursor ? { ...cursor.catalog, items: resume ? cursor.catalog.items : [] } :
      { ...first, items: [...first.items] };
    if (!cursor) advance(first);
    if (!resume) {
      for (let n = cursor ? 0 : 1; n < 4 && catalog.next_page_token; n++) {
        const page = await reader.load({ ...query, page_token: catalog.next_page_token }, advance).catch(failed);
        if (!page || obsolete()) return;
        if (page.restarted || page.generation !== generation || !page.items.every(recoveryItem) ||
            page.items.some(item => catalog.items.some(prior => prior.id === item.id))) throw new ReadFailure("measurements", 409);
        advance(page);
        catalog.items.push(...page.items);
        catalog.scan_complete &&= page.scan_complete;
        catalog.next_page_token = page.next_page_token;
      }
    }

    /** @type {RecoveryPage[]} */
    const pages = [];
    const incomplete = new Set(catalog.items.filter(item => item.status === "available").map(item => item.id));
    let offset = resume ? cursor.offset : 0;
    let token = cursor?.token;
    let rows = 0, bytes = 0, received = 0;
    while (offset < catalog.items.length && pages.length < 128 && rows < 1024 && bytes < 2 ** 20) {
      const descriptor = catalog.items[offset];
      const { id, rank, attempt, status } = descriptor;
      if (status !== "available") {
        offset++;
        continue;
      }
      const page = await reader.load({ mode: "rows", generation, id, rank, attempt, limit: 256,
        ...(token && { page_token: token }) }, advance).catch(failed);
      if (!page || obsolete()) return;
      advance(page);
      const actual = page.descriptor;
      if (actual.family !== descriptor.family || actual.source !== descriptor.source || actual.name !== descriptor.name ||
          actual.kind !== descriptor.kind || actual.attachment !== descriptor.attachment ||
          actual.status !== descriptor.status || actual.entity !== descriptor.entity || actual.count !== descriptor.count ||
          actual.version !== descriptor.version || actual.reader !== "record") throw new ReadFailure("measurements", 409);
      pages.push({ ...page, request_token: token ?? null });
      rows += page.items.length;
      received += page.items.length;
      bytes += JSON.stringify(page).length * 2;
      token = page.next_page_token ?? undefined;
      if (!token) {
        // A resumed suffix cannot prove the absence of conflicting earlier facts.
        if (received === descriptor.count && (!cursor?.token || offset !== cursor.offset)) incomplete.delete(id);
        received = 0;
        offset++;
      }
    }
    const next = offset < catalog.items.length || catalog.next_page_token ? { run, catalog, offset, token } : null;
    const partial = Boolean(cursor || next || incomplete.size);
    let comparisons;
    if (!partial && pages.some(p => p.descriptor.source === "continuity" && p.descriptor.name === "load")) {
      comparisons = await reader.calculate("recovery", generation).catch(failed);
      if (!comparisons || obsolete()) return;
    }
    return { run, generation, catalog, pages, comparisons, incompleteIds: [...incomplete], partial, next };
  }

  /** @param {RecoveryCursor|null} [cursor] @param {string|null} [current] */
  function load(cursor = null, current = null) {
    return read(cursor, current, false);
  }
  /** @param {string|null} [current] */
  function setup(current = null) {
    return read(null, current, true);
  }
  return { setup, load, cancel };
}
