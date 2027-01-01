import { metricReader } from "./catalog-data.js";
import { modelPages } from "./logic/model-calculations.js";
import { chartQueue } from "./grid-data.js";
import { sampleQuery } from "./logic/catalog.js";
import { probeWindow } from "./logic/probes.js";
import { ReadFailure } from "./api.js";

/** @import { CatalogPage, Descriptor, RecordDescriptor, RowsQuery } from "../../types/measurements" */
/** @import { ProbeCatalog, ProbeCarry, ProbePage } from "../../types/probes" */
/**
 * @typedef {{q:string, page_token?:string}} Search
 * @typedef {{catalog:ProbeCatalog, pending:RowsQuery[], searches:Search[], carry?:ProbeCarry}} Cursor
 */

// Searches match labels as well as source and family. Give each admitted
// descriptor one search even when its other matches occur on later pages.
/** @param {RecordDescriptor} item */
function sourceQuery(item) {
  if (item.family === "column") return item.name === "extra_json" ? "extra_json" : "probe";
  if (item.family === "measurement" && item.source === "probe") return "probe";
  return item.family;
}

/**
 * A window owns whole row chains when possible. A suffix cannot prove the
 * absence of a conflicting observation on a previous page.
 * @param {string} run
 * @param {(item:Descriptor) => item is RecordDescriptor} accepts
 * @param {import("../../types/measurements").MeasurementRequest} [request]
 */
export function probeReader(run, accepts, request = chartQueue()) {
  const reader = metricReader(run, request);
  let revision = 0;
  function cancel() {
    revision++;
    reader.cancel();
  }
  /** @param {Cursor|null} [cursor] @param {string|null} [current] */
  async function load(cursor, current) {
    const mine = ++revision;
    let catalog = cursor?.catalog;
    let pending = cursor?.pending;
    /** @type {Search[]} */
    let searches = cursor?.searches ?? ["probe", "measurement", "extra_json", "layer"].map((q) => ({ q }));
    if (!pending?.length) {
      /** @type {Map<string,RecordDescriptor>} */
      const items = new Map();
      const more = [];
      /** @type {CatalogPage | undefined} */
      let source = catalog;
      let complete = catalog?.scan_complete ?? true;
      for (const search of searches) {
        // Skip unrelated labels while holding at most one admitted page
        // per search. Larger catalogs resume from the exact unused token.
        /** @type {string | null | undefined} */
        let token = search.page_token;
        const before = items.size;
        for (let read = 0; read < 4; read++) {
          /** @type {CatalogPage | undefined} */
          const page = await reader.load({ q: search.q, ...(token && { page_token: token }), limit: 100 });
          if (!page || mine !== revision) return;
          if (current && current === page.generation) return { unchanged: true };
          if (source && (page.restarted || page.generation !== source.generation)) throw new ReadFailure("measurements", 409);
          complete &&= page.scan_complete;
          source = page;
          for (const item of page.items) if (accepts(item) && sourceQuery(item) === search.q) items.set(item.id, item);
          if (page.next_page_token && page.next_page_token === token) throw new ReadFailure("measurements", 409);
          token = page.next_page_token;
          if (!token || search.q === "layer" || before !== items.size) break;
        }
        if (token) more.push({ q: search.q, page_token: token });
      }
      if (!source) return;
      searches = more;
      catalog = { ...source, scan_complete: complete, items: [...items.values()],
        probePending: more.some((search) => search.q !== "layer") };
      const generation = catalog.generation;
      pending = catalog.items.filter((item) => item.status === "available")
        .sort((a, b) => Number(b.source === "probe") - Number(a.source === "probe"))
        .map((item) => sampleQuery(item, generation));
    }
    if (!catalog) return;
    /** @type {ProbePage[]} */
    let pages = [];
    const incomplete = new Set(catalog.items.filter((item) => item.status === "available").map((item) => item.id));
    const suffix = pending[0]?.page_token ? pending[0].id : null;
    let bytes = 0, rows = 0;
    while (pending.length && pages.length < 24 && rows < 1024 && bytes < 2 ** 20) {
      const [query, ...rest] = pending;
      const page = await reader.load(query);
      if (!page || mine !== revision) return;
      pages.push({ ...page, request_token: query.page_token ?? null });
      pending = rest;
      if (page.next_page_token) {
        if (page.next_page_token === query.page_token) throw new ReadFailure("measurements", 409);
        pending.unshift({ ...query, page_token: page.next_page_token });
      } else if (query.id !== suffix) incomplete.delete(query.id);
      rows += page.items.length;
      bytes += JSON.stringify(page).length * 2;
    }
    const partial = Boolean(searches.length || pending.length || cursor);
    const generation = catalog.generation;
    if (catalog.calculation_reads) for (const family of /** @type {const} */ (["model", "probes"])) {
      if (!pages.some(p => (p.descriptor.family === "layer") === (family === "model"))) continue;
      const result = await reader.calculate(family, generation);
      if (!result || mine !== revision) return;
      pages = modelPages(pages, result);
    }
    const { carry, ...window } = probeWindow({ run, generation, history: "resolved", catalog, pages,
      incompleteIds: [...incomplete], partial }, cursor?.carry);
    const next = searches.length || pending.length ? { catalog, pending, searches, carry } : null;
    return { generation, ...window, next };
  }
  return { load, cancel };
}
