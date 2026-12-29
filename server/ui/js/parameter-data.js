import { metricReader } from "./catalog-data.js";
import { chartQueue } from "./grid-data.js";
import { ReadFailure } from "./api.js";

/**
 * @typedef {import("../../types/parameters.js").ParameterDescriptor} Descriptor
 * @typedef {{q:string, page_token?:string}} Search
 * @typedef {import("../../types/measurements.js").RowsQuery} Query
 * @typedef {import("../../types/parameters.js").ParameterCatalog} Catalog
 * @typedef {{catalog:Catalog, pending:Query[], searches:Search[]}} Cursor
 */

/**
 * A window owns whole row chains when possible. A suffix cannot prove the
 * absence of a conflicting observation on a previous page.
 * @param {string} run
 * @param {(item:Descriptor) => string | null} sourceQuery
 * @param {import("../../types/measurements").MeasurementRequest} [request]
 */
export function parameterReader(run, sourceQuery, request = chartQueue()) {
  const reader = metricReader(run, request);
  let revision = 0;
  function cancel() {
    revision++;
    reader.cancel();
  }
  /** @param {Cursor|null} [cursor] @param {string|null} [current] @param {(generation:string)=>void} [observe] */
  async function load(cursor, current, observe) {
    const mine = ++revision;
    let catalog = cursor?.catalog;
    let pending = cursor?.pending;
    /** @type {Search[]} */
    let searches = cursor?.searches ?? ["training", "optimizer", "parameter", "extra_json", "measurement"].map((q) => ({ q }));
    if (!pending?.length) {
      /** @type {Map<string,Descriptor>} */
      const items = new Map();
      const more = [];
      let complete = catalog?.scan_complete ?? true;
      for (const search of searches) {
        // Skip unrelated labels while holding at most one admitted page
        // per search. Larger catalogs resume from the exact unused token.
        let token = search.page_token;
        const before = items.size;
        for (let read = 0; read < 4; read++) {
          const page = await reader.load({ q: search.q, ...(token && { page_token: token }), limit: 100 },
            /** @param {{generation:string}} progress */ (progress) => observe?.(progress.generation));
          if (!page || mine !== revision) return;
          if (!catalog) observe?.(page.generation);
          if (current && current === page.generation) return { unchanged: true };
          if (catalog && (page.restarted || page.generation !== catalog.generation)) throw new ReadFailure("measurements", 409);
          complete &&= page.scan_complete;
          catalog = { ...page, items: [] };
          for (const item of page.items) if (item.reader === "record" && sourceQuery(item) === search.q) items.set(item.id, item);
          if (page.next_page_token && page.next_page_token === token) throw new ReadFailure("measurements", 409);
          token = page.next_page_token ?? undefined;
          if (!token || before !== items.size) break;
        }
        if (token) more.push({ q: search.q, page_token: token });
      }
      if (!catalog) return;
      searches = more;
      catalog = { ...catalog, scan_complete: complete, items: [...items.values()],
        trainingPending: more.some((search) => search.q === "training"),
        optimizerPending: more.some((search) => search.q === "optimizer") };
      const generation = catalog.generation;
      pending = catalog.items.filter((item) => item.status === "available")
        .map(({ id, rank }) => ({ id, rank, generation, mode: "rows", limit: 256 }));
    }
    if (!catalog) return;
    /** @type {import("../../types/parameters.js").ParameterPage[]} */
    const pages = [];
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
    const next = searches.length || pending.length ? { catalog, pending, searches } : null;
    return { run, generation, history: /** @type {const} */ ("resolved"), catalog, pages, partial, incompleteIds: [...incomplete], next };
  }
  // A single catalog response establishes the generation before reading the run,
  // even when full discovery still needs more scan pages.
  /** @param {AbortSignal} [signal] */
  async function generation(signal) {
    if (signal?.aborted) return null;
    signal?.addEventListener("abort", reader.cancel, { once: true });
    /** @type {string|null} */
    let seen = null;
    try {
      const page = await reader.load({ q: "training", limit: 1 }, /** @param {{generation:string}} progress */ (progress) => {
        seen = progress.generation;
        reader.cancel();
      });
      return page?.generation ?? seen;
    } catch {
      return null;
    } finally {
      signal?.removeEventListener("abort", reader.cancel);
    }
  }
  return { load, generation, cancel };
}
