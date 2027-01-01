/** @import { RanksPage } from "../../types/api" */
/** @import { CatalogPage, CatalogQuery, DiscoveryPage, DiscoveryQuery, MeasurementPage, MeasurementQuery, MeasurementRequest, PointQuery, RowsQuery, SamplePage } from "../../types/measurements" */

import { apiPath, queryPath, read, ReadFailure } from "./api.js";
import { calculationMatches, derivedMatches } from "./logic/calculations.js";
import { measurementMatches } from "./logic.js";

// Notify before discovery can restart a changed view. An empty generation invalidates prior evidence.
/** @param {MeasurementRequest} request @param {(generation:string)=>void} observed
 * @param {AbortSignal} [signal] @returns {MeasurementRequest} */
export function observeGeneration(request, observed, signal) {
  /** @type {MeasurementRequest} */
  const checked = async (path, options) => {
    const active = () => !options.signal.aborted && !signal?.aborted;
    let page;
    try {
      page = await request(path, options);
    } catch (error) {
      if (active() && error && typeof error === "object" && "status" in error && error.status === 409) observed("");
      throw error;
    }
    if (active() && page) observed(page.generation);
    return page;
  };
  return Object.defineProperty(checked, "generation", { get: () => request.generation });
}

// A scan token advances the bounded index build. Sorted result pages are user-driven.
/**
 * @param {string} run
 * @param {MeasurementRequest} [request]
 * @param {typeof measurementMatches} [matches]
 */
export function metricReader(run, request = read, matches = measurementMatches) {
  const base = apiPath("runs", run, "measurements");
  /** @type {AbortController | undefined} */
  let current;
  function cancel() {
    current?.abort();
  }

  /**
   * @overload
   * @param {CatalogQuery} query
   * @param {(page: CatalogPage) => void} [progress]
   * @returns {Promise<CatalogPage | undefined>}
   */
  /**
   * @overload
   * @param {PointQuery | RowsQuery} query
   * @param {(page: SamplePage) => void} [progress]
   * @returns {Promise<SamplePage | undefined>}
   */
  /**
   * @overload
   * @param {MeasurementQuery} query
   * @param {(page: MeasurementPage) => void} [progress]
   * @returns {Promise<MeasurementPage | undefined>}
   */
  /**
   * @overload
   * @param {DiscoveryQuery} query
   * @param {(page: DiscoveryPage) => void} [progress]
   * @returns {Promise<DiscoveryPage | undefined>}
   */
  /**
   * @param {DiscoveryQuery} query
   * @param {(page: DiscoveryPage) => void} [progress]
   */
  async function load(query, progress) {
    cancel();
    current = new AbortController();
    const signal = request.generation ? AbortSignal.any([current.signal, request.generation.signal]) : current.signal;
    const path = query.mode ? apiPath("runs", run, "measurements", "read") : base;
    const params = new URLSearchParams(Object.entries(query).map(([key, value]) => [key, String(value)]));
    params.delete("occurrence");
    /** @type {((page: DiscoveryPage) => boolean) | null} */
    const accept = query.mode && query.generation
      ? (page) => page.generation === query.generation && page.complete === true && matches(query, page) : null;
    /** @type {string | null | undefined} */
    let generation = query.generation;
    let restarted = false;
    while (!signal.aborted) {
      let page;
      try {
        page = await request(queryPath(path, params), { signal, inspection: query.mode === "point", accept });
      } catch (error) {
        if (signal.aborted) return;
        if (!error || typeof error !== "object" || !("status" in error) || error.status !== 409 || query.mode || restarted) throw error;
        restarted = true;
        generation = null;
        params.delete("page_token");
        continue;
      }
      if (signal.aborted) return;
      if (!page || generation && page.generation !== generation) throw new ReadFailure(base, 409);
      generation = page.generation;
      if (!matches(query, page) || (query.mode === "rows" || query.mode === "point") && query.derived &&
          (!(page.mode === "rows" || page.mode === "point") || !derivedMatches(page))) throw new ReadFailure(base, 409);
      if (!page.scan_in_progress && page.status !== "scanning") return { ...page, restarted };
      const token = page.next_page_token;
      if (!token || token === params.get("page_token")) throw new Error("Invalid measurement continuation");
      progress?.(page);
      params.set("page_token", token);
    }
  }

  /** One immutable calculation chain. The server consumes each token exactly once.
   * @param {import("../../types/calculations").Calculation} calculation @param {string} generation
   * @param {string|null} [token] @param {{from_step:string,to_step?:string,rank?:string,attempt?:string}} [range]
   * @returns {Promise<import("../../types/calculations").CalculationPage|undefined>} */
  async function calculate(calculation, generation, token, range) {
    cancel();
    current = new AbortController();
    const signal = request.generation ? AbortSignal.any([current.signal, request.generation.signal]) : current.signal;
    const path = apiPath("runs", run, "measurements", "read");
    const params = new URLSearchParams({ calculation, generation, limit: "256", ...range });
    const paged = calculation === "host" || calculation === "phases" || calculation === "device";
    const seen = new Set();
    const items = [];
    let bytes = 0;
    while (!signal.aborted) {
      if (token) {
        seen.add(token);
        params.set("page_token", token);
      }
      /** @type {unknown} */
      const page = await request(queryPath(path, params), { signal, accept: null });
      if (signal.aborted) return;
      if (!calculationMatches(page, calculation, generation, range) || seen.has(page.next_page_token))
        throw new ReadFailure(base, 409);
      items.push(...page.items);
      bytes += JSON.stringify(page.items).length * 2;
      token = page.next_page_token;
      if (!token || paged && (seen.size >= 31 || bytes >= 6 * 2 ** 20 || items.length >= 4096)) return { ...page, items };
      if (seen.size >= 255 || bytes >= 32 * 2 ** 20) return { ...page, items: [], status: "unavailable",
        reason: "limit", complete: false, next_page_token: null };
    }
  }

  return { load, calculate, cancel };
}

/** @param {string} run @param {string | undefined} token @param {AbortSignal} signal @returns {Promise<RanksPage>} */
export async function rankOptions(run, token, signal) {
  const params = new URLSearchParams({ limit: "100" });
  if (token) params.set("page_token", token);
  const page = await read(queryPath(apiPath("runs", run, "ranks"), params), { signal });
  if (page.run_id !== run || !Array.isArray(page.ranks) || page.ranks.length > 100) throw new ReadFailure("ranks", 409);
  return page;
}
