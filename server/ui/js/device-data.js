import { ReadFailure } from "./api.js";
import { calculatedDevices } from "./logic/calculations.js";
import { metricReader } from "./catalog-data.js";
import { chartQueue } from "./grid-data.js";

/** @import { Descriptor, RecordDescriptor, SamplePage, MeasurementRequest } from "../../types/measurements" */
/** @typedef {{generation:string, calculated?:boolean, catalogToken?:string|null, pending: RecordDescriptor[], token?:string|null}} Cursor */

/** @param {Descriptor} item @returns {item is RecordDescriptor} */
function snapshot(item) {
  return item.reader === "record" && item.attachment === "training" && item.family === "system" &&
    item.name === "device_snapshot" && item.source === "record" && item.kind === "summary" && item.version === 1;
}

/** @param {string} run @param {MeasurementRequest} [request] */
export function deviceReader(run, request = chartQueue()) {
  const reader = metricReader(run, request);
  let revision = 0;
  function cancel() {
    revision++;
    reader.cancel();
  }
  /** @param {string} generation @param {number[]|null} expected @param {string|null} [token] */
  async function shared(generation, expected, token) {
    const page = await reader.calculate("device", generation, token);
    if (!page) return;
    /** @type {Cursor|null} */
    const next = page.next_page_token ? { generation, pending: [], calculated: true, token: page.next_page_token } : null;
    return { run, generation, next, ...calculatedDevices(page, expected, !!token) };
  }

  /** @param {Cursor|null} cursor @param {number[]|null} expected */
  async function load(cursor, expected) {
    const mine = ++revision;
    if (cursor?.calculated) return shared(cursor.generation, expected, cursor.token);
    let { pending = [], token, catalogToken, generation } = cursor ?? {};
    let complete = !cursor && !!expected;
    const gaps = [];
    if (pending.length) {
      const probe = await reader.load({ q: "device_snapshot", limit: 1 });
      if (!probe || mine !== revision) return;
      if (probe.generation !== generation) throw new ReadFailure("measurements", 409);
    } else {
      const catalog = await reader.load({ q: "device_snapshot", limit: 100, ...(catalogToken && { page_token: catalogToken }) });
      if (!catalog || mine !== revision) return;
      if (generation && (catalog.restarted || catalog.generation !== generation || catalogToken && catalogToken === catalog.next_page_token))
        throw new ReadFailure("measurements", 409);
      if (!cursor && catalog.calculation_reads) return shared(catalog.generation, expected);
      generation = catalog.generation;
      catalogToken = catalog.next_page_token;
      pending = catalog.items.filter(snapshot);
      const ranks = new Set(pending.map((item) => item.rank));
      complete &&= catalog.scan_complete && !!expected?.every((rank) => ranks.has(rank));
    }
    if (!generation) return;
    /** @type {SamplePage[]} */
    const pages = [];
    let rows = 0, bytes = 0;
    while (pending.length && pages.length < 24 && rows <= 3072 - 256 && bytes < 6 * 2 ** 20) {
      const [item, ...rest] = pending;
      if (item.status !== "available") {
        gaps.push("Rank " + item.rank + " · " + item.status.replaceAll("_", " "));
        pending = rest;
        complete = false;
        continue;
      }
      const page = await reader.load({ id: item.id, rank: item.rank, mode: "rows", generation, limit: 256, ...(token && { page_token: token }) });
      if (!page || mine !== revision) return;
      if (!snapshot(page.descriptor) || page.descriptor.attempt !== item.attempt || token && token === page.next_page_token)
        throw new ReadFailure("measurements", 409);
      complete &&= item.complete && (page.complete || !!page.next_page_token) && (page.status === "available" || page.status === "no_sample") && !page.thinned &&
        !page.missing_ranges.length && page.missing_omitted === 0 && page.projection_omitted === 0 &&
        (page.omitted === 0 || page.omitted === "0") && page.items.every((item) => item.status === "available");
      pages.push(page);
      rows += page.items.length;
      bytes += JSON.stringify(page).length * 2;
      token = page.next_page_token;
      if (!token) pending = rest;
    }
    /** @type {Cursor|null} */
    const next = pending.length || catalogToken ? { pending, generation, catalogToken, token } : null;
    return { run, generation, pages, next, complete: complete && !next, gaps };
  }
  return { load, cancel };
}
