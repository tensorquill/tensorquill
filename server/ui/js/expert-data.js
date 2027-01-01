import { metricReader } from "./catalog-data.js";
import { chartQueue } from "./grid-data.js";
import { EXPERT_CELLS, expertGap, expertSource } from "./logic/experts.js";
import { EXPERT_PAGE_BUDGET, fitsExpertBudget, routerName } from "./logic/route-view.js";
import { chartMatches } from "./logic/grid.js";
import { measurementMatches } from "./logic/catalog.js";
import { ReadFailure } from "./api.js";

/** @import { MeasurementRequest, RecordDescriptor, SamplePage, TilePage } from "../../types/measurements" */
/** @import { Attachments } from "./logic/route-view.js" */

/** @typedef {{generation?:string, after:string}} Cursor */
/** @typedef {{generation:string,id:string,step:string,index:number,token?:string,related?:SamplePage[]}} Calls */

/** @param {string} run @param {MeasurementRequest} [request] */
export function expertReader(run, request = chartQueue()) {
  const reader = metricReader(run, request, (query, page) =>
    query.mode ? chartMatches(query, page) : measurementMatches(query, page));
  let revision = 0;
  function cancel() {
    revision++;
    reader.cancel();
  }

  /** @param {Cursor|null} [cursor] @param {string} [known] @param {string} [selected] */
  async function* discover(cursor, known, selected) {
    let reads = 0;
    let complete = true, calculation_reads = false, generation = cursor?.generation;
    /** @type {Map<string,string>} */
    const names = new Map();
    /** @type {Map<string,RecordDescriptor>} */
    const first = new Map(), chosen = new Map(), gaps = new Map();
    let smallest = "", more = false;
    // Rust sorts descriptors by measurement before entity. Only the chosen
    // router and its fallback need all the fields from later result pages.
    for (const q of ["router", "routing", "measurement", "extra_json"]) {
      /** @type {string|undefined} */
      let token;
      const seen = new Set();
      do {
        if (reads === 16) {
          yield { pending: true, generation };
          reads = 0;
        }
        const mine = revision;
        reads++;
        const page = await reader.load({ q, limit: 100, ...(token && { page_token: token }) });
        if (!page || mine !== revision) return;
        if (generation && (page.restarted || generation !== page.generation)) throw new ReadFailure("measurements", 409);
        if (page.generation === known) return { unchanged: true };
        generation = page.generation;
        complete &&= page.scan_complete;
        calculation_reads ||= page.calculation_reads === true;
        for (const item of page.items) {
          if (item.reader !== "record") continue;
          if (expertGap(item)) gaps.set(item.id, item);
          if (item.family === "router" && item.name === "moe_source" && item.attachment === "training") {
            const { key } = routerName(item);
            if (key === smallest) first.set(item.id, item);
            if (key === selected) chosen.set(item.id, item);
            continue;
          }
          if (!expertSource(item)) continue;
          const { key, name } = routerName(item);
          if (cursor && key <= cursor.after) continue;
          if (!smallest || key < smallest) {
            smallest = key;
            first.clear();
          }
          if (key === smallest) first.set(item.id, item);
          if (key === selected) chosen.set(item.id, item);
          names.set(key, name);
          if (names.size > 100) {
            more = true;
            names.delete([...names.keys()].sort()[100]);
          }
        }
        token = page.next_page_token ?? undefined;
        if (token && seen.has(token)) throw new ReadFailure("measurements", 409);
        seen.add(token);
      } while (token);
    }
    if (!generation) return;
    const choices = [...names.keys()].sort().map(key => ({ key, name: names.get(key) ?? "" }));
    const key = selected && names.has(selected) ? selected : smallest;
    const items = [...(key === smallest ? first : chosen).values(), ...gaps.values()];
    return { generation, key, choices, items, complete, calculation_reads, next: more ? { generation, after: choices[99].key } : null };
  }

  /** @type {ReturnType<typeof discover>|undefined} */
  let progress;
  /** @param {Cursor|null} [cursor] @param {string} [known] @param {string} [selected] */
  async function catalog(cursor, known, selected, resume = false) {
    const mine = ++revision;
    const search = resume && progress ? progress : discover(cursor, known, selected);
    progress = undefined;
    const result = await search.next();
    if (mine !== revision) return;
    if (!result.done) progress = search;
    return result.value;
  }

  /**
   * @param {{generation:string, items:RecordDescriptor[], calculation_reads?:boolean}} group
   * @param {Attachments} range
   * @param {(item:RecordDescriptor) => "tile" | "rows"} modeFor
   * @param {Calls} [cursor]
   */
  async function window(group, range, modeFor, cursor) {
    const mine = ++revision;
    const first = BigInt(range.first);
    let last = BigInt(range.last);
    if (cursor && (cursor.generation !== group.generation || cursor.step !== String(first) ||
        cursor.id !== group.items[cursor.index]?.id)) throw new ReadFailure("measurements", 409);
    // All bands of a call must be present before publishing it. Retry a
    // shorter interval, then page whole rows if a single attachment is dense.
    let dense = Boolean(cursor);
    for (;;) {
      const result = await project(group, { first, last }, modeFor, mine, dense, cursor);
      if (mine !== revision || !result) return;
      if (!result.overflow) {
        let calculations;
        if (group.calculation_reads && result.pages.length) {
          let low = 9223372036854775807n, high = -1n;
          for (const page of result.pages) for (const row of page.items) {
            const observed = page.descriptor.source === "routing" ? row.metadata?.observed_step : row.step;
            if (!/^(0|[1-9]\d{0,18})$/.test(String(observed))) continue;
            const step = BigInt(String(observed));
            if (step < low) low = step;
            if (step > high) high = step;
          }
          if (high >= low) {
            calculations = await reader.calculate("experts", group.generation, undefined, {
              from_step: String(low), ...(high < 9223372036854775807n && { to_step: String(high + 1n) }) });
            if (!calculations || mine !== revision) return;
          } else calculations = null;
        }
        return { ...result, calculations, range: { first, last } };
      }
      if (dense) throw new ReadFailure("measurements", 413);
      if (last === first) dense = true;
      else last = first + (last - first) / 2n;
    }
  }

  /**
   * @param {{generation:string, items:RecordDescriptor[]}} group
   * @param {Attachments} range
   * @param {(item:RecordDescriptor) => "tile" | "rows"} modeFor
   * @param {number} mine @param {boolean} dense @param {Calls} [cursor]
   */
  async function project(group, range, modeFor, mine, dense, cursor) {
    /** @param {RecordDescriptor} item */
    const overlaps = item => (!item.first || BigInt(item.first.step) <= range.last) &&
      (!item.last || BigInt(item.last.step) >= range.first);
    if (!dense && !fitsExpertBudget(group.items.filter(overlaps))) return { overflow: /** @type {const} */ (true) };
    /** @type {(SamplePage|TilePage)[]} */
    const pages = [...(cursor?.related ?? [])];
    const join = dense && group.items[0]?.family === "router";
    let reads = 0, bytes = 0, cells = 0, complete = !dense;
    for (const page of pages) {
      bytes += JSON.stringify(page).length * 2;
      cells += page.items.length * (page.descriptor.shape?.[0] ?? 1);
    }
    /** @param {Calls} next */
    function boundary(next) {
      if (!dense || !reads) return { overflow: /** @type {const} */ (true) };
      // Legacy facts for one attachment may arrive after many empty descriptors.
      if (join) next.related = pages.flatMap(page => page.mode === "rows" ? [page] : []);
      return { overflow: /** @type {const} */ (false), pages: join ? [] : pages, complete: false, next };
    }
    for (let index = cursor?.index ?? 0; index < group.items.length; index++) {
      const item = group.items[index];
      if (!overlaps(item)) continue;
      const mode = dense ? "rows" : modeFor(item);
      const fields = (item.shape?.[0] ?? 1) * (item.shape?.[1] ?? 1);
      const limit = dense ? Math.max(1, Math.min(256, Math.floor(EXPERT_CELLS / (2 * fields)))) : 256;
      const query = { generation: group.generation, id: item.id, rank: item.rank, mode, limit,
        from_step: String(range.first), ...(range.last < 9223372036854775807n && { to_step: String(range.last + 1n) }) };
      let token = index === cursor?.index ? cursor.token : undefined;
      const seen = new Set();
      do {
        const next = { generation: group.generation, id: item.id, step: String(range.first), index, token };
        if (reads >= EXPERT_PAGE_BUDGET || bytes >= 4 * 2 ** 20 || dense && cells + limit * fields > EXPERT_CELLS) {
          return boundary(next);
        }
        const page = await reader.load({ ...query, ...(token && { page_token: token }) });
        if (!page || mine !== revision) return;
        if (page.mode === "overview" || page.descriptor.attempt !== item.attempt ||
            page.items.some((row) => row.displaced || BigInt(row.step) < range.first || BigInt(row.step) > range.last)) {
          throw new ReadFailure("measurements", 409);
        }
        if (mode === "rows" || page.mode === "tile" && page.expert_from === 0) cells += page.items.length * fields;
        bytes += JSON.stringify(page).length * 2;
        if (cells > EXPERT_CELLS || bytes > 4 * 2 ** 20) {
          return boundary(next);
        }
        reads++;
        if (!join || page.items.length) pages.push(page);
        token = page.next_page_token ?? undefined;
        if (token && seen.has(token)) throw new ReadFailure("measurements", 409);
        seen.add(token);
        if (page.missing_ranges?.length || page.missing_omitted) complete = false;
      } while (token);
    }
    return { overflow: /** @type {const} */ (false), pages, complete, next: undefined };
  }
  return { catalog, window, cancel };
}
