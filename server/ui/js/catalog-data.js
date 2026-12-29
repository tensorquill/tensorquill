import { apiPath, read, ReadFailure } from "./api.js";
import { measurementMatches } from "./logic.js";

// A scan token advances the bounded index build. Sorted result pages are user-driven.
export function metricReader(run, request = read, matches = measurementMatches) {
  const base = apiPath("runs", run, "measurements");
  let current;
  function cancel() {
    current?.abort();
  }

  async function load(query, progress) {
    cancel();
    current = new AbortController();
    const { signal } = current;
    const params = new URLSearchParams(query);
    params.delete("occurrence");
    let generation = query.generation;
    let restarted = false;
    while (!signal.aborted) {
      let page;
      try {
        page = await request(base + (query.mode ? "/read?" : "?") + params, { signal });
      } catch (error) {
        if (signal.aborted) return;
        if (error.status !== 409 || query.mode || restarted) throw error;
        restarted = true;
        generation = null;
        params.delete("page_token");
        continue;
      }
      if (signal.aborted) return;
      if (generation && page.generation !== generation) throw new ReadFailure(base, 409);
      generation = page.generation;
      if (!matches(query, page)) throw new ReadFailure(base, 409);
      if (!page.scan_in_progress && page.status !== "scanning") return { ...page, restarted };
      const token = page.next_page_token;
      if (!token || token === params.get("page_token")) throw new Error("Invalid measurement continuation");
      progress?.(page);
      params.set("page_token", token);
    }
  }

  return { load, cancel };
}

export async function rankOptions(run, token, signal) {
  const params = new URLSearchParams({ limit: 100 });
  if (token) params.set("page_token", token);
  const page = await read(apiPath("runs", run, "ranks") + "?" + params, { signal });
  if (page.run_id !== run || !Array.isArray(page.ranks) || page.ranks.length > 100) throw new ReadFailure("ranks", 409);
  return page;
}
