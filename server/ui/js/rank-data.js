/** @import { RanksData } from "../../types/app" */
/** @import { Inspection, InspectionPoint } from "../../types/selection" */
/** @import { RankRead, RankTable, Observation } from "../../types/ranks" */
import { apiPath, queryPath, decodedCache, read, ReadFailure } from "./api.js";
import { metricReader } from "./catalog-data.js";
import { rankEvidence, rankMembership, previousRanks, rankBoundary, rankPeers, peerLaunch, rankComparisons, observedProgress, rankWindow } from "./logic/rank-evidence.js";
import { trainingRow } from "./logic/selection.js";
import { isLive } from "./logic/ranks.js";
import { isIncidentStep } from "./logic/incidents.js";

/** @param {RanksData} model @param {number} [selectedRank] @param {InspectionPoint | null} [pin] */
export function rankReadKey(model, selectedRank, pin) {
  return JSON.stringify([model.source?.state, model.ranks, model.token, model.notRead, model.old, selectedRank, pin?.rank,
    pin?.sample, pin?.generation, pin?.stale, model.status && { ...model.status, written_at_ms: undefined, restart: [...previousRanks(model.status)],
      incidents:model.status.incidents?.map(event => [event.kind,event.step]),
      ranks:model.status.ranks.map(({seconds_since_progress, heartbeat_age_seconds, phase_seconds, ...rank}) => rank) }]);
}

/** @param {string} run */
export function rankReader(run) {
  /** @type {AbortController | undefined} */
  let active;
  /** @type {Map<InspectionPoint,AbortSignal>} */
  const targets = new Map();
  function cancel() {
    active?.abort();
    targets.clear();
  }
  /** @type {Map<number,Observation>} */
  let previous = new Map();
  /** @type {Map<number,Observation>} */
  let latest = new Map();
  /** @type {RanksData["status"] | undefined} */
  let observer;
  let observedAt = 0;
  /** @typedef {{key:string, at:number, tables:RankTable[], facts:Record<string,string>}} Details */
  /** @type {ReturnType<typeof decodedCache<string, Details>>} */
  const saved = decodedCache();
  function dispose() {
    cancel();
    saved.clear();
  }
  const query = { training:true, q:"boundary", limit:100 };
  /** @param {number} rank @param {number} step @param {AbortSignal} signal */
  async function exact(rank, step, signal, inspection = false) {
    const path = apiPath("runs", run, "ranks", rank, "rows");
    const scope = "page_size=1&from_step=" + step + "&to_step=" + (step + 1);
    for (const columns of ["grad_norm,step_time", "grad_norm", "step_time"]) {
      try {
        return await read(queryPath(path, "columns=" + columns + "&" + scope), {signal, inspection});
      } catch (error) {
        if (signal.aborted || !(error instanceof ReadFailure) || error.status !== 400 || error.code !== "unknown_column") throw error;
      }
    }
    return read(queryPath(path, scope), {signal, inspection});
  }
  /** @param {RanksData} model @param {InspectionPoint | null | undefined} pin @param {AbortSignal} owner @param {number} [selectedRank] */
  async function load(model, pin, owner, selectedRank) {
    cancel();
    active = new AbortController();
    const cancelled = AbortSignal.any([active.signal, owner]);
    // Stop optional reads before the next live poll can starve a large page.
    const live = model.ranks.some(row => isLive(row.state));
    const signal = live ? AbortSignal.any([cancelled, AbortSignal.timeout(3500)]) : cancelled;
    const time = performance.now() / 1000;
    const metrics = metricReader(run);
    signal.addEventListener("abort", metrics.cancel, { once:true });
    /** @type {RankRead} */
    const input = { run, pin, samples: new Map(), reports: [] };
    if (signal.aborted) return;
    const key = rankReadKey(model, selectedRank, pin);
    if (saved.get(run)?.key !== key) saved.clear();
    /** @type {Record<string,string>} */
    const facts = {};
    /** @type {ReadFailure | undefined} */
    let failure;
    /** @param {unknown} error */
    function failed(error) {
      if (!signal.aborted && error instanceof ReadFailure &&
          (!error.status || error.status === 429 || error.status >= 500 || error.code === "unreadable")) failure ??= error;
      return undefined;
    }
    /** @param {RanksData["ranks"][number]} row */
    async function support(row) {
      if (!isIncidentStep(row.rank)) return;
      const step = row.last_step;
      const tip = await (isIncidentStep(step) && Number.isSafeInteger(step + 1) ?
        exact(row.rank, step, signal) :
        read(queryPath(apiPath("runs", run, "ranks", row.rank, "rows"), "page_size=1"), {signal})).catch(failed);
      input.samples.set(row.rank, {tip});
      if (tip || !failure) facts["row" + row.rank] = JSON.stringify(tip ?? null);
      if (signal.aborted || failure || !row.report || !model.status?.replica) return;
      const report = await read(apiPath("runs", run, "ranks", row.rank, "report"), {signal}).catch(failed);
      if (report?.run_id === run && report.rank === row.rank) {
        const { run_id, rank, attempt, last_step, steps, rebuilds, training_parts, judge_revision, thresholds, behind, history_changed } = report;
        const summary = { run_id, rank, attempt, last_step, steps, rebuilds, training_parts, judge_revision, thresholds,
          behind, history_changed, incidents: [] };
        input.reports.push(summary);
        facts["report" + rank] = JSON.stringify(summary);
      } else if (!failure) facts["report" + row.rank] = "absent";
    }
    // All loaded pages contribute to the verdict. Only the active window needs launch and cursor projections.
    const {members} = rankMembership(model);
    for (const history of [previous, latest]) {
      for (const rank of history.keys()) if (!members.has(rank)) history.delete(rank);
    }
    const current = model.ranks.filter(row => members.has(row.rank));
    const window = rankWindow({...model, ranks: current}, selectedRank, pin);
    const priority = new Set(window);
    const listed = [...window, ...current.filter(row => !priority.has(row))];
    for (let start = 0; start < listed.length && !signal.aborted && !failure; start += 100) {
      const page = listed.slice(start, start + 100);
      for (let i = 0; i < page.length && !signal.aborted && !failure; i += 3) {
        await Promise.all(page.slice(i, i + 3).map(support));
      }
    }
    if (!signal.aborted && !failure && current.length > 1) {
      input.catalog = await metrics.load(query).catch(failed);
      if (input.catalog?.calculation_reads && !signal.aborted) {
        input.replicas = await metrics.calculate("replicas", input.catalog.generation).catch(failed);
      }
      if (input.catalog || !failure) facts.generation = input.catalog?.generation ?? "absent";
    }
    for (const row of window) {
      if (signal.aborted || failure) break;
      const step = row.last_step;
      const sample = input.samples.get(row.rank);
      if (!sample?.tip || !isIncidentStep(step) || !Number.isSafeInteger(step + 1)) continue;
      let catalog = input.catalog;
      if (catalog?.next_page_token && Number.isSafeInteger(row.attempt)) {
        const page = await metrics.load({ ...query, rank:row.rank, attempt:String(row.attempt) }).catch(failed);
        if (page?.generation === catalog.generation) catalog = page;
      }
      const boundary = rankBoundary(catalog, row);
      /** @type {string | undefined} */
      let early;
      /** @param {number} n */
      async function launch(n) {
        if (!boundary || signal.aborted || failure) return;
        const query = { id: boundary.d.id, rank: row.rank, generation: boundary.generation,
          mode: /** @type {const} */ ("rows"), limit:256 };
        const page = await metrics.load({ ...query, from_step:String(n), to_step:String(n+1) }).catch(failed);
        const stamp = peerLaunch(boundary, page, String(n), model.status);
        if (stamp !== null || signal.aborted || failure) return stamp ?? undefined;
        if (!early) {
          const first = await metrics.load(query).catch(failed);
          early = peerLaunch(boundary, first, undefined, model.status) ?? undefined;
        }
        return early;
      }
      sample.launch = await launch(step);
      const selected = Number(pin?.sample.step);
      if (pin && sample.launch && isIncidentStep(selected) && selected <= step) {
        sample.atPin = selected === step ? sample.tip : await exact(row.rank, selected, signal).catch(failed);
        sample.pinnedLaunch = selected === step ? sample.launch : await launch(selected);
      }
    }
    if (cancelled.aborted) return;
    if (failure) {
      cancel();
      const view = rankEvidence(model);
      view.failure = failure;
      const previousDetails = saved.get(run);
      if (previousDetails && Object.entries(facts).every(([part,value]) => previousDetails.facts[part] === value)) {
        view.tables = previousDetails.tables;
        view.staleAt = previousDetails.at;
      } else saved.clear();
      view.notes.push("Current rank details unavailable.");
      return view;
    }
    const view = rankEvidence(model, input);
    rankPeers(view, model, input);
    rankComparisons(view, model, input);
    if (signal.aborted) view.notes.push("Live read limit reached · remaining details unavailable.");
    if (window.length < current.length) view.notes.push("Launch checks limited to " + window.length + " listed ranks, including the selection.");
    if (observer !== model.status) {
      observer = model.status;
      previous = latest;
      observedAt = time;
    }
    latest = observedProgress(view, model, previous, observedAt);
    for (const row of view.rows) if (row.target) targets.set(row.target, cancelled);
    if (signal.aborted) saved.clear();
    else saved.set(run, { key, facts, at:Date.now(), tables:view.tables });
    return view;
  }
  /** @param {Inspection} inspect @param {InspectionPoint} point */
  async function pin(inspect, point) {
    const owner = targets.get(point);
    if (!owner || owner.aborted || (inspect.current().pin ?? undefined) !== point.origin) return;
    const signal = AbortSignal.any([owner, inspect.begin()]);
    const page = await exact(point.rank, Number(point.sample.step), signal, true).catch(() => null);
    if (signal.aborted) return;
    if (point.generation) {
      const reader = metricReader(run);
      signal.addEventListener("abort", reader.cancel, { once:true });
      const current = await reader.load(query).catch(() => undefined);
      signal.removeEventListener("abort", reader.cancel);
      if (signal.aborted) return;
      if (!current?.scan_complete || current.generation !== point.generation) return false;
    }
    const row = trainingRow(page, point);
    if (!row || page?.stored_through?.attempt !== row.attempt || page.stored_through.step !== point.basis?.last) return false;
    const reading = row.grad_norm ?? null;
    inspect.choose("pin", { ...point, reading, series:"grad_norm", at: Date.now(), status:"available" });
    return true;
  }
  return { load, cancel, dispose, pin };
}
