import { ago, capital } from "./words.js";
import { isLive, leftOut, stateWords, unknownFreshness, unwatched, validTime } from "./ranks.js";

/** @import { RunStatus, StatusClock, StatusRank } from "../../../types/api" */
/** @import { RanksData, Stale } from "../../../types/app" */
/**
 * @typedef {{ old: true, byClock: true, written?: never, seen?: never, since?: never, moved?: never }
 *   | { old: boolean, byClock: boolean, written?: number | null, since?: number, moved?: boolean, seen: number }} StatusLook
 * @typedef {{ path?: string, status?: number, retryAfter?: number }} ReadProblem
 * @typedef {{ name?: unknown, message?: unknown }} Failure
 * @typedef {<T extends string | null>(text: T) => string | T} Annotate
 * @typedef {{ lead: Annotate, fact: Annotate, mark(mark: string): string,
 *   live(live: boolean, pending?: boolean): boolean } & ({ stale: false, info?: never, now?: never } | { stale: true, info: Stale, now: number })} LastKnown
 */

// How long the runs list waits before it lists the runs again while none of them is read on.
export const LISTING_MS = 30000;

/** @param {number} failures @param {number} poll */
export function retryDelay(failures, poll, random = 0, advice = 0) {
  const delay = Math.min(60000, poll * 2 ** Math.max(0, failures - 1) * (1 + random / 4));
  return Math.max(advice, Math.round(delay));
}

// When a read of one part of a view is made again after it failed; never when the server refused the read itself (a 4xx, as for
// a column that no part of the rank has), since it refuses the same read each time.
/** @param {ReadProblem} error @param {number} failures @param {number} poll @param {number} random */
export function partRetryDelay(error, failures, poll, random) {
  return error.status !== undefined && error.status >= 400 && error.status < 500 ? null : retryDelay(failures, poll, random, error.retryAfter);
}

/** @param {ReadProblem & {wait: number, lastGoodClock: string}} options */
export function troubleText(options) {
  const { path, status, wait, lastGoodClock } = options;
  const what = status ? "Read failed (" + (path || "server") + " answered " + status + ")" :
    "The server did not answer" + (path ? " (" + path + ")" : "");
  const last = lastGoodClock ? "Last successful read at " + lastGoodClock : "No read has succeeded yet";
  return what + ", trying again in " + Math.round(wait / 1000) + " s. " + last + ".";
}

// What the button for more of a list says once a read of them failed: it can be pressed again.
/** @param {string} what @param {ReadProblem} error */
export function moreFailedText(what, error) {
  return "Reading more " + what + " failed (" + (error.path || "the read") + (error.status ? " answered " + error.status : " had no answer") + "). Try again";
}

/** @param {{error: unknown, wait: number, lastGoodClock: string, kept: boolean}} options */
export function drawTroubleText(options) {
  const { error, wait, lastGoodClock, kept } = options;
  const why = error && /** @type {Failure} */ (error).message ? String(/** @type {Failure} */ (error).message) : String(error);
  const last = lastGoodClock ? "the last good read was at " + lastGoodClock : "no read has been drawn yet";
  return "This view could not be drawn from the latest reads (" + why + "); reading and drawing it again in " + Math.round(wait / 1000) + " s. " +
    (kept ? "What is shown is from before: " + last + "." : "Nothing of it is shown until then: " + last + ".");
}

const FAILURE_WORDS = {
  listener: "A view that follows the run's reads could not draw them",
  draw: "A view could not be drawn as last known",
  release: "A view's release, run as the page left it, failed",
};

/** @param {keyof typeof FAILURE_WORDS} where @param {unknown} error */
export function failureReport(where, error) {
  const name = error && /** @type {Failure} */ (error).name ? String(/** @type {Failure} */ (error).name) : typeof error;
  const message = error && /** @type {Failure} */ (error).message ? String(/** @type {Failure} */ (error).message) : String(error);
  return {
    key: [where, name, message].join("|"),
    text: "TensorQuill page: " + (FAILURE_WORDS[where] || where) + " (" + message + "). The same failure is not reported again.",
  };
}

// Whether the status of a run is still being written. Its server writes it again at least every `refresh_seconds` until the run
// has finished or is given up, so one that has not come for twice as long is old: its server was killed, or came back and has
// not heard of the run. At the first look only a clock tells: the read API's, which then gives an active run's state as
// `unknown`, or the page's own for any other. Once the page has seen a status come, or none for that long, its own wait does,
// so that two clocks that disagree do not call a server gone for longer. `before` is the look before this one; what came after
// a longer gap between the two, as in a tab that was hidden, may have come at any time of it. A gap of up to two of the page's 5 s
// polls is never longer, as a status can be written more often than the page reads. Old `byClock` is what a clock alone says so far:
// it may be wrong, so the run is read on (`readsAgain`) until a status comes or the page has waited as long itself.
/** @param {StatusLook | null | undefined} before
 * @param {StatusClock | null} status
 * @param {number} now
 * @param {string | null} [state]
 * @param {string | null} [detailState]
 * @returns {StatusLook | null} */
export function statusLook(before, status, now, state, detailState) {
  if (unknownFreshness(status)) return { old: true, byClock: true };
  if (!status || status.server_running !== true || status.summary === "finished" || status.abandoned) return null;
  const { written_at_ms: written, refresh_seconds: refresh } = status;
  const wait = 2000 * Number(refresh);
  const active = status.summary === "active";
  const expired = state === "unknown" || (active && detailState === "unknown");
  const look = before && before.written === written ? before : { written, since: now, moved: before != null &&
    ((!active && !expired) || Number(written) > Number(before.written)) && now - Number(before.seen) <= Math.max(wait, 10000) };
  const late = expired || (state !== "active" && now - Number(written) > wait);
  const waited = now - Number(look.since) > wait;
  const byClock = !waited && late && !look.moved;
  return { ...look, seen: now, old: waited || byClock, byClock };
}

// Only the run summary applies the server's expiry to an active status.
/** @param {RunStatus | null} status */
export function needsRunState(status) {
  return status?.summary === "active" && status.server_running === true && Number(status.refresh_seconds) > 0 && validTime(status.written_at_ms);
}

// The state to show of a run whose status is `old`, or whose state the read API could not know by its clock and the page can.
/** @param {string | null | undefined} state @param {RunStatus | null | undefined} status @param {boolean | null} [old] */
export function stateNow(state, status, old) {
  if (old) return isLive(state) ? "unknown" : state;
  return state === "unknown" && status?.summary === "active" ? status.summary : state;
}

const summaries = new Set(["active", "degraded", "stalled", "finished", "capture_stopped", "server_stopped"]);
const incomplete = new Set(["ranks[]", "ranks[].rank", "ranks[].attempt", "ranks[].state", "ranks[].capture_stopped"]);

// A later write can settle which non-live state to display, but the sources
// still need another read. Expiry is the read API's view of an active write.
/** @typedef {{state?: string | null, status_written_ms?: number | null}} Observation */
/**
 * @param {Observation | undefined} source
 * @param {RunStatus | null | undefined} status
 * @param {boolean | null} [old]
 * @param {string[]} [notRead]
 * @param {Observation} [detail]
 */
export function captureReading(source, status, old, notRead = [], detail) {
  const state = source ? source.state : status?.summary;
  const pending = { state: "unknown", retry: true };
  if (!status) return isLive(state) && status === null ? pending : { state, retry: false };
  const observed = status.summary;
  if (!observed || !summaries.has(observed) || notRead.some((key) => incomplete.has(key))) return pending;
  const samples = [source, detail].filter(/** @returns {sample is Observation} */ (sample) => sample?.state != null);
  const matches = samples.every((sample) => sample.state === observed || (sample.state === "unknown" && observed === "active"));
  if (matches) {
    if (isLive(observed) && (unknownFreshness(status) || !status.server_running || status.abandoned ||
      status.ranks?.some((rank) => rank.capture_stopped != null || rank.state === "capture_stopped"))) return pending;
    const expired = samples.some((sample) => sample.state === "unknown");
    return { state: stateNow(expired ? "unknown" : observed, status, old ?? expired), retry: false };
  }
  samples.push({ state: observed, status_written_ms: status.written_at_ms });
  if (samples.some((sample) => !validTime(sample.status_written_ms))) return pending;
  const latest = samples.reduce((a, b) => Number(a.status_written_ms) > Number(b.status_written_ms) ? a : b);
  if (!latest.state || !summaries.has(latest.state) || isLive(latest.state)) return pending;
  if (samples.some((sample) => sample.status_written_ms === latest.status_written_ms && sample.state !== latest.state)) return pending;
  return { state: latest.state, retry: true };
}

// A ranks page and status are independent reads. Keep unmatched status entries
// for ranks outside this page, but never attach another attempt's facts to a row.
/** @param {RanksData} model */
export function rankReading(model) {
  const { status, old, notRead } = model;
  const capture = captureReading(model.source, status, old, notRead);
  /** @type {Map<number, StatusRank>} */
  const byRank = new Map();
  /** @type {Set<number>} */
  const duplicate = new Set();
  for (const entry of status?.ranks || []) {
    if (entry.rank == null) continue;
    if (byRank.has(entry.rank)) duplicate.add(entry.rank);
    byRank.set(entry.rank, entry);
  }
  for (const rank of duplicate) byRank.delete(rank);
  let changed = duplicate.size > 0;
  let world = status?.world_size;
  const ranks = (model.ranks || []).map((row) => {
    const entry = byRank.get(row.rank);
    if (!entry && !isLive(row.state)) return row;
    if (!entry || (isLive(row.state) && !entry.state) || (row.attempt ?? 0) !== (entry.attempt ?? 0)) {
      changed = true;
      // A newly active rank can belong to a restart with a larger world.
      if (isLive(row.state) && leftOut(row.rank, false, status)) world = null;
      // Older statuses can name a rank state without dating it to an
      // attempt. Never transfer a heartbeat, stop or end from such a read.
      if (entry?.state && entry.attempt == null && !entry.capture_stopped && entry.state !== "capture_stopped") {
        byRank.set(row.rank, { rank: row.rank, state: entry.state });
      } else byRank.delete(row.rank);
      return { ...row, state: null };
    }
    if (row.state && entry.state && row.state !== entry.state) changed = true;
    return row;
  });
  const retry = changed || capture.retry;
  return {
    ranks,
    state: changed ? "unknown" : capture.state,
    retry,
    status: changed && status ? { ...status, world_size: world, ranks: [...byRank.values()] } : status,
    conflict: retry && !unwatched(status, old) ? "Current rank states are unconfirmed. Waiting for matching status." : null,
  };
}

/** @param {RanksData} model */
export function rankReadConflict(model) {
  return rankReading(model).conflict;
}

/** @param {Stale | null | undefined} stale @param {number} now @returns {LastKnown} */
export function lastKnown(stale, now) {
  if (!stale) return { stale: false, lead: (text) => text, fact: (text) => text, mark: (mark) => mark, live: (live, pending) => live && !pending };
  const age = typeof stale.lastGood === "number" ? ", " + lastKnownAge(stale.lastGood, now) : "";
  return {
    stale: true,
    info: stale,
    now,
    lead: (text) => (text ? "Last known" + age + ": " + text : text),
    fact: (text) => (text ? text + " (last known" + age + ")" : text),
    mark: (mark) => (mark === "clear" || mark === "live" ? "unknown" : mark),
    live: () => false,
  };
}

/** @param {number} lastGood @param {number} now */
export function lastKnownAge(lastGood, now) {
  return "read " + ago(lastGood, now);
}

/** @param {string} text @param {LastKnown} known */
export function captionLastKnown(text, known) {
  if (!known.stale) return { caption: text, age: "" };
  const info = known.info || {};
  return { caption: "Last known: " + text, age: typeof info.lastGood === "number" ? "Last known, " + lastKnownAge(info.lastGood, known.now) + "." : "" };
}

/** @param {string} text */
export function isLastKnownText(text) {
  return /last known, read/i.test(String(text));
}

/** @param {string} text @param {number} lastGood @param {number} now */
export function retimeLastKnown(text, lastGood, now) {
  return String(text).replace(/(last known, )read (\d+ (s|min|h)|\d+ days) ago/gi, (all, lead) => lead + lastKnownAge(lastGood, now));
}

/** @param {Partial<Stale> & {
 *   state?: string | null, live?: boolean, again?: boolean, listed?: boolean, readMs?: number,
 *   now: number, lastGoodClock?: string, note?: string
 * }} options */
export function freshnessWords(options) {
  const { state, live, again, listed, readMs, now, failing, drawFailed, lastGood, lastGoodClock, note } = options;
  const lead = state ? capital(stateWords(state)) + ", " : "";
  if (failing) {
    const when = typeof lastGood === "number" ? "the last good read was at " + (lastGoodClock || "") + " (" + ago(lastGood, now) + ")" : "no read has succeeded yet";
    const known = state ? "; the run was " + stateWords(state) + " then" : "";
    const lead = drawFailed ? "The latest reads could not be drawn; " :
      options.reportChanged ? "Awaiting a matching report. " : options.overdue ? "Refresh overdue. " : "Refresh failed. ";
    return { dot: false, text: lead + (drawFailed ? when : capital(when)) + known + (note ? "; " + note : "") };
  }
  const next = live || again ? ", read again every 5 s while this tab shows" : listed ? ", listed again every " + LISTING_MS / 1000 + " s while this tab shows" : "";
  const text = (lead ? lead + "read " : "Read ") + ago(readMs, now) + next + (note ? "; " + note : "");
  return { dot: Boolean(live), text };
}
