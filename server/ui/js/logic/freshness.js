import { ago, capital } from "./words.js";
import { isLive, stateWords, unknownFreshness, validTime } from "./ranks.js";

// How long the runs list waits before it lists the runs again while none of them is read on.
export const LISTING_MS = 30000;

export function retryDelay(failures, poll) {
  return Math.min(30000, poll * Math.pow(2, Math.max(0, failures - 1)));
}

// When a read of one part of a view is made again after it failed; never when the server refused the read itself (a 4xx, as for
// a column that no part of the rank has), since it refuses the same read each time.
export function partRetryDelay(error, failures, poll) {
  return error.status >= 400 && error.status < 500 ? null : retryDelay(failures, poll);
}

export function troubleText(options) {
  const { path, status, wait, lastGoodClock } = options;
  const what = status ? "Read failed (" + (path || "server") + " answered " + status + ")" :
    "The server did not answer" + (path ? " (" + path + ")" : "");
  const last = lastGoodClock ? "Last successful read at " + lastGoodClock : "No read has succeeded yet";
  return what + ", trying again in " + Math.round(wait / 1000) + " s. " + last + ".";
}

// What the button for more of a list says once a read of them failed: it can be pressed again.
export function moreFailedText(what, error) {
  return "Reading more " + what + " failed (" + (error.path || "the read") + (error.status ? " answered " + error.status : " had no answer") + "). Try again";
}

export function drawTroubleText(options) {
  const { error, wait, lastGoodClock, kept } = options;
  const why = error && error.message ? String(error.message) : String(error);
  const last = lastGoodClock ? "the last good read was at " + lastGoodClock : "no read has been drawn yet";
  return "This view could not be drawn from the latest reads (" + why + "); reading and drawing it again in " + Math.round(wait / 1000) + " s. " +
    (kept ? "What is shown is from before: " + last + "." : "Nothing of it is shown until then: " + last + ".");
}

const FAILURE_WORDS = {
  listener: "A view that follows the run's reads could not draw them",
  draw: "A view could not be drawn as last known",
  release: "A view's release, run as the page left it, failed",
};

export function failureReport(where, error) {
  const name = error && error.name ? String(error.name) : typeof error;
  const message = error && error.message ? String(error.message) : String(error);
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
export function statusLook(before, status, now, state) {
  if (unknownFreshness(status)) return { old: true, byClock: true };
  if (!status || status.server_running !== true || status.summary === "finished" || status.abandoned) return null;
  const { written_at_ms: written, refresh_seconds: refresh } = status;
  const wait = 2000 * refresh;
  const look = before && before.written === written ? before : { written, since: now, moved: Boolean(before) && now - before.seen <= Math.max(wait, 10000) };
  const late = state === "unknown" || (state !== "active" && now - written > wait);
  const waited = now - look.since > wait;
  const byClock = !waited && late && !look.moved;
  return { ...look, seen: now, old: waited || byClock, byClock };
}

// Only the run summary applies the server's expiry to an active status.
export function needsRunState(status) {
  return status?.summary === "active" && status.server_running === true && status.refresh_seconds > 0 && validTime(status.written_at_ms);
}

// The state to show of a run whose status is `old`, or whose state the read API could not know by its clock and the page can.
export function stateNow(state, status, old) {
  if (old) return isLive(state) ? "unknown" : state;
  return state === "unknown" && status ? status.summary : state;
}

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

export function lastKnownAge(lastGood, now) {
  return "read " + ago(lastGood, now);
}

export function captionLastKnown(text, known) {
  if (!known.stale) return { caption: text, age: "" };
  const info = known.info || {};
  return { caption: "Last known: " + text, age: typeof info.lastGood === "number" ? "Last known, " + lastKnownAge(info.lastGood, known.now) + "." : "" };
}

export function isLastKnownText(text) {
  return /last known, read/i.test(String(text));
}

export function retimeLastKnown(text, lastGood, now) {
  return String(text).replace(/(last known, )read (\d+ (s|min|h)|\d+ days) ago/gi, (all, lead) => lead + lastKnownAge(lastGood, now));
}

export function freshnessWords(options) {
  const { state, live, again, listed, readMs, now, failing, drawFailed, lastGood, lastGoodClock, note } = options;
  const lead = state ? capital(stateWords(state)) + ", " : "";
  if (failing) {
    const when = typeof lastGood === "number" ? "the last good read was at " + (lastGoodClock || "") + " (" + ago(lastGood, now) + ")" : "no read has succeeded yet";
    const known = state ? "; the run was " + stateWords(state) + " then" : "";
    const lead = drawFailed ? "The latest reads could not be drawn; " : "Refresh failed. ";
    return { dot: false, text: lead + (drawFailed ? when : capital(when)) + known + (note ? "; " + note : "") };
  }
  const next = live || again ? ", read again every 5 s while this tab shows" : listed ? ", listed again every " + LISTING_MS / 1000 + " s while this tab shows" : "";
  const text = (lead ? lead + "read " : "Read ") + ago(readMs, now) + next + (note ? "; " + note : "");
  return { dot: Boolean(live), text };
}
