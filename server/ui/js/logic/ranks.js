import { capital, formatStep, joinWords, plural, rankList, utcText } from "./words.js";

export const LIVE_STATES = ["active", "starting", "paused"];
const ATTENTION_STATES = ["silent", "unresponsive", "reconnecting", "lost", "capture_stopped"];

export const STATE_WORDS = {
  active: "live",
  starting: "starting",
  paused: "paused",
  silent: "silent",
  unresponsive: "unresponsive",
  reconnecting: "reconnecting",
  lost: "lost",
  finished: "finished",
  capture_stopped: "capture stopped",
  abandoned: "abandoned",
};

export function stateWords(state) {
  if (typeof state !== "string" || !state) return "unknown";
  return STATE_WORDS[state] || state.replace(/_/g, " ");
}

export function isLive(state) {
  return LIVE_STATES.includes(state) || ["silent", "unresponsive", "reconnecting"].includes(state);
}

// Whether an open page reads a run again. A run with no state has no status yet, and one degraded or stalled can still train
// on while a rank of it is live, or is lost and the server has not given the run up: the sender of a lost rank tries again
// without end, and a new step recovers the rank. So it can when its server was killed (the state is not known) or stopped, once
// a server is back. A status that names another state was read as the run changed. `byClock` is `statusLook`'s.
export function readsAgain(state, status, byClock) {
  if (byClock || !state || isLive(state)) return true;
  if (!["degraded", "stalled", "unknown", "server_stopped"].includes(state)) return false;
  return !status || status.summary !== state || (status.ranks || []).some((rank) => isLive(rank.state) || (rank.state === "lost" && !status.abandoned));
}

// Whether a status is of the past: its server no longer writes it (`old`, from `statusLook`) or says in it that it has stopped.
// What it says of the ranks was so then, and nobody has watched them since.
export function unwatched(status, old) {
  return Boolean(old) || Boolean(status && status.summary === "server_stopped");
}

export function validTime(ms) {
  return Number.isFinite(ms) && Number.isFinite(new Date(ms).getTime());
}

export function unknownFreshness(status) {
  return status && status.summary !== "finished" && status.summary !== "server_stopped" && !status.abandoned &&
    (typeof status.server_running !== "boolean" || !validTime(status.written_at_ms) || !Number.isFinite(status.refresh_seconds) || !(status.refresh_seconds > 0));
}

export function unwatchedLine(status, old) {
  if (old && unknownFreshness(status)) return "The freshness of this run's status is unknown.";
  if (!unwatched(status, old)) return null;
  const at = new Date(typeof status.written_at_ms === "number" ? status.written_at_ms : NaN);
  const written = Number.isNaN(at.getTime()) ? "" : "last written " + utcText(at.getTime());
  return (old ? "The server no longer writes this run's status" + (written && ", " + written)
    : "The server that watched this run has stopped" + (written && ", its status " + written)) + ": nothing is watching the run for stalls.";
}

export function atLastStatus(status, old, text) {
  return unwatched(status, old) ? "At the server's last status: " + lowerFirst(text) : text;
}

export function rankStateText(state, notes, past) {
  return capital(stateWords(state)) + (past && state !== "finished" ? " at the last status" : "") + (notes.length ? ", " + notes.join(", ") : "");
}

export function rankMark(state, past) {
  if (LIVE_STATES.includes(state)) return past ? "unknown" : "live";
  if (state === "finished") return "clear";
  if (state === "lost") return "invariant";
  if (["silent", "unresponsive", "reconnecting"].includes(state)) return "anomaly";
  if (state === "capture_stopped") return "not_checked";
  return "unknown";
}

// Whether a rank that the store holds is none of the run's newest job. The server judges a job started again with fewer ranks by its own
// world size, and leaves the ranks of the larger one before it out of the status; a rank past that size that it does judge it names.
export function leftOut(rank, named, status) {
  return !named && typeof status?.world_size === "number" && rank >= status.world_size;
}

export function heardAt(watched, status) {
  const ages = [watched?.seconds_since_progress, watched?.heartbeat_age_seconds].filter((age) => Number.isFinite(age) && age >= 0);
  if (!ages.length || !validTime(status?.written_at_ms)) return null;
  const heard = status.written_at_ms - Math.min(...ages) * 1000;
  return validTime(heard) ? heard : null;
}

// An attempt as the ranks view gives it: a start time in ms (past 1e11) by the time it started, in UTC, a small number as
// itself, none as "unknown"; in a sentence, "attempt N" or "the attempt started YYYY-MM-DD HH:MM:SS UTC"; as the title of the
// ranks view's cell, "Attempt N" or "The attempt started" and its time, and none for no attempt.
export function attemptText(attempt) {
  if (!Number.isSafeInteger(attempt)) return "unknown";
  return attempt > 1e11 && validTime(attempt) ? "started " + utcText(attempt) : String(attempt);
}

export function attemptWords(attempt) {
  return (typeof attempt === "number" && attempt > 1e11 && validTime(attempt) ? "the attempt " : "attempt ") + attemptText(attempt);
}

export function attemptTitle(attempt) {
  if (!Number.isSafeInteger(attempt)) return null;
  return attempt > 1e11 && validTime(attempt) ? "The attempt started " + utcText(attempt) : "Attempt " + attempt;
}

export function rankCount(ranks, summary) {
  return ranks.length + (summary.ranks_omitted || 0);
}

export function rankNotes(watched, rank, status) {
  if (leftOut(rank, Boolean(watched), status)) return ["not of the run's newest job"];
  const notes = [];
  if (watched && watched.liveness === "not_checked") notes.push("liveness not checked");
  if (watched && watched.ended && watched.ended.state && watched.ended.state !== "closed") notes.push(String(watched.ended.state).replace(/_/g, " "));
  if (watched && raised(watched)) notes.push(raisedWords([watched]));
  return notes;
}

function raised(rank) {
  return Boolean(rank.ended) && rank.ended.state === "closed" && rank.ended.outcome === "raised";
}

function raisedWords(ranks) {
  const names = [...new Set(ranks.map((rank) => rank.ended.exception).filter(Boolean).map(String))].sort();
  return "closed by an exception" + (names.length ? " (" + names.slice(0, 3).join(", ") + (names.length > 3 ? " and " + plural(names.length - 3, "more", "more") : "") + ")" : "");
}

// Such a run reads finished, as one whose sessions closed by themselves: how it ended is said beside that.
export function captureOutcome(state, status) {
  return { ended: state === "finished", raised: Boolean(status?.ranks?.some(raised)) };
}

export function raisedLines(status) {
  const ranks = (status && Array.isArray(status.ranks) ? status.ranks : []).filter(raised);
  if (!ranks.length) return [];
  return ["The " + (ranks.length === 1 ? "session" : "sessions") + " of " + rankList(ranks.map((rank) => rank.rank)) + (ranks.length === 1 ? " was " : " were ") + raisedWords(ranks) + "."];
}

// What the server counts in the ranks' entries of what it got and did not store: a count only, from which no state follows.
const NOT_STORED = [
  ["lines_skipped", "skipped and did not store", ["line of the records", "lines of the records"], () => "not a JSON object, or of another run."],
  ["lines_left_out", "left out and did not store", ["line of the records", "lines of the records"],
    () => "a rank, attempt or step it cannot store, another rank than the file's, a line too long, or content that ingest refused."],
  ["rows_not_newer", "received and did not store", ["row", "rows"], (held, count) => {
    const late = counted(held, "late_steps_confirmed");
    return "the step was not above one already kept for the attempt. A row sent again is counted again, so " + formatStep(count) +
      " is not a number of steps lost" + (late ? ", but at least " + plural(late, "step", "steps") + " came late and " + (late === 1 ? "is" : "are") + " not in the store." : ".");
  }],
  ["dropped_rows", "received and did not store at most", ["row", "rows"], (held) => {
    const keys = keysOf(held, "dropped_row_keys").map((key) => (key === "unsupported_schema_version" ? "an unsupported schema version" : "a null " + key));
    return (keys.join(", ") || "a null key") + ". A row sent again is counted again.";
  }],
  ["refused_batches", "refused and did not store", ["batch of rows", "batches of rows"], (held) => {
    const keys = keysOf(held, "refused_batch_keys");
    return "a key column is missing or of another type" + (keys.length ? " (" + keys.join(", ") + ")" : "") + ".";
  }],
  ["scalars_not_newer", "received and did not store", ["scalar-only record", "scalar-only records"], (held, count) =>
    "the seq was not above one already kept for the attempt. A record sent again is counted again, so " + formatStep(count) + " is not a number of records lost."],
];

function counted(ranks, key) {
  return ranks.reduce((total, rank) => total + (typeof rank[key] === "number" && rank[key] > 0 ? rank[key] : 0), 0);
}

function keysOf(ranks, key) {
  return [...new Set(ranks.flatMap((rank) => Object.keys(rank[key] || {})))].sort();
}

export function notStoredLines(status) {
  const ranks = status && Array.isArray(status.ranks) ? status.ranks : [];
  return NOT_STORED.flatMap(([key, verb, [one, many], why]) => {
    const held = ranks.filter((rank) => counted([rank], key));
    const count = counted(held, key);
    return count ? ["The server " + verb + " " + plural(count, one, many) + " of " + rankList(held.map((rank) => rank.rank)) + ": " + why(held, count)] : [];
  });
}

export function hostAliases(ranks) {
  const aliases = new Map();
  for (const { host } of ranks) {
    if (typeof host === "string" && host && !aliases.has(host)) aliases.set(host, "Host " + (aliases.size + 1));
  }
  return aliases;
}

export function rankColumns(ranks) {
  const hosts = (ranks || []).some((rank) => rank && typeof rank.host === "string" && rank.host);
  return ["Rank", "State", "Last step", "Attempt", ...(hosts ? ["Host"] : []), "Last heard"];
}

// As the server counts them (`is_stopped` in watchdog/run_state.rs): a reconnecting rank has a severity only when it was stopped
// before its stream dropped.
function isStopped(rank) {
  return ["lost", "silent", "unresponsive"].includes(rank.state) || (rank.state === "reconnecting" && ["warning", "critical"].includes(rank.severity));
}

function stoppedWords(ranks) {
  const troubled = ranks.filter(isStopped);
  const named = troubled.slice(0, 3).map((rank) => {
    const at = typeof rank.last_step === "number" ? " at step " + formatStep(rank.last_step) : "";
    const held = rank.state === "reconnecting" && rank.stopped_as;
    const verb = rank.state === "lost" ? " was lost" : held ? " was " + stateWords(held) : " is " + stateWords(rank.state);
    return "rank " + rank.rank + verb + at + (held ? " and is reconnecting" : "");
  });
  if (troubled.length > 3) named.push(plural(troubled.length - 3, "more", "more"));
  return named;
}

// The ranks that the server expects and has not seen, as a status and its incidents name them: the lowest listed, the others
// counted. `seen` are ranks known otherwise, as those the store lists.
export function neverConnected(source, seen) {
  const known = new Set((seen || []).map((rank) => rank.rank));
  const listed = (source && Array.isArray(source.missing_ranks) ? source.missing_ranks : []).filter((rank) => typeof rank === "number" && !known.has(rank));
  const omitted = source && typeof source.missing_ranks_omitted === "number" ? source.missing_ranks_omitted : 0;
  const count = listed.length + omitted;
  return { count, words: count ? (listed.length ? rankList(listed, omitted) : plural(omitted, "more rank", "more ranks")) + " never connected" : "" };
}

function countWords(ranks, missing) {
  const total = ranks.length + missing;
  const live = ranks.filter((rank) => LIVE_STATES.includes(rank.state)).length;
  const finished = ranks.filter((rank) => rank.state === "finished").length;
  const parts = [];
  if (finished === total) parts.push(total === 1 ? "Its one rank finished" : "All " + formatStep(total) + " ranks finished");
  else if (live === total) parts.push(total === 1 ? "Its one rank is live" : "All " + formatStep(total) + " ranks are live");
  else {
    if (live > 0) parts.push(formatStep(live) + " of " + plural(total, "rank", "ranks") + (live === 1 ? " is live" : " are live"));
    if (finished > 0) parts.push(live > 0 ? formatStep(finished) + " finished" : formatStep(finished) + " of " + plural(total, "rank", "ranks") + " finished");
  }
  return parts.join(", ");
}

export function livenessLead(status, ranks, old) {
  const incidents = status && Array.isArray(status.incidents) ? status.incidents : [];
  const stall = incidents.find((incident) => incident && incident.kind === "job_stalled");
  const stalled = Boolean(stall) || (status && status.summary === "stalled");
  const named = stoppedWords(ranks || []);
  if (!stalled && !named.length) return null;
  const steps = (ranks || []).map((rank) => rank.last_step).filter((step) => typeof step === "number");
  const step = stall && typeof stall.step === "number" ? stall.step : steps.length ? Math.max(...steps) : null;
  const missing = neverConnected(status, ranks);
  const body = [joinWords(named), countWords(ranks || [], missing.count), missing.words].filter(Boolean).join("; ");
  if (!stalled) return atLastStatus(status, old, capital(body) + ".");
  return atLastStatus(status, old, "Stalled" + (step === null ? "" : " at step " + formatStep(step)) + (body ? ": " + lowerFirst(body) : "") + ".");
}

function lowerFirst(text) {
  return /^(All|Its) /.test(text) ? text.charAt(0).toLowerCase() + text.slice(1) : text;
}

// Whether a rank entry of a status names its rank. One whose `rank` is absent (`readStatus` keeps it) stands for no rank.
function namesRank(entry) {
  return Boolean(entry) && typeof entry.rank === "number";
}

export function knownRanks(listed, status) {
  const watched = new Map((status && Array.isArray(status.ranks) ? status.ranks : []).filter(namesRank).map((rank) => [rank.rank, rank]));
  const ranks = listed.filter((rank) => !leftOut(rank.rank, watched.has(rank.rank), status))
    .map((rank) => Object.assign({}, rank, { state: (watched.get(rank.rank) || rank).state }));
  for (const rank of listed) watched.delete(rank.rank);
  return [...ranks, ...watched.values()];
}

// The names of a status not read (`readStatus`) by which the run's ranks cannot all be counted: a rank entry or its rank, and the
// ranks the status counts beside its entries.
const COUNT_NOT_READ = ["missing_ranks", "missing_ranks_omitted", "ranks[]", "ranks[].rank", "world_size"];

// `notRead`, the names of the run's status not read: when one of them leaves the ranks uncounted, or a rank entry names no rank,
// the sentence speaks for the ranks listed alone.
export function ranksHeadline(listed, status, more, notRead) {
  const ranks = knownRanks(listed, status);
  const uncounted = (notRead || []).some((name) => COUNT_NOT_READ.includes(name)) ||
    (status && Array.isArray(status.ranks) ? status.ranks : []).some((entry) => !namesRank(entry));
  return ranksSentence(ranks, more && ranks.length === listed.length, neverConnected(status, ranks), uncounted);
}

export function ranksSentence(ranks, more, missing = { count: 0, words: "" }, uncounted = false) {
  if (ranks.length === 0) return "No rank of this run has been seen yet.";
  const listedOnly = more || uncounted;
  const total = ranks.length + (listedOnly ? 0 : missing.count);
  const counted = listedOnly ? "the " + plural(total, "rank", "ranks") + " listed" : plural(total, "rank", "ranks");
  const all = listedOnly ? "All of " + counted : total === 1 ? "Its one rank" : "All " + counted;
  const count = (states) => ranks.filter((rank) => states.includes(rank.state)).length;
  const live = count(LIVE_STATES);
  const finished = count(["finished"]);
  const parts = [];
  if (finished === total) parts.push(all + " finished");
  else if (live === total) parts.push(all + (total === 1 ? " is live" : " are live"));
  else {
    if (live > 0) parts.push(formatStep(live) + " of " + counted + (live === 1 ? " is live" : " are live"));
    if (finished > 0) parts.push((live > 0 ? "" : formatStep(finished) + " of " + counted + " ") +
      (live > 0 ? formatStep(finished) + " finished" : "finished"));
  }
  const troubled = ranks.filter((rank) => ATTENTION_STATES.includes(rank.state));
  const named = troubled.slice(0, 3).map((rank) => {
    const at = typeof rank.last_step === "number" ? " at step " + formatStep(rank.last_step) : "";
    const verb = rank.state === "lost" ? " was lost" : rank.state === "capture_stopped" ? "'s capture stopped" : " is " + stateWords(rank.state);
    return "rank " + rank.rank + verb + at;
  });
  if (troubled.length > 3) named.push(plural(troubled.length - 3, "more", "more"));
  const others = ranks.length - live - finished - troubled.length;
  if (others > 0 && parts.length === 0 && named.length === 0) parts.push(plural(others, "rank is", "ranks are") + " in no state the server names");
  if (missing.words) named.push(missing.words);
  let sentence = parts.join(", ");
  if (named.length) sentence = sentence ? sentence + "; " + joinWords(named) : capital(joinWords(named));
  return sentence + (more ? "; the run holds more ranks." : ".");
}
