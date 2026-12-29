/** @import { RunStatus } from "../../../types/api.js" */
/** @import { Stale } from "../../../types/app.js" */
/** @import { GuidanceFields, Incident, JoinedRank } from "../../../types/evidence.js" */

// The guidance a judge's report stores with an incident, laid out for the incident page: its nine parts in the order
// the guidance gives them, each a heading and lines of text, or one sentence that says why none is shown. Every line is
// the stored text, or a stored value under the label the command's `--guidance` gives it; the page makes no guidance of
// its own, and a value the guidance does not give reads as not known, never as another step's, attempt's or rank's.
// A part longer than GUIDANCE_SHOWN lines shows that many, and the rest under a fold, no line left out; the parts that
// limit what may be concluded (coverage limits, what cannot be concluded, incomplete evidence) are never folded.
// The guidance is shown only when every element the page reads is of the type the judge writes, at every depth:
// otherwise none of it is, so that a guidance cut or bent by another writer never reads as whole. A key the page does
// not read is left alone.
// A character that is not printable (a control character, a mark that turns the reading direction) is given as its
// escape, as the judge already gives it in what it stores; text that is already printable is shown as stored.

import { capital, formatStep, moreText, plural, rankList } from "./words.js";
import { lastKnown } from "./freshness.js";
import { LIVENESS_KINDS } from "./incidents.js";
import { atLastStatus, attemptWords, heardAt, neverConnected, rankStateText, unknownFreshness, unwatched, validTime } from "./ranks.js";
import { PARTS_CHANGED, partsChanged, READS_PENDING, reportMatchesAttempt } from "./reports.js";

export const GUIDANCE_HEADINGS = ["Observed", "Supporting measurements", "Location and batch", "Timing", "Coverage limits",
  "Possible explanations", "Next check", "Cannot conclude", "Incomplete evidence"];

export const GUIDANCE_NONE = "No guidance is stored with this incident. The judge stores none for some kinds of incident; " +
  "for the others it was cut to fit the server's size limit, or none could be made.";
export const GUIDANCE_UNREAD = "The guidance stored with this incident is not in the form this page reads (guidance version 1), so it is not shown.";

export const GUIDANCE_SHOWN = 40;
const WHOLE = ["Coverage limits", "Cannot conclude", "Incomplete evidence"];

/** @type {Record<string, string>} */
const ESCAPES = { "\t": "\\t", "\n": "\\n", "\r": "\\r" };

/** @param {unknown} value */
export function visibleText(value) {
  return String(value).replace(/(?! )[\p{C}\p{Z}]/gu, (c) => {
    if (ESCAPES[c]) return ESCAPES[c];
    const code = /** @type {number} */ (c.codePointAt(0));
    const hex = code.toString(16).padStart(code < 0x100 ? 2 : code < 0x10000 ? 4 : 8, "0");
    return (code < 0x100 ? "\\x" : code < 0x10000 ? "\\u" : "\\U") + hex;
  });
}

/** @param {unknown} value */
function shown(value) {
  return visibleText(typeof value === "string" ? value : JSON.stringify(value) ?? "null");
}

/** @param {unknown} value @returns {value is Record<string, unknown>} */
const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
/** @template T @param {T[] | undefined} value @returns {T[]} */
const list = (value) => (Array.isArray(value) ? value : []);
/** @param {unknown} n @returns {n is number} */
const known = (n) => Number.isSafeInteger(n);

// The types the judge writes, for every element the page reads: "text", "step" (a whole number) and "list" (any list),
// with "?" for one that may be null, a list of one type as [type], and an object as the types of its keys. A fact, a
// hypothesis and an entry of next_check.inspect may be anything: one that is not as the judge writes it is shown as JSON.
const SHAPE = /** @type {const} */ ({
  guidance_version: 1,
  observed: { summary: "text", facts: ["any"] },
  supporting_measurements: [{ name: "text", status: "text", step: "step?", note: "text?" }],
  location: {
    scope: "text", rank: "step?", ranks: ["step"], attempt: "step?", step: "step?", entities: "object",
    microbatch: { status: "text", batch_hash: "text?", microbatches: "step?", train_batches: "step?", step_skipped: "flag?",
      references: "list", incomplete_reasons: ["text"] },
  },
  timing: { first_affected_step: "step?", detected_at_step: "step?", through_step: "step?", lag_kind: "text", lag_basis: "text?", interval_note: "text?" },
  coverage_limits: {
    proven_tier: "text", kind_check_state: "text", report_freshness: "text", scope_limit: "text?", sampling_cadence_note: "text?",
    missing_ranks: ["step"], stopped_ranks: ["step"],
    not_checked_reasons: [{ check: "text", reason: "text", records: "step?", first_step: "step?", parameters: ["text"], ranks: ["step"] }],
  },
  hypotheses: { disclaimer: "text", items: ["any"] },
  next_check: { action: "text", inspect: ["any"], what_it_separates: "text" },
  cannot_conclude: ["text"],
  incomplete_evidence_notes: ["text"],
});

const CO_OCCURRING = /** @type {const} */ ({ rank: "step", attempt: "step?", step: "step", batch_comparison: "text",
  members: [{ kind: "text", category: "text?", class: "text", microbatch_status: "text" }] });

/** @typedef {GuidanceFields<typeof SHAPE>} Fields */
/** @typedef {Fields["supporting_measurements"][number] & {value?: unknown}} Measurement */
/** @typedef {Omit<Fields, "supporting_measurements"> & {supporting_measurements: Measurement[]}} Guidance */

/** @param {unknown} value @param {unknown} shape @returns {boolean} */
function fits(value, shape) {
  if (Array.isArray(shape)) return Array.isArray(value) && value.every((item) => fits(item, shape[0]));
  if (isObject(shape)) return isObject(value) && Object.entries(shape).every(([key, inner]) => fits(value[key], inner));
  if (typeof shape !== "string") return value === shape;
  if (shape.endsWith("?") && value === null) return true;
  const type = shape.replace("?", "");
  return type === "any" || (type === "text" && typeof value === "string") || (type === "step" && known(value)) ||
    (type === "flag" && typeof value === "boolean") || (type === "list" && Array.isArray(value)) || (type === "object" && isObject(value));
}

/** @param {unknown} g @returns {g is Guidance} */
function readable(g) {
  return fits(g, SHAPE) && /** @type {Guidance} */ (g).supporting_measurements.every((entry) => entry.name !== "co_occurring_at_step" || fits(entry.value, CO_OCCURRING));
}

/** @param {string} heading @param {string[]} lines */
function folded(heading, lines) {
  const summary = moreText(lines.length, GUIDANCE_SHOWN, "more line", "more lines");
  return { heading, lines: lines.slice(0, GUIDANCE_SHOWN), more: summary ? { summary, lines: lines.slice(GUIDANCE_SHOWN) } : null };
}

/** @param {Guidance["location"]} place */
function where(place) {
  const ranks = list(place.ranks).filter(known);
  const who = known(place.rank) ? "rank " + place.rank : ranks.length ? "ranks " + ranks.join(", ") : "no rank named";
  const attempt = known(place.attempt) ? "attempt " + place.attempt : "no attempt named";
  const step = known(place.step) ? "step " + formatStep(place.step) : "no step named";
  return [who, attempt, step];
}

/** @param {Guidance["supporting_measurements"][number]} entry */
function measurement(entry) {
  if (!isObject(entry)) return shown(entry);
  const at = known(entry.step) ? " at step " + formatStep(entry.step) : "";
  const value = entry.value;
  if (entry.name === "co_occurring_at_step" && isObject(value)) {
    const members = list(/** @type {GuidanceFields<typeof CO_OCCURRING>} */ (value).members).map((m) => shown(m?.kind) + (m?.category ? " " + shown(m.category) : "") +
      " (" + shown(m?.class) + ", batch " + shown(m?.microbatch_status) + ")").join("; ");
    const attempt = known(value.attempt) ? "attempt " + value.attempt : "no attempt shared by every member";
    return shown(entry.name) + " (" + shown(entry.status) + ")" + at + ": rank " + shown(value.rank) + ", " + attempt +
      ", step " + (known(value.step) ? formatStep(value.step) : "not known") + "; also recorded on this update: " + members + ". " + shown(entry.note);
  }
  return shown(entry.name) + " (" + shown(entry.status) + ")" + at + (value !== null && value !== undefined ? ": " + shown(value) : "") +
    (entry.note ? ". " + shown(entry.note) : "");
}

/** @param {Guidance} g */
function location(g) {
  const place = g.location;
  const batch = place.microbatch;
  const lines = ["Scope " + shown(place.scope) + "; " + where(place).join("; ")];
  if (batch.status !== "not_applicable") {
    const noted = known(batch.microbatches) && known(batch.train_batches) ? "; " + batch.train_batches + " of " + batch.microbatches + " microbatches noted" : "";
    lines.push("Batch: " + shown(batch.status) + (batch.batch_hash ? "; hash " + shown(batch.batch_hash) : "") + noted +
      (batch.step_skipped ? "; update skipped" : "") +
      (list(batch.incomplete_reasons).length ? "; incomplete (" + list(batch.incomplete_reasons).map(shown).join(", ") + ")" : ""));
    if (list(batch.references).length) lines.push("References: " + shown(batch.references));
  }
  const named = Object.entries(isObject(place.entities) ? place.entities : {}).filter(([, found]) => found && (!Array.isArray(found) || found.length));
  if (named.length) lines.push("Entities: " + named.map(([name, found]) => shown(name) + " " + shown(found)).join("; "));
  return lines;
}

/** @param {Guidance["timing"]} t */
function timing(t) {
  const steps = [known(t.first_affected_step) ? "first affected step " + formatStep(t.first_affected_step) : "first affected step not known",
    known(t.detected_at_step) ? "detected at step " + formatStep(t.detected_at_step) : "detection step not known"];
  if (known(t.through_step)) steps.push("through step " + formatStep(t.through_step));
  steps.push("lag " + shown(t.lag_kind));
  return [steps.join("; "), ...[t.lag_basis, t.interval_note].filter((w) => typeof w === "string" && w).map(shown)];
}

/** @param {Guidance["coverage_limits"]} c */
function limits(c) {
  const lines = ["Proven tier " + shown(c.proven_tier) + "; kind check " + shown(c.kind_check_state) + "; report " + shown(c.report_freshness)];
  for (const words of [c.scope_limit, c.sampling_cadence_note]) if (typeof words === "string" && words) lines.push(shown(words));
  for (const r of list(c.not_checked_reasons)) {
    if (!isObject(r)) continue;
    const on = list(r.ranks).length ? " on rank(s) " + list(r.ranks).map(shown).join(", ") : "";
    lines.push("Not checked" + on + " (" + shown(r.check) + "): " + shown(r.reason) + (known(r.records) ? "; " + r.records + " record(s)" : "") +
      (known(r.first_step) ? "; from step " + formatStep(r.first_step) : "") + (list(r.parameters).length ? "; parameters " + shown(r.parameters) : ""));
  }
  if (list(c.missing_ranks).length) lines.push("Missing ranks: " + list(c.missing_ranks).map(shown).join(", "));
  if (list(c.stopped_ranks).length) lines.push("Stopped ranks: " + list(c.stopped_ranks).map(shown).join(", "));
  return lines;
}

// What the incident page shows of an incident's stored guidance: `{ sentence }` where none is shown, else `{ parts }`,
// each `{ heading, lines, more }` in the order of GUIDANCE_HEADINGS, `more` being `{ summary, lines }` or null.
/** @param {Incident} incident */
export function guidanceView(incident) {
  const g = incident?.guidance;
  if (g === undefined || g === null) return { sentence: GUIDANCE_NONE, parts: [] };
  if (!readable(g)) return { sentence: GUIDANCE_UNREAD, parts: [] };
  const check = g.next_check;
  const bodies = [
    [shown(g.observed.summary), ...g.observed.facts.map((f) => (isObject(f) ? shown(f.label) + ": " + (f.value == null ? "unavailable" : shown(f.value)) + " [" + shown(f.source_field) + "]" : shown(f)))],
    g.supporting_measurements.length ? g.supporting_measurements.map(measurement) : ["none"],
    location(g),
    timing(g.timing),
    limits(g.coverage_limits),
    [shown(g.hypotheses.disclaimer), ...g.hypotheses.items.map((item) => shown(isObject(item) ? item.statement : item))],
    [shown(check.action), ...(Array.isArray(check.inspect) ? ["Inspect: " + check.inspect.map(shown).join("; ")] : []),
      ...(typeof check.what_it_separates === "string" ? ["Separates: " + shown(check.what_it_separates)] : [])],
    g.cannot_conclude.map(shown),
    g.incomplete_evidence_notes.length ? g.incomplete_evidence_notes.map(shown) : ["nothing noted"],
  ];
  return { sentence: null, parts: GUIDANCE_HEADINGS.map((heading, i) => (WHOLE.includes(heading) ? { heading, lines: bodies[i], more: null } : folded(heading, bodies[i]))) };
}

// What the server's status and the run's summary, as last read, give now of the ranks an incident rests on, for the part
// the incident page draws beside the stored guidance (whose coverage was true when its report was stored). Dated by the
// status's own `written_at_ms`, the server's clock, never by the page's; each line said as last known when the view's
// latest read failed (`stale`). A rank's report is current by the server's rule (`hasCurrentReport`): of the attempt the
// status names, its capture not stopped, reaching the rank's stored step; anything else is said for what it is, and a rank
// the reads do not give is unavailable, never what an earlier read or the stored guidance said of it. With a status the page
// calls stopped (`old`, or a server that stopped), every fact of it is said as of the server's last status, in the ranks
// view's words (`rankStateText`, `atLastStatus`), and nothing is said of now; after a failed read nothing says "now" either.
/**
 * @param {{incident: Incident, ranks: JoinedRank[], status: RunStatus | null, omitted?: number, old: boolean, stale?: Stale | null, now?: number}} options
 */
export function coverageNow(options) {
  const { incident, ranks, status, omitted, old, stale, now } = options;
  const known = lastKnown(stale, typeof now === "number" ? now : Date.now());
  const lines = [];
  const written = status && validTime(status.written_at_ms) ? serverTime(status.written_at_ms) : null;
  if (!status) lines.push("No status of the run is written, so no report can be called current.");
  else if (old && unknownFreshness(status)) lines.push("The freshness of this run's status is unknown.");
  else if (old) lines.push("The server's status stopped coming: it was last written at " + (written || "a time it does not give") + ", and what follows is as of then.");
  else lines.push(written ? "As the server's status written at " + written + " gives it:" : "As the server's status gives it (it gives no time it was written):");
  const listed = Array.isArray(ranks) ? ranks : [];
  const past = Boolean(status) && unwatched(status, old);
  const nowWord = past || stale ? "" : " now";
  for (const number of incidentRanks(incident)) {
    const rank = listed.find((item) => item && item.rank === number);
    lines.push(LIVENESS_KINDS.includes(incident.kind) ? livenessNow(number, rank, status, past) : rankNow(number, rank, status, past, nowWord));
    const entry = rank && rank.entry;
    const attempt = entry && typeof entry.attempt === "number" ? entry.attempt : null;
    if (Number.isSafeInteger(incident.attempt) && attempt !== null && attempt !== incident.attempt) {
      lines.push("This incident was found in " + attemptWords(incident.attempt) + ". It stays as it was found.");
    }
  }
  const stopped = listed.filter((rank) => rank && rank.entry && rank.entry.capture_stopped != null).map((rank) => rank.rank);
  if (stopped.length) lines.push(atLastStatus(status, old, "Capture stopped on " + rankList(stopped) + "."));
  const never = neverConnected(status, listed);
  if (never.count) lines.push(atLastStatus(status, old, capital(never.words) + "."));
  if (omitted !== undefined && omitted > 0) lines.push(plural(omitted, "rank", "ranks") + " of the run " + (omitted === 1 ? "is" : "are") + " not read here.");
  const heading = past ? "Coverage at the server's last status" : stale ? "Coverage as last read" : "Coverage now";
  return { heading, lines: lines.map((line) => known.lead(line)) };
}

/** @param {number} ms */
function serverTime(ms) {
  const iso = new Date(ms).toISOString();
  return iso.slice(0, 10) + " " + iso.slice(11, 19) + " UTC";
}

// The ranks an incident names: its own rank, else those it lists, as numbers or as `{ rank }` (a stall or a silence of the status).
/** @param {Incident} incident */
function incidentRanks(incident) {
  if (known(incident?.rank)) return [incident.rank];
  return [...new Set(list(incident?.ranks).map((item) => (isObject(item) ? item.rank : item)).filter(known))];
}

// A stall or a silence is the server's own word on a rank's liveness: said by the status's state of the rank, in the ranks
// view's words for the same status (at the last status, when the page calls the status stopped).
/**
 * @param {number} number
 * @param {JoinedRank | undefined} rank
 * @param {RunStatus | null} status
 * @param {boolean} past
 */
function livenessNow(number, rank, status, past) {
  if (!status) return "What rank " + number + " is doing is not known: no status of the run is written.";
  if (!rank || !rank.entry) {
    return past ? "What rank " + number + " was doing at the server's last status is not known: it does not name the rank."
      : "What rank " + number + " is doing is not known: the server's status does not name the rank.";
  }
  const heard = heardAt(rank.entry, status);
  return "Rank " + number + ": " + rankStateText(rank.entry.state, [], past) + (heard === null ? "" : ", last heard at " + serverTime(heard)) + ".";
}

/**
 * @param {number} number
 * @param {JoinedRank | undefined} rank
 * @param {RunStatus | null} status
 * @param {boolean} past
 * @param {string} now
 */
function rankNow(number, rank, status, past, now) {
  const who = "Rank " + number + "'s ";
  if (!rank) return who + "report is unavailable: the run's summary does not list the rank" + now + ".";
  if (!status) return who + "report cannot be called current: no status of the run is written.";
  if (rank.entry === null) return who + "report is unavailable: " + (past ? "the server's last status did not name the rank." : "the server's status does not name the rank" + now + ".");
  const entry = rank.entry || {};
  if (partsChanged(rank)) return who + "report cannot be called current. " + PARTS_CHANGED;
  if (entry.capture_stopped != null) return who + "capture stopped: its report covers its stored steps, and the rank is unknown from the stop on.";
  const report = rank.report;
  if (!report || !Number.isFinite(report.last_step)) return who + "report is unavailable: the judge has stored none.";
  const expected = typeof entry.attempt === "number" ? entry.attempt : 0;
  if (!reportMatchesAttempt(rank)) {
    if (entry.attempt_without_steps !== true && typeof report.attempt === "number" && report.attempt > expected) {
      const said = past ? "server's last status" : "server's status";
      return who + "report is of a later attempt than the " + said + " gives the rank: " + attemptWords(report.attempt) + ", judged through step " +
        formatStep(report.last_step) + "; the " + said + " has the rank in " + attemptWords(expected) + ".";
    }
    return who + "report " + (past ? "was of an earlier attempt at the server's last status: " : "is of an earlier attempt: ") + attemptWords(report.attempt) +
      ", judged through step " + formatStep(report.last_step) + "; the rank " + (past ? "was in " : "is" + now + " in ") + attemptWords(expected) + ".";
  }
  if (!Number.isFinite(rank.last_step)) {
    return who + "report cannot be called current: the run's summary gives no stored step for the rank. It is judged through step " +
      formatStep(report.last_step) + " of " + attemptWords(report.attempt) + ".";
  }
  if (Number(report.last_step) < Number(rank.last_step)) {
    return who + "report is behind what is stored: judged through step " + formatStep(report.last_step) + " of " + attemptWords(report.attempt) +
      ", stored through step " + formatStep(rank.last_step) + ".";
  }
  if (rank.thresholdIssue === READS_PENDING) return who + "report cannot be called current. " + READS_PENDING;
  if (rank.thresholdIssue) return who + "report cannot be called current because " + rank.thresholdIssue + ".";
  return who + "report " + (past ? "was current at the server's last status" : "is current") + ": judged through step " + formatStep(report.last_step) +
    " of " + attemptWords(report.attempt) + ".";
}
