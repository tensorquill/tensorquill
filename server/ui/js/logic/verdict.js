/** @import { Rank, RunListing, RunReason, RunStatus, RunSummary, StatusRank } from "../../../types/api.js" */
/** @import { RunData } from "../../../types/app.js" */
/** @import { CheckParts, JoinedRank, ReportedRank } from "../../../types/evidence.js" */

/**
 * @typedef {Pick<RunData, "ranks" | "incidents" | "first" | "last" | "status">
 *   & Partial<Pick<RunData, "pending" | "reading" | "noSteps" | "notRead">>
 *   & {omitted?: number, old?: boolean | null, parts?: CheckParts}} StandingOptions
 */

import { capital, formatStep, plural, rankList, stepText } from "./words.js";
import { CLASSES, classWords, countsByClass } from "./kinds.js";
import { leftOut, livenessLead, unwatchedLine } from "./ranks.js";
import { isIncidentStep, LIVENESS_KINDS } from "./incidents.js";
import { statusNotReadSentence, unreadLiveness } from "./status-read.js";
import {
  coversParts, coversReport, earlierReports, unownedReport, partsChanged, PARTS_CHANGED, hasCurrentReport, judgedThrough, omittedWords, thresholdIssue, READS_PENDING, readingSentence, readingWhy,
  reportMatchesAttempt, unreportedRanks, upToDate,
} from "./reports.js";

export const NOT_YET_TAKEN = "The server has not yet taken the report into its state.";

/** @param {Rank[]} ranks @param {RunStatus | null} status @returns {JoinedRank[]} */
export function joinRanks(ranks, status) {
  /** @type {Map<number, StatusRank>} */
  const entries = new Map();
  for (const entry of status && Array.isArray(status.ranks) ? status.ranks : []) {
    if (entry && typeof entry.rank === "number" && !entries.has(entry.rank)) entries.set(entry.rank, entry);
  }
  return (ranks || []).filter((rank) => !leftOut(rank?.rank, entries.has(rank?.rank), status))
    .map((rank) => Object.assign({}, rank, { entry: entries.get(rank && rank.rank) || null }));
}

/** @param {RunReason[]} reasons @returns {(string | undefined)[]} */
function judgingCodes(reasons) {
  // A stale comparison also says report_not_current, without a ranks_unknown reason.
  return reasons.some((entry) => entry.code === "ranks_unknown") ? ["no_steps", "report_not_current", "ranks_unknown"] : ["no_steps"];
}

/** @param {RunReason} reason @param {JoinedRank[]} ranks @param {(string | undefined)[]} codes */
function olderThanReports(reason, ranks, codes) {
  if (!reason || !codes.includes(reason.code)) return false;
  const fresh = new Set((ranks || []).filter(upToDate).map((rank) => rank.rank));
  if (reason.code === "no_steps" || reason.code === "report_not_current") return fresh.size > 0;
  return Array.isArray(reason.ranks) && reason.ranks.length > 0 && reason.ranks.every((rank) => fresh.has(rank));
}

/** @param {RunStatus | null} status */
function reasonsOf(status) {
  return status && status.run_state && Array.isArray(status.run_state.reasons) ? status.run_state.reasons.filter((entry) => entry && typeof entry === "object") : [];
}

/** @param {RunStatus | null} status */
function stateOf(status) {
  return status && status.run_state && typeof status.run_state.state === "string" ? status.run_state.state : null;
}

/** @param {StandingOptions} options */
export function runStanding(options) {
  const incidents = options.incidents || [];
  const ranks = options.ranks || [];
  const status = options.status || null;
  const first = typeof options.first === "number" ? options.first : 0;
  const last = typeof options.last === "number" ? options.last : first;
  const runState = stateOf(status);
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  const reported = ranks.filter(hasCurrentReport).length;
  const unreported = unreportedRanks(ranks);
  // The summary can bound the incident range even when we could not verify the full reports.
  const reportedThrough = judgedThrough(ranks, last, first);
  const unread = readingWhy(options.reading);
  const judged = unread ? null : reportedThrough;
  const stopped = unreadLiveness(options.notRead, status) ? null : livenessLead(status, status && Array.isArray(status.ranks) && status.ranks.length ? status.ranks : ranks, options.old ?? undefined);
  const counts = countsByClass(incidents);
  const worst = CLASSES.find((cls) => counts[cls] > 0) || (counts.unknown > 0 ? "unknown" : null);
  const look = incidents.length > 0 || runState === "unhealthy" || stopped !== null;
  const behind = reported > 0 && !unreported.length && reportedThrough !== null && reportedThrough < last;
  let why = "";
  if (!reported) why = earlierReports(ranks).length ? "no current report" : "no judge has reported";
  else if (unreported.length) why = plural(unreported.length, "rank has", "ranks have") + " no current report";
  else if (omitted) why = plural(omitted, "rank was", "ranks were") + " not read (the summary lists the first " + formatStep(ranks.length) + ")";
  else if (unread) why = unread;
  else if (options.pending) why = "the reads of this run do not yet agree";
  else if (options.parts?.outdated) why = options.parts.outdated +
    (behind ? " Steps " + formatStep(reportedThrough + 1) + " to " + formatStep(last) + " not judged yet." : "");
  else if (behind) why = "steps " + formatStep(reportedThrough + 1) + " to " + formatStep(last) + " not judged yet";
  else if (options.old) why = unwatchedLine(status, true).replace(/^The/, "the").replace(/[.]$/, "");
  else if (options.notRead?.length) why = "part of the run's status could not be read";
  else if (runState !== "healthy") {
    const reasons = reasonsOf(status);
    const codes = judgingCodes(reasons);
    const own = reasons.find(/** @returns {entry is RunReason & {detail: string}} */ (entry) => entry.state === runState && typeof entry.detail === "string" && entry.detail !== "" &&
      !codes.includes(entry.code));
    const older = reasons.some((entry) => olderThanReports(entry, ranks, codes));
    why = own ? "the server says " + runState + ": " + own.detail.replace(/[.]$/, "")
      : older ? "the server has not yet taken the report into its state"
      : "the server says " + (runState || "nothing of its state");
  }
  const partial = !look && why !== "";
  let mark = "clear";
  let words = "Judged, nothing fired";
  if (look) {
    mark = worst || "unknown";
    words = worst ? "Needs a look" : "Needs a look: " + (stopped ? "the job stalled or a rank stopped" : "the server says unhealthy");
  } else if (partial) {
    mark = "not_checked";
    words = "Not judged whole: " + why;
  }
  return { look, partial, why, judged, reportedThrough, behind, reported, unreported, omitted, runState, stopped, mark, words };
}

/** @param {JoinedRank[]} ranks @param {RunStatus | null} status */
function unlistedSteps(ranks, status) {
  /** @type {Set<number | undefined>} */
  const listed = new Set((ranks || []).map((rank) => rank.rank));
  return (status?.ranks || []).filter((entry) => !listed.has(entry.rank) && !entry.attempt_without_steps && Number.isFinite(entry.last_step));
}

/**
 * @param {Pick<RunSummary, "last_step" | "ranks_omitted">} summary
 * @param {RunStatus | null} status
 * @param {JoinedRank[]} ranks
 * @param {RunListing} [listing]
 */
export function stepsChanged(summary, status, ranks, listing) {
  if (listing && listing.last_step !== summary.last_step) return true;
  if (unlistedSteps(ranks, status).length > (summary.ranks_omitted || 0)) return true;
  return ranks.some((rank) => hasCurrentReport(rank) && (
    (Number.isFinite(rank.attempt) && rank.attempt !== rank.report.attempt) ||
    (rank.entry?.last_step !== undefined && rank.last_step !== rank.entry.last_step)));
}

// Whether the judge's last word on a run is still to come: a rank's report does not reach its last stored step, or the status does
// not hold yet what follows the reports, the ranks judged in the run's state (`ranks_unknown`) and the ranks compared (`covers`).
/** @param {JoinedRank[]} ranks @param {RunStatus | null} status */
export function judgeOwes(ranks, status) {
  const stored = (ranks || []).filter(/** @returns {rank is JoinedRank & {last_step: number}} */ (rank) => typeof rank.last_step === "number");
  if (!stored.every(/** @returns {rank is ReportedRank & {last_step: number}} */ (rank) => reportMatchesAttempt(rank) && rank.report.last_step >= rank.last_step)) return true;
  if (stored.some(partsChanged) || !coversParts(status?.replica, stored)) return true;
  /** @type {Set<number | undefined>} */
  const unknown = new Set(reasonsOf(status).find((entry) => entry.code === "ranks_unknown")?.ranks);
  const covers = status?.replica?.covers;
  if (stored.some((rank) => (hasCurrentReport(rank) && unknown.has(rank.rank)) || !coversReport(covers?.[rank.rank], rank.report))) return true;
  return unlistedSteps(ranks, status).some((entry) => (!entry.capture_stopped && unknown.has(entry.rank)) || !coversReport(covers?.[String(entry.rank)], entry));
}

/** @param {JoinedRank[]} ranks @param {RunStatus | null} status */
export function judgeProgress(ranks, status) {
  const shown = ranks.map(({ rank, report }) => [rank, report?.attempt, report?.last_step, report?.training_parts, report?.behind, report?.history_changed,
    status?.replica?.covers?.[rank], status?.replica?.training_parts?.[rank]]);
  const other = unlistedSteps(ranks, status).map(({ rank }) => [rank, status?.replica?.covers?.[String(rank)]]);
  return JSON.stringify([shown, other]);
}

export const JUDGE_WAIT_MS = 10 * 60 * 1000;

// An open page reads a run that is over on for that word, until none of it has come for ten minutes.
/**
 * @param {JoinedRank[]} ranks
 * @param {RunStatus | null} status
 * @param {number} waitedMs
 * @param {boolean} [pending]
 */
export function waitsForJudge(ranks, status, waitedMs, pending) {
  return waitedMs < JUDGE_WAIT_MS && (pending || judgeOwes(ranks, status));
}

/** @param {StandingOptions & {parts: CheckParts}} options */
export function verdictLines(options) {
  const { incidents, parts, first, last } = options;
  const standing = runStanding(options);
  const detected = incidents.filter((incident) => !LIVENESS_KINDS.includes(incident.kind));
  const clause = standing.behind ? "; steps " + formatStep(Number(standing.reportedThrough) + 1) + " to " + formatStep(last) + " not judged yet." : null;
  /** @param {string} sentence */
  const withClause = (sentence) => (clause ? sentence.replace(/[.]$/, "") + clause : sentence);
  const ranks = options.ranks || [];
  const changed = ranks.some(partsChanged);
  // A changed part count alone cannot date a report to an earlier attempt.
  /** @param {JoinedRank} item */
  const prior = ({ report, entry, attempt }) => Number.isFinite(report?.attempt) && Number.isFinite(entry?.attempt ?? attempt) &&
    report?.attempt !== entry?.attempt && report?.attempt !== attempt;
  const unknown = ranks.some(unownedReport);
  const stored = earlierReports(changed || unknown ? ranks.filter(prior) : ranks);
  const other = thresholdIssue(ranks);
  const noJudge = other ? "No rank has a current report from the judge (" + other + "), so nothing here says whether the run is healthy."
    : stored.length
    ? "No rank has a current report from the judge (" + rankList(stored) + " " + (stored.length === 1 ? "has a report" : "have reports") +
      " of an earlier attempt), so nothing here says whether the run is healthy."
    : unknown ? "The store has a report, but no matching rank status confirms its coverage. Run health is unknown."
    : "No judge has reported on this run, so nothing here says whether it is healthy.";
  let detector;
  if (!standing.reported && changed) detector = other || stored.length ? noJudge : PARTS_CHANGED;
  else if (!standing.reported && !other && (options.ranks || []).some(reportMatchesAttempt)) {
    const stopped = options.ranks.filter(reportMatchesAttempt).map((rank) => rank.rank);
    const earlier = [];
    const missing = [];
    for (const rank of options.ranks) {
      if (reportMatchesAttempt(rank)) continue;
      if (rank.entry && typeof rank.report?.last_step === "number" && rank.report.attempt !== (rank.entry.attempt ?? 0)) {
        earlier.push(rank.rank);
      } else missing.push(rank.rank);
    }
    detector = "Capture stopped on " + rankList(stopped) + ". No rank has a current report from the judge. Later coverage is unknown.";
    if (earlier.length) detector += " " + capital(rankList(earlier)) + (earlier.length === 1 ? " has a report" : " have reports") +
      " of an earlier attempt.";
    if (missing.length) detector += " No matching report for " + rankList(missing) + ".";
  } else if (options.noSteps && !standing.reported && !stored.length && !options.pending) detector = "The latest status reports no training steps.";
  else if (!standing.reported) detector = noJudge;
  else if (detected.length) {
    detector = withClause(verdictSentence({ incidents: detected, parts, first, last }));
    if (standing.unreported.length) detector += " " + capital(plural(standing.unreported.length, "rank has", "ranks have")) +
      " no current report (" + rankList(standing.unreported) + "), so there may be more.";
  } else if (standing.unreported.length) {
    detector = formatStep(standing.unreported.length) + " of " + plural(options.ranks.length, "rank", "ranks") +
      (standing.unreported.length === 1 ? " has" : " have") + " no current report from the judge (" + rankList(standing.unreported) +
      "), so nothing here says whether the run is healthy.";
  } else if (standing.omitted) {
    detector = "The page read " + plural(options.ranks.length, "rank", "ranks") + " of the run and not the other " + formatStep(standing.omitted) +
      ", so nothing here says whether the run is healthy.";
  } else if (options.pending) {
    detector = withClause(READS_PENDING);
  } else if (parts?.outdated) {
    detector = withClause(parts.outdated);
  } else if (readingWhy(options.reading)) {
    detector = withClause(readingSentence({ first, last: standing.behind ? standing.reportedThrough : last, reading: options.reading }));
  } else {
    detector = withClause(verdictSentence({ incidents: [], parts, first, last: standing.behind ? standing.reportedThrough : last }));
  }
  if (changed && stored.length && (standing.reported || other)) {
    detector += " " + capital(rankList(stored)) + (stored.length === 1 ? " has a report" : " have reports") + " of an earlier attempt.";
  }
  if (changed && (standing.reported || other || stored.length) && ranks.some((rank) => partsChanged(rank) && !prior(rank))) {
    detector += " " + PARTS_CHANGED;
  }
  // What the status says, or that part of it could not be read (`notRead`), leads where nothing fired and every rank is judged.
  const notRead = statusNotReadSentence(options.notRead);
  const server = (options.old || notRead || standing.runState !== "healthy") && !detected.length && standing.reported && !standing.unreported.length
    ? options.old ? unwatchedLine(options.status, true)
      : (standing.runState !== "healthy" && serverStateSentence(options.status, options.ranks)) || notRead : null;
  if (standing.stopped) return { lead: standing.stopped, second: detector, standing };
  if (server && standing.behind) return { lead: detector, second: server, standing };
  if (server) return { lead: server, second: detector, standing };
  return { lead: detector, second: null, standing };
}

/** @param {RunStatus | null} status @param {JoinedRank[]} ranks */
export function serverStateSentence(status, ranks) {
  const state = stateOf(status);
  if (state === "healthy") return null;
  const reasons = reasonsOf(status);
  const codes = judgingCodes(reasons);
  const own = reasons.find(/** @returns {entry is RunReason & {detail: string}} */ (entry) => entry.state === state && typeof entry.detail === "string" && entry.detail !== "" && !codes.includes(entry.code));
  if (own) return "The server does not call this run healthy (" + state + "): " + own.detail.replace(/[.]$/, "") + ".";
  if (reasons.some((entry) => olderThanReports(entry, ranks, codes))) return NOT_YET_TAKEN;
  if (reasons.some((entry) => entry.state === state && codes.includes(entry.code))) return null;
  return "The server does not call this run healthy (" + (state || "no state") + "): " + (status ? "it gives no reason" : "the run has no status yet") + ".";
}

// The lines said under the verdict of what the server says and of the status: first the sentence of what of the status was not
// read (`notRead`, `readStatus`'s names), unless the verdict already says it in `shown`.
/**
 * @param {Pick<StandingOptions, "status" | "ranks" | "notRead" | "old"> & {shown?: (string | null)[], stopped?: boolean}} options
 */
export function serverLines(options) {
  const { status, ranks, shown, stopped, old } = options;
  const notRead = statusNotReadSentence(options.notRead);
  const said = (shown || []).filter(Boolean).join(" ");
  const lines = old && !said.includes(unwatchedLine(status, true)) ? [unwatchedLine(status, true)] : [];
  let older = false;
  const reasons = reasonsOf(status);
  const codes = judgingCodes(reasons);
  for (const entry of reasons) {
    if (entry.code === "incidents" || typeof entry.detail !== "string" || !entry.detail) continue;
    if (stopped && (entry.code === "status_summary" || entry.code === "observations")) continue;
    if (codes.includes(entry.code)) {
      older = older || olderThanReports(entry, ranks, codes);
      continue;
    }
    const detail = entry.detail.replace(/[.]$/, "");
    if (said.includes(detail)) continue;
    const line = capital(detail) + ".";
    if (!lines.includes(line)) lines.push(line);
  }
  if (older && !said.includes(NOT_YET_TAKEN)) lines.push(NOT_YET_TAKEN);
  return notRead && !(shown || []).includes(notRead) ? [notRead, ...lines] : lines;
}

// The run's last step comes with its status. Before the first one the page knows what the store holds of the lowest rank alone.
/** @param {Pick<RunData, "first" | "last" | "storedRank" | "noSteps"> & {lastStep: number | null}} options */
export function storedFact(options) {
  const { first, last, lastStep, storedRank } = options;
  if (typeof lastStep === "number") return stepText(first, last);
  if (storedRank === null) return options.noSteps ? "no step in the latest status" : "none known";
  const stored = stepText(first, last) + " on rank " + storedRank;
  return stored + (options.noSteps ? " (stored history). No step in the latest status." : "; the run's last step is not known");
}

/**
 * @param {Pick<StandingOptions, "noSteps" | "pending" | "ranks" | "last" | "omitted" | "parts"> & {judged: number | null}} options
 */
export function judgedFact(options) {
  if (options.noSteps && !options.pending) return "no step reported for the current attempts";
  const { ranks, judged, last } = options;
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  if ((ranks || []).some(partsChanged)) return PARTS_CHANGED;
  if (!(ranks || []).some(hasCurrentReport)) {
    if (!thresholdIssue(ranks) && (ranks || []).some(reportMatchesAttempt)) return "unknown after capture stopped";
    return earlierReports(ranks).length ? "not judged: no rank has a current report" : "not judged: no judge has reported";
  }
  const unreported = unreportedRanks(ranks);
  if (unreported.length) return "no step for every rank: " + rankList(unreported) + " " + (unreported.length === 1 ? "has" : "have") + " no current report";
  if (judged === null) return "unknown";
  const behind = Number(last) - judged;
  if (omitted) return "step " + formatStep(judged) + " on the ranks read; " + omittedWords(omitted);
  if (options.parts?.outdated) {
    return options.parts.outdated + (behind > 0 ? " Judged through step " + formatStep(judged) + "." : "");
  }
  if (options.pending && !behind) return "step " + formatStep(judged) + ", pending confirmation";
  return "step " + formatStep(judged) + (behind > 0 ? ", " + plural(behind, "step", "steps") + " behind the last stored" : ", up to date");
}

/** @param {Pick<StandingOptions, "noSteps" | "pending" | "ranks" | "omitted"> & {count: number}} options */
export function incidentsNote(options) {
  if ((options.ranks || []).some(partsChanged)) return PARTS_CHANGED;
  if (options.pending) return READS_PENDING;
  if (options.noSteps && !options.count) return "None reported for the current attempts.";
  const judged = (options.ranks || []).some(hasCurrentReport);
  if (!judged && earlierReports(options.ranks).length) {
    if (thresholdIssue(options.ranks) || options.ranks.some(unownedReport)) return "No current judge report is available.";
    if ((options.ranks || []).some(reportMatchesAttempt)) return "Capture stopped. Later updates are unknown.";
    return options.count ? "No current judge report is available." : "None reported for the ranks' latest attempts.";
  }
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  if (!options.count && judged && omitted) return "None in the steps judged on the ranks read; " + omittedWords(omitted) + ".";
  if (!options.count) return judged ? "None in the steps judged." : "None reported: no judge has looked at this run.";
  return judged ? "" : "These are the server's own, from what it receives; no judge has looked at the records.";
}

/** @param {Pick<StandingOptions, "incidents" | "first" | "last"> & {parts: CheckParts}} options */
export function verdictSentence(options) {
  const { incidents, parts, first, last } = options;
  if (incidents.length) {
    const counts = countsByClass(incidents);
    const steps = incidents.map((incident) => incident.step);
    const lead = counts.invariant + counts.anomaly + counts.unknown > 0 ? "Unhealthy" : "Observations only";
    const when = steps.every(isIncidentStep)
      ? "the first at step " + formatStep(Math.min(...steps)) : "first affected step unknown";
    return lead + ": " + classWords(counts) + ", " + when + ".";
  }
  const checked = parts.clear.length;
  const off = parts.notChecked.length;
  let sentence = "Nothing fired in " + plural(checked, "kind", "kinds") + " checked over " + stepText(first, last);
  sentence += off ? "; " + plural(off, "kind was", "kinds were") + " not checked." : ".";
  return sentence;
}
