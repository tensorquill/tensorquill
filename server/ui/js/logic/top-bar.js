/** @import { RunRoute, SavedFinding, WorkspaceData } from "../../../types/app" */
/** @import { Incident, JoinedRank } from "../../../types/evidence" */
import { attemptWords, captureOutcome, neverConnected, unwatched } from "./ranks.js";
import { kindWords } from "./kinds.js";
import { missingOnly, findIncident, incidentKey, isIncidentStep, ownAttempt, rankText } from "./incidents.js";
import { completeCoverage, judgedRanks } from "./checked.js";
import { captureReading, rankReading } from "./freshness.js";
import { READS_PENDING, thresholdIssue } from "./reports.js";
import { formatStep, plural } from "./words.js";

/** @param {string | null} theme */
export function themeButton(theme) {
  const dark = theme === "dark";
  const shown = "Theme: " + (dark ? "dark" : "light");
  return { text: shown, label: shown + ". Use the " + (dark ? "light" : "dark") + " theme", pressed: dark ? "true" : "false" };
}

/** @param {unknown} id */
export function storeLabel(id) {
  if (typeof id !== "string" || !id) return { text: "", title: null };
  return { text: "store " + id.slice(0, 8), title: "Store " + id };
}

/** @param {WorkspaceData} data @param {JoinedRank[]} ranks @param {boolean} complete @param {boolean} past @param {boolean} stopped */
function coverageLabel(data, ranks, complete, past, stopped) {
  if (!data.incidents) return "Rank status only";
  if (complete) return plural(ranks.length, "current rank report", "current rank reports");
  if (ranks.some((r) => r.entry?.capture_stopped != null)) return stopped ? "Partial coverage" : "Rank capture stopped · partial coverage";
  if (past) return "Last reported coverage";
  if (data.reading?.failed?.length || data.notRead?.length) return "Incomplete reads";
  if (data.summary?.ranks_omitted || data.reading?.omitted) return "Some ranks omitted";
  if (neverConnected(data.status, ranks).count) return "Some ranks missing";
  const issue = thresholdIssue(ranks);
  if (issue && issue !== READS_PENDING) return "Thresholds unavailable or inconsistent";
  if (issue || data.pending || data.reading?.pending) return "Reports pending";
  return "Incomplete judgment";
}

const CAPTURE = new Map([
  ["active", "Capture live"], ["capture_stopped", "Capture stopped"], ["server_stopped", "Server stopped"],
  ["degraded", "Run degraded"], ["stalled", "Run stalled"],
]);

/** @param {WorkspaceData} data @param {RunRoute} route @param {SavedFinding | null} [previous] */
export function workspaceFacts(data, route, previous) {
  const { summary, ranks, incidents } = data;
  const observed = summary ? null : rankReading(data);
  const status = observed ? observed.status : data.status;
  const past = unwatched(status, data.old);
  const { state } = observed || data.capture || captureReading(summary, status, data.old, data.notRead);
  const outcome = captureOutcome(state, status);
  const capture = outcome.ended ? "Capture ended" : CAPTURE.get(state ?? "") ?? "Capture unknown";
  const qualified = judgedRanks(ranks, data.reports ?? []);
  const complete = !!incidents && !past && completeCoverage(data, qualified);
  const coverage = coverageLabel(data, qualified, complete, past, state === "capture_stopped");
  const saved = route.view !== "incident" || route.key === previous?.key || route.key === previous?.address ? previous : null;
  const key = saved?.key ?? route.key;
  const index = key && incidents ? findIncident(incidents, key, !saved) : -1;
  const event = index >= 0 && incidents ? incidents[index] : null;
  /** @type {SavedFinding | null | undefined} */
  const selection = event && data.incidents ? { key: incidentKey(event), address: route.key ?? saved?.address ?? key, step: event.step, rank: event.rank,
    attempt: ownAttempt(event), at: data.readAt } : saved && incidents ? { ...saved, lost: true } : saved;
  const rank = selection ? selection.rank : ranks.length === 1 && !summary?.ranks_omitted ? ranks[0].rank : null;
  const attempt = selection ? selection.attempt : ranks.find((r) => r.rank === rank)?.attempt;
  const scope = Number.isSafeInteger(rank) ? "Rank " + rank + " · " + attemptWords(attempt) :
    selection ? "Run finding" : plural(ranks.length, "rank", "ranks") + (summary?.ranks_omitted || data.token ? " loaded" : "");
  const update = selection ? (isIncidentStep(selection.step) ? (event && missingOnly(event) ? "Job step " : "Step ") + formatStep(selection.step) : "Selected finding") +
    (selection.lost ? " · unavailable" : "") : null;
  return { capture, complete, training: outcome.raised ? "Training exception" : null, coverage, scope, selection, index, update, previousRead: selection && !event ? selection.at : null };
}

/** @param {Incident | null | undefined} item */
export function findingLead(item) {
  if (!item) return null;
  const name = kindWords(item.kind);
  const xid = item.kind === "hardware_errors" && Array.isArray(item.xid) && item.xid.every(Number.isSafeInteger) ? item.xid.slice(0, 3) : [];
  const where = rankText(item);
  const step = isIncidentStep(item.step) ? (missingOnly(item) ? "Job step " : "Step ") + formatStep(item.step) : "";
  return [name, xid.length ? "Xid " + xid.join(", ") : "", step, where].filter(Boolean).join(" · ");
}
