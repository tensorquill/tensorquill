/** @import { RunData } from "../../../types/app.js" */
/** @import { LocalState } from "../../../types/local.js" */
/** @import { DetectorRow, DetectorRegister, DetectorState, DetectorFilter } from "../../../types/register.js" */

/** @import { Replica, Report, KindCheck, Incident } from "../../../types/evidence.js" */
/** @typedef {ReturnType<typeof checkFacts>} Facts */
/** @typedef {ReturnType<typeof reportScope>} Scope */
import { reportName, capital, formatStep, rankList, utcText, hasPrivateName } from "./words.js";
import { boundedReason, checkFacts, judgedRanks, publicNeed } from "./checked.js";
import { evidenceFields, evidencePreview as preview } from "./guidance.js";
import { probeBlockCount, members as peers, probeParticipants, detectorIdentity, ownAttempt, isIncidentStep, LIVENESS_KINDS, rankText, sameFinding } from "./incidents.js";
import { CLASSES, classOf, countsByClass, fieldLabel, fieldRole, numericEvidence, KIND_CLASS, kindWords, PLAN_KIND } from "./kinds.js";
import { relatedLabel } from "./related-label.js";
import { runLabel } from "./runs.js";
import { checksEveryAttempt, serverKind } from "./local-report.js";
import { unreadLiveness } from "./status-read.js";
import { comparisonRanks, comparisonReports, OTHER_THRESHOLDS, partsChanged, READS_PENDING, reportMatches, reportMatchesAttempt, upToDate } from "./reports.js";

/** @type {Record<DetectorState | "findings", string>} */
export const detectorStates = {
  findings: "Findings", checked: "Checked", partial: "Partial", warming: "Warming", pending: "Pending",
  stale: "Stale", historical: "Historical", incompatible: "Incompatible", unknown: "Unknown",
  unavailable: "Unavailable", not_configured: "Not configured",
};

export const coverageLabels = { ...detectorStates, clear: "Checked and clear" };

/** @param {DetectorRow} row */
function hasServerFindings(row) {
  return (row.groupsTotal ?? row.groups) > 0;
}

/** @param {DetectorRow} row */
function hasFindings(row) {
  return hasServerFindings(row) || row.localGroups > 0;
}

/** @param {DetectorRow} row @param {number|null} checked */
export function detectorStatus(row, checked) {
  return checked != null && row.registered && row.state === "checked" && row.groupsTotal === 0 && !row.localGroups
    ? "clear" : row.state;
}

/** @param {DetectorRegister} model */
export function detectorSummary(model) {
  const listed = countsByClass(model.rows.flatMap(row => row.findings));
  const clear = model.checked == null ? null : model.rows.filter(row => detectorStatus(row, model.checked) === "clear").length;
  return { ...listed, clear, unchecked: model.checked == null ? null : model.total - model.checked };
}

const order = [...CLASSES, "unknown"];

/** @param {DetectorRow} row */
function priority(row) {
  return hasFindings(row) ? order.indexOf(row.cls) : order.length;
}

/** @param {DetectorRow[]} rows @param {DetectorFilter} filters */
export function filterDetectors(rows, { query = "", cls, state, rank }) {
  const needle = query.trim().toLowerCase();
  return rows.filter(row => (!cls || row.cls === cls) &&
    (!state || (state === "findings" ? hasFindings(row) : row.state === state)) &&
    (rank == null || row.localAffected.includes(rank) || (hasServerFindings(row) ? row.affected : row.expected).includes(rank)) &&
    (!needle || row.registered && row.kind.toLowerCase().includes(needle) || row.name.toLowerCase().includes(needle)))
    .sort((a, b) => priority(a) - priority(b));
}

const registered = Object.keys(KIND_CLASS);
const rankKinds = registered.filter(serverKind);

/** @param {Pick<Incident, "kind">} item */
export function detectorLabel(item) {
  return Object.hasOwn(KIND_CLASS, item.kind) ? item.kind : typeof item.kind === "string" && hasPrivateName(item.kind) ? "Label withheld" : runLabel(item.kind);
}

/** @param {Incident} item */
export function detectorStep(item) {
  return isIncidentStep(item.step) ? item.step : null;
}

/** @param {Incident} item @returns {Incident} */
export function displayIncident(item) {
  const registered = Object.hasOwn(KIND_CLASS, item.kind);
  const fields = /** @type {Incident} */ (evidenceFields(item, !registered));
  if (!registered) return { ...fields, kind: detectorLabel(item), class: classOf(item), step: detectorStep(item),
    rank: isIncidentStep(item.rank) ? item.rank : undefined, attempt: isIncidentStep(item.attempt) ? item.attempt : undefined };
  const attempt = ownAttempt(item);
  if (attempt != null) fields.attempt = attempt;
  return fields;
}

/** @param {Incident} item */
export function detectorReach(item) {
  return rankText(item);
}

/** @param {number[]} numbers */
const sorted = numbers => [...new Set(numbers)].sort((a, b) => a - b);

/** @param {RunData} data */
export function reportScope(data) {
  const { reading, status, summary } = data;
  const expected = sorted([...data.ranks.map(r => r.rank), ...(status?.ranks || []).flatMap(r => r.rank ?? []),
    ...(status?.missing_ranks ?? [])]);
  const scope = [];
  /** @type {Map<number, Incident[]>} */
  const listed = new Map();
  if (Array.isArray(data.listed?.incidents)) for (const item of data.listed.incidents) {
    if (!item || !isIncidentStep(item.rank)) continue;
    if (!listed.has(item.rank)) listed.set(item.rank, []);
    listed.get(item.rank)?.push(item);
  }
  const names = [summary.run_id, status?.run_id, data.listed?.run_id];
  const foreign = names.some(name => name != null && name !== data.runId);
  const seen = new Set(status?.ranks.map(entry => entry.rank));
  const ambiguous = foreign || seen.size !== (status?.ranks.length ?? 0) || seen.has(undefined);
  if (ambiguous) scope.push("Run or rank identity could not be confirmed.");
  const omitted = Math.max(summary.ranks_omitted ?? 0, reading?.omitted ?? 0) + (status?.missing_ranks_omitted ?? 0);
  if (omitted) scope.push(omitted + " ranks omitted.");
  const world = status?.world_size ?? summary.world_size;
  if (world != null && (expected.length !== world || expected.at(-1) !== world - 1)) scope.push("Expected " + world + " ranks.");
  if (!expected.length) scope.push("No rank scope.");
  /** @type {Map<number,Report>} */
  const reports = new Map();
  const supplied = new Set();
  const failed = new Set([...(reading?.failed ?? []), ...(reading?.limited ?? [])]);
  /** @type {Map<number, {step: number | null, at: number | null, report?: Report}>} */
  const earlier = new Map(reading?.earlier?.map(item => [item.rank, { step: item.step, at: item.at }]));
  const gaps = [];
  const byRank = new Map(data.ranks.map(rank => [rank.rank, rank]));
  for (const report of data.reports) {
    const rank = byRank.get(report?.rank);
    if (!rank) continue;
    const previous = earlier.get(rank.rank);
    if (supplied.has(rank.rank)) {
      if (previous) delete previous.report;
      reports.delete(rank.rank);
      continue;
    }
    supplied.add(rank.rank);
    if (ambiguous || !reportMatchesAttempt(rank) || rank.entry?.capture_stopped ||
        !Number.isSafeInteger(rank.rank) || !Number.isSafeInteger(report.attempt) || !Number.isSafeInteger(report.last_step) ||
        report.run_id != null && report.run_id !== data.runId) continue;
    if (previous) {
      if (report.attempt === rank.report.attempt && report.last_step === previous.step &&
          (report.last_step !== rank.report.last_step || report.training_parts === rank.report.training_parts)) previous.report = report;
      continue;
    }
    if (failed.has(rank.rank) || report.behind === true && report.last_step === rank.last_step ||
        !reportMatches(report, rank.report, rank.rank, rank.last_step)) continue;
    reports.set(rank.rank, report);
  }
  const confirmed = [...reports.values()];
  const judged = judgedRanks(data.ranks, confirmed);
  const threshold = judged.filter(r => r.thresholdIssue);
  const conflict = threshold.some(r => r.thresholdIssue === OTHER_THRESHOLDS);
  for (const rank of judged) {
    const n = rank.rank;
    if (rank.thresholdIssue || rank.report && rank.report.threshold_group == null) {
      const group = rank.report?.threshold_group;
      const why = rank.thresholdIssue === OTHER_THRESHOLDS ? "different thresholds" : rank.thresholdIssue;
      gaps.push("Rank " + n + " · " + (why || "threshold group unavailable") + (group == null ? "" : " (group " + group + ")"));
    }
    const at = earlier.get(n)?.at;
    if (earlier.has(n)) gaps.push("Rank " + n + " · previous report" + (at == null ? "" : " read " + utcText(at)));
    if (failed.has(n)) gaps.push("Rank " + n + " · " + (reading.limited?.includes(n) ? "report memory limit reached" : "report read failed"));
    if (partsChanged(rank)) gaps.push("Rank " + n + " · training history changed");
    else if (rank.entry?.capture_stopped) gaps.push("Rank " + n + " · capture stopped");
    else if (failed.has(n) || earlier.has(n)) continue;
    else if (!reportMatchesAttempt(rank) || !reports.has(n)) gaps.push("Rank " + n + " · no matching report");
    else if (rank.report.last_step !== rank.last_step) gaps.push("Rank " + n + " · judged through step " + rank.report.last_step);
  }
  const absent = expected.filter(n => !byRank.has(n));
  if (absent.length) scope.push("Missing reports for " + rankList(absent));
  if (data.pending || reading?.pending || reading?.total > reading?.read && !failed.size) gaps.push(READS_PENDING);
  const verified = new Set(judged.filter(rank => !rank.thresholdIssue && Number.isSafeInteger(rank.report?.threshold_group) &&
    reports.has(rank.rank)).map(rank => rank.rank));
  const eligible = new Set(judged.filter(rank => verified.has(rank.rank) && upToDate(rank) &&
    rank.last_step === rank.report.last_step).map(rank => rank.rank));
  const qualified = !scope.length && !earlier.size && !failed.size && !data.pending &&
    !reading?.pending && judged.every(rank => !rank.report || (reports.has(rank.rank) &&
      reportMatchesAttempt(rank) && !rank.entry?.capture_stopped && Number.isSafeInteger(rank.report.threshold_group) &&
      (rank.thresholdIssue == null || rank.thresholdIssue === OTHER_THRESHOLDS) && Number(rank.last_step) >= rank.report.last_step));
  const whole = !scope.length && !gaps.length && eligible.size === expected.length;
  const stated = whole && confirmed.every(r => rankKinds.every(k => {
    const value = r.kind_checks?.[k]?.value;
    return value === "checked" || value === "unavailable" || value === "not_configured";
  }));
  return { expected, eligible, verified, scope, gaps, conflict, qualified, reports, listed, confirmed, whole, stated, failed, earlier, ambiguous };
}

/** @param {KindCheck} check @param {Facts} facts @param {string} kind */
function sufficient(check, facts, kind) {
  if (kind === "loss_weighting_mismatch" && check.check === "loss_weighting_participants" && facts.weighting) return true;
  if (kind === "batch_plan_mismatch" && facts.plan && check.pending?.length && !facts.jobOpen.length) return true;
  return check.enough_history === true;
}

/** @param {DetectorRow} row @param {Scope} scope @param {Facts} facts */
function rankCoverage(row, scope, facts) {
  const { kind } = row;
  /** @type {Set<DetectorState>} */
  const states = new Set();
  const values = facts.kinds.get(kind)?.values;
  /** @type {Map<string,number[]>} */
  const reasons = new Map();
  /** @param {string} why @param {number} rank */
  const note = (why, rank) => {
    if (!reasons.has(why)) reasons.set(why, []);
    reasons.get(why)?.push(rank);
  };
  if (kind === "batch_plan_mismatch" && facts.jobOpen.length) {
    states.add(facts.plan?.not_checked.length ? "unavailable" : "pending");
    row.reasons.push(...facts.jobOpen);
  }
  for (const [n, report] of scope.reports) {
    const check = report.kind_checks?.[kind];
    const fact = values?.get(n);
    const value = fact?.value;
    /** @type {DetectorState} */
    let state = "unknown";
    let gaps = fact?.reasons;
    if (check?.value === "checked" && !sufficient(check, facts, kind) && value !== "not_finished") {
      const history = check.enough_history !== false ? "History not stated" :
        Number.isSafeInteger(check.records) && Number.isSafeInteger(check.records_needed) ?
          check.records + " of " + check.records_needed + " records" : "Still warming up";
      if (value !== "checked") note(history, n);
      else gaps = new Set([history]);
    }
    if (check && value === "checked") {
      if (sufficient(check, facts, kind)) {
        state = "checked";
        if (scope.eligible.has(n)) row.eligible.push(n);
        if (scope.verified.has(n) && report.last_step != null) row.through = Math.min(row.through ?? report.last_step, report.last_step);
      } else if (check.enough_history === false) state = "warming";
    } else if (value === "not_configured" || value === "partial" || value === "unavailable") state = value;
    else if (value === "not_checked") state = check?.value === "checked" ? "partial" : "unavailable";
    else if (value === "not_finished") state = "pending";
    states.add(state);
    if (state !== "checked") {
      if (gaps?.size) for (const why of gaps) note(why, n);
      else note(detectorStates[state], n);
    }
  }
  let declared;
  for (const [why, ranks] of reasons) {
    const line = capital(rankList(ranks.sort((a, b) => a - b))) + " · " + why;
    if (publicNeed(kind, why)) declared = line;
    row.reasons.push(line);
  }
  const sufficientPrefix = states.size === 1 && states.has("checked") && scope.qualified;
  row.reasons.push(...scope.scope, ...scope.gaps);
  if (scope.conflict) row.state = "incompatible";
  else if (scope.ambiguous) row.state = "unknown";
  else if (!scope.whole) {
    if (scope.eligible.size && scope.eligible.size < scope.expected.length || scope.scope.length) row.state = "partial";
    else if (scope.earlier.size) row.state = "stale";
    else if (scope.failed.size) row.state = "unavailable";
    else row.state = "pending";
  } else if (states.size === 1) row.state = [...states][0];
  else if (states.has("warming") && states.size === 2 && states.has("checked")) row.state = "warming";
  else row.state = "partial";
  return { sufficientPrefix, declared };
}

/** @param {DetectorRow} row @param {RunData} data @param {Scope} scope */
function watcher(row, { status, notRead }, scope) {
  if (!status || scope.ambiguous || unreadLiveness(notRead, status) || !status.ranks.length) {
    row.state = "unavailable";
    row.reasons.push("Progress status unavailable.");
    return;
  }
  const stopped = status.summary === "server_stopped" &&
    (status.ranks.some(r => r.state !== "finished") || status.missing_ranks?.length);
  row.reasons.push(...scope.scope);
  for (const rank of status.ranks) {
    if (rank.liveness === "not_checked") row.reasons.push("Rank " + rank.rank + " · " + (rank.liveness_reason || "liveness not checked"));
    else if (!stopped && rank.rank != null) row.eligible.push(rank.rank);
  }
  if (stopped) row.reasons.push("Watcher stopped before every rank finished.");
  const listed = new Set(status.ranks.map(r => r.rank));
  const missing = row.expected.filter(n => !listed.has(n));
  if (missing.length) row.reasons.push("No progress status for " + rankList(missing));
  row.state = !row.eligible.length ? "unavailable" : row.reasons.length ? "partial" : "checked";
}

// Match the producer's versioned comparison settings in evidence_status._comparison_covers_rank.
/** @param {Pick<RunData, "status" | "notRead">} data @param {Pick<Scope, "whole" | "confirmed">} scope */
export function comparisonReady(data, scope) {
  const replica = data.status?.replica;
  if (!scope.whole || !replica || data.status?.cross_rank_unread || data.notRead?.includes("cross_rank_unread")) return false;
  if (replica.training_parts === undefined) return !!comparisonRanks(replica, scope.confirmed);
  return !!comparisonReports(replica, scope.confirmed);
}

// These are reported limitations even when the comparison itself is unavailable.
/** @param {DetectorRow} row @param {Replica["probe"]} probe */
function probeLimits(row, probe) {
  const reason = probe?.not_checked?.reason;
  if (typeof reason === "string" && reason) row.reasons.push(reason);
  if (probe?.not_sent) row.reasons.push(typeof probe.not_sent === "string" ? "Probe result not sent · " + probe.not_sent : "Probe unavailable.");
  const missed = probe?.not_run;
  if (missed != null) {
    if (!Array.isArray(missed)) row.reasons.push("Probe failures unreadable.");
    else for (const miss of missed) row.reasons.push(isIncidentStep(miss?.rank) && typeof miss.reason === "string"
      ? "Rank " + miss.rank + " · " + miss.reason : "Probe failure unreadable.");
  }
  const span = probe?.not_raised_steps;
  if (isIncidentStep(span?.count) && span.count > 0) {
    const dated = isIncidentStep(span.first) && isIncidentStep(span.last) && span.first <= span.last;
    const where = dated ? " · " + (span.first === span.last ? "step " + span.first : "steps " + span.first + " to " + span.last) : "";
    row.reasons.push(span.count + (span.count === 1 ? " probe difference withheld" : " probe differences withheld") + where);
  }
  if (!probe) return;
  const steps = probe.steps?.count;
  const compared = probe.compared?.count;
  const raising = probe.compared?.can_raise;
  if (steps == null || compared == null || raising == null) {
    row.state = probe.not_sent || probe.not_checked || row.reasons.length ? "unavailable" : "unknown";
    row.reasons.push("Probe comparison counts unknown.");
    return;
  }
  return { steps, compared, raising };
}

/** @param {DetectorRow} row @param {RunData} data @param {Scope} scope @param {boolean} ready */
function comparison(row, data, scope, ready) {
  const { status } = data;
  const replica = status?.replica;
  const duplicate = row.kind === "duplicate_batches";
  const drift = row.kind === "replica_drift";
  const counts = row.kind === "replica_activation_mismatch" ? probeLimits(row, replica?.probe) : undefined;
  if (!ready || !replica || !status) {
    if (!drift) row.reasons.push(...scope.scope, ...scope.gaps);
    row.reasons.push(READS_PENDING);
    row.state = scope.conflict ? "incompatible" : "pending";
    return;
  }
  const column = duplicate ? "data_json" : "extra_json";
  const gaps = scope.confirmed.flatMap(r => Array.isArray(r.not_checked) ? r.not_checked.flatMap(gap =>
    Array.isArray(gap?.kinds) && gap.kinds.includes(row.kind) ? ["Rank " + r.rank + " · " + (gap.reason || "comparison input unavailable")] : []) : []);
  const unread = Object.entries(replica.columns_not_read ?? {}).filter(([, value]) => value?.[column] != null);
  if (gaps.length || unread.length || data.notRead?.includes(duplicate ? "duplicate_batches" : "replica")) {
    row.reasons.push(...gaps);
    row.state = "unavailable";
    row.reasons.push("Unread comparison input" + (unread.length ? " · " + column + " on ranks " + unread.map(([n]) => n).join(", ") : ""));
    return;
  }
  if (duplicate) {
    const compared = new Set(peers(status.ranks_compared));
    row.eligible = row.expected.filter(n => compared.has(n));
    if (row.eligible.length < 2) row.eligible = [];
    row.state = !status.ranks_compared ? "unknown" : row.eligible.length >= 2 && row.eligible.length === row.expected.length ? "checked" :
      row.eligible.length ? "partial" : "not_configured";
    if (row.state !== "checked") row.reasons.push("Batch hashes not compared for " + rankList(row.expected.filter(n => !row.eligible.includes(n))));
  } else replicaCoverage(row, replica, counts);
  if (row.eligible.length) row.through = Math.min(...row.eligible.map(n => Number(scope.reports.get(n)?.last_step)));
}

/** @param {import("../../../types/evidence").ProbeDifference} entry */
export function probeExclusions(entry) {
  const blocks = entry.blocks_not_compared;
  const rows = blocks && typeof blocks === "object" && !Array.isArray(blocks) ? Object.entries(blocks) : [];
  const total = isIncidentStep(entry.blocks_not_compared_total) ? Math.max(entry.blocks_not_compared_total, rows.length) : rows.length;
  if (!total) return "";
  const shown = rows.slice(0, 3).map(([name, why]) => {
    const safe = typeof why === "string" && (why === "shape" || why === "dtype" ||
      why.length < 160 && /^not read on ranks? [0-9]+(, [0-9]+)*$/.test(why));
    return (reportName(name) ? name : "Name withheld") + " · " + (safe ? why : "reason unavailable");
  });
  return total + (total === 1 ? " block" : " blocks") + " excluded" +
    (shown.length ? " · " + shown.join(" · ") : "") + (total > shown.length ? " · " + (total - shown.length) + " more" : "");
}

/** @param {DetectorRow} row @param {Replica} replica @param {ReturnType<typeof probeLimits>} counts */
function replicaCoverage(row, replica, counts) {
  const launches = new Set();
  const eligible = new Set(row.eligible);
  /** @param {unknown} launch @param {unknown} step @param {unknown} group @param {number[]} observed */
  function include(launch, step, group, observed) {
    const members = peers(group);
    if (typeof launch !== "string" || !launch || !isIncidentStep(step) || observed.length < 2 ||
        members.some(n => !row.expected.includes(n)) || observed.some(n => !members.includes(n))) return false;
    launches.add(launch);
    for (const n of observed) eligible.add(n);
    const missing = members.filter(n => !observed.includes(n));
    if (missing.length) row.reasons.push("Step " + step + " · missing " + rankList(missing));
    return true;
  }
  if (row.kind === "replica_drift") {
    const steps = replica?.steps;
    if (!Array.isArray(steps) || !steps.length || steps.every(s => s?.fingerprints_why === "one_rank")) return;
    if (row.state === "unavailable") return;
    if (row.state === "not_configured") row.reasons = [];
    const compared = steps.filter(s => s?.coverage === "complete" && !s.missing?.length &&
      (s.fingerprints === "agree" || s.fingerprints === "drift" || Array.isArray(s.gathered) && s.gathered.length) &&
      include(s.launch, s.step, s.group, peers(s.group)));
    if (compared.length !== steps.length) {
      row.reasons.push(compared.length + " of " + steps.length + " replica steps compared.");
      const missing = sorted(steps.flatMap(s => peers(s?.missing)));
      if (missing.length) row.reasons.push("Missing " + rankList(missing));
    }
    if (!eligible.size) {
      row.state = "unavailable";
      return;
    }
  } else {
    const probe = replica.probe;
    if (!probe) row.reasons.push("No replica probe supplied.");
    if (!counts) return;
    const { steps, raising, compared } = counts;
    if (![steps, raising, compared].every(isIncidentStep) || raising > compared || compared > steps) {
      row.state = "unknown";
      row.reasons.push("Probe comparison counts are inconsistent.");
      return;
    }
    if (!raising) {
      if (row.reasons.length || steps && probe?.not_compared?.by_why?.one_rank !== steps) row.state = "unavailable";
      row.reasons.push(compared ? compared + " compared · 0 could report a finding." : "No comparable replica probe.");
      return;
    }
    const entries = probe?.differ?.entries;
    /** @type {Map<string, number[]>} */
    const comparedPeers = new Map();
    /** @param {string|number|null|undefined} launch @param {number|null|undefined} step @param {unknown} group */
    const place = (launch, step, group) => JSON.stringify([launch, step, peers(group)]);
    if (Array.isArray(entries)) for (const entry of entries) {
      if (entry?.can_raise !== true) continue;
      const missing = peers(entry.missing);
      const observed = peers(entry.compared ?? entry.observed).filter(n => !missing.includes(n));
      if (include(entry.launch, entry.step, entry.group, observed)) {
        comparedPeers.set(place(entry.launch, entry.step, entry.group), observed);
        const excluded = probeExclusions(entry);
        if (excluded) row.reasons.push("Step " + entry.step + " · " + excluded);
      } else row.reasons.push("Probe membership unconfirmed.");
    }
    for (const item of row.findings) {
      const named = probeParticipants(item);
      const observed = named.length ? named : comparedPeers.get(place(item.launch, item.step, item.group));
      if (observed && include(item.launch, item.step, item.group, observed)) row.affected.push(...observed);
      else row.reasons.push("Affected ranks unknown for a listed probe.");
    }
    row.affected = sorted(row.affected);
    if (raising !== steps || probe?.not_compared?.count) row.reasons.push(raising + " of " + steps + " probe comparisons could report.");
  }
  row.eligible = sorted([...eligible]);
  if (launches.size > 1) row.reasons.push("Comparisons span different launches.");
  const unknown = row.expected.filter(n => !eligible.has(n));
  if (unknown.length) row.reasons.push("Comparison unconfirmed for " + rankList(unknown));
  row.state = row.reasons.length ? "partial" : "checked";
}

/** @param {Incident} item */
export function participants(item) {
  if (item.kind === "replica_activation_mismatch") return probeParticipants(item);
  const members = Array.isArray(item.ranks) ? item.ranks : Array.isArray(item.group) ? item.group : [];
  const missing = LIVENESS_KINDS.includes(item.kind) && Array.isArray(item.missing_ranks) ? item.missing_ranks : [];
  return [item.rank, ...missing, ...members.map(r => typeof r === "number" ? r : r?.rank)]
    .filter(/** @returns {n is number} */ n => n != null && Number.isSafeInteger(n) && n >= 0);
}

// A previous read dates only members that were actually in its retained report.
/** @param {Incident} item @param {Scope} scope @param {boolean} ready @param {RunData} data
 * @returns {{source: "current" | "historical" | "pending", at?: number | null}} */
function memberSource(item, scope, ready, data) {
  const n = item.rank;
  if (n != null) {
    const previous = scope.earlier.get(n);
    const report = previous ? previous.report : scope.reports.get(n);
    if (!previous && !scope.verified.has(n)) {
      const waiting = scope.failed.has(n) || data.reading?.pending && !scope.reports.has(n);
      return { source: waiting ? "pending" : "historical" };
    }
    if (!report || !Array.isArray(report.incidents) ||
        !report.incidents.some(i => i?.kind === item.kind && sameFinding(item, i))) return { source: "pending" };
    // A repeated step or load can belong to an attempt rolled back past this tip.
    const prior = checksEveryAttempt(item.kind) && isIncidentStep(item.attempt) && item.attempt !== report.attempt;
    if (!prior && isIncidentStep(item.step) && report.last_step != null && item.step > report.last_step) return { source: "pending" };
    if (previous) return { source: "historical", at: previous.at };
    if (Array.isArray(data.listed?.incidents)) {
      const listed = scope.listed.get(n) ?? [];
      const earlierPlan = item.kind === PLAN_KIND && listed.some(entry => entry.kind === PLAN_KIND && entry.category !== item.category);
      if (!earlierPlan && !listed.some(entry => entry.kind === item.kind && sameFinding(item, entry))) return { source: "pending" };
    }
  } else if (scope.ambiguous || !ready && !LIVENESS_KINDS.includes(item.kind)) {
    return { source: "historical" };
  }
  return { source: "current" };
}

/** @param {Incident} item */
export function probeBlockSummary(item) {
  const { total, named } = probeBlockCount(item);
  return total > named ?
    total + " differing blocks · " + named + " named · " + (total - named) + " omitted" : "";
}

/** @param {Incident} item */
function occurrenceFacts(item) {
  const probe = item.kind === "replica_activation_mismatch";
  const repeated = item.kind === "repeated_steps";
  const spike = item.kind === "grad_spike" || item.kind === "update_spike";
  const values = repeated ? item.steps : spike ? item.spike_steps : item.affected_step_list;
  const total = repeated ? item.repeated : spike ? item.spike_count : probe ? item.steps :
    item.kind === "duplicate_batches" ? item.duplicated_steps : item.kind === "stalled_weights" ? item.stalled_steps : item.affected_steps;
  // The gradient lead can be a parameter spike outside the total-norm list.
  const listed = Array.isArray(values) ? values.filter(isIncidentStep) : [];
  const steps = new Set(listed);
  if (isIncidentStep(item.step)) steps.add(item.step);
  const last = probe && isIncidentStep(item.last_step) && isIncidentStep(item.step) && item.last_step > item.step ? item.last_step : null;
  if (last != null) steps.add(last);
  const limits = [];
  const count = repeated || spike || Array.isArray(values) ? listed.length : steps.size;
  const unit = item.kind === "grad_spike" ? " total-norm spike steps listed" : " steps listed";
  if (isIncidentStep(total) && (total > count || probe && total > 1)) limits.push(count + " of " + total + unit);
  if (last != null) limits.push("last step " + last);
  const omitted = probe && probeBlockSummary(item);
  if (omitted) limits.push(omitted);
  return { steps, note: limits.join(" · ") };
}

/** @param {DetectorRow} row @param {Scope} scope @param {boolean} ready @param {RunData} data @param {boolean} stale */
function countGroups(row, scope, ready, data, stale) {
  /** @type {Map<string | Incident,Set<number>>} */
  const groups = new Map();
  for (const item of row.findings) {
    const key = serverKind(item.kind) && Number.isSafeInteger(item.rank) && isIncidentStep(item.step)
      ? JSON.stringify([item.step, detectorIdentity(item)]) : item;
    const occurrences = groups.get(key) ?? new Set();
    const { steps, note } = occurrenceFacts(item);
    for (const step of steps) occurrences.add(step);
    const match = memberSource(item, scope, ready, data);
    const aged = match.source === "current" && (stale || data.old);
    const source = aged ? "historical" : match.source;
    const at = aged ? data.readAt : match.at;
    const age = source === "current" ? "" : detectorStates[source] + (at == null ? "" : " · " + utcText(at));
    row.members.push({ item, basis: match.source, source, age, note });
    groups.set(key, occurrences);
  }
  row.historical = row.members.length > 0 && row.members.every(m => m.source === "historical");
  row.affected = sorted(row.findings.flatMap(participants));
  row.groups = groups.size;
  const replica = data.status?.replica;
  const listed = row.groups > 0 || ready || !replica?.covers && replica?.training_parts === undefined;
  const total = row.kind === "replica_activation_mismatch" && listed ? replica?.probe?.incidents_total : undefined;
  row.groupsTotal = total === undefined ? row.groups : isIncidentStep(total) && total >= row.groups ? total : null;
  let count = 0;
  for (const seen of groups.values()) {
    if (!seen.size) {
      row.occurrences = null;
      row.reasons.push("No occurrence identity supplied.");
      return;
    }
    count += seen.size;
  }
  row.occurrences = count;
}

/** @param {string} kind */
function nextCheck(kind) {
  if (!Object.hasOwn(KIND_CLASS, kind)) return "Check the original report for the detector definition and inputs.";
  if (kind.startsWith("resume_")) return "Compare the selected save, load and missing components.";
  if (kind === "duplicate_batches") return "Compare batch hashes and data shares on the named ranks at the first duplicate step.";
  if (kind.startsWith("replica_")) return "Verify group membership, peer coverage and the first comparable difference.";
  if (LIVENESS_KINDS.includes(kind) || ["collective_hang", "collective_desync", "traincheck_violation"].includes(kind))
    return "Check the last observed phase, source scope and missing participants.";
  if (/^(memory_|gpu_|allocator_|hardware_|input_)/.test(kind)) return "Check device events, sample ages and waits during the affected phase.";
  if (/^(moe_|starved_|routing_|activation_|dead_|attention_)/.test(kind)) return "Verify probe inputs, masks and expert population before comparing neighbors.";
  if (/^(grad_|update_|stalled_|frozen_|loss_scale_|non_finite)/.test(kind)) return "Compare the named tensor, objective and skipped updates around the first affected step.";
  return "Inspect the exact microbatch, batch plan and counted targets.";
}

/** @param {Incident} item @param {RunData} data @param {number | "pending" | "unavailable"} [verifiedRevision] */
export function findingSource(item, data, verifiedRevision) {
  if (LIVENESS_KINDS.includes(item.kind)) return "Watcher";
  const rank = data.ranks.find(row => row.rank === item.rank);
  const revision = item.rank != null ? verifiedRevision ?? rank?.report?.judge_revision : data.status?.replica?.made_with?.judge_revision;
  const source = item.rank != null ? "Rank report" : "Run status";
  if (revision === "pending" || revision === "unavailable") return source + " · Revision " + revision;
  return source + (isIncidentStep(revision) ? " · Judge revision " + revision : " · Revision not supplied");
}

/** @param {Incident} original @param {boolean} supplied */
export function findingProof(original, supplied) {
  const item = displayIncident(original);
  const registered = Object.hasOwn(KIND_CLASS, original.kind);
  const attempt = ownAttempt(item);
  /** @type {[string, string][]} */
  const facts = [];
  if (item.kind === "hardware_errors" && Array.isArray(item.xid) && item.xid.length)
    facts.push(["Xid", item.xid.filter(isIncidentStep).join(", ") || "Unavailable"]);
  const loss = item.training_loss;
  if (loss) facts.push(["Backward objective", runLabel(loss.name) + " · " + preview(String(loss.value))]);
  for (const [field, value] of Object.entries(item)) {
    const role = fieldRole(field);
    if (numericEvidence(role) && typeof value === "number" && Number.isFinite(value) || role === "declaration" && typeof value === "string") {
      const label = relatedLabel(item, field) ?? (field === "train_mb" ? "Training microbatch" : fieldLabel(field));
      facts.push([label, String(value)]);
    }
  }
  const caption = isIncidentStep(item.step) ? "Reported evidence at step " + formatStep(item.step) : "Reported evidence";
  if (attempt != null) facts.push(["Attempt", String(attempt)]);
  const { steps, note } = occurrenceFacts(item);
  if (steps.size > 1) facts.push(["Listed steps", [...steps].sort((a, b) => a - b).map(n => formatStep(n)).join(", ")]);
  return { item, caption, facts, note: registered ? note : "Unregistered detector. Only recognized numeric fields are shown.",
    next: supplied ? null : nextCheck(item.kind), registered };
}

// Local identity relates two explicitly selected reports. It does not verify the live server.
/** @param {string} kind @param {LocalState | undefined} local @param {boolean} [detail] */
export function suppliedCoverage(kind, local, detail = false) {
  /** @type {Pick<DetectorRow, "expected" | "state" | "reasons" | "local" | "localGroups" | "localOccurrences" | "localAffected">} */
  const row = { expected: [], state: "unknown", reasons: [], local: [], localGroups: 0, localOccurrences: 0, localAffected: [] };
  const source = kind === "traincheck_violation" ? "traincheck" : kind === "memory_imbalance" ? null : "flight_recorder";
  const subject = local?.subject && (local.subject.summary ?? local.subject);
  const report = subject?.basis ?? subject;
  if (!local || !report || report.source_kind === "traces" || report.source_kind === "devices") {
    row.state = local?.busy === "subject" ? "pending" : local?.error && !local.subject ? "unavailable" : "not_configured";
    row.reasons.push(row.state === "pending" ? "Reading local evidence." : row.state === "unavailable" ? "Local report unavailable." :
      source === "flight_recorder" ? "No Flight Recorder report supplied." : source ? "No TrainCheck report supplied." :
        "Requires a Python all-ranks memory comparison.");
    return row;
  }
  const c = report.coverage;
  const findings = report.payload.findings.filter(f => f.kind === kind);
  const check = c.offline_checks?.find(r => r.check === kind);
  const external = source && c.external[source];
  const recorder = source === "flight_recorder" ? c.flight_recorder : null;
  row.localGroups = findings.length;
  const count = findings.reduce((n, f) => n + (f.occurrences ?? 0), 0);
  row.localOccurrences = Number.isSafeInteger(count) && findings.every(f => f.occurrences != null) ? count : null;
  row.localAffected = sorted(findings.flatMap(f => f.memory?.ranks ?? f.in_scope));
  if (!detail) row.local.push("User supplied · " + report.generated_at_utc + " · " + rankList(report.scope));
  if (!detail && local.match === "exact") row.local.push("Matches local reference only.");
  if (check?.value === "checked" && (!detail || check.enough_history !== true)) row.local.push(check.enough_history === true ? "Source check ran." :
    check.enough_history === false ? "Insufficient history." : "History not stated.");
  const disabled = check?.value === "not_configured" || external === "not_configured" || c.offline_checks && c.offline_disabled.includes(kind);
  const file = source === "flight_recorder" && c.offline_checks ? c.file_results.flight_recorder : null;
  const limited = file && (file.problem_count > 1 || file.ignored_before_buffer_start > 0);
  if (limited) row.local.push(file.problem_count + " problems · " + file.ignored_before_buffer_start + " ignored before the buffer start.");
  if (disabled) row.local.push("Source check not configured.");
  if (recorder?.incomplete_dumps) row.local.push("Incomplete dumps · received " + rankList(recorder.dumped_ranks));
  if (c.missing.length) row.local.push("Missing " + rankList(c.missing));
  if (c.stopped?.length) row.local.push("Capture stopped · " + rankList(c.stopped));
  const origin = source && c.origins?.[source];
  if (source && external === "carried" && !origin) row.local.push("Source origin unknown.");
  const windows = origin?.identity.ranks ?? report.identity.ranks;
  const conflict = source !== "traincheck" && new Set(windows.map(w => w.launch)).size > 1;
  if (conflict) row.local.push("Ranks belong to different launches.");
  const older = origin && origin.observed_ns.some(ns => BigInt(ns) < BigInt(origin.latest_training_ns));
  if (older) row.local.push("Source predates the training evidence.");
  const changed = origin && c.latest_training_ns && BigInt(origin.latest_training_ns) < BigInt(c.latest_training_ns);
  if (changed) row.local.push("Training advanced after the source reference.");
  let partial = c.missing.length || recorder?.incomplete_dumps || limited || report.scope.length !== report.identity.ranks.length;
  let earlier = false;
  let incompatible = false;
  if (!source) {
    const selected = new Map(windows.map(window => [window.rank, window.attempt]));
    const inputs = c.memory_inputs ?? [];
    const peaks = inputs.filter(input => input.state === "checked");
    for (const input of inputs) {
      const rank = "Rank " + input.rank + " · ";
      if (input.state !== "checked") row.local.push(rank + "no usable memory peak · " + (input.reason || input.state));
      else {
        const prior = input.attempt != null && input.attempt !== selected.get(input.rank);
        earlier ||= prior;
        if (!detail || prior) row.local.push(rank + (prior ? "earlier peak" : "peak") + " · attempt " + (input.attempt ?? "unknown") +
          " · step " + (input.step ?? "unknown"));
      }
    }
    incompatible = c.unjudged?.some(r => r.state === "other_thresholds");
    if (incompatible) row.local.push("Peak inputs use different thresholds.");
    if (c.world_size == null) row.local.push("Expected rank count unknown.");
    const unread = c.lines_left_out || c.records_unreadable?.length || report.omissions.not_read;
    if (unread) row.local.push("Training records missing or unreadable.");
    partial ||= c.stopped?.length || unread || c.world_size != null && c.world_size !== report.scope.length ||
      peaks.length > 0 && peaks.length < report.scope.length;
  }
  if (!detail) for (const f of findings) {
    const mark = f.step == null ? "" : " · step " + f.step;
    row.local.push("Finding " + f.index + mark + (f.collective?.collective_seq_id != null ? " · sequence " + f.collective.collective_seq_id : ""));
    if (f.collective?.expected_ranks.length) row.local.push("Expected " + rankList(f.collective.expected_ranks));
    if (f.collective?.missing_ranks.length) row.local.push("Missing participants · " + rankList(f.collective.missing_ranks));
  }
  if (report.omissions.findings) row.local.push(report.omissions.findings + " findings omitted from this report.");
  if (local.match === "historical" || local.match === "incompatible") row.state = local.match;
  else if (external === "read_error") row.state = "unavailable";
  else if (source && disabled || !source && report.source_kind === "rank_file") row.state = "not_configured";
  else if (conflict || incompatible || changed) row.state = "incompatible";
  else if (earlier || older) row.state = "historical";
  else if (partial) row.state = "partial";
  else if (check?.value === "unavailable" || c.degraded.includes(kind)) row.state = "unavailable";
  else if (c.offline_checks && c.offline_waiting.includes(kind)) row.state = "pending";
  else if (disabled) row.state = "not_configured";
  else row.state = "unknown";
  row.reasons.push(external === "read_error" ? "Source read failed." : "Separate from server evidence.");
  return row;
}

/** @param {DetectorRow[]} rows @param {Facts} facts @param {Set<string>} qualified */
function checkedSummary(rows, facts, qualified) {
  const { parts } = facts;
  const byKind = new Map(rows.map(row => [row.kind, row]));
  for (const entry of parts.fired) {
    const row = byKind.get(entry.kind);
    if (row && !row.registered) entry.kind = row.name;
    if (entry.reason) entry.reason = boundedReason(entry.reason);
    if (row?.reasons.length) entry.reason = [...new Set([entry.reason, ...row.reasons].filter(Boolean))].join("; ");
  }
  for (const entry of parts.notChecked) {
    entry.reason = boundedReason(entry.reason);
    const row = byKind.get(entry.kind);
    if (row && !row.registered) entry.kind = row.name;
  }
  parts.clear = parts.clear.filter(kind => {
    const row = byKind.get(kind);
    if (row?.state === "checked" || qualified.has(kind)) return true;
    parts.notChecked.push({ kind: row && !row.registered ? row.name : kind, reason: row?.reasons.join("; ") || "Coverage unknown", value: row?.state === "warming" ? "insufficient" : "unknown", ranks: null });
    return false;
  });
  return parts;
}

/** @param {RunData} data @param {boolean} [stale] @param {LocalState} [local] @returns {DetectorRegister} */
export function detectorRegister(data, stale = false, local) {
  const scope = reportScope(data);
  const ready = comparisonReady(data, scope);
  const incidents = data.incidents.filter(item => typeof item?.kind === "string" && item.kind);
  const facts = checkFacts(scope.confirmed, incidents, ready ? data.status : null, data.pending);
  const ranks = scope.expected;
  /** @type {DetectorRow[]} */
  const rows = [];
  // The existing overview qualifies verified prefixes and subsets in clearStanding.
  const qualified = new Set();
  /** @type {Map<string, Incident[]>} */
  const byKind = new Map();
  for (const item of incidents) {
    if (!byKind.has(item.kind)) byKind.set(item.kind, []);
    byKind.get(item.kind)?.push(item);
  }
  for (const kind of new Set([...registered, ...byKind.keys(), ...facts.kinds.keys()])) {
    if (typeof kind !== "string" || !kind) continue;
    const findings = byKind.get(kind) ?? [];
    /** @type {DetectorRow} */
    const row = { kind, cls: classOf(findings[0] ?? { kind }), registered: Object.hasOwn(KIND_CLASS, kind),
      name: Object.hasOwn(KIND_CLASS, kind) ? kindWords(kind) : detectorLabel({kind}),
      findings, members: [], groups: 0, groupsTotal: 0, occurrences: null,
      affected: [], eligible: [],
      expected: ranks, state: "not_configured", through: null,
      historical: false, local: [], localAffected: [], localOccurrences: 0, localGroups: 0, reasons: [] };
    countGroups(row, scope, ready, data, stale);
    /** @type {string | undefined} */
    let declared;
    if (!row.registered) {
      row.state = "unknown";
      row.reasons.push("Unregistered detector.");
    } else if (serverKind(kind)) {
      const coverage = rankCoverage(row, scope, facts);
      declared = coverage.declared;
      if (coverage.sufficientPrefix && !data.old && kind !== "replica_drift") qualified.add(kind);
      const pending = new Set(row.members.filter(m => m.source === "pending").map(m => m.item.rank));
      if (pending.size) {
        row.eligible = row.eligible.filter(n => !pending.has(n));
        if (!row.eligible.length) row.through = null;
        row.reasons.push(READS_PENDING);
        if (row.state === "checked") row.state = "pending";
        qualified.delete(kind);
      }
      if (row.historical && !scope.earlier.size) row.reasons.push("Finding from a report that is no longer verified.");
    } else if (LIVENESS_KINDS.includes(kind)) watcher(row, data, scope);
    if (["duplicate_batches", "replica_drift", "replica_activation_mismatch"].includes(kind)) comparison(row, data, scope, ready);
    if (!row.groups && hasServerFindings(row)) {
      if (row.state === "checked" || row.state === "not_configured") row.state = "pending";
      row.reasons.push("Finding count supplied without a matching list.");
    }
    const offline = ["memory_imbalance", "traincheck_violation", "collective_hang", "collective_desync"].includes(kind);
    if (offline) Object.assign(row, suppliedCoverage(kind, local));
    if (!offline && (stale || data.old)) {
      row.state = "stale";
      row.reasons.unshift("Last read " + utcText(data.readAt));
    }
    row.reasons = [...new Set(row.reasons.map(text => text === declared ? text : preview(text)))];
    rows.push(row);
  }
  rows.sort((a, b) => Number(hasFindings(b)) - Number(hasFindings(a)));
  const pending = Boolean(data.pending || rows.some(row => !row.groups && hasServerFindings(row) ||
    row.members.some(member => member.source === "pending")));
  const groupsTotal = rows.reduce((n, row) => n + (row.groupsTotal ?? NaN), 0);
  return { rows, ranks: sorted([...ranks, ...rows.flatMap(row => [...row.affected, ...row.localAffected])]), total: registered.length, parts: checkedSummary(rows, facts, qualified),
    pending, checked: scope.stated && !pending && !stale && !data.old ? rows.filter(row => row.state === "checked").length : null,
    fired: rows.filter(row => row.registered && hasServerFindings(row)).length,
    groups: rows.reduce((n, row) => n + row.groups, 0), groupsTotal: Number.isSafeInteger(groupsTotal) ? groupsTotal : null,
    occurrences: rows.some(row => row.occurrences == null) ? null : rows.reduce((n, row) => n + (row.occurrences ?? 0), 0) };
}
