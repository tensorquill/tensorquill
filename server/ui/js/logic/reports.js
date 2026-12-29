import { capital, formatStep, plural, rankList, stepText } from "./words.js";

// How many ranks of the run its summary leaves out. It lists the lowest that the store holds and counts the others, those of an earlier,
// larger job (`leftOut`) among them.
export function omittedRanks(summary, status) {
  const omitted = summary && summary.ranks_omitted > 0 ? summary.ranks_omitted : 0;
  if (!omitted || typeof status?.world_size !== "number") return omitted;
  const next = Math.max(...summary.ranks.map((rank) => rank.rank)) + 1;
  const size = Math.max(status.world_size, next);
  return Math.min(omitted, size - next + (status.ranks || []).filter((entry) => entry.rank >= size).length);
}

export const PARTS_CHANGED = "The stored training parts have changed since this report was judged.";

function validParts(report) {
  const count = report?.training_parts;
  return count === undefined ? ![9, 10].includes(report?.judge_revision) : Number.isSafeInteger(count) && count > 0;
}

// A known forward gap leaves a judged prefix. At the same step a late part
// can change the whole history, including which earlier steps were replaced.
export function partsChanged(rank) {
  return !validParts(rank?.report) || rank?.report?.history_changed === true ||
    (rank?.report?.behind === true && !(rank.report.last_step < rank.last_step));
}

export function hasCurrentReport(rank) {
  return reportMatchesAttempt(rank) && !partsChanged(rank) && rank.entry?.capture_stopped == null && !rank.thresholdIssue;
}

export const OTHER_THRESHOLDS = "the ranks' reports were not judged under the same thresholds";
const MISSING_THRESHOLDS = "the report thresholds are missing or unusable";

export function thresholdIssue(ranks) {
  return (ranks || []).find((rank) => rank?.thresholdIssue)?.thresholdIssue;
}

export function markThresholds(ranks, invalid, disagree) {
  if (!invalid.size && !disagree) return ranks;
  return ranks.map((rank) => hasCurrentReport(rank) && (disagree || invalid.has(rank.rank))
    ? { ...rank, thresholdIssue: invalid.has(rank.rank) ? MISSING_THRESHOLDS : OTHER_THRESHOLDS } : rank);
}

// A group names the first listed rank with the same thresholds in this response alone.
export function summaryRanks(ranks, incomplete, verified) {
  if (incomplete) return ranks.map((rank) => hasCurrentReport(rank) ? { ...rank, thresholdIssue: READS_PENDING } : rank);
  const groups = new Set();
  const invalid = new Set();
  for (const rank of ranks.filter(hasCurrentReport)) {
    const group = rank.report.threshold_group;
    // A server without the group field still has full reports on the run page.
    if (group === undefined && verified?.has(rank.rank)) continue;
    if (!Number.isSafeInteger(group) || group < 0 || group > rank.rank) invalid.add(rank.rank);
    else if (upToDate(rank)) groups.add(group);
  }
  return markThresholds(ranks, invalid, groups.size > 1);
}

// A stop limits coverage even if the report belongs to the current attempt.
export function reportMatchesAttempt(rank) {
  if (!(rank && rank.report && typeof rank.report.last_step === "number" && Number.isFinite(rank.report.last_step))) return false;
  if (rank.entry === null) return false;
  const entry = rank.entry || null;
  if (entry?.attempt_without_steps === true) return false;
  const expected = entry ? (typeof entry.attempt === "number" ? entry.attempt : 0) : rank.attempt;
  const attempt = rank.report.attempt;
  if (typeof expected === "number" || typeof attempt === "number") return expected === attempt;
  return true;
}

export function unreportedRanks(ranks) {
  return (ranks || []).filter((rank) => rank && !hasCurrentReport(rank)).map((rank) => rank.rank);
}

export function earlierReports(ranks) {
  return (ranks || []).filter((rank) => rank && rank.report && typeof rank.report.last_step === "number" && !hasCurrentReport(rank)).map((rank) => rank.rank);
}

function upToDate(rank) {
  return hasCurrentReport(rank) && !(typeof rank.last_step === "number" && rank.report.last_step < rank.last_step);
}

export function firstStepRank(ranks) {
  const numbers = (ranks || []).map((rank) => rank && rank.rank).filter((rank) => typeof rank === "number" && Number.isFinite(rank));
  return numbers.length ? Math.min(...numbers) : null;
}

// The step a run's stored steps begin at: the lowest that a rank read so far begins at, by the first rows read (`starts`) and by the
// attempts read of each rank.
export function firstStored(starts, attempts) {
  const steps = [...starts.map((row) => row?.step), ...attempts.map((rank) => rank.segments[0]?.first)].filter((step) => typeof step === "number");
  return steps.length ? Math.min(...steps) : 0;
}

export function judgeHint(ranks, last) {
  if (last === null || (ranks || []).some(reportMatchesAttempt)) return null;
  if (earlierReports(ranks).length) return { command: false, text: "The judge has not yet reported on the ranks' latest attempts." };
  return { command: true, text: "Start the server with its judge, with the flags this one was given" };
}

function omittedWords(omitted) {
  return plural(omitted, "rank", "ranks") + " of the run not read";
}

export function judgedThrough(ranks, last, first, reading) {
  // An intentionally summary-only view asks for zero reports. A requested full read
  // that is still missing cannot establish the last step judged for the run.
  if (readingWhy(reading)) return null;
  const judged = (ranks || []).filter(hasCurrentReport);
  if (!judged.length) return null;
  if (unreportedRanks(ranks).length) return (typeof first === "number" ? first : 0) - 1;
  const behind = judged
    .filter((rank) => typeof rank.last_step === "number" && rank.report.last_step < rank.last_step)
    .map((rank) => rank.report.last_step);
  return behind.length ? Math.min(...behind) : last;
}

export const READS_PENDING = "Waiting for the incident list, reports and comparison to agree.";

const REPORT_FACTS = ["attempt", "last_step", "steps", "rebuilds"];

export function reportMatches(report, summary, rank, storedStep) {
  if (!report || typeof report !== "object" || !summary || typeof summary !== "object") return false;
  if (rank !== undefined && report.rank !== undefined && report.rank !== rank) return false;
  if (report.training_parts !== summary.training_parts || partsChanged({ report, last_step: storedStep }) ||
      partsChanged({ report: summary, last_step: storedStep })) return false;
  return REPORT_FACTS.every((key) => typeof summary[key] !== "number" || report[key] === summary[key]);
}

function earlierOf(reading) {
  return reading && Array.isArray(reading.earlier) ? reading.earlier : [];
}

export function earlierWords(earlier) {
  if (!earlier || !earlier.length) return "";
  const steps = earlier.map((entry) => entry.step).filter((step) => typeof step === "number");
  const low = steps.length ? Math.min(...steps) : null;
  const high = steps.length ? Math.max(...steps) : null;
  const through = low === null ? "" : low === high ? " through step " + formatStep(low) : " through steps " + formatStep(low) + " to " + formatStep(high);
  return "what " + rankList(earlier.map((entry) => entry.rank)) + " checked is shown from " + (earlier.length === 1 ? "its report" : "their reports") + through;
}

function withEarlier(text, reading) {
  const earlier = earlierWords(earlierOf(reading));
  return earlier ? text + "; " + earlier : text;
}

export function readingWhy(reading) {
  if (!reading || !(reading.total > 0)) return "";
  const failed = Array.isArray(reading.failed) ? reading.failed : [];
  if (failed.length) return withEarlier("the " + (failed.length === 1 ? "report of " : "reports of ") + rankList(failed) + " could not be read", reading);
  if (reading.pending > 0 || earlierOf(reading).length) {
    return withEarlier(formatStep(reading.read) + " of " + plural(reading.total, "rank's report", "ranks' reports") + " read so far", reading);
  }
  return "";
}

export function reportsReadNote(reading) {
  if (!reading || !(reading.total > 0)) return "";
  const failed = Array.isArray(reading.failed) ? reading.failed : [];
  const parts = [];
  if (reading.pending > 0 || failed.length) {
    parts.push("Read from " + formatStep(reading.read) + " of " + plural(reading.total, "rank's report", "ranks' reports") +
      (reading.pending > 0 ? " so far; the others are being read." : "."));
  }
  if (failed.length) parts.push("The " + (failed.length === 1 ? "report of " : "reports of ") + rankList(failed) + " could not be read, so what " +
    (failed.length === 1 ? "it" : "they") + " checked is not known.");
  const earlier = earlierOf(reading);
  if (earlier.length) {
    parts.push(capital(earlierWords(earlier)) + " until " + (earlier.length === 1 ? "its current report is" : "their current reports are") + " read.");
  }
  if (reading.omitted > 0) parts.push("The run's summary leaves out " + plural(reading.omitted, "rank", "ranks") + ", whose reports were not read.");
  return parts.join(" ");
}

export function readingSentence(options) {
  const { first, last, reading } = options;
  return "No incident in " + stepText(first, last) + ", but what was checked is not known whole: " + readingWhy(reading) + ".";
}

export { earlierOf, omittedWords, upToDate, withEarlier };

export function coversReport(mark, report) {
  return Array.isArray(mark) && mark.length === 2 && mark[0] === (report.attempt ?? 0) && mark[1] === report.last_step;
}

// The map must have exactly one count for each covered rank. Older comparisons
// without a map may be used only with reports that also predate part counts.
export function coversParts(replica, ranks) {
  const counts = replica?.training_parts;
  if (counts === undefined) return ![9, 10].includes(replica?.made_with?.judge_revision) &&
    ranks.every(({ report }) => report?.training_parts === undefined && validParts(report));
  if (!counts || typeof counts !== "object" || Array.isArray(counts)) return false;
  const covered = Object.keys(replica.covers || {});
  return covered.length === Object.keys(counts).length && covered.every((rank) => Number.isSafeInteger(counts[rank]) && counts[rank] > 0) &&
    ranks.every(({ rank, report }) => report?.training_parts === counts[rank]);
}

// Accept the judge's comparison only for the exact inputs shown with it.
function comparisonRanks(replica, reports) {
  if (!replica || replica.remake_pending || replica.not_made || replica.waiting ||
      !Array.isArray(reports) || !reports.length || reports.length !== Object.keys(replica.covers || {}).length) return null;
  if (!coversParts(replica, reports.map((report) => ({ rank: report?.rank, report })))) return null;
  const ranks = new Set();
  for (const report of reports) {
    const rank = report?.rank;
    const mark = replica.covers[rank];
    if (report?.history_changed === true || report?.behind === true || ranks.has(rank) ||
        !Array.isArray(mark) || mark[0] !== report?.attempt || mark[1] !== report?.last_step) return null;
    ranks.add(rank);
  }
  return ranks;
}

export function staleComparison(replica, reports) {
  // A summary with a damaged marker has behind but no count.
  const marked = replica?.training_parts !== undefined || [9, 10].includes(replica?.made_with?.judge_revision) ||
    reports?.some((report) => report?.training_parts !== undefined || partsChanged({ report }));
  return marked && !comparisonRanks(replica, reports);
}

function currentOf(status, reports, name) {
  const replica = status?.replica;
  const result = replica?.[name];
  if (!result || replica.made_with?.[name] !== 1) return null;
  const ranks = comparisonRanks(replica, reports);
  return ranks ? { result, ranks } : null;
}

// The whole job's side of a batch plan, by the same rule.
export function currentPlan(status, reports) {
  const result = currentOf(status, reports, "batch_plan")?.result;
  const { categories, check, incidents, not_checked: gaps } = result || {};
  return result?.v === 1 && categories?.units && categories.plan_inconsistent && Array.isArray(incidents) && Array.isArray(gaps) &&
    incidents.every((i) => i?.kind === "batch_plan_mismatch" && Array.isArray(i.ranks)) && gaps.every((g) => g && typeof g === "object") &&
    check?.value === (gaps.length ? "unavailable" : "checked") ? result : null;
}

export function currentWeighting(status, reports) {
  const current = currentOf(status, reports, "loss_weighting");
  if (!current) return null;
  const { result, ranks } = current;
  const { check, compared, missing, last, incidents, not_checked: gaps } = result;
  if (!last || !check || !Number.isInteger(compared) || compared < 0 || !Number.isInteger(missing) || missing < 0 ||
      check.records !== compared || check.value !== (missing ? "unavailable" : "checked") ||
      !Array.isArray(incidents) || incidents.length > Math.min(1, compared) ||
      incidents.some(i => i?.kind !== "loss_weighting_mismatch") ||
      !Array.isArray(gaps) || gaps.some(g => g?.check !== "loss_weighting" || !Number.isInteger(g.records) || g.records < 1) ||
      gaps.reduce((n, g) => n + g.records, 0) !== missing) return null;
  if (!missing && (!compared || !Array.isArray(last.ranks) || last.ranks.length !== ranks.size ||
      !last.ranks.every((r, i) => r === i && ranks.has(r)))) return null;
  return result;
}
