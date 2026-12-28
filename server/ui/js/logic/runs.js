import { ago, formatStep, joinWords, plural } from "./words.js";
import { coversStoredSteps } from "./checked.js";
import { coversParts, coversReport, hasCurrentReport, partsChanged, omittedRanks, staleComparison, summaryRanks } from "./reports.js";
import { joinRanks, runStanding } from "./verdict.js";
import { lastKnown } from "./freshness.js";

export function sortRuns(rows) {
  return rows
    .map((row, at) => ({ row, at }))
    .sort((a, b) =>
      Number(Boolean(b.row.look)) - Number(Boolean(a.row.look)) ||
      Number(Boolean(b.row.live)) - Number(Boolean(a.row.live)) ||
      (b.row.written || 0) - (a.row.written || 0) ||
      a.at - b.at)
    .map((entry) => entry.row);
}

export function listedStatus(run, status) {
  return { ...status, written_at_ms: Number.isFinite(status.written_at_ms) ? run.status_written_ms : null, summary: run.state === "unknown" ? status.summary : run.state };
}

export function movedAt(run, status) {
  if (Array.isArray(status?.ranks) && Number.isFinite(status.written_at_ms)) {
    const since = status.ranks.map((rank) => rank.seconds_since_progress).filter((age) => Number.isFinite(age) && age >= 0);
    if (since.length) return status.written_at_ms - Math.min(...since) * 1000;
  }
  return run.status_written_ms;
}

// Whether the listing's row of a run is another than the row its details were last read for (`kept`): another status, another
// last step, or other counts of incidents by class, which come from the ranks' reports and can change under the same status.
// Both are rows of the listing, never what the details said, so that two sources that disagree are not read at every listing.
export function rowChanged(run, kept) {
  const counts = (row) => JSON.stringify(Object.entries(row && typeof row === "object" ? row : {}).map(([name, count]) => [name, Number(count) || 0])
    .filter(([, count]) => count).sort());
  return kept.written !== run.status_written_ms || kept.last !== run.last_step || counts(kept.counts) !== counts(run.incidents);
}

export function rowView(options) {
  const { run, now } = options;
  const listed = run && run.incidents && typeof run.incidents === "object" ? Object.values(run.incidents).reduce((a, b) => a + (Number(b) || 0), 0) : 0;
  const covers = !options.kept || ((typeof options.kept.last !== "number" || !(run && typeof run.last_step === "number") ||
    options.kept.last >= run.last_step) && !(listed > 0 && options.kept.summary && !(options.kept.incidents || []).length));
  const kept = covers ? options.kept : undefined;
  const known = lastKnown(options.stale, now);
  const last = run && typeof run.last_step === "number" ? run.last_step : 0;
  const read = kept && kept.summary;
  const incidents = kept && kept.incidents ? kept.incidents : [];
  const first = kept && typeof kept.first === "number" ? Math.min(kept.first, last) : 0;
  const omitted = read && omittedRanks(read, kept.status);
  const ranks = read && summaryRanks(joinRanks(Array.isArray(read.ranks) ? read.ranks : [], kept.status), omitted);
  const standing = read ? runStanding({ incidents, ranks,
    status: kept.status, notRead: kept.notRead, first, last, omitted, parts: kept.parts, pending: kept.pending, old: options.old }) : null;
  const failed = Boolean(kept && kept.failed);
  const look = listed > 0 || Boolean(standing && standing.look);
  let category = "fine";
  if (look) category = "look";
  else if (failed) category = "failed";
  else if (!standing) category = "unread";
  else if (standing.partial) category = "partial";
  let mark = standing ? standing.mark : "unknown";
  let words = standing ? standing.words : failed ? "Could not be read" : "Not read yet";
  let counts = !standing ? (failed ? "not read" : "reading") : standing.partial ? standing.why : "none";
  let note = "";
  if (failed) {
    const error = kept.failed.error || {};
    note = "The latest read failed (" + (error.path || "a read") + (error.status ? " answered " + error.status : " had no answer") + ")" +
      (kept.at ? "; shown as last known, read " + ago(kept.at, now) : "") + ".";
    if (!look) {
      mark = "unknown";
      words = "Last known" + (kept.at ? ", read " + ago(kept.at, now) : "") + ": " + (standing ? standing.words : "nothing") + "; the latest read failed";
      if (standing && !standing.partial) counts = "none, as last known";
    }
  }
  if (known.stale) {
    mark = known.mark(mark);
    if (!failed) words = known.lead(words);
    else if (look) words = lastKnown({ lastGood: kept.at }, now).lead(words);
  }
  return { category, look, mark, words, counts, note, standing, judged: standing && standing.judged !== null && !kept.stepsChanged ? standing.judged : first - 1, first, last, incidents,
    live: known.live(Boolean(options.live) && coversStoredSteps(ranks, kept?.status), failed || kept?.pending) };
}

// The ranks whose reports the runs list reads of a run that would read clear, for `kept.parts`: only a report tells that the judge
// that wrote it is older than a check. Where the status holds a comparison of every rank by a judge that compares loss weighting,
// one report tells it of all: such a judge first judges again each rank whose report lacks a check of its own.
export function reportsAsked(run, kept) {
  if (rowView({ run, kept }).mark !== "clear") return [];
  const ranks = joinRanks(kept.summary.ranks, kept.status);
  const { covers, made_with: made } = kept.status.replica || {};
  const all = made?.loss_weighting === 1 && coversParts(kept.status.replica, ranks) && ranks.every(({ rank, report }) => coversReport(covers?.[rank], report));
  return (all ? ranks.slice(0, 1) : ranks).map(({ rank }) => rank);
}

export function comparisonChanged(summary, status, ranks = joinRanks(summary.ranks, status)) {
  const covers = status?.replica?.covers;
  const stored = ranks.filter((rank) => Number.isFinite(rank.last_step));
  const current = stored.filter(hasCurrentReport);
  return stored.some(partsChanged) || staleComparison(status?.replica, current.map(({ rank, report }) => ({ ...report, rank }))) ||
    current.some((rank) => !coversReport(covers?.[rank.rank], rank.report));
}

// A moving cursor can skip one known run and reveal another, leaving the count unchanged.
export function listingChanged(known, listed, token, reads) {
  return !token && reads > 1 && known.some((run) => !listed.has(run.run_id));
}

export function runsCounts(rows) {
  const counts = { total: rows.length, look: 0, failed: 0, unread: 0, partial: 0, fine: 0, live: 0 };
  for (const row of rows) {
    const category = row.category || (row.look ? "look" : row.failed ? "failed" : row.unread ? "unread" : row.partial ? "partial" : "fine");
    counts[category] += 1;
    if (row.live) counts.live += 1;
  }
  return counts;
}

export function runsReadNote(counts) {
  return [counts.failed ? plural(counts.failed, "run's latest read failed", "runs' latest reads failed") : "",
    counts.unread ? plural(counts.unread, "run", "runs") + " not read yet" : ""].filter(Boolean).join("; ");
}

export function runsSentence(rows, more, changed = false) {
  const counts = runsCounts(rows);
  const runs = more || changed ? "the " + plural(counts.total, "run", "runs") + " listed" : plural(counts.total, "run", "runs");
  const end = changed ? "; the listing changed while it was read." : more ? "; the store holds more runs." : ".";
  const rest = [];
  if (counts.partial) rest.push(formatStep(counts.partial) + (counts.partial === 1 ? " is" : " are") + " not judged whole");
  if (counts.failed) rest.push(formatStep(counts.failed) + " could not be read now");
  if (counts.unread) rest.push(formatStep(counts.unread) + (counts.unread === 1 ? " is" : " are") + " not read yet");
  if (counts.look > 0) return formatStep(counts.look) + " of " + runs + (counts.look === 1 ? " needs a look" : " need a look") + (rest.length ? "; " + joinWords(rest) : "") + end;
  if (rest.length) return "No run is known to need a look, but of " + runs + " " + joinWords(rest) + end;
  if (more || changed) return "None of " + runs + " needs a look, " + formatStep(counts.live) + " live" + end;
  return "No run needs a look. " + runs + ", " + formatStep(counts.live) + " live.";
}

const outcomes = {
  skipped: "Skipped", untouched: "Untouched", zero_lr: "Zero learning rate", zero_intent: "Zero intended change",
  rounded_away: "Rounded away", changed: "Stored value changed", master_only: "Only the master changed",
  unavailable: "Unavailable",
};

function fraction(count, denominator) {
  if (!denominator) return "unavailable (no comparable samples)";
  const percent = (100 * count / denominator).toFixed(2);
  return count + " of " + denominator + " (" + percent + "%)";
}

function validRounding(report) {
  const { name, dtype, sampled, requested, numel, master_policy, counts, samples, direct_nonzero: direct } = report;
  if (report.experimental !== true || !["measured", "partial", "unavailable"].includes(report.status) ||
    typeof name !== "string" || !name || new TextEncoder().encode(name).length > 256 ||
    report.layer !== name.split(".").slice(0, -1).join(".") || !["float16", "bfloat16"].includes(dtype) ||
    !["direct", "fp32_master"].includes(master_policy) || !Number.isSafeInteger(numel) || numel < 1 ||
    !Number.isInteger(requested) || requested < 1 || requested > 1024 || sampled !== Math.min(requested, numel) ||
    !Array.isArray(samples) || samples.length !== sampled || !counts || !direct) return false;
  const indices = new Set();
  for (const row of samples) {
    if (!row || !Number.isSafeInteger(row.index) || row.index < 0 || row.index >= numel || indices.has(row.index) ||
      typeof row.outcome !== "string" || !Object.hasOwn(outcomes, row.outcome)) return false;
    if (row.outcome !== "unavailable") {
      if (![row.old, row.stored].every(Number.isFinite) || report.applied !== (row.outcome !== "skipped")) return false;
      if (master_policy === "fp32_master" && ![row.master_old, row.master_new].every(Number.isFinite)) return false;
      if (report.applied && (report.rounding !== "nearest_even" || ![row.delta, row.pre_round].every(Number.isFinite))) return false;
      if ((row.outcome === "changed") !== (row.old !== row.stored)) return false;
      if (["rounded_away", "changed", "master_only"].includes(row.outcome) &&
        (!row.delta || row.touched !== true || !(report.lr > 0) || !Number.isFinite(report.lr))) return false;
      if (row.outcome === "rounded_away" && (row.pre_round === row.old || !Number.isFinite(row.spacing) ||
        row.spacing <= 0)) return false;
    }
    indices.add(row.index);
  }
  for (const key of Object.keys(outcomes)) {
    if (counts[key] !== samples.filter((r) => r.outcome === key).length) return false;
  }
  for (const [key, values] of [["old", report.previous], ["initial", report.start]]) {
    const pairs = samples.filter((s) => Number.isFinite(s[key]) && Number.isFinite(s.stored));
    if (!values || values.denominator !== pairs.length ||
      values.unchanged !== pairs.filter((s) => s[key] === s.stored).length) return false;
  }
  const status = counts.unavailable === sampled ? "unavailable" : counts.unavailable ? "partial" : "measured";
  if (report.status !== status || (status !== "measured" && (typeof report.reason !== "string" || !report.reason))) return false;
  const eligible = master_policy === "direct" ? counts.changed + counts.rounded_away : 0;
  if (![direct.below_spacing, direct.below_half, direct.ties].every((n) => Number.isInteger(n) && n >= 0 && n <= eligible) ||
    direct.below_half + direct.ties > direct.below_spacing) return false;
  return direct.denominator === eligible && direct.rounded_away === counts.rounded_away &&
    direct.rounded_away <= eligible && (master_policy !== "direct" || counts.master_only === 0);
}

export function roundingLines(report) {
  if (report && report.experimental === true && report.status === "unavailable" && Array.isArray(report.samples) &&
    report.samples.length === 0 && typeof report.reason === "string" && report.reason) {
    return ["Sampled update measurements unavailable — " + report.reason.slice(0, 256)];
  }
  if (!report || !validRounding(report)) return ["Sampled update measurements unavailable. Choose a valid local report up to 2 MiB."];
  const { name, dtype, sampled, numel, master_policy, counts, previous, start, direct_nonzero: direct } = report;
  return [
    "Layer " + (report.layer || "(root)") + " · " + name + " · " + dtype + " · " +
      (master_policy === "direct" ? "Direct storage" : "FP32 master"),
    sampled + " of " + numel + " elements sampled. Results describe only those elements.",
    "Rounded away among eligible direct updates — " + fraction(direct.rounded_away, direct.denominator),
    "Unchanged since the previous sample — " + fraction(previous.unchanged, previous.denominator),
    "Unchanged since the start — " + fraction(start.unchanged, start.denominator),
    ...Object.entries(outcomes).map(([key, label]) => label + " — " + fraction(counts[key], sampled)),
    ...(typeof report.reason === "string" ? ["Limited coverage — " + report.reason.slice(0, 256)] : []),
  ];
}
