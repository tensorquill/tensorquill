import { ago, formatStep, joinWords, plural } from "./words.js";
import { coversStoredSteps } from "./checked.js";
import { coversParts, coversReport, hasCurrentReport, partsChanged, omittedRanks, staleComparison, summaryRanks } from "./reports.js";
import { joinRanks, runStanding } from "./verdict.js";
import { captureOutcome, isLive, raisedLines } from "./ranks.js";
import { lastKnown, stateNow } from "./freshness.js";
import { visibleText } from "./guidance.js";
import { runLocator, withheld } from "./routes.js";
import { incidentSpan } from "./incidents.js";
import { kindWords } from "./kinds.js";

// Initial listing and paging share one admission rule. Withheld IDs never join the reader cache.
export function admitRuns(before, rows) {
  const seen = new Set(before.map((run) => run.run_id));
  const added = [];
  let withheld = 0;
  for (const run of Array.isArray(rows) ? rows : []) {
    if (!runLocator(run?.run_id)) withheld++;
    else if (!seen.has(run.run_id)) {
      seen.add(run.run_id);
      added.push(run);
    }
  }
  return { runs: before.concat(added), added, withheld, seen };
}

export function runLabel(value) {
  if (typeof value !== "string" || !value) return "";
  if (withheld(value) || !/^[\p{L}\p{M}\p{N}\p{Cf}\p{Cc} ._()-]+$/u.test(value) || /(?:password|token|secret|bearer|credential|api[_ -]?key)\b/i.test(value)) return "Label withheld";
  const points = Array.from(visibleText(value));
  return points.length <= 160 ? points.join("") : points.slice(0, 159).join("") + "…";
}

export function matchingRuns(rows, query) {
  const match = query.trim().toLowerCase();
  if (!match) return rows;
  return rows.filter(({ run }) => runLocator(run.run_id) && [run.run_id, runLabel(run.name), runLabel(run.project)]
    .some((text) => text !== "Label withheld" && text.toLowerCase().includes(match)));
}

function listedFinding(view, kept, known) {
  const first = view.incidents[0];
  const finding = first ? kindWords(first.kind) + (Number.isSafeInteger(first.step) ? " · Step " + formatStep(first.step) : "") : "";
  const raised = raisedLines(kept?.status);
  return [finding, ...raised].filter(Boolean).map((text) => known.fact(text));
}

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

function tally(counts) {
  return JSON.stringify(Object.entries(counts || {}).map(([name, count]) => [name, Number(count) || 0])
    .filter(([, count]) => count).sort());
}

// Compare listings for scheduling, independently of the evidence returned for a request.
function sameListing(run, kept) {
  return kept.last === run.last_step && tally(kept.counts) === tally(run.incidents);
}

export function rowChanged(run, kept) {
  return kept.written !== run.status_written_ms || !sameListing(run, kept);
}

// A listed step is the request position. Summary, rank reads and occurrences can
// all cross it before the detail read completes, including on a rewind.
function fitsRange(last, detail) {
  if (!Number.isSafeInteger(last) || last !== detail.summary.last_step || detail.first > last) return false;
  const beyond = (step) => step != null && (!Number.isSafeInteger(step) || step > last);
  if (detail.starts?.some((row) => beyond(row?.through) || beyond(row?.step))) return false;
  if (detail.status?.ranks?.some((rank) => beyond(rank.last_step))) return false;
  if (detail.summary.ranks?.some((rank) => beyond(rank.last_step) ||
    (rank.report && rank.report.attempt === rank.attempt && beyond(rank.report.last_step)))) return false;
  return !(detail.incidents || []).some((item) => {
    const span = incidentSpan(item);
    return beyond(span.last) || (item.step != null && span.first < (detail.first ?? 0));
  });
}

// The lowest rank can retain training rows across a restart. Its range can stand
// in for progress only before the run has a status.
export function trainingRange({ summary, status, starts }) {
  const last = summary.last_step ?? starts?.[0]?.through ?? starts?.[0]?.step ?? null;
  const beforeStatus = !status && summary.state == null && !summary.ranks?.some((rank) => rank.attempt != null || rank.last_step != null);
  const progress = beforeStatus ? last : summary.last_step ?? null;
  const noSteps = Boolean(summary.last_step === null && status?.ranks?.every((rank) => rank.last_step === null) &&
    summary.ranks?.every((rank) => rank.last_step === null));
  return { last, progress, noSteps };
}

export function listedEntry(run, read) {
  const counted = Object.values(run.incidents || {}).some((count) => count > 0);
  const matches = read?.summary && sameListing(run, read);
  const noSteps = Boolean(matches && run.last_step === null && trainingRange(read).noSteps);
  const conflict = Boolean(matches && !noSteps && !fitsRange(run.last_step, read));
  const kept = matches && !conflict && (noSteps || !counted || read.incidents?.length) ? read : null;
  const attention = counted || Boolean((noSteps || conflict) && !read.failed && read.incidents?.length);
  return { run, kept, noSteps, conflict, attention, failure: read?.failed };
}

export function rowView(options) {
  return presentRow(listedEntry(options.run, options.kept), options.now, options.stale, options.old, options.live);
}

function presentRow(entry, now, stale, old, live) {
  const { run, kept, noSteps, attention, conflict, failure } = entry;
  const state = stateNow(run.state, kept?.status, old);
  const known = lastKnown(kept?.at < stale?.lastGood ? { lastGood: kept.at } : stale, now);
  const last = run.last_step ?? null;
  const read = !noSteps && kept?.summary;
  const incidents = read && kept.incidents ? kept.incidents : [];
  const first = last === null ? null : kept?.first ?? 0;
  const omitted = read && omittedRanks(read, kept.status);
  const ranks = read && summaryRanks(joinRanks(Array.isArray(read.ranks) ? read.ranks : [], kept.status), omitted);
  const standing = read ? runStanding({ incidents, ranks,
    status: kept.status, notRead: kept.notRead, first, last, omitted, parts: kept.parts, pending: kept.pending, old }) : null;
  const failed = Boolean(failure);
  const look = attention || Boolean(standing?.look);
  let category = "fine";
  if (look) category = "look";
  else if (failed) category = "failed";
  else if (noSteps || conflict) category = "partial";
  else if (!standing) category = "unread";
  else if (standing.partial) category = "partial";
  let mark = standing ? standing.mark : "unknown";
  let words = standing ? standing.words : failed ? "Could not be read" : "Not read yet";
  let counts = !standing ? (failed ? "not read" : "reading") : standing.partial ? standing.why : "none";
  if (noSteps || conflict) {
    mark = "not_checked";
    counts = (look ? "Finding reported. " : "") + (noSteps ? "No training step in the latest status." : "Step range unconfirmed.");
    words = counts;
  }
  let note = "";
  if (failed) {
    const error = failure.error || {};
    note = "The latest read failed (" + (error.path || "a read") + (error.status ? " answered " + error.status : " had no answer") + ")" +
      (kept?.at != null ? "; shown as last known, read " + ago(kept.at, now) : "") + ".";
    if (!look && standing) {
      mark = "unknown";
      words = "Last known" + (kept.at != null ? ", read " + ago(kept.at, now) : "") + ": " + standing.words + "; the latest read failed";
      if (!standing.partial) counts = "none, as last known";
    }
  }
  if (known.stale) {
    mark = known.mark(mark);
    if (!failed) words = known.lead(words);
    else if (look && kept) words = lastKnown({ lastGood: kept.at }, now).lead(words);
  }
  return { category, look, conflict, noSteps, mark, words, counts, note, standing, failed, state, moved: movedAt(run, kept?.status),
    judged: first === null ? null : standing && standing.judged !== null && !kept.stepsChanged ? standing.judged : first - 1, first, last, incidents,
    live: known.live((live ?? isLive(state)) && coversStoredSteps(ranks, kept?.status), failed || kept?.pending) };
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
  const counts = { total: rows.length, look: 0, raised: 0, failed: 0, unread: 0, partial: 0, fine: 0, live: 0 };
  for (const row of rows) {
    const category = row.category || (row.look ? "look" : row.failed ? "failed" : row.unread ? "unread" : row.partial ? "partial" : "fine");
    counts[category] += 1;
    if (row.raised) counts.raised += 1;
    if (category === "look" && row.view?.failed) counts.failed += 1;
    if (category !== "partial" && (row.view?.conflict || row.view?.noSteps)) counts.partial += 1;
    if (row.live) counts.live += 1;
  }
  return counts;
}

export function runsReadNote(counts) {
  return [counts.failed ? plural(counts.failed, "run's latest read failed", "runs' latest reads failed") : "",
    counts.unread ? plural(counts.unread, "run", "runs") + " not read yet" : ""].filter(Boolean).join("; ");
}

export function runsSentence(rows, more, changed = false, withheld = 0) {
  const counts = runsCounts(rows);
  const runs = more || changed ? "the " + plural(counts.total, "run", "runs") + " listed" : plural(counts.total, "run", "runs");
  const end = changed ? "; the listing changed while it was read." : more ? "; the store holds more runs." : ".";
  const rest = [];
  if (counts.partial) rest.push(formatStep(counts.partial) + (counts.partial === 1 ? " is" : " are") + " not judged whole");
  if (counts.failed) rest.push(formatStep(counts.failed) + " could not be read now");
  if (counts.unread) rest.push(formatStep(counts.unread) + (counts.unread === 1 ? " is" : " are") + " not read yet");
  if (withheld || counts.raised) {
    const scope = withheld ? plural(counts.total, "visible run", "visible runs") : runs;
    const result = counts.look ? plural(counts.look, "needs a look", "need a look") : counts.raised ? null : "none known to need a look";
    if (counts.raised) rest.unshift(plural(counts.raised, "run reported a training exception", "runs reported training exceptions"));
    return [scope, result, ...rest, formatStep(counts.live) + " live"].filter(Boolean).join(" · ") + end;
  }
  if (counts.look > 0) return formatStep(counts.look) + " of " + runs + (counts.look === 1 ? " needs a look" : " need a look") + (rest.length ? "; " + joinWords(rest) : "") + end;
  if (rest.length) return "No run is known to need a look, but of " + runs + " " + joinWords(rest) + end;
  if (more || changed) return "None of " + runs + " needs a look, " + formatStep(counts.live) + " live" + end;
  return "No run needs a look. " + runs + ", " + formatStep(counts.live) + " live.";
}

// Each row uses the listing and detail pair published together. A later poll cannot
// change this snapshot while a peer is outstanding or the user filters the table.
export function listingModel(listing, stale, now) {
  const { entries, token, changed, withheld, readsOn } = listing;
  const known = lastKnown(stale, now);
  const rows = sortRuns(entries.map((entry) => {
    const { run, kept, old, failure } = entry;
    const { state, moved, ...view } = presentRow(entry, now, stale, old);
    const readAt = kept?.at ?? null;
    const lastGood = stale || failure ? readAt : null;
    const evidence = lastGood != null ? lastKnown({ lastGood }, now) : known;
    return { run, state, view, readAt, lastGood, raised: captureOutcome(state, kept?.status).raised, findings: listedFinding(view, kept, evidence),
      labels: [run.project, run.name].map(runLabel).filter(Boolean).join(", "),
      category: view.category, look: view.look, live: view.live, written: run.status_written_ms,
      moved, failed: failure?.at };
  }));
  const counts = runsCounts(rows);
  const note = runsReadNote(counts);
  const heading = rows.length ? runsSentence(rows, Boolean(token), changed, withheld) : "No displayable runs in this listing.";
  const omissions = withheld ? known.fact(plural(withheld, "run withheld", "runs withheld") + " for privacy.") : null;
  const visible = rows.map(({ run, labels, findings, state, view, failed }) =>
    [run.run_id, labels, findings, state, run.last_step, run.ranks, run.incidents, view, failed]);
  return { rows, known, readsOn, token, listedAt: listing.listedAt, live: counts.live > 0, headline: known.lead(heading), omissions,
    note: withheld && note ? "Visible runs, " + note : note, signature: [visible, token, changed, withheld, readsOn] };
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
