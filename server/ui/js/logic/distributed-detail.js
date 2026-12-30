/** @import { Incident } from "../../../types/evidence" */
/** @import { RunData } from "../../../types/app" */
import { object } from "./training-inputs.js";
import { duplicatePeers, probePeers, previousRanks } from "./rank-evidence.js";
import { comparisonRanks, comparisonReports, reportMatches } from "./reports.js";
import { findIncident, sameFinding, members, isIncidentStep, LIVENESS_KINDS } from "./incidents.js";
import { routeHash, runLocator } from "./routes.js";
/** @import { LocalState, LocalRelation, LocalTable } from "../../../types/local" */
/** @typedef {{name: string, facts: string[], tables: LocalTable[]}} Supplied */
import { heardAt, rankStateText, unknownFreshness, unwatched, STATE_WORDS } from "./ranks.js";
import { probeBlockSummary, suppliedCoverage, detectorStates, participants } from "./register.js";
import { relations } from "./local.js";
import { kindWords } from "./kinds.js";
import { rankList, utcText } from "./words.js";

/** @param {LocalState["subject"]} subject @param {LocalRelation} match @returns {Supplied[]} */
export function suppliedDetails(subject, match) {
  const report = subject?.summary ?? subject?.basis ?? subject;
  if (!report || report.source_kind === "devices" || report.source_kind === "traces") return [];
  const coverage = report.coverage;
  /** @type {Supplied[]} */
  const details = [];
  /** @type {Supplied[]} */
  const watches = [];
  for (const item of report.payload.findings) {
    const { kind, memory, collective, watchdog, traincheck } = item;
    if (!memory && !collective && !watchdog && !traincheck) continue;
    const name = kindWords(kind) + " · Finding " + item.index;
    const facts = [relations[match] + " · No live verdict"];
    /** @type {LocalTable[]} */
    const tables = [];
    if (watchdog) {
      facts.push("User supplied · " + report.generated_at_utc,
        "Source watchdog · " + (watchdog.written_at_ms == null ? "Time unknown" : watchdog.written_at_ms + " ms since epoch"),
        "Source assessment · " + (watchdog.assessment ?? "Unknown") +
          (watchdog.corroborated_by ? " · Corroborated in this report by " + watchdog.corroborated_by : ""));
      facts.push("Next check · Verify the last observed phase and recording time for each affected rank.");
      if (watchdog.missing_ranks.length || watchdog.missing_ranks_omitted)
        facts.push("Missing " + rankList(watchdog.missing_ranks, watchdog.missing_ranks_omitted));
      if (watchdog.ranks.length) tables.push({ title: "At the supplied observation", columns: ["Rank", "Attempt", "Last step", "Stopped"],
        rows: watchdog.ranks.map(r => [r.rank, r.attempt ?? "—", r.last_step ?? "—", r.stopped ? "Yes" : "No"]) });
    } else {
      const row = suppliedCoverage(kind, { subject, match }, true);
      if (row.state !== "unknown" && row.state !== match) facts.push("Coverage · " + detectorStates[row.state]);
      facts.push(...row.local);
    }
    if (memory) {
      const inputs = new Map(coverage.memory_inputs?.map(input => [input.rank, input]));
      facts.push((inputs.size ? "Python median · " : "Supplied median · ") + memory.median_peak_allocated + " bytes",
        inputs.size ? "Python rule · At least 1.25 times the median and at least 1 GiB above it." :
          "Rule verification unavailable · The report omits the memory inputs.",
        "Next check · Compare process allocator peaks with the shard layout, which the summary omits.");
      tables.push({ title: "Process peaks", columns: ["Rank", "Attempt", "Step", "Peak bytes", "Scope"],
        rows: Object.entries(memory.peak_allocated).map(([rank, peak]) => {
          const n = Number(rank);
          const input = inputs.get(n);
          return [n, input?.attempt ?? "—", input?.step ?? "—", peak, memory.ranks.includes(n) ? "Affected" : "Compared"];
        }) });
    }
    if (traincheck) {
      facts.push("TrainCheck · Distinct rules violated · " + traincheck.distinct_invariants_violated,
        "Rule names withheld. A dash marks a missing value.",
        "Next check · Inspect the original rule and its trace for each listed violation.");
      if (traincheck.multiple_files) facts.push("Multiple files can list the same rule.");
      tables.push({ title: "Listed violations", columns: ["Entry", "First step", "Last step", "Occurrences"],
        rows: traincheck.violations.map((v, i) => [i + 1, v.first_step ?? "—", v.last_step ?? "—", v.occurrences ?? "—"]) });
    }
    if (collective) {
      facts.push("Flight Recorder · " + (collective.collective ?? "Operation unknown") +
        " · Sequence " + (collective.collective_seq_id ?? "unknown"));
      facts.push(kind === "collective_desync"
        ? "Next check · Compare each rank’s operation sequence in the original dumps. The summary omits those traces."
        : "Next check · Verify the expected participants and which ranks entered the operation before the dump.");
      const dumped = new Set(coverage.flight_recorder?.dumped_ranks);
      const missing = new Set(collective.missing_ranks);
      if (collective.expected_ranks.length) tables.push({ title: "Expected participants", columns: ["Rank", "Dump", "At dump time"],
        rows: collective.expected_ranks.map(rank => [rank, dumped.has(rank) ? "Supplied" : "Missing",
          missing.has(rank) ? "Did not enter" : !dumped.has(rank) || collective.all_ranks_entered == null ? "Unknown" : "Entered"]) });
      else facts.push("Expected participants unknown.");
    }
    (watchdog ? watches : details).push({ name, facts, tables });
  }
  return details.concat(watches);
}

/** @param {unknown} value */
const number = value => typeof value === "number" && Number.isFinite(value) ? String(value) : "Unavailable";

/** @param {number | null | undefined} value */
const seconds = value => value != null && Number.isFinite(value) && value >= 0 ? value + " s" : "Unavailable";

/** @param {Incident} item @param {RunData} data */
function watcherDetail(item, { status, old }) {
  /** @type {[string, string][]} */
  const facts = [];
  const missing = members(item.missing_ranks);
  const affected = new Set(participants(item));
  const previous = previousRanks(status);
  const past = !status || unwatched(status, old) || unknownFreshness(status);
  const clock = status?.written_at_ms;
  facts.push(["Observation", (past ? "Last known" : "Watcher") + " · " + (clock == null ? "Time unknown" : utcText(clock))]);
  const entries = status?.ranks ?? [];
  const peers = entries.flatMap(entry => isIncidentStep(entry.rank) && !affected.has(entry.rank) &&
    !previous.has(entry.rank) && !status?.missing_ranks?.includes(entry.rank) ? [entry.rank] : []);
  for (const rank of [...affected].slice(0, 10).concat(peers.slice(0, 5))) {
    const own = affected.has(rank);
    const label = (own ? "Rank " : "Peer ") + rank;
    if (missing.includes(rank)) {
      facts.push([label, "Never connected"]);
      continue;
    }
    const found = entries.filter(r => r.rank === rank);
    if (found.length !== 1 || previous.has(rank) || status?.missing_ranks?.includes(rank)) {
      facts.push([label, "Current progress unavailable"]);
      continue;
    }
    const r = found[0];
    const heard = heardAt(r, status);
    const step = !r.attempt_without_steps && isIncidentStep(r.last_step) ? "step " + r.last_step : "No observed step";
    const state = r.state === "active" ? "Active at observation" : rankStateText(r.state && Object.hasOwn(STATE_WORDS, r.state) ? r.state : null, []);
    const progress = [state, "Attempt " + number(r.attempt), step];
    if (r.capture_stopped && r.state !== "capture_stopped") progress.push("Capture stopped");
    if (own) {
      progress.push("Since progress " + seconds(r.seconds_since_progress), "Last heard " + (heard === null ? "unknown" : utcText(heard)),
        "Silence limit " + seconds(r.silence_threshold_seconds), "Critical after " + seconds(r.critical_after_seconds));
    }
    facts.push([label, progress.join(" · ")]);
  }
  if (affected.size > 10 || peers.length > 5) facts.push(["Preview", "Up to 10 affected ranks and 5 peers"]);
  if (item.missing_ranks_omitted) facts.push(["Other missing ranks", number(item.missing_ranks_omitted)]);
  facts.push(["Configured limits", "Start " + seconds(status?.start_seconds) + " · Pause " + seconds(status?.pause_seconds) +
    " · Silence floor " + seconds(status?.silent_floor_seconds) + " · Critical " + seconds(status?.critical_seconds)]);
  for (const [phase, pause] of Object.entries(status?.pauses ?? {})) {
    const label = ["train", "eval", "checkpoint", "probe", "not_a_step"].includes(phase) ? phase : "Other";
    facts.push(["Pause · " + label, pause.count + " recorded · Total " + seconds(pause.total_seconds) + " · Last " + seconds(pause.last_seconds)]);
  }
  return { heading: "Progress at the watchdog observation", facts,
    note: "Intervals end when the watcher wrote this status. A missing rank has no observed step." };
}

/** @param {Incident} item Safe projection of the selected occurrence. @param {RunData} data */
export function distributedDetail(item, data) {
  const { status, runId: run } = data;
  if (!distributedGroup(item) && item.kind !== "replica_drift") return null;
  const links = runLocator(run) ? [{ label: "Inspect rank progress", href: routeHash({ view: "ranks", run }) }] : [];
  if (LIVENESS_KINDS.includes(item.kind)) return { ...watcherDetail(item, data), links };
  const replica = status?.replica;
  const reports = data.summary.ranks.map(({ rank, report }) => ({ ...report, rank }));
  const matched = comparisonRanks(replica, reports);
  const through = new Map(reports.flatMap(r => isIncidentStep(r.last_step) ? [[r.rank, r.last_step]] : []));
  /** @type {[string, string][]} */
  const facts = [];
  if (item.kind === "replica_activation_mismatch") {
    const probe = replica?.probe;
    const hit = matched && probe && probePeers(item, probe, through);
    const heading = "Replica probe outputs";
    facts.push(["Replica group", members(item.group).join(", ") || "Unavailable"]);
    if (!hit) return { heading, facts, links, note: "No eligible comparison could be verified for this launch, group and step." };
    facts.push(["Evidence", hit.evidence]);
    if (hit.peers.length) facts.push(["Compared ranks", hit.peers.join(", ")]);
    if (hit.missing.length) facts.push(["Missing peers", hit.missing.join(", ")]);
    const blocks = Array.isArray(item.blocks) ? item.blocks.filter(b => typeof b === "string") : [];
    facts.push(["Differing blocks", [probeBlockSummary(item), blocks.join(", ")].filter(Boolean).join(" · ") || "Unavailable"]);
    for (const block of blocks.slice(0, 3)) {
      const values = item.numbers?.[block];
      for (const rank of hit.peers.slice(0, 5)) {
        const row = values?.[rank];
        if (object(row)) facts.push([block + " · Rank " + rank,
          "Std " + number(row.std) + " · Max absolute " + number(row.abs_max) + " · Non-finite " + number(row.nonfinite)]);
      }
    }
    if (blocks.length > 3 || hit.peers.length > 5) facts.push(["Preview", "Up to 3 blocks and 5 ranks"]);
    const gaps = Object.entries(probe.not_compared?.by_why ?? {}).filter(([key, n]) =>
      ["launch", "missing", "one_rank", "device", "settings", "input", "no_replica_observation", "weights_differ",
        "parameters_not_recorded", "parameters_not_all_observed", "buffers_not_recorded", "buffers_differ", "blocks"].includes(key) && isIncidentStep(n));
    if (gaps.length) facts.push(["Not compared", gaps.map(([key, n]) => key.replaceAll("_", " ") + " × " + n).join(" · ")]);
    return { heading, facts, links, note: "The judge compares output signatures. Statistics describe the first reported difference. Gaps cover the full probe history." };
  }
  if (item.kind === "replica_drift") {
    const local = item.rank != null;
    const group = members(item.group);
    const names = Array.isArray(item.parameters) ? item.parameters.filter(p => typeof p === "string") : [];
    const spreads = object(item.parameters) ? Object.entries(item.parameters) : [];
    facts.push(["Replica group", group.join(", ") || "Unavailable"],
      ["Tolerance", number(local ? item.tolerance : matched ? replica?.tolerance : undefined)]);
    if (names.length || !spreads.length) facts.push(["Parameters", names.join(", ") || "Unavailable"]);
    for (const [name, row] of spreads.slice(0, 10)) {
      if (!object(row)) continue;
      facts.push([name, "Norm " + number(row.norm_spread) + " · Sum " + number(row.sum_spread) +
        " · Projection " + number(row.projection_spread) + (row.non_finite === true ? " · Non-finite" : "")]);
    }
    if (spreads.length > 10) facts.push(["Shown", "10 of " + spreads.length + " parameters"]);
    if (!spreads.length) facts.push(["Spread values", "Unavailable"]);
    if (!local && matched && typeof item.launch === "string" && item.launch && group.length && Array.isArray(replica?.steps)) {
      const gaps = replica.steps.filter(r => r?.launch === item.launch && isIncidentStep(r.step) &&
        members(r.group).join() === group.join() && members(r.missing).length);
      if (gaps.length) facts.push(["Missing peers", gaps.slice(0, 5).map(r => "Step " + r.step + " · " + rankList(members(r.missing))).join(" / ") +
        (gaps.length > 5 ? " · " + (gaps.length - 5) + " more steps" : "")]);
    }
    return { heading: local || item.source === "replica_spread" ? "Gathered parameter spreads" : "Replica fingerprints", facts, links,
      note: "A weight norm gives context only. The comparison cannot identify which replica has the intended value." };
  }
  const heading = "Batch hashes across data shares";
  const duplicate = matched && status && duplicatePeers(status, through);
  if (!duplicate || duplicate.step !== item.step || duplicate.count !== item.duplicated_steps ||
      members(item.ranks).join() !== duplicate.repeated.join() || members(item.ranks_compared).join() !== duplicate.covered.join()) {
    return { heading, facts, links, note: "Matching batch comparison unavailable." };
  }
  const { repeated, covered, step, count } = duplicate;
  const expected = new Set([...matched, ...members(status.missing_ranks)]);
  const excluded = [...expected].filter(n => !covered.includes(n));
  facts.push(["First match", "Step " + step + " · " + rankList(repeated)],
    ["Duplicate steps", String(count) + (count > 1 ? " · Last step unavailable" : "")],
    ["Compared ranks", covered.join(", ")], ["Excluded ranks", excluded.join(", ") || "None listed"]);
  const window = replica?.made_with?.duplicate_window;
  if (isIncidentStep(window)) facts.push(["Window per rank", "Up to " + window + " hashed steps"]);
  return { heading, facts, links, note: "The judge found matching hashes on different data shares. Only the first match names the ranks involved." };
}

/** @param {Incident} item */
export function distributedGroup(item) {
  return LIVENESS_KINDS.includes(item.kind) ||
    item.rank == null && ["replica_drift", "replica_activation_mismatch", "duplicate_batches"].includes(item.kind);
}

/** @param {RunData} data */
export function comparisonNotice(data) {
  return data.comparisonPending ? "Waiting for matching rank reports and comparison settings." : null;
}

// Only a read outage can keep a previously verified comparison on screen as last known.
/** @param {RunData} data @param {RunData | null | undefined} previous @param {string} key */
export function comparisonUnavailable(data, previous, key) {
  const failure = data.comparisonFailure;
  const replica = data.status?.replica;
  if (!failure || !previous || data.runId !== previous.runId || !replica || data.stepsChanged) return null;
  const prior = previous.incidents[findIncident(previous.incidents, key)];
  if (!prior || !sameFinding(prior, failure.item)) return null;
  const lost = new Set(data.reading.failed);
  const reports = [...data.reports, ...previous.reports.filter(r => lost.has(r.rank))];
  const current = new Map(data.ranks.map(rank => [rank.rank, rank]));
  if (reports.some(r => !reportMatches(r, current.get(r.rank)?.report, r.rank, current.get(r.rank)?.last_step))) return null;
  return comparisonReports(replica, reports) ? failure.problem : null;
}
