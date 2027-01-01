/** @import { RankRead, RankTable, Observation, RankProgress, RankEvidence } from "../../../types/ranks" */
/** @import { RecordDescriptor, SamplePage, CatalogPage } from "../../../types/measurements" */
/** @import { InspectionPoint } from "../../../types/selection" */
/** @import { RanksData } from "../../../types/app" */
/** @import { JoinedRank } from "../../../types/evidence" */
/** @import { RunStatus, StatusRank } from "../../../types/api" */
import { inspectedHere, displacedBasis, inspectionBasis, trainingRow } from "./selection.js";
import { metricLabel } from "./catalog.js";
import { object } from "./training-inputs.js";
import { validUnits } from "./training-batches.js";
import { rankReading } from "./freshness.js";
import { partsChanged, hasCurrentReport, reportMatches } from "./reports.js";
import { comparisonReady, participants, probeExclusions } from "./register.js";
import { currentParameterReports, wholeSummaries } from "./parameters-reports.js";
import { joinRanks } from "./verdict.js";
import { judgedRanks } from "./checked.js";
import { ranksHeadline, ranksSentence, knownRanks, rankNotes, rankStateText, heardAt, unwatched } from "./ranks.js";
import { unreadLiveness } from "./status-read.js";
import { isIncidentStep, members, missingOnly, watchdogObservation } from "./incidents.js";
import { formatNumber, plural } from "./words.js";
import { kindWords } from "./kinds.js";

/** @param {unknown} n */
const seconds = n => typeof n === "number" && Number.isFinite(n) && n >= 0 ? n + " s" : "—";

const phases = new Set(["train", "eval", "checkpoint", "probe", "not_a_step"]);

/** @param {string | undefined} phase */
const phaseLabel = phase => !phase ? "—" : phases.has(phase) ? phase : "Other";

/** @param {RankRead | undefined} input @param {number} rank */
function ownedPage(input, rank) {
  const page = input?.samples.get(rank)?.tip;
  return Array.isArray(page?.rows) && page.rows.every(r => r?.rank === rank && r.run_id === input?.run) ? page : undefined;
}

/** @param {JoinedRank} rank @param {ReturnType<typeof rankMembership>} membership @param {RankRead} [input]
 * @param {import("../../../types/evidence").Report} [full] @returns {RankProgress} */
function progress(rank, membership, input, full) {
  const {status, entries, members, absent, expected} = membership;
  const watched = entries.get(rank.rank);
  const entry = members.get(rank.rank);
  const current = !!entry;
  const ownsSteps = current && entry.attempt === rank.attempt && !entry.attempt_without_steps;
  const observed = ownsSteps && isIncidentStep(entry.last_step) ? entry.last_step : null;
  const stateLabel = absent.has(rank.rank) ? "Not connected" : !current && rank.rank < expected ? "Not observed yet" :
    watched && !current ? "Previous job" : undefined;
  const state = stateLabel ? null : watched?.state || rank.state;
  const statusNotes = rankNotes(watched, rank.rank, status);
  const page = ownedPage(input, rank.rank);
  const tip = page?.stored_through;
  const held = page?.held;
  const notes = [];
  const valid = tip && isIncidentStep(tip.step) && Number.isSafeInteger(tip.attempt);
  const stored = ownsSteps && valid && tip.attempt === rank.attempt ? tip.step : null;
  if (valid && stored == null) notes.push("Store · attempt " + tip.attempt + " through " + tip.step);
  const holding = held && isIncidentStep(held.last_step) && isIncidentStep(held.rows) && held.rows > 0;
  if (holding) {
    notes.push("Held through " + held.last_step + " · attempt unknown");
  }
  if (!current) {
    if (watched) notes.push("Previous job · " + rankStateText(watched.state, statusNotes) +
      (isIncidentStep(watched.last_step) ? " · observed step " + watched.last_step : ""));
    if (isIncidentStep(rank.report?.last_step) && Number.isSafeInteger(rank.report.attempt)) {
      notes.push("Report · attempt " + rank.report.attempt + " through " + rank.report.last_step + " · coverage unconfirmed");
    }
    return { rank:rank.rank, current, comparable:false, pending:false, state, stateLabel, statusNotes, heardAt:heardAt(watched, status),
      attempt:null, phase:"—", observed:null, stored:null, judged:null, lag:null, notes };
  }
  let judged = null;
  if (entry?.capture_stopped) {
    const step = entry.capture_stopped.step;
    notes.push(step === null ? "Capture stopped before confirmation" :
      isIncidentStep(step) ? "Last confirmation at step " + step : "Capture stop step unknown");
  }
  const report = rank.report;
  const basis = { ...rank, entry, last_step: stored };
  const changed = partsChanged(basis);
  const superseded = full != null && !reportMatches(full, report, rank.rank, stored);
  const comparable = stored != null && observed === stored && !entry.capture_stopped && !changed && !superseded;
  const pending = !!page && !entry.capture_stopped && !!(holding ||
    observed != null && observed !== stored && page.stored_through !== undefined ||
    superseded && stored != null && isIncidentStep(full.last_step));
  if (report && (report.history_changed || stored != null && changed)) {
    notes.push("Training history changed · judged range unknown");
  } else if (superseded) {
    notes.push("Report changed · waiting for matching status");
  } else if (entry && hasCurrentReport(basis) && isIncidentStep(report?.last_step) && report.attempt === rank.attempt &&
      stored != null && report.last_step <= stored) {
    judged = report.last_step;
    if (judged < stored) notes.push(judged + 1 === stored ? "Unjudged step " + stored : "Unjudged range " + (judged + 1) + "–" + stored);
  } else if (report && input) {
    notes.push(isIncidentStep(report.last_step) && report.attempt === rank.attempt ?
      "Report through " + report.last_step + " · coverage unconfirmed" : "Judgment unconfirmed");
  }
  if (entry?.ended?.state === "closed" && entry.ended.outcome !== "raised") {
    notes.push(entry.ended.outcome === "closed" ? "Closed normally" : "Closed · training outcome unknown");
  } else if (entry?.state === "finished" && !entry.ended) notes.push("Training outcome unknown");
  return { rank:rank.rank, current, comparable, pending, state, statusNotes, heardAt:heardAt(entry, status), attempt:rank.attempt,
    phase:phaseLabel(entry.phase), observed, stored, judged, lag:null, notes };
}

/** @param {RankEvidence} view @param {RunStatus} status @param {string[]} notRead */
function watcher(view, status, notRead) {
  const factor = Number.isFinite(status.silent_factor) ? " · Factor " + status.silent_factor : "";
  view.configuration = "Configured · Start " + seconds(status.start_seconds) + " · Pause " + seconds(status.pause_seconds) +
    " · Silence floor " + seconds(status.silent_floor_seconds) + factor + " · Critical " + seconds(status.critical_seconds);
  const visible = new Set(view.rows.filter(row => row.current).map(row => row.rank));
  const intervals = status.ranks.filter(r => r.rank != null && visible.has(r.rank) &&
    (r.phase_seconds != null || r.seconds_since_progress != null || r.heartbeat_age_seconds != null));
  const limits = status.ranks.filter(r => r.rank != null && visible.has(r.rank));
  if (limits.length) view.tables.push({ diagnostic: true, title: "Watchdog thresholds · start limit applies before the first training step",
    columns: ["Rank", "Silence after stepping", "Critical after quiet in this state"], rows: limits.map(r =>
      [r.rank ?? "—", seconds(r.silence_threshold_seconds), seconds(r.critical_after_seconds)]) });
  if (intervals.length) view.tables.push({ diagnostic: true, title: "Watchdog intervals at last status",
    columns: ["Rank", "In phase", "Since progress", "Since heartbeat"], rows: intervals.map(r =>
      [r.rank ?? "—", seconds(r.phase_seconds), seconds(r.seconds_since_progress), seconds(r.heartbeat_age_seconds)]) });
  const pauses = Object.entries(status.pauses ?? {});
  if (pauses.length) view.tables.push({ diagnostic: true, title: "Recorded pauses", columns: ["Phase", "Count", "Total", "Longest", "Last"],
    rows: pauses.map(([phase, v]) => [phaseLabel(phase), v.count, seconds(v.total_seconds), seconds(v.max_seconds), seconds(v.last_seconds)]) });
  if (unreadLiveness(notRead, status)) return;
  for (const event of status.incidents ?? []) {
    if (event.kind !== "rank_silent" && event.kind !== "job_stalled") continue;
    const { step } = watchdogObservation(event, status);
    const label = missingOnly(event) ? " · Job step " : " · Step ";
    view.notes.push("Watchdog · " + kindWords(event.kind) + (isIncidentStep(step) ? label + step : ""));
  }
}

/** @param {RunStatus | null} status */
export function previousRanks(status) {
  return new Set(status?.restart?.flatMap(item => object(item) && item.previous_job === true &&
    isIncidentStep(item.rank) ? [item.rank] : []));
}

/** @param {RanksData} model */
export function rankMembership(model) {
  const { ranks, status, retry } = rankReading(model);
  const entries = new Map(status?.ranks.map(entry => [entry.rank, entry]));
  const previous = previousRanks(status);
  const absent = new Set(status?.missing_ranks?.filter(isIncidentStep));
  const members = new Map([...entries].filter(([n]) => n != null && !previous.has(n) && !absent.has(n)));
  const listed = new Set(ranks.map(rank => rank.rank));
  const missing = retry ? [] : [...absent].filter(n => !listed.has(n));
  const unobserved = [];
  const world = status?.world_size;
  let observed = 0, waiting = 0;
  const expected = !retry && isIncidentStep(world) && world > 0 && world <= 100000 && !status?.missing_ranks_omitted &&
      status?.ranks.every(rank => isIncidentStep(rank.rank)) &&
      !model.notRead?.some(k => ["world_size","missing_ranks","missing_ranks_omitted","ranks[].rank","ranks[]"].includes(k)) ? world : 0;
  for (let n = 0; n < expected; ++n) {
    if (members.has(n)) observed++;
    else if (!absent.has(n)) {
      waiting++;
      if (!listed.has(n) && unobserved.length < 100) unobserved.push(n);
    }
  }
  return { ranks, status, entries, members, absent, world, missing, unobserved, expected, waiting, observed, retry };
}

/** @param {RanksData} model @param {ReturnType<typeof rankMembership>} membership @param {RankProgress[]} rows */
function headline(model, membership, rows) {
  const { ranks, status, members, world, waiting, observed } = membership;
  if (world && world > 100000) return "Declared world size " + world + " · rank membership unverified.";
  const listed = ranks.flatMap((rank, i) => rows[i].stateLabel ? [] : [{ ...rank,
    last_step:rows[i].state === "capture_stopped" ? rows[i].stored : rank.last_step }]);
  const shown = status && { ...status, ranks:status.ranks.filter(entry => entry.rank == null || members.has(entry.rank))
    .map(entry => entry.state === "capture_stopped" ? { ...entry, last_step:null } : entry) };
  if (waiting && world) {
    const stops = knownRanks(listed, shown).filter(row => row.state === "capture_stopped");
    return observed + " of " + world + " ranks observed · " + waiting + " unobserved." +
      (stops.length ? " " + ranksSentence(stops) : "");
  }
  return ranksHeadline(listed, shown, Boolean(model.token), model.notRead);
}

/** @param {RanksData} model */
export function rankHeadline(model) {
  return rankEvidence(model).headline;
}

/** @param {RanksData} model @param {RankRead} [input] @returns {RankEvidence} */
export function rankEvidence(model, input) {
  const membership = rankMembership(model);
  const { ranks, status, missing, unobserved, world, waiting } = membership;
  const reports = new Map(input?.reports.map(report => [report.rank, report]));
  const rows = ranks.map(rank => progress(rank, membership, input, reports.get(rank.rank)));
  const pending = !!status && !status.abandoned && !unwatched(status, model.old) && rows.some(row => row.pending);
  /** @type {RankEvidence} */
  const view = { headline:headline(model, membership, rows), rows, missing, unobserved, pending, tables: [], notes: [], summary: [] };
  if (status) {
    if (isIncidentStep(world) && world && world <= 100000) view.summary.push("Watchdog expects " + plural(world, "rank", "ranks"));
    if (waiting > 100) view.notes.push(unobserved.length + " of " + waiting + " unobserved ranks shown separately.");
    watcher(view, status, model.notRead);
  }
  return view;
}

/** @param {RanksData} model @param {RankEvidence} evidence */
export function rankJudgeInputs(model, evidence) {
  const { ranks, status } = rankReading(model);
  return joinRanks(ranks.map((row,i) => ({ ...row, report:evidence.rows[i].current ? row.report : null,
    last_step:evidence.rows[i].stored })), status);
}

/** @param {CatalogPage | undefined} catalog @param {JoinedRank} row */
export function rankBoundary(catalog, row) {
  if (!catalog?.scan_complete || catalog.next_page_token || !["ledger","mixed","listed"].includes(catalog.membership ?? "")) return;
  const found = catalog.items.filter(/** @returns {d is RecordDescriptor} */ d => d.reader === "record" &&
    d.family === "training" && d.name === "boundary" && d.rank === row.rank && d.attempt === String(row.attempt));
  const d = found[0];
  if (found.length === 1 && d.complete && d.attachment === "training" && d.status === "available" &&
      d.last?.step === String(row.last_step) && "launch_ordinal" in d && isIncidentStep(d.launch_ordinal)) {
    return { d, ordinal: d.launch_ordinal, generation: catalog.generation };
  }
}

/** A valid boundary without a stamp can use the first stamp of this attempt.
 * @param {NonNullable<ReturnType<typeof rankBoundary>>} boundary @param {SamplePage | undefined} page
 * @param {string | undefined} step @param {RunStatus | null} status */
export function peerLaunch({d, ordinal, generation}, page, step, status) {
  if (!page?.complete || page.generation !== generation || page.thinned ||
      page.descriptor.family !== "training" || page.descriptor.name !== "boundary" ||
      page.descriptor.attempt !== d.attempt || page.status !== "available" || !page.items.length ||
      step != null && (page.next_page_token || page.items.length !== 1 || page.items[0].step !== step)) return;
  let stamp = null;
  for (const item of page.items) {
    if (item.attempt !== d.attempt || item.displaced || item.seq != null || item.ordinal != null ||
        item.status !== "available" || item.projection_omitted || !object(item.value)) return;
    const { phase, batch_plan: plan, batch_units: units } = item.value;
    if (phase !== undefined && phase !== "train" || object(plan) && plan.world_size != null &&
        plan.world_size !== status?.world_size || !validUnits(units)) return;
    if (units.launch_ref === undefined) continue;
    if (typeof units.launch_ref !== "string" || !/^[a-f0-9]{64}$/.test(units.launch_ref) ||
        stamp !== null && stamp !== units.launch_ref) return;
    stamp = units.launch_ref;
  }
  return stamp === null ? null : stamp + "/" + ordinal;
}

/** @param {RankEvidence} view @param {RankRead} input @param {RankProgress[]} peers */
function recordedPeers(view, input, peers) {
  const page = input.replicas;
  if (page?.status !== "available" || page.generation !== input.catalog?.generation) return;
  const current = new Map(peers.map(row => [row.rank, row]));
  const progress = page.items.filter(item => item.type === "rank_progress" && item.status === "available");
  /** @type {RankTable} */
  const ranges = { title:"Recorded replica ranges", columns:["Step", "Ranks", "Parameter", "Component", "Min", "Max"], rows:[] };
  for (const item of page.items) {
    if (!("inputs" in item) || !item.value || item.status !== "available" ||
        !item.inputs.some(ref => ref.rank === item.rank && ref.attempt === item.attempt && ref.step === item.step) ||
        item.inputs.some(ref => String(current.get(ref.rank)?.attempt) !== ref.attempt)) continue;
    const { members, group, entity } = item.value;
    if (item.type === "rank_progress" && progress.length === 1 && Array.isArray(members) &&
        members.length === peers.length && item.inputs.length === peers.length) {
      const lags = new Map();
      for (const member of members) {
        if (!object(member) || typeof member.rank !== "number" || typeof member.lag !== "string" ||
            !/^(0|[1-9]\d*)$/.test(member.lag) || !isIncidentStep(Number(member.lag))) continue;
        const row = current.get(member.rank);
        if (row && String(row.attempt) === member.attempt && String(row.stored) === member.step &&
            item.inputs.some(ref => ref.rank === row.rank && ref.step === member.step)) lags.set(row.rank, Number(member.lag));
      }
      if (lags.size === peers.length) for (const row of peers) row.lag = lags.get(row.rank);
    }
    if (item.type !== "replica_comparison" || !Array.isArray(group) || !Array.isArray(item.value.ranges) ||
        group.length < 2 || new Set(group).size !== group.length || group.length !== item.inputs.length ||
        !group.every(rank => item.inputs.some(ref => ref.rank === rank && ref.step === item.step &&
          Number(item.step) <= Number(current.get(rank)?.stored)))) continue;
    const label = metricLabel(entity) ?? "—";
    for (const [index, pair] of item.value.ranges.entries()) {
      if (!Array.isArray(pair) || pair.length !== 2 || !pair.every(Number.isFinite) || pair[0] > pair[1]) continue;
      if (ranges.rows.length >= 256) {
        view.notes.push("Showing the first 256 recorded replica ranges.");
        view.tables.push(ranges);
        return;
      }
      ranges.rows.push([item.step, group.join(", "), label, index + 1, pair[0], pair[1]]);
    }
  }
  if (ranges.rows.length) view.tables.push(ranges);
}

/** @param {RankEvidence} view @param {RanksData} model @param {RankRead} input */
export function rankPeers(view, model, input) {
  const { run, samples, pin, catalog } = input;
  /** @type {RankTable} */
  const localNorms = { title:"Local gradients at stored steps", columns:["Rank", "Step", "Local L2", "Host step (ms)"], rows:[] };
  const { ranks, status, retry } = rankReading(model);
  const eligible = !retry && !unwatched(status, model.old) && status?.run_id === run &&
    new Set(ranks.map(row => row.rank)).size === ranks.length;
  /** @type {Map<string, RankProgress[]>} */
  const launches = new Map();
  /** @type {Map<number,InspectionPoint>} */
  const selected = new Map();
  for (const [index,row] of view.rows.entries()) {
    const rank = ranks[index];
    const sample = samples.get(row.rank);
    const tip = sample?.tip?.stored_through;
    if (!eligible || !row.comparable || !sample || !tip || row.stored == null) continue;
    const basis = inspectionBasis([rank], rank.rank);
    const local = { run, rank: row.rank, basis, sample: { step: String(row.stored), attempt: String(rank.attempt) } };
    const record = trainingRow(sample.tip ?? null, local);
    if (!record) continue;
    const duration = measuredMs(record.step_time);
    if (norm(record.grad_norm) || duration != null) localNorms.rows.push([row.rank, row.stored,
      norm(record.grad_norm) ? record.grad_norm : "—", duration ?? "—"]);
    if (pin?.rank === row.rank && pin.run === run && pin.sample.attempt === local.sample.attempt &&
        pin.series === "grad_norm" && !pin.stale && !pin.pending && !pin.displaced && pin.at != null &&
        !displacedBasis(pin.basis, basis) && (!pin.generation || pin.generation === catalog?.generation)) {
      row.notes.push("Pinned · step " + pin.sample.step + " · gradient " + (norm(pin.reading) ? formatNumber(pin.reading) : "unavailable"));
    }
    if (!pin) row.target = local;
    if (!sample.launch || row.phase !== "train") continue;
    const peers = launches.get(sample.launch) ?? [];
    peers.push(row);
    launches.set(sample.launch, peers);
    if (pin && sample.pinnedLaunch === sample.launch && sample.atPin?.stored_through?.step === tip.step &&
        sample.atPin.stored_through.attempt === tip.attempt) {
      const point = { ...local, launch: sample.launch, generation: catalog?.generation,
        sample: { ...local.sample, step: pin.sample.step } };
      if (trainingRow(sample.atPin ?? null, point)) selected.set(row.rank, point);
    }
  }
  let matched = false;
  /** @type {RankTable} */
  const timing = { title:"Host step duration · matched updates", columns:["Ranks", "Step", "Peers", "Min (ms)", "Max (ms)", "Spread (%)"], rows:[] };
  for (const peers of launches.values()) {
    if (peers.length < 2) continue;
    matched = true;
    const max = Math.max(...peers.map(row => Number(row.stored)));
    if (catalog?.calculation_reads) {
      if (!model.token && peers.length === status?.world_size) recordedPeers(view, input, peers);
    } else for (const row of peers) row.lag = max - Number(row.stored);
    const names = peers.map(row => row.rank).join(", ");
    view.summary.push("Matched training launch · ranks " + names + " · " + catalog?.membership);
    const durations = peers.map(row => measuredMs(samples.get(row.rank)?.tip?.rows[0]?.step_time));
    if (peers.every(row => row.stored === max) && durations.every(n => n != null && n > 0)) {
      const lo = Math.min(...durations.map(Number)), hi = Math.max(...durations.map(Number));
      timing.rows.push([names, max, peers.length, lo, hi, Number(((hi - lo) / hi * 100).toFixed(3))]);
    }
  }
  const total = view.rows.filter(row => row.current).length;
  if (samples.size < total) view.notes.push("Exact readings requested for " + samples.size + " of " + total + " current ranks.");
  const unread = [...samples.values()].filter(sample => !sample.tip).length;
  if (unread) view.notes.push("Store read unavailable for " + plural(unread, "rank", "ranks") + ".");
  if (!matched && ranks.length > 1) view.summary.push("Launch unconfirmed · rank-local progress only");
  if (timing.rows.length) view.tables.push(timing);
  if (localNorms.rows.length) view.tables.push(localNorms);
  if (!pin) return;
  const from = selected.get(pin.rank);
  if (from && pin.run === run && pin.sample.attempt === from.sample.attempt && !displacedBasis(pin.basis, from.basis ?? null) &&
      (pin.launch == null || pin.launch === from.launch) && (pin.peerLaunch == null || pin.peerLaunch === from.launch) &&
      (pin.generation == null || pin.generation === from.generation) &&
      !pin.group && !pin.members && pin.sample.seq == null && pin.sample.ordinal == null && pin.available !== false &&
      (!pin.status || pin.status === "available")) {
    for (const row of view.rows) {
      const to = selected.get(row.rank);
      if (!to || to === from) continue;
      const scoped = { ...pin, launch: from.launch, generation: from.generation };
      const point = inspectedHere({ pin: scoped }, to, { from, to });
      // The launch authorizes this switch. The destination is still an ordinary rank-local training update.
      if (point && typeof to.launch === "string") row.target = { run, rank: point.rank, sample: point.sample, history: point.history,
        generation: point.generation, peerLaunch: to.launch, origin: pin, basis: to.basis };
    }
  }
  if (!view.rows.some(row => row.target)) view.notes.push("No verified peer at the pinned update.");
}

/** @param {RankEvidence} view @param {RanksData} model @param {RankRead} input */
export function rankComparisons(view, model, input) {
  const { run: runId, reports } = input;
  const { status, ranks: listed, retry } = rankReading(model);
  const replica = status?.replica;
  const ranks = judgedRanks(rankJudgeInputs(model, view), reports);
  const pending = retry || !!model.token || status?.run_id !== runId || unwatched(status, model.old) ||
    ranks.length !== reports.length || ranks.length !== status.ranks.length ||
    ranks.some(row => !isIncidentStep(row.last_step) || row.entry?.last_step !== row.last_step);
  const current = currentParameterReports({ runId, ranks, reports, status, old:model.old, stepsChanged:retry, pending });
  if (!replica || pending || !comparisonReady(model, {whole:current.reports.length === ranks.length, confirmed:current.reports})) {
    if (listed.length > 1 || replica) view.notes.push(model.token ? "Rank comparisons unavailable · load the remaining ranks." :
      "Rank comparisons unavailable · matching reports and training parts required.");
    return;
  }
  const through = new Map(current.reports.map(r => [r.rank, Number(r.last_step)]));
  const checks = checkedPeers(status, through);
  if (checks.rows.length) view.tables.unshift(checks);
  const probe = replica.probe;
  if (probe?.v === 2 && Array.isArray(probe.incidents) && isIncidentStep(probe.incidents_total) &&
      probe.incidents_total > probe.incidents.length) {
    view.notes.push("Reported probe incidents · " + probe.incidents.length + " of " + probe.incidents_total + " listed");
  }
  if (probe?.v === 2 && isIncidentStep(probe.steps?.count) && isIncidentStep(probe.compared?.count) &&
      probe.steps.count >= probe.compared.count) {
    view.notes.push("Probe updates · " + probe.compared.count + " compared · " +
      (probe.steps.count - probe.compared.count) + " unmatched");
  }
  view.tables.push(...wholeSummaries(current.whole, through));
}

/** @param {unknown} n @returns {n is number | "nan" | "inf"} */
function norm(n) {
  return typeof n === "number" && Number.isFinite(n) && n >= 0 || n === "inf" || n === "nan";
}

/** @param {unknown} duration */
function measuredMs(duration) {
  return typeof duration === "number" && Number.isFinite(duration * 1000) && duration >= 0 ? duration * 1000 : null;
}

/** @param {RunStatus} status @param {Map<number,number>} through */
export function duplicatePeers(status, through) {
  const { replica, duplicate_batches: duplicate } = status;
  const unread = Object.values(replica?.columns_not_read ?? {});
  const covered = members(status.ranks_compared);
  const repeated = members(duplicate?.ranks);
  if (!unread.some(v => v?.data_json != null) && duplicate && isIncidentStep(duplicate.step) && isIncidentStep(duplicate.duplicated_steps) && duplicate.duplicated_steps &&
      repeated.length >= 2 && covered.join() === members(duplicate.ranks_compared).join() && covered.every(n => through.has(n)) &&
      repeated.every(n => covered.includes(n) && Number(through.get(n)) >= Number(duplicate.step))) {
    return { step:duplicate.step, count:duplicate.duplicated_steps, repeated, covered };
  }
}

/** @param {RunStatus} status @param {Map<number,number>} through
 * @returns {RankTable} */
function checkedPeers(status, through) {
  const { replica } = status;
  /** @type {(number|string)[][]} */
  const rows = [];
  const unread = Object.values(replica?.columns_not_read ?? {});
  const duplicate = duplicatePeers(status, through);
  if (duplicate) rows.push(["Duplicate batches", duplicate.step, duplicate.repeated.join(", "), "—",
    plural(duplicate.count, "step", "steps") + " · ranks compared " + duplicate.covered.join(", ")]);
  if (Array.isArray(replica?.steps)) for (const fact of replica.steps) {
    if (!isIncidentStep(fact?.step)) continue;
    const group = members(fact.group);
    const missing = members(fact.missing);
    const complete = !unread.some(v => v?.extra_json != null) && fact.coverage === "complete" &&
      (fact.missing === undefined || Array.isArray(fact.missing) && !fact.missing.length) && group.length > 1 &&
      typeof fact.launch === "string" && fact.launch && group.every(n => Number(through.get(n)) >= Number(fact.step));
    const label = complete && fact.fingerprints === "agree" ? "Fingerprints agree" :
      complete && fact.fingerprints === "drift" ? "Fingerprint drift" : "Insufficient";
    rows.push(["Replica", fact.step, group.join(", ") || "—", missing.join(", ") || "—", label]);
  }
  const probe = replica?.probe;
  if (probe?.v === 2 && Array.isArray(probe.incidents)) {
    for (const hit of probe.incidents) {
      const result = probePeers(hit, probe, through);
      if (result && isIncidentStep(hit.step)) rows.push(["Probe mismatch", hit.step, result.peers.join(", ") || "—", result.missing.join(", ") || "—", result.evidence]);
    }
  }
  return { title:"Judged peer comparisons", columns:["Check", "Step", "Ranks", "Missing", "Evidence"], rows };
}

/** @param {import("../../../types/evidence").Incident} hit
 * @param {NonNullable<import("../../../types/evidence").Replica["probe"]>} probe @param {Map<number,number>} through */
export function probePeers(hit, probe, through) {
  if (probe.v !== 2 || !Array.isArray(probe.incidents)) return;
  const entries = probe.differ?.entries;
  const count = probe.differ?.count;
  const eligible = probe.compared?.can_raise;
  const compared = probe.compared?.count;
  const steps = probe.steps?.count;
  if (hit?.kind !== "replica_activation_mismatch" || !isIncidentStep(hit.step)) return;
  if (!probe.differ && !probe.compared && probe.not_sent === "over_cap" && isIncidentStep(probe.incidents_total) && probe.incidents_total > 0) {
    return { peers: [], missing: [], evidence: "Reported · details not sent" };
  }
  const group = members(hit.group);
  if (!Array.isArray(entries) || !group.length || typeof hit.launch !== "string" || !hit.launch ||
      !isIncidentStep(steps) || !isIncidentStep(compared) || !isIncidentStep(eligible) ||
      eligible < 1 || eligible > compared || compared > steps) return;
  const matches = entries.filter(e => e?.launch === hit.launch && e.step === hit.step && members(e.group).join() === group.join());
  const named = participants(hit);
  const match = matches[0];
  const total = probe.incidents_total ?? probe.incidents.length;
  const omitted = !match && isIncidentStep(count) && count > entries.length && count <= compared &&
    isIncidentStep(total) && total >= probe.incidents.length && total <= eligible && total <= count;
  if (!omitted && (matches.length !== 1 || match.can_raise !== true || match.result !== "differ")) return;
  const peers = omitted ? named : members(match.compared);
  if (match?.observed !== undefined && members(match.observed).join() !== peers.join()) return;
  const missing = group.filter(n => !peers.includes(n));
  if (omitted && !peers.length) {
    return { peers: [], missing: [], evidence: "Reported · peer details omitted" };
  }
  if (peers.length < 2 || peers.some(n => !group.includes(n) || !(Number(through.get(n)) >= Number(hit.step))) ||
      named.length && named.join() !== peers.join() || !omitted && missing.join() !== members(match.missing).join()) return;
  const excluded = match && probeExclusions(match);
  return { peers, missing, evidence: omitted ? "Reported · comparison details omitted" :
    excluded ? "Partial · " + excluded : missing.length ? "Partial" : "Compared group" };
}

/** @param {Observation | undefined} before @param {Observation} after */
export function rankProgress(before, after) {
  if (!before || before.attempt !== after.attempt || before.phase !== after.phase || before.step > after.step ||
      !(after.time > before.time)) return null;
  return { steps: after.step - before.step, seconds: after.time - before.time };
}

/** @param {RankEvidence} view @param {RanksData} model @param {Map<number,Observation>} previous @param {number} time */
export function observedProgress(view, model, previous, time) {
  /** @type {Map<number,Observation>} */
  const next = new Map();
  if (rankReading(model).retry || unwatched(model.status, model.old)) return next;
  /** @type {RankTable} */
  const table = { title:"Observed progress · browser clock", columns:["Rank","From step","To step","Steps","Elapsed (s)"], rows:[] };
  for (const row of view.rows) {
    if (!row.comparable || row.observed == null || row.attempt == null || row.phase !== "train") continue;
    const now = { step:row.observed, phase:row.phase, time, attempt:row.attempt };
    const before = previous.get(row.rank);
    const change = rankProgress(before, now);
    if (before && change && change.steps > 0) {
      table.rows.push([row.rank, before.step, now.step, change.steps, Number(change.seconds.toPrecision(4))]);
    }
    next.set(row.rank, now);
  }
  if (table.rows.length) view.tables.push(table);
  return next;
}

/** @param {RanksData} model @param {number | undefined} selected @param {InspectionPoint | null | undefined} pin */
export function rankWindow(model, selected, pin) {
  const wanted = new Set([selected, pin?.rank]);
  const priority = model.ranks.filter(row => wanted.has(row.rank));
  return [...priority, ...model.ranks.slice(-100).filter(row => !wanted.has(row.rank)).slice(priority.length - 100)];
}
