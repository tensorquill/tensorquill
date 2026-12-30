/** @import { CatalogPage, SamplePage, RecordDescriptor, RowsQuery, PanelPage } from "../../../types/measurements" */
/** @typedef {{rank:number, attempt:number, step:number}} Tip */
/** @typedef {"backward" | "training"} Family */
/** @typedef {{catalog:CatalogPage, page?:SamplePage, at:number, failed?:boolean} | "loading" | "failed"} Reading */
/** @typedef {Partial<Record<Family, Reading>>} Recent */
import { formatNumber, utcText } from "./words.js";
import { hasCurrentReport } from "./reports.js";
import { serverLines, verdictLines } from "./verdict.js";
import { previousRanks } from "./rank-evidence.js";
import { measurementMatches } from "./catalog.js";
import { count } from "./training-inputs.js";
import { trainingReadPlan } from "./training-window.js";
/** @import { RunData } from "../../../types/app" */
/** @import { LocalState } from "../../../types/local" */
/** @import { DetectorRegister } from "../../../types/register" */
/** @typedef {Record<string, string | number | boolean | null>} Cells */
import { aggregate } from "./local.js";
import { judgmentScope } from "./service-health.js";
import { classOf, KIND_CLASS } from "./kinds.js";
import { isIncidentStep, LIVENESS_KINDS, ownAttempt } from "./incidents.js";
import { comparisonReady, detectorRegister, participants } from "./register.js";

/** @param {unknown} value */
const number = value => isIncidentStep(value) ? value : null;

/** @param {RunData["reports"][number] | undefined} report */
function usesPreClip(report) {
  const trend = report && "gradient_trend" in report && report.gradient_trend;
  return !!trend && typeof trend === "object" && "series" in trend && trend.series === "clip_grad_norm";
}

/** @param {RunData["incidents"][number]} item @param {RunData["reports"][number] | undefined} report */
function preClipFinding(item, report) {
  return item.kind === "grad_spike" && report && isIncidentStep(report.attempt) &&
    ownAttempt(item) === report.attempt && usesPreClip(report);
}

/** @param {RunData["incidents"][number]} item @param {RunData["reports"][number] | undefined} report */
export function preClipMagnitude(item, report) {
  return preClipFinding(item, report) && typeof item.grad_norm === "number" && Number.isFinite(item.grad_norm) && item.grad_norm >= 0
    ? formatNumber(item.grad_norm) : null;
}

/** @param {RunData} data */
export function overviewSignature(data) {
  return [data.listed?.incidents, data.reports.map(usesPreClip)];
}

/** @param {string} name @param {Cells[]} rows */
function table(name, rows) {
  if (!rows.length) return "";
  const headings = Object.keys(rows[0]);
  const widths = headings.map(key => Math.max(3, key.length, ...rows.map(row => String(row[key] ?? "—").length)));
  const lines = rows.map(row => headings.map((key, i) => String(row[key] ?? "—").padEnd(widths[i])));
  return ["## " + name, "", headings.map((key, i) => key.padEnd(widths[i])).join(" | "),
    widths.map(w => "-".repeat(w)).join(" | "), ...lines.map(line => line.join(" | ").trimEnd())].join("\n");
}

/** @param {RunData} data @param {DetectorRegister} register @param {boolean} changing @param {boolean} past */
function evidence(data, register, changing, past) {
  const sources = new Map(register.rows.flatMap(row => row.members.map(m => [m.item, m.basis])));
  const states = data.incidents.map(item => {
    const source = sources.get(item) ?? "pending";
    return source !== "current" ? source : changing ? "pending" : past ? "historical" : "current";
  });
  const current = states.indexOf("current");
  const historical = states.filter(source => source === "historical").length;
  const pending = states.filter(source => source === "pending").length;
  const detected = states.filter((_, i) => !LIVENESS_KINDS.includes(data.incidents[i].kind));
  const confirmed = Object.freeze(states.flatMap((source, i) => source === "current" ? [i] : []));
  const verdictLabel = !detected.length || detected.includes("current") ? "" :
    detected.every(source => source === "historical") ? "Previous findings · " : "Pending confirmation · ";
  const leadIndex = !data.incidents.length ? null : Math.max(0, current);
  const limited = Array.from({ length: Math.min(256, states.length) }, (_, i) => i);
  if (current >= limited.length) limited[limited.length - 1] = current;
  const findings = limited.map(i => {
    const item = data.incidents[i];
    return {
      kind: typeof item.kind === "string" && Object.hasOwn(KIND_CLASS, item.kind) ? item.kind : "unregistered",
      class: classOf(item), source: states[i],
      scope: LIVENESS_KINDS.includes(item.kind) ? "watchdog" : isIncidentStep(item.rank) ? "rank" : "run",
      rank: number(item.rank), attempt: number(ownAttempt(item)), step: number(item.step), ranks: new Set(participants(item)).size,
    };
  });
  const leadLabel = current >= 0 || leadIndex === null ? "" :
    findings[0]?.source === "historical" ? "Previous finding · " : "Pending confirmation · ";
  const detectors = register.rows.filter(r => r.registered).map(r => ({
    kind: r.kind, state: r.state, eligible: r.eligible.length, expected: r.expected.length,
    groups: r.groups, total: r.groupsTotal, occurrences: r.occurrences, local_groups: r.localGroups,
  }));
  return { findings, detectors, leadIndex, leadLabel, verdictLabel, confirmed, historical, pending };
}

// Keep equality of unread reasons without copying their text into either format.
/** @param {RunData} data @param {ReturnType<typeof judgmentScope>["scope"]} scope */
function limitations(data, scope) {
  /** @type {Map<unknown, number>} */
  const reasons = new Map();
  /** @type {{rank:number|null, cause:string, reason:number|null}[]} */
  const rows = [];
  let omitted = 0;
  /** @param {number | null} rank @param {string} cause @param {unknown} [reason] */
  function add(rank, cause, reason) {
    if (rows.length === 256) {
      omitted++;
      return;
    }
    rows.push({ rank, cause, reason: cause === "incidents_not_read" ? reasons.get(reason) ?? null : null });
  }
  if (data.notRead?.includes("incidents")) {
    const status = Symbol();
    reasons.set(status, 1);
    add(null, "incidents_not_read", status);
  }
  for (const [n, report] of scope.reports) {
    const unread = new Set();
    const checks = new Set();
    for (const entry of Array.isArray(report.not_checked) ? report.not_checked : []) {
      if (entry?.check === "incidents_not_read") unread.add(entry.reason ?? null);
      else checks.add(typeof entry?.check === "string" ? entry.check : null);
    }
    if (!Array.isArray(report.incidents) || report.incidents.some(item => !item || typeof item.kind !== "string" || !item.kind)) {
      unread.add(Symbol());
    }
    for (const reason of unread) {
      if (!reasons.has(reason)) reasons.set(reason, reasons.size + 1);
      add(number(n), "incidents_not_read", reason);
    }
    for (const check of checks) {
      const known = check && (Object.hasOwn(KIND_CLASS, check) ||
        ["batch_plan_missing", "flight_recorder", "traincheck", "cuda", "cuda_memory", "columns_not_read"].includes(check));
      add(number(n), known ? check : "other_check");
    }
  }
  return { rows, omitted, distinct: reasons.size };
}

/** @param {LocalState | undefined} local @returns {{info:Cells, blocks:Cells[]}} */
function supplied(local) {
  if (!local?.subject) return { info: { source: local?.busy ? "reading" : local?.error ? "read_failed" : "not_supplied" }, blocks: [] };
  const input = aggregate(local.subject);
  const basis = input.basis ?? input;
  const omissions = typeof basis.omissions === "object" ? basis.omissions : null;
  const blocks = ["carried", "not_recorded", "not_from_records", "not_in_judged_evidence", "not_in_stored_reports"]
    .flatMap(cause => basis.blocks?.[cause] ? [{ cause, count: basis.blocks[cause] }] : []);
  const info = { source: input.source, relation: local.match, version: input.source_version, ranks: input.ranks_in_scope,
    observations: input.observations ?? null, limited: input.limited_observations ?? null,
    findings: basis.findings ?? null, unread_incident_reasons: basis.unread_incidents ?? null,
    omitted_findings: omissions?.findings ?? null, omitted_observations: typeof input.omissions === "object" ? null : input.omissions ?? null,
    records: basis.records ?? null, lines_left_out: basis.lines_left_out ?? null, unread_records: basis.unread_records ?? null };
  return { info, blocks };
}

/** @param {RunData} data @param {boolean} stale @param {LocalState | undefined} local @param {DetectorRegister} register */
function snapshot(data, stale, local, register) {
  const { parts, total } = register;
  const { scope, judgment, past, membership: launch, changing } = judgmentScope(data, stale);
  const { findings, detectors, leadIndex, leadLabel, verdictLabel, confirmed, historical, pending } = evidence(data, register, changing, past);
  const previous = previousRanks(data.status);
  const known = !changing && !scope.ambiguous && launch.expected > 0;
  const membership = {
    world_size: number(launch.world ?? data.summary.world_size), observed: known ? launch.observed : null,
    unobserved: known ? launch.waiting : null, named_missing: launch.absent.size,
  };
  const listed = new Set([...scope.expected, ...(known ? launch.unobserved : [])]);
  const outside = known ? scope.expected.filter(n => n >= launch.expected).length : 0;
  const ranks = [...listed].sort((a, b) => a - b).slice(0, 100).map(n => {
    const { rank, entry, matched, through, state } = judgment(n);
    const report = matched ? scope.reports.get(n) : undefined;
    const observed = matched && !entry?.attempt_without_steps ? number(entry?.last_step) : null;
    const comparable = !past && through !== null && observed !== null && observed === rank?.last_step;
    const waiting = known && n < launch.expected && !launch.members.has(n) && !launch.absent.has(n);
    const label = previous.has(n) ? "Previous job" : waiting ? "Unobserved" : state;
    return { rank: number(n), attempt: number(rank?.attempt), state: label, observed_step: observed, judged_step: through,
      unjudged_steps: comparable ? observed - through : null,
      judge_revision: number(report?.judge_revision), training_parts: number(report?.training_parts),
      kind_checks: report?.kind_checks && typeof report.kind_checks === "object" && !Array.isArray(report.kind_checks) ?
        Object.keys(report.kind_checks).length : null,
      lines_left_out: matched ? number(entry?.lines_left_out) : null, lines_skipped: matched ? number(entry?.lines_skipped) : null };
  });
  const gaps = limitations(data, scope);
  const omissions = { unread_incident_reasons: gaps.distinct, gap_rows: gaps.omitted,
    findings: data.incidents.length - findings.length, ranks: Math.max(number(data.summary.ranks_omitted) ?? 0, number(data.reading?.omitted) ?? 0),
    missing_ranks: number(data.status?.missing_ranks_omitted) ?? 0, rank_rows: (known ? launch.expected + outside : listed.size) - ranks.length };
  const title = "Browser report";
  const currentFired = new Set(confirmed.map(i => data.incidents[i].kind)).size;
  const reported = parts.fired.length + parts.clear.length + parts.notChecked.length;
  const state = past ? "stale" : changing || register.pending || data.reading?.pending ||
    !scope.expected.length || !scope.confirmed.length && !scope.failed.size && !data.hasJudge ? "pending" : "partial";
  const checked = past || changing ? null : register.checked;
  const preClip = new Set(confirmed.filter(i => {
    const item = data.incidents[i];
    const report = scope.reports.get(item.rank ?? -1);
    return preClipFinding(item, report);
  }));
  const { info, blocks } = supplied(local);
  const facts = Object.freeze([
    state[0].toUpperCase() + state.slice(1) + " · Detector register " +
      (checked === null ? total + " kinds, checked total unavailable" : checked + " checked of " + total) +
      " · Combined evidence " + (reported ? reported + " kinds · " + parts.clear.length + " marked clear · " +
        currentFired + " with current findings" : "unavailable"),
    ...(known && (launch.observed < launch.expected || previous.size) ? [launch.observed + " of " + launch.expected +
      " ranks observed · " + launch.waiting + " unobserved · " + launch.absent.size + " named missing."] : []),
    "Scoped browser subset. Run identifiers, raw evidence and private details are omitted.",
    ...(historical || pending ? ["Finding counts include " + historical + " historical and " + pending + " pending confirmation."] : []),
    ...(ranks.some(r => r.lines_left_out != null || r.lines_skipped != null) ? ["Line counts by rank can include earlier attempts."] : []),
    ...(local?.subject ? ["User-supplied evidence is separate from server findings."] : []),
    ...(gaps.distinct ? ["Unread incidents have numbered reasons. Identical numbers refer to the same reason."] : []),
  ]);
  const summary = { state, registered: total, checked, breakdown: "combined", reported, reported_clear: parts.clear.length,
    reported_fired: parts.fired.length, current_fired: currentFired, groups: register.groups, current: confirmed.length, historical, pending, occurrences: register.occurrences,
    comparison: !past && !changing && comparisonReady(data, scope) ? "matched" : "withheld" };
  const doc = { title, facts, scope: summary, membership, findings, ranks, omissions, gaps: gaps.rows, local: info, local_blocks: blocks, detectors };
  const markdown = ["# " + title, ...facts, table("Scope", [summary]), table("Finding locations", findings),
    table("Rank membership", [membership]), table("Rank reports", ranks), table("Omissions", [omissions]), table("Coverage gaps", gaps.rows),
    table("Local evidence", [info]), table("Local block states", blocks), table("Registered detectors", detectors)].filter(Boolean).join("\n\n");
  return Object.freeze({ title, facts, json: JSON.stringify(doc, null, 2), markdown,
    leadIndex, leadLabel, verdictLabel, confirmed, preClip, checked, total, state });
}

/** @param {RunData} data @param {boolean} stale @param {LocalState | undefined} local @param {boolean} enabled */
export function overviewFrame(data, stale, local, enabled) {
  const register = detectorRegister(data, stale, local);
  return { register, report: enabled ? snapshot(data, stale, local, register) : null };
}

/** @param {RunData} data @param {DetectorRegister} register @param {boolean} stale */
export function confirmedRows(data, register, stale) {
  const { changing, past, scope } = judgmentScope(data, stale);
  if (changing || past) return;
  return new Map(register.rows.filter(row => row.registered).flatMap(row =>
    row.members.filter(member => member.source === "current").map(({ item }) =>
      [item, !!preClipFinding(item, scope.reports.get(item.rank ?? -1))])));
}

/** @param {ReturnType<typeof snapshot> | null} report @param {Parameters<typeof verdictLines>[0]} options */
export function overviewVerdict(report, options) {
  if (!report) return verdictLines(options);
  const { confirmed, verdictLabel } = report;
  const incidents = verdictLabel ? options.incidents : confirmed.map(i => options.incidents[i]);
  const result = verdictLines({ ...options, incidents });
  if (!verdictLabel || !result.standing.reported) return result;
  if (result.standing.stopped) return { ...result, second: verdictLabel + result.second };
  return { ...result, lead: verdictLabel + result.lead };
}

/** @param {RunData} data @returns {Tip | null} */
export function overviewTip(data) {
  const { scope, judgment, past, changing } = judgmentScope(data, false);
  if (past || changing || scope.ambiguous) return null;
  let tip = null;
  for (const rank of scope.expected) {
    const { rank: row, entry, matched } = judgment(rank);
    const step = entry?.last_step;
    if (!matched || entry?.attempt_without_steps || !isIncidentStep(rank) || !isIncidentStep(entry?.attempt) ||
        !isIncidentStep(step) || row?.last_step !== step) continue;
    if (!tip || step > tip.step) tip = { rank, step, attempt: entry.attempt };
  }
  return tip;
}

/** @param {RecordDescriptor} d @param {Tip} tip */
function metric(d, tip) {
  if (d.reader !== "record" || d.attachment !== "training" || d.source !== "record" ||
      d.version !== 1 || d.kind !== "scalar" || d.rank !== tip.rank || d.attempt !== String(tip.attempt) ||
      d.entity != null || d.last?.step !== String(tip.step)) return null;
  if (d.family === "backward" && d.population === "rank" && d.reduction === "sum") return "loss";
  return d.family === "training" && d.name === "grad_norm" ? "gradient" : null;
}

/** @param {RunData} data */
export function overviewOwner(data) {
  const tip = overviewTip(data);
  if (!tip) return null;
  const report = data.ranks.find(row => row.rank === tip.rank)?.report;
  return JSON.stringify([data.runId, tip, report?.training_parts, report?.rebuilds, report?.history_changed]);
}

/** @param {Tip} tip */
export function overviewCatalogs(tip) {
  const families = /** @type {const} */ (["backward", "training"]);
  return families.map(q => ({ rank: tip.rank, attempt: String(tip.attempt), q, limit: 100 }));
}

/** @param {Tip} tip @param {CatalogPage} catalog @param {Family} family @returns {RowsQuery[]} */
export function overviewQueries(tip, catalog, family) {
  if (!catalog.scan_complete || catalog.next_page_token ||
      !measurementMatches({rank:tip.rank, attempt:String(tip.attempt), limit:100}, catalog)) return [];
  const entries = catalog.items.filter(d => d.reader === "record" && d.family === family && metric(d, tip));
  const d = entries[0];
  if (entries.length !== 1 || d.reader !== "record" || d.status !== "available" || !d.complete) return [];
  return trainingReadPlan([d], catalog.generation, String(tip.step));
}

/** @param {Tip} tip @param {Exclude<Reading, string>} input @param {RowsQuery} query */
function valueAt(tip, input, query) {
  const page = input.page;
  const descriptor = input.catalog.items.find(d => d.id === query.id);
  if (!page || page.generation !== query.generation || !measurementMatches(query, page) ||
      page.status !== "available" || !page.complete || page.next_page_token || page.thinned || page.items.length !== 1 ||
      page.missing_ranges?.length || page.missing_omitted || page.projection_omitted || page.omitted ||
      page.requested?.from_step !== query.from_step || page.requested?.to_step !== query.to_step ||
      descriptor?.reader !== "record" || metric(page.descriptor, tip) !== metric(descriptor, tip) ||
      page.descriptor.name !== descriptor.name) return "No verified sample";
  const item = page.items[0];
  if (item.status !== "available" || item.displaced || item.projection_omitted || item.step !== String(tip.step) ||
      item.seq != null || item.ordinal != null) return "No verified sample";
  const value = item.value;
  if (!Number.isFinite(value) && value !== "nan" && value !== "inf" && value !== "-inf") return "Unreadable";
  const numeric = { shown: formatNumber(value), exact: String(value), note: "" };
  if (page.descriptor.family !== "backward") return numeric;
  const n = "contributions" in item ? item.contributions : null;
  if (!count(n) || !Number(n)) return "Contribution count unavailable";
  return { ...numeric, note: "pre-scale sum · " + n + (Number(n) === 1 ? " contribution" : " contributions") + " · expected count unknown" };
}

/** @param {RunData} data @param {boolean} stale @param {Recent | null} [input] */
export function overviewReadings(data, stale, input) {
  const tip = overviewTip(data);
  const scope = tip ? "Rank " + tip.rank + " · attempt " + tip.attempt + " · step " + tip.step : "Latest step unavailable";
  const generations = new Set(Object.values(input ?? {}).flatMap(read =>
    typeof read === "object" ? [read.catalog.generation, read.page?.generation ?? read.catalog.generation] : []));
  /** @param {Family} family */
  function point(family) {
    const read = input?.[family];
    const empty = { note: "", age: "", exact: "" };
    if (!tip) return { ...empty, shown: data.old || stale ? "Stale snapshot" : "No matched step" };
    if (generations.size > 1) return { ...empty, shown: "Measurements changed" };
    if (!read || typeof read === "string") return { ...empty, shown: read === "loading" ? "Loading…" : "Read unavailable" };
    const query = overviewQueries(tip, read.catalog, family)[0];
    if (!query) return { ...empty, shown: !read.catalog.scan_complete || read.catalog.next_page_token ?
      "Partial catalog" : "No unique sample at this step" };
    const sample = valueAt(tip, read, query);
    if (typeof sample === "string") return { ...empty, shown: sample };
    const age = read.failed || stale ? "Last verified " + utcText(read.at) : "";
    return { ...sample, age };
  }
  const loss = point("backward");
  const gradient = point("training");
  return { scope, tip, loss: loss.shown, lossSupport: loss.exact && "Recorded sums · coverage unknown", lossNote: loss.note, lossAge: loss.age, lossExact: loss.exact,
    gradient: gradient.shown, gradientAge: gradient.age, gradientExact: gradient.exact };
}

/** @param {ReturnType<typeof overviewReadings>} readings @param {Recent} input */
export function overviewCharts(readings, input) {
  const { tip, lossExact, lossAge, gradientExact, gradientAge } = readings;
  if (!tip) return null;
  const items = [];
  let page, clip;
  for (const { q } of overviewCatalogs(tip)) {
    const read = input[q];
    const verified = q === "backward" ? lossExact && !lossAge : gradientExact && !gradientAge;
    if (!verified || typeof read !== "object") continue;
    page = read.catalog;
    const item = page.items.find(d => d.id === read.page?.id);
    if (item) items.push(item);
    if (q === "training") {
      const matches = page.items.filter(d => d.reader === "record" && d.family === "training" && d.name === "clip_grad_norm" &&
        d.attachment === "training" && d.source === "record" && d.kind === "scalar" && d.version === 1 && d.entity == null &&
        count(d.count) && Number(d.count) > 0 && d.attempt === String(tip.attempt) && d.rank === tip.rank &&
        d.status === "available" && d.complete && d.last?.step === String(tip.step));
      if (matches.length === 1) {
        clip = matches[0];
        items.push(clip);
      }
    }
  }
  // The exact reading and chart both use the resolved history of this descriptor.
  return page && items.length ? { clip, page: { ...page, items }, query: { rank: tip.rank, limit: 100 } } : null;
}

/** @param {Parameters<typeof serverLines>[0]} options */
export function observationNotes(options) {
  const { status } = options;
  const reasons = status?.run_state?.reasons;
  if (!status || !Array.isArray(reasons) || !reasons.some(reason => reason?.code === "observations")) return [];
  const remaining = serverLines({ ...options, status: { ...status, run_state: { ...status.run_state,
    reasons: reasons.filter(reason => reason?.code !== "observations") } } });
  return serverLines(options).filter(note => !remaining.includes(note));
}

/** @param {ReturnType<typeof import("./incidents.js").batchDisplay>} batch @param {RunData["ranks"]} ranks
 * @param {RunData["incidents"][number]} item */
export function batchDisclosure(batch, ranks, item) {
  const facts = batch.facts;
  if (!facts || !item.batch || facts.step_skipped || item.step_skipped ||
      typeof facts.microbatches === "string" || typeof facts.train_batches === "string") return null;
  const refs = item.batch.references;
  if (refs.some(({ mb, ref }) => !Number.isSafeInteger(mb) ||
      Object.values(ref).flat().some(n => typeof n === "number" && !Number.isSafeInteger(n)))) return null;
  const rank = ranks.find(row => row.rank === facts.rank);
  if (!hasCurrentReport(rank) || rank.attempt !== facts.attempt ||
      rank.report.last_step < Math.max(rank.last_step ?? 0, rank.entry?.last_step ?? 0)) return null;
  if (facts.incomplete.length) return "Incomplete batch evidence";
  return facts.batch_hash && refs.length && refs.length === facts.microbatches && facts.microbatches === facts.train_batches
    ? "Batch evidence" : null;
}

/** @param {"loss" | "gradient"} key @param {PanelPage | null} page @param {Reading | undefined} read */
export function overviewTrend(key, page, read) {
  if (!page || typeof read !== "object" || read.failed || !read.page || !page.complete || page.status !== "available" ||
      page.generation !== read.catalog.generation || page.generation !== read.page.generation || page.id !== read.page.id ||
      page.history !== "resolved" || page.resolution !== "exact" || page.thinned || page.omitted || page.projection_omitted ||
      page.next_page_token || page.page_token || page.missing_ranges?.length || page.missing_omitted || page.support_gap ||
      (page.mode !== "rows" && page.mode !== "overview") || page.items.length < 33) return null;
  const { descriptor } = read.page;
  const tip = { step: Number(descriptor.last?.step), attempt: Number(descriptor.attempt), rank: descriptor.rank };
  if (!isIncidentStep(tip.step) || !isIncidentStep(tip.attempt) || page.rank !== tip.rank ||
      page.descriptor.id !== descriptor.id || page.descriptor.name !== descriptor.name || !page.descriptor.complete ||
      page.descriptor.status !== "available" || metric(page.descriptor, tip) !== key || metric(descriptor, tip) !== key) return null;
  const from = tip.step - 32;
  const values = [];
  for (const row of page.items.slice(-33)) {
    const item = "min" in row ? row.min : row;
    if ("min" in row && (row.count !== 1 || row.masked || row.nan || row.posinf || row.neginf ||
        !row.max || row.max.displaced !== false || row.max.seq != null || row.max.ordinal != null ||
        row.max.value !== item?.value || row.max.step !== item?.step)) return null;
    if (page.mode === "rows" && (!("attempt" in row) || row.attempt !== descriptor.attempt || row.status !== "available" || row.projection_omitted)) return null;
    if (!item || item.displaced !== false || item.step !== String(from + values.length) || item.ordinal != null || item.seq != null ||
        typeof item.value !== "number" || !Number.isFinite(item.value) || item.value <= 0) return null;
    values.push(item.value);
  }
  if (values[32] !== read.page.items[0]?.value) return null;
  // The projection has no expected contribution counts for the backward sums.
  if (key === "loss") return { from, values, change: null, join: false, label: null };
  const change = (values[32] / values[0] - 1) * 100;
  if (!Number.isFinite(change)) return null;
  const amount = change && Math.abs(change) < 0.05 ? formatNumber(change) : change.toFixed(1);
  const label = (change > 0 ? "+" : "") + amount + "% vs step " + from;
  return { from, values, change, join: true, label };
}

/** @param {number | undefined} value */
export function incidentNorm(value) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? formatNumber(Number(value.toPrecision(3))) : null;
}
