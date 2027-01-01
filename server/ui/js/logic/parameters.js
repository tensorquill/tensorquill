/** @import { ParameterDescriptor, ParameterCarry, ParameterPage, ParameterSample, ParameterInput, ParameterRow, ParameterSeries,
 * ParameterEvidence, ParameterSelection, ParameterScope } from "../../../types/parameters.js" */
/** @import { Descriptor } from "../../../types/measurements.js" */
import { frozenRows, ordinaryWeightRows, parameterSummaries } from "./parameters-reports.js";
import { distinct, optimizerRecord } from "./parameters-optimizer.js";
import { metricEntry } from "./catalog.js";
import { optimizerOutcome } from "./optimizer-outcome.js";
import { inspectedHere } from "./selection.js";

const named = new Map([
  ["grad_norms", "Gradient"], ["weight_norms", "Weight"], ["update_rms", "Pre-storage direction"],
]);
const totals = new Map([
  ["grad_norm", "Gradient total"], ["clip_grad_norm", "Pre-clip gradient"],
  ["weight_norm", "Weight total"], ["lr", "Learning rate"],
]);

/** @param {Descriptor} item */
export function parameterSource(item) {
  if (item.reader !== "record" || item.attachment === "scalar") return null;
  if (item.family === "parameter" && named.has(item.name ?? "")) return "parameter";
  if (item.family === "training" && (totals.has(item.name ?? "") ||
      ["frozen_check", "step_skipped", "weight_dtypes", "weights_unchanged"].includes(item.name ?? ""))) return "training";
  if (item.family === "measurement" && item.source === "optimizer") return "optimizer";
  if (item.family === "column" && item.name === "extra_json") return "extra_json";
  if (item.family === "measurement" && item.status !== "available" && (!item.source || item.source === "record")) return "measurement";
  return null;
}

/** @param {Descriptor} item @returns {item is ParameterDescriptor} */
export function parameterDescriptor(item) {
  return parameterSource(item) !== null;
}

/** @param {ParameterScope} scope @param {ParameterDescriptor} item @param {ParameterSample} sample
 * @returns {ParameterRow} */
function observation(scope, item, sample) {
  const { rank, attempt, id, name } = item;
  const { step } = sample;
  const entity = metricEntry(item).entity;
  const key = "parameter/" + JSON.stringify([id, rank, attempt, step, sample.ordinal]);
  const target = { ...scope, rank, occurrence: key, sample: { attempt, step } };
  return { rank, attempt, step, attached: step, entity, key, label: named.get(name ?? "") ?? totals.get(name ?? "") ?? name ?? "Withheld",
    target, status: sample.status, details: [], values: [], support: id };
}

/** @param {string} n */
const position = (n) => typeof n === "string" && /^(0|-?[1-9]\d{0,18})$/.test(n) &&
  BigInt(n) >= -(2n ** 63n) && BigInt(n) < 2n ** 63n;

/** @param {ParameterScope} scope @param {ParameterDescriptor} item @param {ParameterPage} page */
function matches(scope, item, page) {
  /** @type {(keyof ParameterPage["descriptor"])[]} */
  const fields = ["id", "family", "name", "entity", "attempt", "rank", "source", "kind", "version", "status", "attachment",
    "population", "units", "reduction", "cadence", "label_omitted"];
  return page.generation === scope.generation && page.history === scope.history && page.mode === "rows" &&
    page.resolution === "exact" && page.rank === item.rank && page.id === item.id &&
    JSON.stringify(page.descriptor?.dimensions) === JSON.stringify(item.dimensions) &&
    fields.every((field) => page.descriptor?.[field] === item[field]);
}

/** @param {ParameterInput} input @returns {ParameterEvidence} */
export function parameterEvidence({ run, generation, history = "resolved", catalog, pages, decisions, incompleteIds = [], partial = false, reports = [], whole }) {
  const scope = { run, generation, history };
  /** @type {ParameterRow[]} */
  const rows = [];
  /** @type {unknown[][]} */
  const gaps = [];
  if (catalog.generation !== generation) return { ...scope, rows, tables: [], complete: false };
  const pending = !catalog.scan_complete || (catalog.optimizerPending ?? Boolean(catalog.next_page_token));
  const trainingPending = catalog.trainingPending ?? Boolean(catalog.next_page_token);
  let complete = !pending && !trainingPending && !partial && !catalog.next_page_token;
  const unfinished = new Set();
  /** @type {Map<string, ReturnType<typeof optimizerOutcome>>} */
  const outcomes = new Map();
  /** @type {ParameterDescriptor[]} */
  const openSkips = [];
  /** @param {ParameterRow} row */
  const skipPending = (row) => trainingPending || openSkips.some((item) =>
    item.rank === row.rank && item.attempt === row.attempt &&
    (!item.first || !item.last || !position(item.first.step) || !position(item.last.step) ||
      BigInt(item.first.step) <= BigInt(row.step) && BigInt(row.step) <= BigInt(item.last.step)));
  /** @param {Pick<ParameterRow, "rank"|"attempt"|"step">} row */
  const stepKey = (row) => [row.rank, row.attempt, row.step].join("/");
  /** @param {ParameterRow} row */
  const decisionAt = row => decisions?.get(stepKey(row)) ?? outcomes.get(stepKey(row));
  const observations = [];
  /** @type {Map<string, Map<string, ParameterRow | null>>} */
  const updates = new Map();
  let remainingNames = 4096;
  const items = new Map(catalog.items.filter(parameterDescriptor).map((d) => [d.id, d]));
  for (const item of items.values()) {
    const entry = metricEntry(item);
    const owner = item.rank + "/" + item.attempt;
    const skip = item.family === "training" && item.name === "step_skipped";
    /** @param {string} reason @param {string} [at] */
    function gap(reason, at) {
      complete = false;
      gaps.push([item.rank, item.attempt, entry.name, entry.entity ?? "—", at ?? item.first?.step ?? "—",
        at ?? item.last?.step ?? "—", reason]);
    }
    if (item.status !== "available" || !position(item.attempt) || item.label_omitted) {
      if (item.source === "optimizer" && item.label_omitted && item.status === "available") unfinished.add(owner);
      if (skip) openSkips.push(item);
      gap(entry.status);
      continue;
    }
    const parts = pages.filter((page) => matches(scope, item, page));
    const samples = parts.flatMap((page) => page.items);
    const open = incompleteIds.includes(item.id) || samples.length !== item.count || !parts.length ||
      parts.at(-1)?.next_page_token || parts.some((page, i) => page.missing_ranges?.length || page.missing_omitted ||
        (page.request_token ?? null) !== (i ? parts[i - 1].next_page_token : null));
    if (open && item.source === "optimizer") unfinished.add(owner);
    if (skip && (open || parts.some((part) => !part.complete && !part.next_page_token &&
        part.items.every((sample) => sample.status === "available")))) openSkips.push(item);
    if (open || parts.some((page) => !page.complete && !page.next_page_token || page.projection_omitted ||
        page.omitted || page.omitted === null)) complete = false;
    const comparable = catalog.scan_complete && !open && item.complete !== false && parts.at(-1)?.complete;
    const repeated = new Set();
    const seen = new Set();
    for (const sample of samples) {
      const key = JSON.stringify([sample.step, sample.ordinal]);
      if (seen.has(key)) repeated.add(key);
      seen.add(key);
    }
    for (const sample of samples) {
      if (sample.attempt !== item.attempt || !position(sample.step) || sample.seq != null || sample.displaced && history === "resolved" ||
        repeated.has(JSON.stringify([sample.step, sample.ordinal])) || sample.status !== "available") {
        if (skip) outcomes.set(stepKey({ ...item, step: sample.step }), { application: "unknown" });
        gap("Unavailable or ambiguous", sample.step);
        continue;
      }
      const row = observation(scope, item, sample);
      if (sample.calculated === null) gap("Calculation unavailable", sample.step);
      if (skip) {
        const key = stepKey(row);
        const result = decisions ? optimizerOutcome(null, decisions.get(key) ?? null) :
          outcomes.has(key) || item.kind !== "scalar" || item.version != null && item.version !== 1 ||
          sample.ordinal != null || !sample.update || typeof sample.update !== "object" || Array.isArray(sample.update)
          ? /** @type {const} */ ({ application: "unknown" }) : optimizerOutcome(sample);
        outcomes.set(key, result);
        if (result.application === "unknown") gap("Unreadable skip", sample.step);
        continue;
      }
      if (item.family === "measurement") {
        try {
          observations.push(optimizerRecord(item, sample, row));
        } catch {
          gap("Unreadable optimizer observation", sample.step);
        }
        continue;
      }
      if (item.name === "weight_dtypes" || item.name === "weights_unchanged") {
        const checks = item.kind === "summary" ? ordinaryWeightRows(row, sample, remainingNames) : [];
        remainingNames -= Math.max(0, checks.length - 1);
        if (!checks.length) gap("Unreadable weight check", sample.step);
        if (row.status === "partial") complete = false;
        rows.push(...checks);
        continue;
      }
      if (item.name === "frozen_check") {
        const changes = frozenRows(row, item, sample.value);
        if (!changes.length) gap("Unreadable frozen check", sample.step);
        if (row.status === "unavailable" || row.status === "partial" || sample.projection_omitted) complete = false;
        rows.push(...changes);
        continue;
      }
      const n = sample.calculated ? sample.calculated.reading : sample.value;
      if (item.kind !== "scalar" || sample.ordinal != null || (item.family === "parameter" && !row.entity) ||
          !(typeof n === "number" && Number.isFinite(n) && n >= 0 || n === "nan" || n === "inf" || n === "-inf")) {
        gap("Unreadable", sample.step);
        continue;
      }
      if (item.name === "lr") {
        row.label += " · Group " + (row.entity ?? "unknown");
        row.entity = null;
      }
      const unit = item.name === "update_rms" ? "RMS" : item.name === "lr" ? "rate" : "L2";
      if (item.name === "clip_grad_norm" && item.population === "job") row.context = "Whole job";
      row.details.push(["Scope", row.context ?? "Rank local"]);
      // Only ordinary, unambiguous scalar projections can share a pinned
      // update. Optimizer observations keep their own occurrence and support.
      if (item.attachment === "training" && item.source === "record") {
        const key = JSON.stringify([item.rank, item.attempt, row.step, row.entity,
          item.family, item.version, item.population ?? "rank"]);
        const measures = updates.get(key) ?? new Map();
        const measure = JSON.stringify([item.name, item.entity]);
        const unique = comparable && !sample.displaced && !sample.projection_omitted && !measures.has(measure);
        measures.set(measure, unique ? row : null);
        updates.set(key, measures);
      }
      row.values.push({ label: row.label, value: n, unit });
      rows.push(row);
    }
  }
  for (const measures of updates.values()) {
    const keys = new Set([...measures.values()].flatMap((row) => row ? [row.key] : []));
    if (keys.size < 2) continue;
    for (const row of measures.values()) if (row) row.target.scalarPeers = keys;
  }
  const { kept, conflicts } = distinct(observations);
  for (const { row } of conflicts) {
    gaps.push([row.rank, row.attempt, row.label, row.entity, row.attached, row.attached, "Conflicting aliases or ownership"]);
    complete = false;
  }
  for (const { row, applied } of kept) {
    const unresolved = pending || unfinished.has(row.rank + "/" + row.attempt);
    if (unresolved) {
      gaps.push([row.rank, row.attempt, row.label, row.entity, row.attached, row.attached, "Incomplete optimizer history"]);
      complete = false;
      continue;
    }
    const outcome = decisionAt(row);
    if (applied != null && outcome?.reporter) row.details.push(["Reporter", outcome.reporter]);
    if (applied != null && outcome?.application === "partial") row.details.push(["Skipped", outcome.skipped + " of " + outcome.of]);
    if (applied && (skipPending(row) ||
        outcome?.application === "unknown" || outcome?.application === "skipped")) {
      const reason = outcome?.application === "skipped" ? "Conflicting skip" : "Application unverified";
      row.status = reason;
      row.details = row.details.filter(([label]) => label !== "Applied" && label !== "Ratio" && label !== "Displacement");
      row.details.push(["Applied", "Unknown"], ["Ratio", reason]);
      row.values = row.values.filter((v) => v.label !== "Measured ratio" && v.label !== "Measured displacement");
      row.refusals = (row.refusals ?? []).filter((v) => v.label !== "Measured ratio" && v.label !== "Measured displacement");
      row.refusals.push({ label: "Measured ratio", unit: "×", reason }, { label: "Measured displacement", unit: "RMS", reason });
      gaps.push([row.rank, row.attempt, row.label, row.entity, row.step, row.step, reason]);
      complete = false;
    }
    if (decisions && applied != null) {
      row.details = row.details.filter(([label]) => label !== "Applied");
      row.details.push(["Reported applied", applied ? "Yes" : "No"], ["Update decision", outcome?.application ?? "unknown"]);
    }
    rows.push(row);
  }
  for (const row of rows) if (row.label === named.get("update_rms") && decisionAt(row)?.application === "skipped") {
    row.status = "Conflicting skip";
  }
  rows.sort((a, b) => a.step === b.step ? 0 : BigInt(a.step) < BigInt(b.step) ? -1 : 1);
  const tables = gaps.length ? [{ title: "Parameter evidence gaps",
    columns: ["Rank", "Attempt", "Measure", "Parameter", "First record", "Last record", "Reason"], rows: gaps }] : [];
  if (history === "resolved") tables.push(...parameterSummaries(reports, whole));
  return { ...scope, rows, tables, complete };
}

/** @param {ParameterSelection["pin"]} point */
export function parameterPoint(point) {
  if (!point || point.stale || point.pending || point.displaced || point.source === "optimizer") return;
  if (point.sample.ordinal != null || point.sample.seq != null || point.sample.occurrence) return;
  return point;
}

/** @param {ParameterSelection["pin"]} point @param {ParameterRow["target"]} target */
export function parameterMatches(point, target) {
  if (!point || point.sample.step !== target.sample.step || !inspectedHere({ pin: point }, target)) return false;
  if (!point.occurrence) return true;
  return point.generation === target.generation &&
    (point.occurrence === target.occurrence || target.scalarPeers?.has(point.occurrence) === true);
}

/** @param {ParameterEvidence} evidence @param {ParameterSelection} selection @param {string|null} [entity] */
export function parameterRowsAt(evidence, selection, entity) {
  const point = parameterPoint(selection.preview ?? selection.pin);
  if (!point) return [];
  const selected = evidence.rows.filter((row) => (entity === undefined || entity === row.entity) &&
    parameterMatches(point, row.target));
  const owner = selected.findIndex((row) => row.key === point.occurrence);
  if (owner > 0) selected.unshift(...selected.splice(owner, 1));
  return selected;
}

/** @param {ParameterEvidence} evidence @param {ParameterSelection} selection @param {string|null} [entity] */
export function parameterSelection(evidence, selection, entity) {
  const entities = [...new Set(evidence.rows.flatMap((row) => row.entity === null ? [] : [row.entity]))].sort();
  const rows = evidence.rows.filter((row) => entity === undefined || row.entity === entity);
  const selected = parameterRowsAt(evidence, selection, entity);
  /** @type {Map<string, ParameterSeries>} */
  const traces = new Map();
  for (const row of rows) {
    for (const measure of [...row.values, ...row.refusals ?? []]) {
      const { label, unit } = measure;
      const { step, rank, attempt, target } = row;
      const value = "value" in measure ? measure.value : null;
      const status = "reason" in measure ? measure.reason : "available";
      const key = JSON.stringify([rank, attempt, row.support, label]);
      /** @type {ParameterSeries} */
      const series = traces.get(key) ?? { key, rank, attempt, label, unit, context: row.context ?? "Rank local",
        support: row.context ? row.support : undefined, items: [] };
      series.items.push({ step, value, target, status });
      traces.set(key, series);
    }
  }
  return { ...evidence, rows, selected, series: [...traces.values()], entities };
}

/** @param {ParameterDescriptor} item */
const competing = (item) => item.source === "optimizer" || item.name === "step_skipped" || item.name === "step_skipped_part";

// A retry or tied alias may arrive on another descriptor page. Only a bounded,
// uninterrupted chain for this snapshot can establish which updates are distinct.
/** @param {ParameterInput} input @param {ParameterCarry} [previous] */
export function parameterWindow(input, previous) {
  const { run, generation, history = "resolved", catalog } = input;
  const prior = previous?.run === run && previous.generation === generation && previous.history === history ? previous : null;
  const items = new Map(prior?.items.map((item) => [item.id, item]));
  const pages = [...prior?.pages ?? []];
  let limited = prior?.limited ?? false;
  let bytes = prior?.bytes ?? 0, rows = prior?.rows ?? 0;
  const incomplete = new Set(input.incompleteIds);
  for (const item of catalog.items.filter(competing)) {
    if (limited || items.has(item.id)) continue;
    bytes += JSON.stringify(item).length * 2;
    if (items.size >= 512 || bytes > 8 * 1024 ** 2) limited = true;
    else items.set(item.id, item);
  }
  for (const page of input.pages) {
    if (limited || !competing(page.descriptor)) continue;
    const item = items.get(page.id);
    const chain = pages.filter((old) => old.id === page.id);
    const token = page.request_token ?? null;
    const old = chain.find((p) => (p.request_token ?? null) === token);
    if (old) {
      limited = JSON.stringify(old) !== JSON.stringify(page);
      continue;
    }
    bytes += JSON.stringify(page).length * 2;
    rows += page.items.length;
    if (!item || !matches({ run, generation, history }, item, page) || token !== (chain.at(-1)?.next_page_token ?? null) ||
        pages.length >= 128 || rows > 4096 || bytes > 8 * 1024 ** 2) limited = true;
    else pages.push(page);
  }
  for (const id of items.keys()) {
    const page = pages.findLast((p) => p.id === id);
    if (page && !page.next_page_token) incomplete.delete(id);
    else incomplete.add(id);
  }
  const carry = { run, generation, history, limited, bytes, rows, items: [...items.values()], pages };
  return { carry, limited, partial: limited || Boolean(input.partial), incompleteIds: [...incomplete],
    catalog: { ...catalog, optimizerPending: limited || catalog.optimizerPending,
      items: [...carry.items, ...catalog.items.filter((item) => !competing(item))] },
    pages: [...pages, ...input.pages.filter((page) => !competing(page.descriptor))] };
}
export { currentParameterReports, parameterResearch } from "./parameters-reports.js";
