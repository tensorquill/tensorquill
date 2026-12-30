import { trainingCovers } from "./training-window.js";
import { key } from "./training-inputs.js";
import { percent } from "./training-batches.js";
import { utcText } from "./words.js";
import { trainingMatches, trainingTraceReading } from "./training.js";
import { inspectedHere } from "./selection.js";
import { plotExtent } from "./grid.js";

/**
 * @typedef {import("../../../types/training.js").TrainingTrace} Trace
 * @typedef {import("../../../types/training.js").TrainingPoint} Point
 * @typedef {import("../../../types/selection.js").Selection} Selection
 * @typedef {import("../../../types/selection.js").StepRange} Range
 */

/** @param {Trace[]} traces @param {Point[]} boundaries */
export function trainingDomain(traces, boundaries) {
  const group = traces[0];
  const targets = new Map(boundaries.filter((point) => point.rank === group?.rank && point.sample.attempt === group.attempt)
    .map((point) => [point.sample.step, point]));
  const steps = [...targets.keys()].sort((a, b) => Number(BigInt(a) - BigInt(b)));
  const origin = targets.get(steps[0]) ?? group?.items[0]?.target ?? group?.occurrences?.[0]?.target;
  const ends = traces.flatMap((trace) => trace.occurrences?.length
    ? trace.occurrences.map((item) => item.step) : [trace.items[0]?.step, trace.items.at(-1)?.step]);
  const values = [...ends, steps[0], steps.at(-1)].filter((v) => v != null).map(Number);
  const extent = plotExtent({ first: Math.min(...values), last: Math.max(...values) }, {});
  return {
    extent,
    /** @param {Selection} state */
    selected(state) { return origin && inspectedHere(state, origin); },
    /** @param {string} step */
    at(step) { return targets.get(step); },
    /** @param {Range} range @param {string|undefined} step @param {boolean} forward */
    move(range, step, forward) {
      const eligible = steps.filter((key) => Number(key) >= range.first && Number(key) <= range.last);
      const next = forward ? eligible.find((key) => step == null || BigInt(key) > BigInt(step))
        : eligible.findLast((key) => step == null || BigInt(key) < BigInt(step));
      return next == null ? undefined : targets.get(next);
    },
  };
}

/** @param {Trace} trace @returns {import("../../../types/chart.js").TraceMark[]} */
export function trainingMarks(trace) {
  return trace.items.map(({ step, value, join, target }) => {
    const position = { step, seq: target.sample.seq ?? null, ordinal: target.sample.ordinal ?? null, attempt: trace.attempt };
    return { step, y: value, join, sample: value == null ? { ...position, status: "unavailable" } :
      { ...position, status: "available", value, precision: null } };
  });
}

/** @param {number|undefined} at @param {boolean} stale @param {boolean} [partial] */
export function trainingRead(at, stale, partial) {
  if (at == null) return "Training evidence unavailable";
  return (stale ? "Last known · " : "") + (partial ? "Partial window · " : "") + "Read " + utcText(at);
}

/** @param {import("../../../types/training.js").TrainingTable[]} tables @param {"data"|"curves"} area */
export function trainingTables(tables, area) {
  const visible = tables.filter((table) => table.kind === area || table.kind === "both")
    .sort((a, b) => Number(a.kind === "both") - Number(b.kind === "both"));
  if (area === "data") {
    const tokens = visible.findIndex(table => table.rows.some(row => row.nonPaddingShare));
    if (tokens > 0) visible.unshift(...visible.splice(tokens, 1));
  }
  return visible;
}

/** @param {import("../../../types/selection.js").InspectionPoint} point */
export function trainingLabel(point) {
  const batch = /^group\/(\d+)\/mb\/(\d+)$/.exec(point.entity ?? "");
  const note = /^data\/(\d+)$/.exec(point.entity ?? "");
  const group = /^group\/(\d+)$/.exec(point.entity ?? "");
  return "Step " + point.sample.step + (batch ? " · Group " + batch[1] + " · Batch " + batch[2] :
    note ? " · Data batch " + note[1] : group ? " · Group " + group[1] : "") +
    (point.sample.seq == null ? "" : " · Sequence " + point.sample.seq) +
    (point.sample.ordinal == null ? "" : " · Ordinal " + point.sample.ordinal);
}

/** @param {Selection} selection @param {Point|undefined} target @param {Point[]} [peers] */
export function trainingMarker(selection, target, peers) {
  const point = selection.preview ?? selection.pin;
  if (!point || !(target && trainingMatches(point, target) || peers?.some((peer) => trainingMatches(point, peer)))) return null;
  return point === selection.pin ? "pin" : "preview";
}

/** @param {string} text */
export function attachmentStep(text) {
  const value = text.trim();
  return /^(0|[1-9][0-9]{0,18})$/.test(value) && BigInt(value) <= 9223372036854775807n ? value : null;
}

/** @param {Trace[]} traces */
export function trainingGroups(traces) {
  /** @type {Map<string,Trace[]>} */
  const groups = new Map();
  const order = ["loss", "logged", "lr", "scale"];
  for (const trace of traces) {
    const label = "Rank " + trace.rank + " · Attempt " + trace.attempt;
    if (!groups.has(label)) groups.set(label, []);
    groups.get(label)?.push(trace);
  }
  for (const group of groups.values()) group.sort((a, b) => order.indexOf(a.metric) - order.indexOf(b.metric));
  return groups;
}

/** @param {import("../../../types/selection.js").InspectionPoint | null | undefined} point @param {Trace} trace */
export function trainingReading(point, trace) {
  if (!point) return { label: trace.pending && !trace.items.length ? "Unresolved" : "Point or use ← →", amount: null };
  const label = "Step " + point.sample.step + " · ";
  const origin = trace.items[0]?.target ?? trace.occurrences?.[0]?.target;
  if (point.stale || point.pending || point.displaced || origin && !inspectedHere({pin:point},origin))
    return { label: label + "Unavailable", amount: null };
  const item = trainingTraceReading(point, trace);
  const plotted = trace.items.find((candidate) => candidate.step === point.sample.step);
  const known = trace.coverage ? trainingCovers(trace.coverage,point.sample.step) : !trace.pending;
  if (!item && !plotted && trace.otherWindow?.has(point.sample.step)) return { label: label + "In another window", amount: null };
  if (!item) return { label: label + (plotted ? "Other occurrence" : known ? "No sample" : "Unresolved"), amount: null };
  return { label: label + item.text, amount: item.value, alternate: item !== plotted ? item : undefined };
}

/** @param {import("../../../types/training.js").TrainingEvidence} model */
export function tokenGroups(model) {
  /** @typedef {NonNullable<import("../../../types/training.js").TrainingRow["tokens"]>} Counts */
  /** @type {Map<string,Counts[]>} */
  const batches = new Map();
  for (const table of model.tables) for (const { target, tokens } of table.rows) {
    if (!target || !tokens) continue;
    const id = key(target);
    if (!batches.has(id)) batches.set(id, []);
    batches.get(id)?.push(tokens);
  }
  /** @param {Counts[]} rows @param {"slots"|"valid"|"supervised"|"eligible"} column */
  function total(rows, column) {
    let sum = 0n;
    for (const row of rows) {
      const value = row[column];
      if (value == null) return null;
      sum += BigInt(value);
    }
    return sum;
  }
  /** @type {Map<string, Point[]>} */
  const groups = new Map();
  for (const point of model.points) {
    if (!batches.has(key(point))) continue;
    const id = "Rank " + point.rank + " · Attempt " + point.sample.attempt;
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id)?.push(point);
  }
  /** @type {Map<string, Trace[]>} */
  const result = new Map();
  for (const [id, points] of groups) {
    points.sort((a,b) => Number(BigInt(a.sample.step) - BigInt(b.sample.step)));
    const {rank, sample:{attempt}} = points[0];
    const rows = points.flatMap(point => batches.get(key(point)) ?? []);
    const slots = total(rows, "slots"), valid = total(rows, "valid");
    const counted = total(rows,"supervised");
    const coverage = rows.every(row => row.supported && row.policy != null && row.policy === rows[0].policy)
      ? percent(counted, total(rows, "eligible")) : "—";
    /** @type {[string,string][]} */
    const totals = [["Observed microbatches", rows.length.toLocaleString("en-US")], ["Token slots", slots?.toLocaleString("en-US") ?? "—"],
      ["Non-padding", percent(valid, slots)], ["Supervised tokens", counted?.toLocaleString("en-US") ?? "—"],
      ["Supervised / eligible", coverage === "—" ? "Unknown" : coverage]];
    /** @type {Trace} */
    const share = {rank, attempt, metric:"logged", key:"token-share", label:"Non-padding · % of slots",
      pending: !model.complete, items: [], totals};
    /** @type {Trace} */
    const supervised = {...share, key:"token-supervised", label:"Supervised tokens", items:[]};
    let priorSupported = false;
    for (const target of points) {
      const step = target.sample.step;
      const group = batches.get(key(target)) ?? [];
      const slots = total(group,"slots"), valid = total(group,"valid"), count = total(group,"supervised");
      const previous = share.items.at(-1);
      const supported = group.every(row => row.supported);
      const adjacent = priorSupported && supported && !!previous && BigInt(previous.step) + 1n === BigInt(step);
      priorSupported = supported;
      const value = slots && valid != null && Number.isSafeInteger(Number(slots)) ? Number(valid) / Number(slots) * 100 : null;
      const safeCount = count != null && Number.isSafeInteger(Number(count)) ? Number(count) : null;
      share.items.push({target, step, value, text:percent(valid, slots), join:adjacent && previous?.value != null && value != null});
      supervised.items.push({target, step, value:safeCount, text:String(count ?? "—"),
        join:adjacent && supervised.items.at(-1)?.value != null && safeCount != null});
    }
    const visible = [share, supervised].filter(trace => trace.items.some(item => item.value != null));
    if (visible.length) result.set(id, visible);
  }
  return result;
}
