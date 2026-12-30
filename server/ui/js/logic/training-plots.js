import { trainingCovers } from "./training-window.js";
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
  return tables.filter((table) => table.kind === area || table.kind === "both")
    .sort((a, b) => Number(a.kind === "both") - Number(b.kind === "both"));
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
