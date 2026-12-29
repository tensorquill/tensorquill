import { traceMarks, zoomRange } from "./grid.js";
import { cursorCenter, inspectedHere, stepInput } from "./selection.js";

/** @import { ProbeSeries } from "../../../types/probes" */
/** @import { ProbeMark } from "../../../types/chart" */
/** @import { Selection, StepRange } from "../../../types/selection" */
/** @typedef {{key:ProbeSeries["key"],label:string,range:StepRange,complete:boolean,spans:never[],scope:ProbeMark["sample"]["target"],marks:ProbeMark[]}} Plot */

/** @param {ProbeSeries[]} series @returns {Plot[]} */
export function layerPlots(series, complete = true) {
  const steps = series.flatMap(({ items }) => items.map(({ step }) => Number(step)));
  const range = { first: Math.min(...steps), last: Math.max(...steps) };
  if (!steps.length || steps.some((n) => cursorCenter(String(n), range) == null)) return [];
  return series.filter((line) => line.items.length).map((line) => ({
    key: line.key, label: line.label, range, complete, spans: [], scope: line.items[0].target, marks: traceMarks(line.key, line),
  }));
}

/** @param {Plot} plot @param {Selection} selection */
export function layerCursor(plot, selection) {
  const point = inspectedHere(selection, plot.scope);
  const step = !point || point.stale || point.pending ? null : point.sample.step;
  const matches = plot.marks.filter((mark) => mark.step === step);
  const mark = matches.length === 1 ? matches[0] : null;
  const unknown = step != null && !matches.length && !plot.complete;
  const value = mark?.text ?? mark?.flag ?? (matches.length ? "Ambiguous" : unknown ? "Unknown" : "No sample");
  return { step, unknown, amount: mark?.y ?? null, label: step == null ? "" : "Step " + step + " · " + value };
}

/** @param {Plot} plot @param {string} step */
export function layerTarget(plot, step) {
  const matches = plot.marks.filter((mark) => mark.step === step);
  if (matches.length === 1) return matches[0].sample.target;
  const { run, generation, history, rank, sample } = plot.scope;
  return { run, generation, history, rank, occurrence: "probe-gap", series: plot.scope.occurrence, sample: { attempt: sample.attempt, step } };
}

/** @param {Plot} plot @param {string|null} step @param {number} direction */
export function layerMove(plot, step, direction) {
  const next = direction > 0
    ? plot.marks.find((mark) => step === null || Number(mark.step) > Number(step))
    : plot.marks.findLast((mark) => step === null || Number(mark.step) < Number(step));
  return next?.step ?? null;
}

/** @param {Plot} plot @param {string} value */
export function layerStep(plot, value) {
  const step = stepInput(value, plot.range);
  return step === null ? null : layerTarget(plot, step);
}

/** @param {StepRange} extent @param {StepRange} range @param {string|null} step @param {number} direction @returns {StepRange} */
export function layerRange(extent, range, step, direction) {
  return direction === 0 ? extent : zoomRange(range, step, direction, extent);
}

/**
 * @typedef {Pick<import("../../../types/app").RunData, "reports" | "reading">} Reports
 * @param {Reports} data
 */
export function currentProbeReports(data) {
  return data.reports.filter((report) => !data.reading?.earlier?.some(({ rank }) => report.rank === rank));
}

/** @param {Selection["pin"]} point @param {string} generation @param {boolean} restartedPartial */
export function resetProbeBinding(point, generation, restartedPartial) {
  return Boolean(point?.generation && (point.generation !== generation ||
    restartedPartial && point.occurrence?.startsWith("probe/")));
}
