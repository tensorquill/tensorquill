import { cursorCenter, inspectedHere } from "./selection.js";
import { parameterMatches, parameterPoint } from "./parameters.js";

/**
 * @typedef {import("../../../types/parameters.js").ParameterPoint} Point
 * @typedef {import("../../../types/parameters.js").ParameterSelection} Selection
 * @typedef {ReturnType<typeof import("./parameters.js").parameterSelection>["series"][number]} Series
 * @typedef {Extract<import("../../../types/chart.js").TraceMark,{sample:object}> & {target:Point}} Mark
 * @typedef {{key:string,label:string,address:string,group:string,range:{first:number,last:number},marks:Mark[],scope:Point,complete:boolean}} Plot
 */

/** @param {Series} line @returns {Mark[]} */
function marksFor(line) {
  const items = line.items.toSorted((a, b) => Number(a.step) - Number(b.step));
  return items.map(({ step, target, status, value }, i) => {
    const position = { step, attempt: target.sample.attempt, seq: target.sample.seq ?? null, ordinal: target.sample.ordinal ?? null };
    if (status !== "available" || value == null) {
      return { step, target, y: null, flag: status === "available" ? "Unavailable" : status, sample: { ...position, status: "unavailable" } };
    }
    const amount = typeof value === "string" && /^-?\d+$/.test(value) ? Number(value) : value;
    const y = typeof amount === "number" && Number.isFinite(amount) ? amount : null;
    const last = items[i - 1];
    const join = y != null && last?.status === "available" && Number.isFinite(last.value) &&
      Number(last.step) + 1 === Number(step) && items[i - 2]?.step !== last.step && items[i + 1]?.step !== step;
    return { step, target, y, text: String(value), flag: y == null ? String(value) : undefined, join,
      sample: { ...position, status: "available", precision: null, value } };
  });
}

/** @param {Series[]} series @param {boolean} complete @returns {Plot[]} */
export function parameterPlots(series, complete) {
  const range = { first: Infinity, last: -Infinity };
  for (const line of series) for (const { step } of line.items) {
    range.first = Math.min(range.first, Number(step));
    range.last = Math.max(range.last, Number(step));
    if (cursorCenter(step, range) == null) return [];
  }
  return series.filter((line) => line.items.length).map((line) => {
    const scope = line.items[0].target;
    const label = measurementLabel(line);
    const address = ["Rank " + scope.rank, "Attempt " + scope.sample.attempt, line.context].filter(Boolean).join(" · ");
    const group = JSON.stringify([scope.rank, scope.sample.attempt, line.support, line.context]);
    return { key: line.key, label, address, group, scope, range, complete, marks: marksFor(line) };
  });
}

/** @param {Plot} plot @param {Selection} selection */
export function parameterCursor(plot, selection) {
  const point = parameterPoint(inspectedHere(selection, plot.scope));
  const step = point?.sample.step ?? null;
  const candidates = plot.marks.filter((mark) => mark.step === step);
  const matches = candidates.filter((mark) => parameterMatches(point, mark.target));
  const mark = matches.length === 1 ? matches[0] : null;
  const absent = matches.length ? "Ambiguous" : candidates.length ? "Different observation" : plot.complete ? "No sample" : "Unknown";
  return { step, amount: mark?.y ?? null, label: step == null ? "" : "Step " + step + " · " + (mark?.text ?? mark?.flag ?? absent) };
}

/** @param {Plot} plot @param {string} step @returns {Point} */
export function parameterTarget(plot, step) {
  const matches = plot.marks.filter((mark) => mark.step === step);
  if (matches.length === 1) return matches[0].target;
  const { run, generation, history, rank, sample } = plot.scope;
  return { run, generation, history, rank, sample: { step, attempt: sample.attempt } };
}

/** @param {import("../../../types/parameters.js").ParameterRow[]} rows */
export function parameterDetails(rows) {
  return rows.flatMap((row) => {
    const location = "Rank " + row.rank + " · Attempt " + row.attempt + " · Step " + row.step;
    const source = row.attached === row.step ? location : location + " · Attached at " + row.attached;
    return [
      ...row.values.map(({ label, value, unit }) => [source, label, value ?? "—", unit, row.status]),
      ...(row.refusals ?? []).map(({ label, unit, reason }) => [source, label, "—", unit, reason]),
      ...(row.context ? [[source, "Support", row.context, "", row.label]] : []),
      ...row.details.map(([label, value]) => [source, label, value, "", row.label]),
    ];
  });
}

/** @param {Plot[]} plots */
export function parameterGroups(plots) {
  /** @type {Map<string,Plot[]>} */
  const peers = new Map();
  for (const plot of plots) {
    const group = peers.get(plot.group) ?? [];
    group.push(plot);
    peers.set(plot.group, group);
  }
  const groups = [];
  for (const group of peers.values()) {
    for (let i = 0; i < group.length; i += 4) groups.push(group.slice(i, i + 4));
  }
  return groups;
}

/** @param {{label:string,unit:string}} item */
function measurementLabel({ label, unit }) {
  return unit && !label.endsWith(" " + unit) ? label + " · " + unit : label;
}

/** @param {import("../../../types/parameters.js").ParameterRow} row */
export function parameterReadout(row) {
  const values = row.values.map(({ label, value, unit }) => {
    const suffix = unit && !label.endsWith(" " + unit) ? " (" + unit + ")" : "";
    return label + " " + (value ?? "—") + suffix;
  });
  for (const { label, reason } of row.refusals ?? []) values.push(label + " · " + reason);
  if (!values.length) return row.details.map(([label, value]) => label + " · " + value).join(" · ");
  return values.join(" · ");
}
