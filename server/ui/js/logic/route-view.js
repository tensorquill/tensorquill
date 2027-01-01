/** @import { ExpertCell, ExpertLoss, ExpertSummary } from "../../../types/experts" */
/** @import { RecordDescriptor } from "../../../types/measurements" */
import { expertGap, expertGroup, expertMode, expertSource } from "./experts.js";
import { inspectedHere } from "./selection.js";
import { hasCurrentReport, partsChanged, reportMatches } from "./reports.js";

/** @param {import("../../../types/app").RunData|undefined} data */
export function routingRanks(data) {
  if (!data || data.old || data.stepsChanged || data.summary?.ranks_omitted || data.status?.missing_ranks?.length ||
      data.status?.missing_ranks_omitted || data.ranks.some((rank) => rank.entry?.capture_stopped || partsChanged(rank))) return [];
  const ranks = data.ranks.map((r) => r.rank).sort((a, b) => a - b);
  for (const size of [data.summary?.world_size, data.summary?.manifest?.world_size, data.status?.world_size]) {
    if (size != null && (ranks.length !== size || ranks.some((rank, i) => rank !== i))) return [];
  }
  if (data.status?.ranks?.some((entry) => entry.rank == null || !ranks.includes(entry.rank) || entry.capture_stopped)) return [];
  return ranks;
}

/** @param {import("../../../types/app").RunData|undefined} data
 * @returns {import("../../../types/experts").ExpertSupport[]}
 */
export function routingSupport(data) {
  if (!data || data.old || data.stepsChanged) return [];
  return data.reports.flatMap((report) => {
    const member = data.ranks.find((entry) => entry.rank === report.rank);
    if (!member || !hasCurrentReport(member) || report.last_step !== member.last_step || member.report.behind ||
        data.reading?.earlier?.some((old) => old.rank === report.rank) || data.reading?.failed?.includes(report.rank) ||
        !reportMatches(report, member.report, member.rank, member.last_step) || !Number.isSafeInteger(report.attempt)) return [];
    return [{ rank: report.rank, attempt: String(report.attempt), report }];
  });
}

/** @param {import("../../../types/app").RunData|undefined} data @param {string|undefined} router */
export function routerMembership(data, router) {
  return JSON.stringify([routingRanks(data), routingSupport(data).map(({ rank, attempt, report }) =>
    [rank, attempt, report?.behind, report?.history_changed, router && report?.expert_load?.routers?.[router]?.complete])]);
}

/** @import { ExpertSegment } from "../../../types/experts" */
/** @import { InspectionPoint, Selection, StepRange } from "../../../types/selection" */
/** @typedef {{first:bigint,last:bigint}} Attachments */
/** @typedef {{run:string, generation:string, segment:ExpertSegment, origin:bigint, range:StepRange, partial?:boolean}} RoutingPlot */

/** @param {number} i @param {number} pixels @param {number} count */
export function routingEdge(i, pixels, count) {
  return Math.round(i * pixels / count);
}

/** @param {number} x @param {number} pixels @param {number} count */
function cellIndex(x, pixels, count) {
  let lo = 0, hi = count;
  while (lo + 1 < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (x < routingEdge(mid, pixels, count) / pixels) hi = mid;
    else lo = mid;
  }
  return lo;
}

/**
 * @param {StepRange} range @param {number} start @param {number} size @param {number} x @param {number} y
 * @param {number} [width] @param {number} [height] @param {bigint} [origin]
 */
export function routingCell(range, start, size, x, y, width, height, origin = 0n) {
  if (!(x >= 0 && x < 1 && y >= 0 && y < 1) || !size) return null;
  const n = range.last - range.first + 1;
  const step = origin + BigInt(range.first + cellIndex(x, width ?? n, n));
  return { step: String(step), expert: start + cellIndex(y, height ?? size, size) + 1 };
}

/** @param {RoutingPlot} plot @param {string} step @param {number} expert @returns {InspectionPoint} */
export function routingPoint({ run, generation, segment }, step, expert) {
  const series = "expert/" + segment.key;
  const column = segment.columns.find((entry) => entry.step === step);
  return { run, generation, rank: segment.rank ?? segment.ranks[0], series, history: "resolved",
    ...(segment.members && { group: JSON.stringify(segment.members), members: segment.members }),
    sample: { step, attempt: segment.attempt }, entity: String(expert),
    ...(!column && segment.members && { status: "no_sample" }),
    ...(column?.contributors ? { contributors: column.contributors } : { id: column?.item.id }),
    occurrence: JSON.stringify([series, step, expert, column?.contributors ??
      [column?.sample.step, column?.sample.ordinal, column?.sample.seq, ...(column?.retries ?? [])]]) };
}

/** @param {import("../../../types/experts").ExpertColumn} column */
function attachment(column) {
  const sources = column.contributors;
  if (sources?.some(source => source.step !== sources[0].step)) {
    return sources.map(source => "Rank " + source.rank + " attached at " + source.step).join(" · ");
  }
  return null;
}

/** @param {RoutingPlot} plot @param {Selection} selection */
export function routingCursor(plot, selection) {
  const scope = routingPoint(plot, "", 1);
  const point = inspectedHere(selection, scope);
  const selected = selection.preview ?? selection.pin;
  const step = !selected ? plot.segment.columns[0]?.step : point && !point.stale && !point.pending ? point.sample.step : null;
  const expert = point && step != null && point.series === scope.series ? Number(point.entity) : null;
  const found = plot.segment.columns.find((entry) => entry.step === step);
  const source = found && expert != null && step != null ? routingPoint(plot, step, expert) : null;
  const replaced = source && (point?.id !== source.id || point?.occurrence !== source.occurrence);
  const column = replaced ? undefined : found;
  const pinned = Boolean(selection.pin && !selection.preview && step != null);
  const before = step != null && !column && plot.segment.columns.findLast((entry) => BigInt(entry.step) < BigInt(step));
  const after = step != null && !column && plot.segment.columns.find((entry) => BigInt(entry.step) > BigInt(step));
  const cell = expert && column?.cells[expert - 1];
  const attachments = column && attachment(column);
  const unavailable = point?.stale && point.contributors ? "Previous pooled observation unavailable. Press Escape to inspect current counts." :
    "Selection unavailable for this rank and attempt.";
  const label = step == null ? unavailable :
    [pinned ? "Pinned step " + step : "Step " + step, replaced ? "Original observation unavailable" : !column && (plot.partial ? "Unknown coverage" : "No sample in this segment"),
      before && "Previous " + before.step, after && "Next " + after.step,
      column && !attachments && column.sample.step !== step && "Attached at " + column.sample.step,
      cell && "Expert " + expert + " · " + cellValues(cell).slice(0, 2).join(" · "),
      column?.assignments === "0" && "No traffic"].filter(Boolean).join(" · ");
  return { step, expert, column, pinned, label, attachments, replaced };
}

export const EXPERT_PAGE_BUDGET = 96;

/** @param {RecordDescriptor[]} entries */
export function fitsExpertBudget(entries) {
  /** @param {RecordDescriptor} item */
  const cost = (item) => expertMode(item) === "tile" ? Math.ceil((item.shape?.[0] ?? 1) / 128) : 1;
  return entries.reduce((n, item) => n + cost(item), 0) <= EXPERT_PAGE_BUDGET;
}

// Keep all fields of a rank and attempt together, even when sorted by field name.
/** @param {RecordDescriptor[]} entries */
function batches(entries) {
  if (fitsExpertBudget(entries)) return [entries];
  return [...Map.groupBy(entries, item => JSON.stringify([item.rank, item.attempt])).values()];
}

/** @param {RecordDescriptor} item */
export function routerName(item) {
  return { key: JSON.stringify([item.family, expertGroup(item)]),
    name: expertGroup(item) + (item.family === "router" ? " · recorded counts" : " · supplied routing") };
}

/** @param {RecordDescriptor[]} descriptors */
export function routingGroups(descriptors) {
  /** @type {Map<string, RecordDescriptor[]>} */
  const groups = new Map();
  for (const item of descriptors) {
    if (!expertSource(item)) continue;
    const { key } = routerName(item);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)?.push(item);
  }
  return Array.from(groups).flatMap(([id, entries]) => {
    const pages = batches(entries);
    return pages.map((all, page) => {
      const split = pages.length > 1;
      const key = split ? JSON.stringify([id, all[0].rank, all[0].attempt]) : id;
      const items = all.filter((item) => item.first && item.last);
      const unavailable = all.filter((item) => !item.first || !item.last)
        .map((item) => [item.name, item.status, item.reason].filter(Boolean).join(" · "));
      const name = routerName(all[0]).name +
        (split ? " · rank " + all[0].rank + " · attempt " + all[0].attempt + " · group " + (page + 1) + " of " + pages.length : "");
      const endpoints = items.flatMap(item => [item.first?.step, item.last?.step]);
      const steps = endpoints.flatMap(value => value && /^-?\d{1,19}$/.test(value) ? [BigInt(value)] : []);
      const valid = steps.length > 0 && steps.length === endpoints.length;
      const first = valid ? steps.reduce((a,b) => a < b ? a : b) : 0n;
      const last = valid ? steps.reduce((a,b) => a > b ? a : b) : 0n;
      const fields = items.reduce((sum, item) => sum + (item.shape?.[0] ?? 1) * (item.shape?.[1] ?? 1), 0);
      const width = BigInt(Math.max(1, Math.min(256, Math.floor(65536 / fields))));
      return { key, name, items, unavailable, width, split, extent: valid ? { first, last } : null };
    });
  });
}

/**
 * A refusal without a router name can overlap any routing record at this rank and attempt.
 * @param {RecordDescriptor[]} descriptors
 * @param {RecordDescriptor[]|undefined} entries
 * @param {Attachments | null} range
 */
export function routingGaps(descriptors, entries, range) {
  return descriptors.filter((item) => expertGap(item) && (!entries || entries.some((entry) =>
    entry.rank === item.rank && entry.attempt === item.attempt)) &&
    (!range || !item.first || !item.last || BigInt(item.first.step) <= range.last && BigInt(item.last.step) >= range.first))
    .map((item) => ["Rank " + item.rank, "attempt " + item.attempt,
      item.first && item.last && "steps " + item.first.step + "–" + item.last.step, item.reason ?? item.status].filter(Boolean).join(" · "));
}

/** @param {ExpertSegment} segment @param {RecordDescriptor[]} descriptors */
export function assignmentLabel(segment, descriptors) {
  if (segment.stage != null) return "";
  const unknown = "Assignment point unknown";
  const forms = { counts: "Counts", indices: "Selected IDs", map: "Assignment map", scores: "Scores" };
  const labels = new Set();
  for (const { rank, attempt } of segment.members ?? [segment]) {
    const sources = descriptors.filter(d => d.family === "router" && d.name === "moe_source" &&
      d.entity === segment.router && d.rank === rank && d.attempt === attempt);
    if (sources.length !== 1) return unknown;
    const { status, label_omitted, routing_form: form, routing_point: point = "unknown" } = sources[0];
    if (status !== "available" || label_omitted || typeof form !== "string" || !Object.hasOwn(forms, form) ||
        (point !== "requested" && point !== "dispatched" && point !== "unknown") ||
        (form === "scores" && point === "dispatched")) return unknown;
    labels.add((point === "unknown" ? unknown : point === "requested" ? "Requested" : "Dispatched") + " · " + forms[form]);
  }
  return labels.size === 1 ? [...labels][0] : unknown;
}

/** @param {ExpertSegment} segment */
export function segmentLabel(segment) {
  const { rank, ranks, attempt, config, call, topK, scoring, stage, expertSet, mask, replica, shard } = segment;
  return [rank == null ? "Pooled listed ranks " + ranks.join(", ") : "Rank " + rank, !segment.members && "Attempt " + attempt,
    topK != null && "Top-" + topK, scoring && scoring + (segment.partialScoring ? " where recorded" : ""), stage, config != null && "Configuration " + config,
    call != null && "Call " + call, expertSet != null && "Expert set " + expertSet, mask != null && "Mask " + mask,
    replica != null && "Replica " + replica, shard != null && "Shard " + shard].filter(Boolean).join(" · ");
}

/** @param {number|null|undefined} value */
const decimal = (value) => value == null ? "—" : String(Number(value.toPrecision(6)));
/** @param {number|null} value */
export const percentage = (value) => value == null ? "—" : decimal(100 * value) + "%";
/** @param {ExpertLoss|null} loss */
function lossLabel(loss) {
  return loss ? loss.sum + " / " + loss.support + " = " + decimal(loss.mean) + " · " + loss.reduction + " · ID " + loss.id : "—";
}

/** @param {ExpertCell} cell @param {boolean} [heat] */
export function cellValues(cell, heat = false) {
  return [cell.excluded ? "Excluded" : cell.count ?? "Missing", percentage(cell.share), decimal(cell.score),
    cell.leftOut ?? "—", lossLabel(cell.loss), ...(heat ? [decimal(cell.heat)] : [])];
}

/** @param {ExpertSummary | null | undefined} summary */
export function measures(summary) {
  const counters = summary?.counters;
  return [
    ["Assignments", summary?.assignments], ["Eligible tokens", summary?.eligible],
    ["Peak / mean", decimal(summary?.peak)], ["MaxVio", decimal(summary?.maxVio)],
    ["Minimum", summary?.min], ["Maximum", summary?.max], ["Min / median", decimal(summary?.minOverMedian)],
    ["Largest share", summary && percentage(summary.largestShare)], ["Zero with traffic", summary?.dead],
    ["Load entropy · nats", decimal(summary?.loadEntropy)], ["Diversity", decimal(summary?.diversity)],
    ["Token entropy · nats", decimal(summary?.tokenEntropy)], ["Entropy tokens", summary?.entropySupport],
    ["Max |logit|", decimal(summary?.maxAbsLogit)], ["Masked logits", summary?.maskedLogits],
    ["Z-loss", decimal(summary?.zLoss)], ["Excluded", counters?.excluded], ["Dropped", counters?.dropped],
    ["Unassigned", counters?.unassigned], ["Unrouted", counters?.unrouted], ["Left out", counters?.leftOut],
    ["Auxiliary loss", summary && lossLabel(summary.auxiliary)],
  ].map(([label, value]) => [String(label), String(value ?? "—").replaceAll("_", " ")]);
}

/** @param {ExpertSegment[]} segments @param {Attachments} attachments */
export function observedPlots(segments, attachments) {
  const plots = [];
  for (const segment of segments) {
    /** @type {Map<bigint, ExpertSegment["columns"]>} */
    const bands = new Map();
    for (const column of segment.columns) {
      const band = (BigInt(column.step) - BigInt(segment.columns[0].step)) / 256n;
      if (!bands.has(band)) bands.set(band, []);
      bands.get(band)?.push(column);
    }
    for (const [band, columns] of bands) {
      const first = columns[0].step, last = columns[columns.length - 1].step;
      const origin = segment.config == null ? attachments.first : BigInt(first);
      const end = segment.config == null ? attachments.last : BigInt(last);
      const range = { first: 0, last: Number(end - origin) };
      const key = bands.size > 1 ? JSON.stringify([segment.key, String(band)]) : segment.key;
      const window = columns.length === segment.columns.length ? segment.window : null;
      const label = segmentLabel(segment) + " · Steps " + first + "–" + last;
      plots.push({ key, label, origin, segment: { ...segment, columns, window }, range });
    }
  }
  return plots;
}
