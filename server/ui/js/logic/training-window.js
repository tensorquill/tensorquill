/** @import { TrainingCoverage, TrainingSource, TrainingPosition } from "../../../types/training.js" */
import { count, object } from "./training-inputs.js";
/** @import { RecordDescriptor, SamplePage, RowsQuery, Measurement, MeasurementGap, History } from "../../../types/measurements.js" */
/** @import { RunData } from "../../../types/app.js" */
import { inspectionBasis, isProbeRecord } from "./selection.js";

/** @param {Partial<RunData>} data */
export function trainingReports(data) {
  const earlier = new Set(data.reading?.earlier?.map(({ rank }) => rank));
  const ranks = new Map(data.ranks?.map(row=>[row.rank,row]));
  const reports = data.reports?.filter((report) => {
    const row = ranks.get(report.rank);
    if (data.old || earlier.has(report.rank)) return false;
    if (!row) return !ranks.size;
    return row.attempt === report.attempt && row.last_step === report.last_step &&
      row.report?.training_parts === report.training_parts && row.report?.rebuilds === report.rebuilds;
  });
  return {
    marks: data.ranks?.map(row=>({rank:row.rank,basis:inspectionBasis([row],row.rank)})),
    reports,
    incidents: data.incidents?.filter(({ rank }) => rank != null && !earlier.has(rank)),
    status: data.status,
  };
}

/** @param {Partial<RunData>} data */
export function trainingBasis(data) {
  const { marks, reports, incidents } = trainingReports(data);
  return JSON.stringify([data.runId, data.status?.world_size, data.status?.replica, marks, data.attempts, data.pending, data.old,
    data.stepsChanged, data.reading?.earlier, reports, incidents]);
}

/** @param {RecordDescriptor[]} descriptors @param {string} generation @param {string} [attachment] @returns {RowsQuery[]} */
export function trainingReadPlan(descriptors, generation, attachment) {
  const range = attachment == null ? {} : { from_step: attachment,
    ...(attachment !== "9223372036854775807" && { to_step: String(BigInt(attachment) + 1n) }) };
  return descriptors.filter((d) => d.status === "available" || d.status === "unreadable" && (d.family === "scalar" || d.name === "extra_json")).map(({ id, rank }) =>
    ({ mode: "rows", id, rank, generation, limit: 256, ...range }));
}

/** @param {SamplePage[]} pages @param {RowsQuery[]} pending @param {1|256} [maxReplyRows] */
export function trainingContinuation(pages, pending, maxReplyRows = 256) {
  return !!pending.length && pages.length < 32 &&
    pages.reduce((n, page) => n + page.items.length, 0) <= 4096 - maxReplyRows &&
    JSON.stringify(pages).length * 2 < 4 * 2 ** 20;
}

/** @param {SamplePage} page @param {RecordDescriptor} d @param {string} generation @param {History} history */
function matchesPage(page,d,generation,history) {
  return page.generation === generation && page.history === history && page.id === d.id && page.descriptor.id === d.id &&
    page.descriptor.attempt === d.attempt && page.descriptor.rank === d.rank && page.rank === d.rank &&
    page.mode === "rows" && !page.thinned && page.resolution === "exact";
}

/** @param {Measurement} item @param {RecordDescriptor} d @param {History} history */
function matchesPosition(item,d,history) {
  return item.attempt === d.attempt && count(item.step) && count(item.attempt) &&
    (history !== "resolved" || !item.displaced) && (item.seq == null || count(item.seq) && d.attachment === "scalar") &&
    (item.ordinal == null || count(item.ordinal));
}

/** @param {RecordDescriptor[]} descriptors @param {SamplePage[]} pages @param {string} generation @param {ReadonlySet<string>} [checked] @returns {RowsQuery[]} */
export function trainingBoundaryQueries(descriptors,pages,generation,checked) {
  const boundaries = new Map(descriptors.filter((d)=>d.family === "training" && d.name === "boundary" && d.status === "available")
    .map((d)=>[d.rank + "/" + d.attempt,d]));
  const known = new Set();
  /** @type {RowsQuery[]} */
  const lookups = [];
  for (const page of pages) {
    const d = boundaries.get(page.rank + "/" + page.descriptor.attempt);
    if (!d || !matchesPage(page,d,generation,"resolved")) continue;
    for (const item of page.items) if (matchesPosition(item,d,"resolved")) known.add([page.rank,item.attempt,item.step].join("/"));
  }
  for (const page of pages) {
    const d = page.descriptor;
    if (!matchesPage(page,d,generation,"resolved") || d.source !== "training" || d.attachment !== "training" ||
        d.family !== "measurement" || d.kind !== "calls" || d.name !== "microbatch" && d.name !== "update") continue;
    const boundary = boundaries.get(d.rank + "/" + d.attempt);
    if (!boundary) continue;
    for (const item of page.items) {
      if (!matchesPosition(item,d,"resolved")) continue;
      const header = Array.isArray(item.value) ? item.value[0] : null;
      if (!object(header) || !count(header.observed_step) || d.name === "microbatch" && header.consumed !== true) continue;
      const id = [d.rank,d.attempt,header.observed_step].join("/");
      if (known.has(id) || checked?.has(boundary.id + "/" + header.observed_step)) continue;
      known.add(id);
      lookups.push(...trainingReadPlan([boundary],generation,String(header.observed_step)));
      if (lookups.length === 12) return lookups;
    }
  }
  return lookups;
}

/** Only ordinary scalar resolution can merge the training and scalar attachments.
 * @param {RecordDescriptor} d @param {History} history */
export function trainingSeries(d,history) {
  if (d.family === "training" && d.name === "lr") return rateSource(d.rank,d.attempt,d.entity ?? "");
  const attempt = history === "resolved" && d.family === "scalar" ? null : d.attempt;
  if (d.label_omitted) return JSON.stringify([d.rank,attempt,d.id]);
  const family = d.family === "measurement" ? [d.family,d.kind,d.attachment] : d.family;
  return JSON.stringify([family,d.rank,attempt,d.name,d.entity,d.source,d.version,d.units,
    d.population,d.reduction,d.cadence,d.dtype,d.direction,d.dimensions && Object.entries(d.dimensions).sort()]);
}

/** @param {number} rank @param {string} attempt @param {string} index */
export const rateSource = (rank,attempt,index) => JSON.stringify(["lr",rank,attempt,index]);

/** @param {TrainingPosition} a @param {TrainingPosition} b */
export function priority(a,b) {
  return Number(a.item.seq != null) - Number(b.item.seq != null) ||
    (a.descriptor.attempt_order ?? 0) - (b.descriptor.attempt_order ?? 0) ||
    Number(BigInt(a.item.seq ?? -1) - BigInt(b.item.seq ?? -1)) ||
    Number(BigInt(a.item.ordinal ?? -1) - BigInt(b.item.ordinal ?? -1));
}

/** A group can move between rate indices. Resolve its physical source at
 * this update before checking for a winner or establishing absence.
 * @param {TrainingCoverage} coverage @param {string} step @param {TrainingPosition} [candidate] @returns {boolean} */
export function trainingCovers(coverage,step,candidate) {
  const source = coverage instanceof Map ? coverage.get(step) : coverage;
  if (!source?.known || !count(step) || source.attachment != null && source.attachment !== step ||
      source.columns && !trainingCovers(source.columns,step,candidate?.descriptor.family === "scalar" ? candidate : undefined)) return false;
  const withheld = source.withheld.get(step);
  if (withheld === null || withheld && (!candidate || priority(withheld,candidate) >= 0)) return false;
  const n = BigInt(step);
  if (source.from != null && n < BigInt(source.from) || source.to != null && n >= BigInt(source.to)) return false;
  let lo = 0, hi = source.gaps.length;
  while (lo < hi) {
    const i = (lo + hi) >> 1;
    if (BigInt(source.gaps[i].first) <= n) lo = i + 1;
    else hi = i;
  }
  return !lo || BigInt(source.gaps[lo-1].last) < n;
}

/** @param {TrainingSource} source @param {unknown} first @param {unknown} last */
function exclude(source,first,last) {
  if (count(first) && count(last) && BigInt(first) <= BigInt(last)) {
    source.gaps.push({first:String(first),last:String(last)});
  } else source.known = false;
}

/** The catalog bounds include refused occurrences. The page's actual
 * extent covers measured rows only.
 * @param {TrainingSource} source @param {RecordDescriptor} d */
function unlocated(source,d) {
  exclude(source,d.first?.step,d.last?.step);
}

/** Only missing positions and unresolved competitors affect a winner.
 * A shared flush omission is still counted in the history summary.
 * @param {TrainingSource} source @param {RecordDescriptor} descriptor @param {SamplePage} page @param {Measurement[]} items */
function recordSupport(source,descriptor,page,items) {
  if (items.length !== page.items.length || page.missing_omitted) source.known = false;
  if (!page.next_page_token && !items.length && !page.complete &&
      (descriptor.status !== "available" || !page.missing_ranges.length)) unlocated(source,descriptor);
  let located = 0;
  for (const item of items) {
    if (descriptor.status === "available" && item.status === "available" && !item.projection_omitted) continue;
    const current = {descriptor,item};
    const prior = source.withheld.get(item.step);
    if (!prior || priority(current,prior) > 0) source.withheld.set(item.step,current);
    located++;
  }
  if (page.projection_omitted > located) unlocated(source,descriptor);
}

/** @param {TrainingSource} coverage */
function combineGaps(coverage) {
  const gaps = coverage.gaps.sort((a,b)=>Number(BigInt(a.first)-BigInt(b.first)));
  let end = 0;
  for (const gap of gaps) {
    const prior = gaps[end-1];
    if (prior && BigInt(gap.first) <= BigInt(prior.last)) {
      if (BigInt(prior.last) < BigInt(gap.last)) prior.last = gap.last;
    } else gaps[end++] = gap;
  }
  gaps.length = end;
}

/** Primary requested ranges establish absence. An extra boundary lookup supplies
 * an observed update only, never absence or presence of a metric at that step.
 * @param {import("../../../types/training.js").TrainingInput} input */
export function trainingWindow(input) {
  const byId = new Map(input.descriptors?.map((d)=>[d.id,d]));
  const loaded = new Map(), terminal = new Set(), continued = new Set();
  const pending = new Set(input.pending?.map(q=>q.id));
  const related = new Set(input.related ?? []);
  const exhausted = input.rangeComplete ?? (input.partial == null ? input.complete : !input.partial);
  const descriptors = input.descriptors ?? input.pages.map(p=>p.descriptor);
  // Only a successfully indexed part can defer to the column occurrences.
  const indexedScopes = new Set(descriptors.filter(d=>d.family === "column" && d.status === "unreadable")
    .map(d=>[d.rank,d.attempt,d.attachment === "scalar" ? "seq" : "step"].join("/")));
  /** @param {MeasurementGap} gap */
  const indexed = (gap) => gap.indexed_columns === true && gap.reason === "unreadable" &&
    count(gap.first) && count(gap.last) && BigInt(gap.first) <= BigInt(gap.last) &&
    indexedScopes.has([gap.rank,gap.attempt,gap.domain].join("/"));
  const catalog = !input.catalogOmitted && (input.catalogExhausted ?? input.catalogComplete ?? exhausted) &&
    (input.catalogComplete !== false || input.catalogGaps != null && input.catalogOmitted === 0);
  /** @param {TrainingSource} source @param {RecordDescriptor} d @param {MeasurementGap[]} gaps */
  function missingRanges(source,d,gaps) {
    const resolved = input.history === "resolved" && (d.family === "scalar" || d.family === "column");
    for (const gap of gaps) {
      if (gap.rank != null && gap.rank !== d.rank || !resolved && gap.attempt != null && gap.attempt !== d.attempt) continue;
      if (indexed(gap)) continue;
      if (gap.domain === "step") exclude(source,gap.first,gap.last);
      else source.known = false;
    }
  }
  /** @type {Map<string,TrainingSource>} */
  const coverage = new Map();
  /** @param {string} id @param {TrainingSource} [columns] @returns {TrainingSource} */
  function forSeries(id,columns) {
    let range = coverage.get(id);
    if (!range) {
      range = { known:catalog, attachment:input.attachment, columns, withheld:new Map(), gaps:[] };
      coverage.set(id,range);
    }
    return range;
  }
  /** A scalar merge resolves across eligible attempts. Structured scores
   * can only compete with a column in the same attempt and attachment.
   * @param {RecordDescriptor} d */
  function scopes(d) {
    const id = trainingSeries(d,input.history);
    const local = ["extra",d.rank,d.attempt,d.attachment].join("/");
    if (d.family === "scalar" || d.family === "column" && d.name === "extra_json") {
      const columns = forSeries("extra/" + d.rank + "/" + (input.history === "historical" ? d.attempt : ""));
      if (d.family === "column") return [columns,forSeries(local)];
      return [forSeries(id,columns)];
    }
    const columns = d.family === "measurement" && d.kind === "scalar" ? forSeries(local) : undefined;
    return [forSeries(id,columns)];
  }
  const pages = [];
  let incompatible = 0, unmatched = 0, gaps = false;
  for (const page of [...input.pages,...related]) {
    const entry = byId.get(page.id);
    const d = entry?.status === page.descriptor.status ? entry : page.descriptor;
    if (isProbeRecord(d)) continue;
    const lookup = related.has(page);
    if (!matchesPage(page,d,input.generation,input.history) ||
        (lookup ? d.family !== "training" || d.name !== "boundary" :
          input.attachment != null && page.items.some((item)=>item.step !== input.attachment))) {
      if (!lookup) for (const range of scopes(d)) range.known = false;
      incompatible++;
      continue;
    }
    const items = page.items.filter(item=>matchesPosition(item,d,input.history));
    unmatched += page.items.length - items.length;
    const incomplete = !page.complete && !page.next_page_token || !!(page.missing_ranges.length || page.missing_omitted || page.projection_omitted);
    if (!lookup) {
      loaded.set(d.id,(loaded.get(d.id) ?? 0) + items.length);
      if (page.next_page_token) continued.add(d.id);
      else terminal.add(d.id);
      if (incomplete && d.status === "available") gaps = true;
      const ranges = scopes(d);
      for (const range of ranges) {
        missingRanges(range,d,page.missing_ranges);
        recordSupport(range,d,page,items);
      }
      if (page.requested) {
        const {from_step:from,to_step:to} = page.requested;
        if (!/^-?\d{1,20}$/.test(from) || !/^-?\d{1,20}$/.test(to) || BigInt(from) >= BigInt(to)) {
          for (const range of ranges) range.known = false;
          incompatible++;
        } else {
          for (const range of ranges) {
            if (range.from == null || BigInt(from) > BigInt(range.from)) range.from = from;
            if (range.to == null || BigInt(to) < BigInt(range.to)) range.to = to;
          }
        }
      }
    }
    pages.push({items,descriptor:d,lookup,incomplete});
  }
  const catalogGaps = input.catalogGaps?.filter(gap=>!indexed(gap));
  for (const id of continued) if (!terminal.has(id)) pending.add(id);
  for (const d of descriptors) {
    if (isProbeRecord(d)) continue;
    if (catalogGaps?.length) for (const source of scopes(d)) missingRanges(source,d,catalogGaps);
    if (d.status !== "available" && d.status !== "unreadable") {
      if (d.kind === "scalar") for (const source of scopes(d)) unlocated(source,d);
      continue;
    }
    const truncated = !terminal.has(d.id) || (input.attachment == null ?
      d.count == null ? input.limited : String(loaded.get(d.id)) !== String(d.count) : input.limited);
    if (!truncated && !pending.has(d.id)) continue;
    pending.add(d.id);
    for (const source of scopes(d)) unlocated(source,d);
  }
  for (const range of coverage.values()) combineGaps(range);
  const unresolved = pending.size > 0;
  const rangeComplete = exhausted && !unresolved && !incompatible && !unmatched && !gaps;
  return { pages, incompatible, unmatched, unresolved, rangeComplete, closed:rangeComplete && input.attachment == null, coverage };
}
