import { batches, recorded } from "./training-batches.js";
/** @import { Descriptor, RecordDescriptor } from "../../../types/measurements.js" */
/** @import { InspectionPoint } from "../../../types/selection.js" */
/** @import { TrainingInput, TrainingEvidence, TrainingState, TrainingTable, TrainingPoint } from "../../../types/training.js" */
import { displacedBasis, matchesSample } from "./selection.js";
import { metricEntry } from "./catalog.js";
import { inputs, table, amount, count, object, missing, key } from "./training-inputs.js";
import { trainingWindow } from "./training-window.js";
import { objectives } from "./training-objective.js";

/** @param {Descriptor[]} items @returns {RecordDescriptor[]} */
export function trainingDescriptors(items) {
  const order = ["boundary", "step_skipped", "update", "microbatch", "coverage", "lr", "grad_scale"];
  /** @param {RecordDescriptor} d */
  const priority = (d) => d.family === "backward" ? 2 : order.indexOf(d.name ?? "") < 0 ? 9 : order.indexOf(d.name ?? "");
  return items.filter(/** @returns {d is RecordDescriptor} */ (d) => d.reader === "record" && (
    ["backward", "scalar"].includes(d.family) ||
    d.family === "training" && ["boundary", "lr", "grad_scale", "step_skipped"].includes(d.name ?? "") ||
    d.family === "measurement" && (d.source === "training" || d.kind === "scalar" || d.status !== "available") ||
    d.family === "column" && ["extra_json", "data_json"].includes(d.name ?? ""))).sort((a,b) => priority(a) - priority(b));
}

/** @param {TrainingInput} input */
export function trainingState(input) {
  const { run, generation, history } = input;
  const window = trainingWindow(input);
  const scope = { run, generation, history };
  /** @type {TrainingState} */
  const state = { scope, batchTotals:input.batchTotals, coverage:window.coverage, closed:window.closed, rangeComplete:window.rangeComplete, world: input.status?.world_size, complete: input.complete && window.closed, facts: [], updates: new Map(), missing: new Map(), tables: [], unlinked: [] };
  const omitted = new Map();
  const bases = new Map(input.marks?.map((row)=>[row.rank,row.basis]));
  if (window.incompatible) missing(state,"Incompatible read",window.incompatible);
  if (window.unmatched) missing(state,"Unmatched occurrence",window.unmatched);
  if (window.unresolved) missing(state,"Unresolved read");
  const refused = table(state,"both","Unavailable measurements",["Rank / attempt","Source","State","Entries"]);
  for (const d of input.descriptors ?? []) {
    if (d.status === "available") continue;
    const entry = metricEntry(d);
    refused.push({cells:[d.rank + "/" + d.attempt,entry.heading,entry.status,amount(d.count)]});
    state.complete = false;
  }
  for (const {items,descriptor:d,lookup,incomplete} of window.pages) {
    if (incomplete) state.complete = false;
    if (d.status !== "available" && !items.length) missing(state, "Unavailable input");
    for (const item of items) {
      /** @type {TrainingPoint} */
      const target = { ...scope, rank: d.rank, basis:bases.get(d.rank), displaced:item.displaced, sample: { step: item.step, attempt: item.attempt } };
      if (d.family === "scalar" || d.family === "measurement" && d.kind === "scalar") {
        target.id = d.id;
        target.entity = d.entity;
        Object.assign(target.sample, { seq: item.seq ?? null, ordinal: item.ordinal ?? null, occurrence: true });
      }
      const id = key(target);
      if (item.omitted && count(item.omitted)) {
        omitted.set(id + "/" + (item.seq ?? "training"), item.omitted);
        state.complete = false;
      }
      if (item.status !== "available" || item.projection_omitted || d.status !== "available") {
        missing(state, item.status === "omitted" ? "Omitted input" : "Unavailable input");
        if (d.name !== "boundary" || item.status !== "available") continue;
      }
      if (d.family === "training" && d.name === "boundary") {
        const prior = state.updates.get(id);
        if (prior && lookup) continue;
        if (prior || !object(item.value)) {
          if (prior) prior.conflict = true;
          missing(state, "Ambiguous update");
        } else {
          const launchOrdinal = "launch_ordinal" in d && typeof d.launch_ordinal === "number" && count(d.launch_ordinal)
            ? d.launch_ordinal : undefined;
          state.updates.set(id, { target, launchOrdinal, groups:new Map(), fields: item.value, displaced: item.displaced });
        }
      } else state.facts.push({ descriptor: d, item, target });
    }
  }
  for (const [id,boundary] of state.updates) if (boundary.conflict) state.updates.delete(id);
  state.updates = new Map([...state.updates].sort(([,a],[,b]) => Number(BigInt(a.target.sample.step) - BigInt(b.target.sample.step))));
  return { state, omitted };
}

/** @param {TrainingInput} input @returns {TrainingEvidence} */
export function trainingEvidence(input) {
  const { state, omitted } = trainingState(input);
  const { scope } = state;
  const points = [...state.updates.values()].map((u) => u.target);
  const ranks = new Set(points.map((p) => p.rank));
  if (count(input.status?.world_size) && ranks.size < Number(input.status?.world_size)) missing(state, "Ranks outside the read", Number(input.status?.world_size) - ranks.size);
  const observations = inputs(state);
  const kept = batches(state, observations);
  recorded(state, kept, input.incidents ?? []);
  state.tables.push({kind:"both",title:"Unlinked observations",columns:["Rank / attempt / attachment", "Observed step", "Group", "Source", "Reported facts"],
    rows:state.unlinked});
  const traces = objectives(state, input).filter((trace) => {
    const marks = trace.pending && trace.metric === "logged" ? trace.occurrences ?? [] : trace.items;
    if (!marks.length) return false;
    if (marks.length <= 1024 && marks.every((i) => Number.isSafeInteger(Number(i.step)))) return true;
    missing(state,"Trace outside plotting limits · see table");
    return false;
  });
  const summary = [points.length + " recorded rank update" + (points.length === 1 ? "" : "s") + " · " + ranks.size + " observed rank" + (ranks.size === 1 ? "" : "s")];
  if (omitted.size) {
    state.complete = false;
    const total = [...omitted.values()].reduce((n, value) => n + BigInt(value), 0n);
    summary.push(total + (total === 1n ? " omission" : " omissions") + " across attachments");
  }
  for (const [reason, n] of state.missing) summary.push(reason + " · " + n);
  if (!state.complete) summary.push("Partial evidence · counts cover visible observations only");
  return { ...scope, pending:!state.rangeComplete, points, traces, tables: state.tables.filter((t) => t.rows.length), complete: state.complete, summary };
}

/** @param {InspectionPoint} point */
function exact(point) {
  const {sample} = point;
  return !!(sample.occurrence || sample.seq != null || sample.ordinal != null || point.id && point.item);
}

/** @param {InspectionPoint} point @param {TrainingPoint} target */
export function trainingMatches(point, target) {
  if (point.stale || point.pending || point.displaced || target.displaced ||
      point.status && point.status !== "available" || point.available === false || point.run !== target.run ||
      point.generation && point.generation !== target.generation || (point.history ?? "resolved") !== target.history ||
      point.rank !== target.rank || point.sample.attempt !== target.sample.attempt || point.sample.step !== target.sample.step ||
      point.launch !== target.launch || point.group !== target.group) return false;
  if (point.entity && target.entity && point.entity !== target.entity &&
      !(point.entity.startsWith(`${target.entity}/mb/`) || target.entity.startsWith(`${point.entity}/mb/`)) &&
      point.entity !== target.related && !("related" in point && point.related === target.entity)) return false;
  const {sample} = point;
  if (!target.sample.occurrence || !exact(point)) return !target.requiresOccurrence;
  return (!point.id || point.id === target.id) && matchesSample({...sample,occurrence:true},target.sample);
}

/** @param {InspectionPoint|null|undefined} point @param {import("../../../types/training.js").TrainingTrace} trace */
export function trainingTraceReading(point, trace) {
  if (!point) return;
  const matches = (exact(point) && trace.occurrences?.length ? trace.occurrences : trace.items).filter((i) => trainingMatches(point,i.target));
  return matches.length === 1 ? matches[0] : undefined;
}

/** @param {TrainingEvidence} model @param {InspectionPoint} point */
export function trainingRebind(model,point) {
  const probe = {...point,generation:model.generation};
  if (point.stale || point.pending || point.displaced || point.sample.attempt == null) return null;
  const candidates = point.entity || point.id || exact(point)
    ? model.tables.flatMap((t) => t.rows.map((r) => r.target)) : model.points;
  for (const target of candidates) {
    if (target && target.id === point.id && (target.entity ?? null) === (point.entity ?? null) &&
        !!target.sample.occurrence === exact(point) && !displacedBasis(point.basis,target.basis ?? null) && trainingMatches(probe,target)) return target;
  }
  return null;
}

/** @param {TrainingEvidence} model @param {InspectionPoint|null} point @returns {TrainingTable[]} */
export function trainingSelection(model, point) {
  if (!point) return [];
  return model.tables.map((t) => ({ ...t, rows: t.rows.filter(({target,peers}) =>
    target && trainingMatches(point,target) || peers?.some((p) => trainingMatches(point,p))) })).filter((t) => t.rows.length);
}

/** Accept only the verified local reader's in-memory research result.
 * @param {unknown} doc @returns {TrainingTable[]} */
export function trainingAudits(doc) {
  if (!object(doc) || doc.source_kind !== "research" || !Array.isArray(doc.payload)) return [];
  const ids = new Map();
  /** @param {unknown} value */
  function reference(value) {
    if (typeof value !== "string" || !/^[0-9a-f]{64}$/.test(value)) return "—";
    if (!ids.has(value)) ids.set(value, ids.size + 1);
    return "#" + ids.get(value);
  }
  /** @type {TrainingTable[]} */
  const tables = [];
  for (const family of ["leakage", "contamination"]) {
    const rows = [];
    const leak = family === "leakage";
    for (const row of doc.payload) {
      if (!object(row) || row.family !== family || !count(row.rank) || !count(row.step)) continue;
      const data = object(row.data) ? row.data : {};
      const status = typeof row.outcome === "string" && ["complete", "historical", "unavailable", "refused", "requested",
        "incompatible", "skipped"].includes(row.outcome) ? row.outcome : "Unknown";
      const channel = data.observed === "attention" || data.observed === "target" ? data.observed : "Unknown";
      const supported = row.status === "complete" && status === "complete" && data.revision != null &&
        data.revision === data.expected_revision && (!leak || data.validated === true && channel !== "Unknown");
      const share = supported && count(data.hits) && count(data.checked) && Number(data.checked) > 0 && BigInt(data.hits) <= BigInt(data.checked) ?
        (Number(data.hits) / Number(data.checked) * 100) + "%" : "—";
      const date = typeof data.audited_at_utc === "string" && /^[\dT:.Z+-]{10,40}$/.test(data.audited_at_utc) ? data.audited_at_utc : "—";
      rows.push({ cells: [String(row.rank), String(row.step), status, amount(data.hits), amount(data.checked), amount(data.excluded), share, date,
        [data.dataset, data.split, data.revision].map(reference).join(" / "), reference(data.expected_revision),
        reference(data.source), reference(data.window), reference(data.method),
        ...(leak ? [reference(data.layout), channel, data.validated === true ? "Yes" : "Unconfirmed"] :
          [reference(data.benchmark), reference(data.benchmark_revision), Number.isFinite(data.threshold) ? String(data.threshold) : "—"]),
        ] });
    }
    if (rows.length) tables.push({ kind: "data", title: leak ? "Supplied boundary leakage" : "Supplied contamination",
      columns: ["Rank", "Step", "State", "Hits", "Checked", "Excluded", "Share", "Audit (UTC)", "Dataset / split / revision", "Expected revision", "Source", "Window", "Method",
        ...(leak ? ["Layout", "Channel", "Validated"] : ["Benchmark", "Benchmark revision", "Threshold"]),
        ], rows });
  }
  return tables;
}
