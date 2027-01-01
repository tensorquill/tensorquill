import { trainingState } from "./training.js";
import { count, inputs, key, object } from "./training-inputs.js";
import { batches, partitions } from "./training-batches.js";
import { optimizerOutcome } from "./optimizer-outcome.js";
import { optimizerDecisions } from "./training-objective.js";
import { union } from "./host.js";

/** @import { WorkRates, WorkStep } from "../../../types/work-rates" */
/** @import { Boundary, Window } from "../../../types/training" */
/** @import { HostEvidence, HostSpan } from "../../../types/host" */
/** @import { Scope } from "./host-view.js" */

const quantities = [
  ["non_padding", "Valid tokens"], ["slots", "Token slots"], ["padding", "Padding tokens"],
  ["supervised", "Supervised tokens"], ["rows", "Rows"], ["examples", "Examples"],
];

/** @param {number} n */
const show = n => Number.isFinite(n) ? String(Number(n.toPrecision(6))) : "—";

/** @param {WorkStep[]} steps @param {string} unit */
function total(steps, unit) {
  let amount = 0n;
  for (const step of steps) {
    const value = step.counts.get(unit);
    if (value == null) return;
    amount += value;
  }
  return amount;
}

/** @param {Window[]} rows */
function consumption(rows) {
  /** @type {Map<string,bigint>} */
  const counts = new Map();
  for (const [field, unit] of quantities) {
    let sum = 0n;
    if (rows.length && rows.every(({facts}) => {
      const value = facts[field];
      if (!count(value)) return false;
      sum += BigInt(value);
      return true;
    })) counts.set(unit, sum);
  }
  return counts;
}

/** @param {WorkRates} result @param {HostSpan[]} spans @param {boolean} confirmed */
function throughput(result, spans, confirmed) {
  const {steps, tables, facts} = result;
  const first = steps[0], last = steps[steps.length - 1];
  const elapsed = last.end - first.start;
  /** @type {[bigint,bigint][]} */
  const intervals = [];
  for (const span of spans) {
    if (span.phase !== "pause" && span.phase !== "evaluation") continue;
    if (span.start_ns != null && BigInt(span.start_ns) >= last.end ||
        span.end_ns != null && BigInt(span.end_ns) <= first.start) continue;
    if (span.start_ns == null || span.end_ns == null) {
      confirmed = false;
      continue;
    }
    intervals.push([BigInt(span.start_ns), BigInt(span.end_ns)]);
  }
  const timed = steps.reduce((n, step) => n + step.end - step.start, 0n);
  // Intersect the two unions without expanding every pause against every step.
  const pauses = union(intervals);
  for (const {start,end} of steps) intervals.push([start,end]);
  const paused = timed + pauses - union(intervals);
  const active = confirmed ? timed - paused : 0n;
  facts.push("Steps " + first.step + "–" + last.step + " · " + steps.length + " attempts · " +
    show(Number(elapsed)/1e9) + " s elapsed · " + show(Number(elapsed-timed)/1e9) + " s between steps.");
  if (confirmed) facts.push(show(Number(active)/1e9) + " s active · " + show(Number(paused)/1e9) + " s in pauses or evaluation during steps.");
  else result.gaps.push("Active rates need confirmed pauses and complete pause and evaluation intervals.");
  const rows = [];
  for (const unit of [...quantities.map(([,name]) => name), "Attempted updates", "Applied updates", "Applied valid tokens"]) {
    const n = total(steps, unit);
    if (n != null) result.units.push(unit);
    rows.push({cells:[unit, n == null ? "—" : String(n), n == null || !active ? "—" : show(Number(n)*1e9/Number(active)),
      n == null ? "—" : show(Number(n)*1e9/Number(elapsed))]});
  }
  facts.push("Processing includes skips. Applied updates require success from every optimizer.");
  if (result.units.length < rows.length) result.gaps.push("Missing totals need complete counts, matching data partitions or verified optimizer outcomes.");
  tables.push({ kind:"both", title:"Observed throughput", columns:["Unit","Total","Active / s","Elapsed / s"], rows });
}

/** @import {RecordDescriptor, SamplePage, MeasurementGap} from "../../../types/measurements" */
/** @typedef {{generation:string,descriptors:RecordDescriptor[],pages:SamplePage[],catalogGaps:MeasurementGap[]}} Source */

/** Only native record fields and named training calls carry work evidence.
 * @param {RecordDescriptor} d */
export function workChannel(d) {
  if (d.attachment !== "training") return;
  const {family, source, name, kind} = d;
  if (family === "training" && (name === "boundary" || name === "step_skipped")) return name;
  if (family !== "measurement") return;
  if (source === "record" && name === "measurements") return name;
  if ((source === "training" || source === "record" && kind === "omission") &&
      (name === "microbatch" || name === "update")) return name;
}

/** A projection repeats every omission attached to its training row.
 * Only a named omission in this attempt can narrow that loss to one input.
 * @param {Source} source */
function rateInputs({descriptors,pages,catalogGaps}) {
  const unrelated = catalogGaps.length > 0 && catalogGaps.every(g => g.domain === "seq" || g.domain === "manifest");
  /** @type {Set<NonNullable<ReturnType<typeof workChannel>>>} */
  const missing = new Set();
  /** @type {Map<string,bigint>} */
  const named = new Map();
  for (const d of descriptors) {
    if (d.status === "available" && d.kind !== "omission" && (d.complete || unrelated)) continue;
    const channel = workChannel(d);
    if (d.kind === "omission" && d.name && channel !== "measurements" && count(d.count)) {
      const owner = d.rank + "/" + d.attempt;
      named.set(owner, (named.get(owner) ?? 0n) + BigInt(d.count));
    }
    if (channel) missing.add(channel);
  }
  const available = descriptors.filter(d => d.status === "available" && workChannel(d));
  const ids = new Set(available.map(d => d.id));
  /** @type {Map<string,bigint>} */
  const seen = new Map();
  const training = [];
  for (const page of pages) {
    const d = page.descriptor;
    const channel = workChannel(d);
    if (!channel || !ids.has(d.id)) continue;
    const owner = d.rank + "/" + d.attempt;
    let explained = true;
    const items = page.items.map(i => {
      if (i.status !== "available" || d.family === "measurement" && !count(i.ordinal)) missing.add(channel);
      if (i.omitted === undefined || i.omitted === 0 || i.omitted === "0") return i;
      const id = owner + "/" + i.step;
      const prior = seen.get(id);
      if (!count(i.omitted) || prior != null && prior !== BigInt(i.omitted)) explained = false;
      else if (prior == null) {
        seen.set(id, BigInt(i.omitted));
        const left = (named.get(owner) ?? 0n) - BigInt(i.omitted);
        if (left < 0n) explained = false;
        named.set(owner,left);
      }
      return {...i, omitted:0};
    });
    const loss = page.omitted !== 0 && page.omitted !== "0" && page.omitted !== undefined;
    if (!explained || loss && (!count(page.omitted) || !page.items.some(i=>count(i.omitted) && BigInt(i.omitted)>0n))) {
      missing.add("measurements");
    }
    const gaps = page.missing_ranges.filter(g => g.domain !== "seq" && g.domain !== "manifest");
    training.push({...page, items, missing_ranges:gaps,
      complete:page.complete || !gaps.length && (loss || unrelated && !!page.missing_ranges.length)});
  }
  return {available, training, missing, disclosed:unrelated || !!named.size};
}

/** Validate complete observations before retaining the last hundred updates.
 * Draw conflicts, delayed calls, launch stamps and pause endpoints may live anywhere in this attempt.
 * @param {string} run @param {Source} source @param {HostEvidence} host */
function workSlice(run, source, host) {
  const {generation,catalogGaps} = source;
  const {available,training,missing,disclosed} = rateInputs(source);
  const invalid = missing.has("boundary") || source.descriptors.some(d => workChannel(d) === "boundary" &&
    (d.kind !== "summary" || d.source !== "record")) ||
    training.some(p => workChannel(p.descriptor) === "boundary" && p.items.some(i => i.ordinal != null || i.seq != null ||
      i.status !== "available" || !object(i.value) || i.value.phase != null && i.value.phase !== "train" ||
      object(i.value.batch_units) && i.value.batch_units.launch_ref != null &&
      (typeof i.value.batch_units.launch_ref !== "string" || !/^[0-9a-f]{64}$/.test(i.value.batch_units.launch_ref))));
  const {state} = trainingState({run,generation,history:"resolved",descriptors:available,pages:training,complete:true,catalogGaps});
  const boundaries = [...state.updates.values()];
  const plans = new Set(boundaries.map(u => u.fields.batch_plan).filter(object).map(p => p.world_size).filter(n => n != null));
  const [world] = plans;
  if (typeof world === "number") state.world = world;
  const channels = Map.groupBy(state.facts, f => workChannel(f.descriptor));
  // The readers share update identities but validate each source independently.
  const reports = {...state, complete:true, facts:channels.get("update") ?? []};
  inputs(reports);
  const work = {...state, complete:true, facts:channels.get("microbatch") ?? []};
  const observations = inputs(work);
  const measured = work.complete && !missing.has("measurements") && !missing.has("microbatch");
  const rows = batches(work, observations, true);
  const coverage = {groups:measured && !missing.has("update"), native:!missing.has("step_skipped")};
  const compatible = reports.complete && !missing.has("measurements");
  const skips = Map.groupBy(channels.get("step_skipped") ?? [], f => key(f.target));
  const local = Map.groupBy(rows,row=>key(row.target));
  const updates = boundaries.slice(-100).map(u => {
    const id = key(u.target);
    const decision = compatible ? applied(u, skips.get(id) ?? [], local.get(id) ?? [], coverage) : undefined;
    u.groups.clear();
    return {...u,decision};
  });
  const steps = new Set(updates.map(u => u.target.sample.step));
  const kept = measured ? rows.filter(r => steps.has(r.target.sample.step)) : [];
  const spans = host.spans.filter(s => s.phase === "step" ? s.observed_step != null && steps.has(s.observed_step) :
    !s.rank && (s.phase === "pause" || s.phase === "evaluation"));
  const native = host.training.filter(t => t.name === "step_time" && (!steps.size || steps.has(t.step)))
    .sort((a,b) => Number(BigInt(a.step)-BigInt(b.step)));
  if (!steps.size && new Set(native.map(t=>t.step)).size !== native.length) native.length = 0;
  return {run, generation, rank:source.descriptors[0].rank, attempt:source.descriptors[0].attempt,
    updates, kept, spans, native:native.slice(-100), sizes:[...plans], disclosed, invalid:invalid || !state.closed};
}

/** @param {string} run @param {Source} source @param {HostEvidence} host */
export function workSlices(run,source,host) {
  const groups = Map.groupBy(source.descriptors,d => d.rank + "/" + d.attempt);
  const pages = Map.groupBy(source.pages,p => p.rank + "/" + p.descriptor.attempt);
  const spans = Map.groupBy(host.spans,s => s.rank + "/" + s.attempt);
  const native = Map.groupBy(host.training,t => t.rank + "/" + t.attempt);
  return [...groups].map(([id, descriptors]) => workSlice(run, {
    ...source, descriptors, pages:pages.get(id) ?? [],
  }, {...host, spans:spans.get(id) ?? [], training:native.get(id) ?? []}));
}

/** @param {string} run @param {import("../host-data.js").Window} window @param {Scope|undefined} scope
 * @param {HostEvidence} host @param {boolean} confirmed @returns {WorkRates} */
export function workRates(run, window, scope, host, confirmed) {
  const { generation, complete } = window;
  /** @type {WorkRates} */
  const result = { key:JSON.stringify([run,generation,scope?.key]), facts:[], gaps:[], tables:[], units:[], steps:[],
    assertion:"The model, precision, allocation, price and target are unchanged over this sample and the remaining work." };
  if ("calculations" in window) return calculatedRates(result, window.calculations.work, scope, confirmed);
  const { catalogGaps } = window;
  if (window.limited && window.recent) result.facts.push("Recent rates use verified steps from every page. Earlier host tables may be missing.");
  if (!scope || scope.mismatched || !complete && !window.recent ||
      catalogGaps.some(g => g.domain !== "seq" && g.domain !== "manifest")) {
    result.gaps.push(window.next ? "Choose More observations to finish the rate window." :
      window.recent === null ? "This history exceeds the per-rank or recent evidence limit." :
      "Rates need complete training boundaries and a current rank history.");
    return result;
  }
  const slices = (window.recent ?? workSlices(run, window, host)).filter(s =>
    scope.ready.has(s.rank) && String(scope.bases.get(s.rank)?.attempt) === s.attempt);
  if (slices.some(s => s.disclosed)) result.gaps.push("Other observations are missing. Rates use only verified training inputs.");
  const updates = slices.flatMap(s => s.updates)
    .sort((a,b)=>Number(BigInt(a.target.sample.step)-BigInt(b.target.sample.step)));
  const localClock = slices.find(s => s.rank === 0 && !s.invalid && s.generation === generation && s.run === run);
  if (slices.some(s => s.invalid || s.generation !== generation || s.run !== run) || !updates.length) {
    localTiming(result, localClock);
    result.gaps.push("Rates need complete training boundaries and a current rank history.");
    return result;
  }
  const sizes = new Set(slices.flatMap(s => s.sizes));
  if (scope.world != null) sizes.add(scope.world);
  const [declared] = sizes;
  const world = sizes.size ? declared : !scope.more && scope.bases.size === 1 ? 1 : undefined;
  if (sizes.size > 1 || typeof world !== "number" || !count(world) || world < 1) {
    localTiming(result, localClock);
    result.gaps.push("Job rates need consistent rank membership.");
    return result;
  }
  const kept = slices.flatMap(s=>s.kept);
  const {state} = trainingState({run,generation,history:"resolved",complete:true,pages:[]});
  state.world = world;
  state.updates = new Map(updates.map(u=>[key(u.target),u]));
  /** @type {Map<string,Window[]>} */
  const counted = new Map();
  if (world > 1) partitions(state,kept,counted);
  host = {...host, spans:slices.flatMap(s=>s.spans),training:slices.flatMap(s=>s.native)};
  const ranks = new Set(updates.map(u => u.target.rank));
  const current = !scope.more && ranks.size === world && [...ranks].every(r => r >= 0 && r < world) &&
    scope.bases.size === world;
  const byStep = Map.groupBy(updates, u => u.target.sample.step);
  const local = Map.groupBy(kept, row => key(row.target));
  const spans = host.spans.filter(s => s.rank === 0 && s.attempt === String(scope.bases.get(0)?.attempt));
  const times = Map.groupBy(spans.filter(s => s.phase === "step"), s => s.observed_step);
  /** @type {string|undefined} */
  let clock;
  /** @type {string|undefined} */
  let regime;
  for (const [step, peers] of [...byStep].reverse()) {
    const primary = peers.find(u => u.target.rank === 0);
    const at = times.get(step);
    if (!current || !primary || peers.length !== world ||
        world > 1 && (!primary.launch || peers.some(u => u.launch !== primary.launch))) break;
    const rows = world === 1 && primary.support ? local.get(key(primary.target)) : counted.get(step);
    const counts = consumption(rows && peers.every(u => count(u.fields.microbatches)) ? rows : []);
    const span = at?.length === 1 ? at[0] : undefined;
    if (!span?.elapsed_ms || span.reason === "unreadable" || span.start_ns == null || span.end_ns == null) {
      if (!result.steps.length && counts.size) result.facts.push("Step " + step + " · " + world + (world === 1 ? " observed rank · " : " observed ranks · ") +
        [...counts].map(([unit,n]) => n + " " + unit.toLowerCase()).join(" · "));
      break;
    }
    clock ??= span.process;
    const start = BigInt(span.start_ns), end = BigInt(span.end_ns);
    const next = result.steps[0];
    if (clock !== span.process || next && (end > next.start || BigInt(next.step) !== BigInt(step)+1n)) break;
    const layout = JSON.stringify([...new Set(rows?.map(({facts:f}) =>
      JSON.stringify([f.dataset,f.revision,f.split,f.partition,f.plan])))].sort());
    regime ??= layout;
    if (layout !== regime) break;
    counts.set("Attempted updates", 1n);
    const outcomes = new Set(peers.map(u => u.decision));
    const [all] = outcomes;
    if (outcomes.size === 1 && all != null) {
      counts.set("Applied updates", all ? 1n : 0n);
      const tokens = counts.get("Valid tokens");
      if (tokens != null) counts.set("Applied valid tokens", all ? tokens : 0n);
    }
    result.steps.unshift({step, start, end, counts});
    if (result.steps.length === 100) break;
  }
  if (result.steps.length) {
    const population = !sizes.size ? "Rank 0 only · job size unknown" :
      world === 1 ? "Single rank" : world + " ranks · " + (scope.world ? "run status" : "batch plans");
    result.facts.push(population + " · Rank 0 attempt " + scope.bases.get(0)?.attempt + " · Clock " + clock);
    if (world > 1 && result.steps.some(s => s.counts.has("Valid tokens")))
      result.facts.push("Each matching data partition counts once per step.");
    throughput(result, spans.filter(s => s.process === clock), confirmed);
  } else result.gaps.push("Job rates need complete peers in one launch and a positive timed step.");
  result.key = JSON.stringify([result.key, world, clock, regime, result.steps[0]?.step, result.steps.at(-1)?.step, result.units]);
  localTiming(result, localClock);
  spread(result, host, byStep, world);
  return result;
}

/** Only catalogs without calculation reads use the raw interval path.
 * @param {WorkStep[]} steps @param {string} unit */
function legacyForecast(steps, unit) {
  if (steps.length < 10) return { forecast_reason: "insufficient_history" };
  const n = total(steps, unit);
  if (!n) return;
  const end = steps[steps.length-1];
  const mid = Math.floor(steps.length/2);
  return {
    elapsed_per_second: Number(n)*1e9/Number(end.end - steps[0].start),
    half_rates: [
      Number(total(steps.slice(0,mid),unit))*1e9/Number(steps[mid].start - steps[0].start),
      Number(total(steps.slice(mid),unit))*1e9/Number(end.end - steps[mid].start),
    ],
  };
}

/** @param {WorkRates} rates @param {string} unit @param {string} remaining */
export function forecast({steps, units, byUnit}, unit, remaining) {
  /** @param {string} why */
  const missing = why => ({seconds:null, facts:[], gaps:[why]});
  const basis = byUnit ? byUnit.get(unit) : legacyForecast(steps, unit);
  if (basis?.forecast_reason === "insufficient_history") return missing("An estimate needs at least 10 consecutive comparable attempts.");
  if (!count(remaining)) return missing("Enter the whole number of units remaining at the last observed step.");
  if (!basis?.elapsed_per_second || !basis.half_rates || !units.includes(unit))
    return missing("This unit needs a known, positive elapsed rate.");
  const {elapsed_per_second: rate, half_rates: halves} = basis;
  const end = steps[steps.length-1];
  const seconds = Number(remaining)/rate;
  const facts = ["Estimated time remaining " + show(seconds) + " s · " + remaining + " " + unit.toLowerCase() +
    ` at ${show(rate)}/s elapsed · steps ${steps[0].step}\u2060–\u2060${end.step}.`,
    "First and second half rates " + halves.map(v => `${show(v)}/s (${v > 0 ? show(Number(remaining)/v) + " s" : "no estimate"})`).join(" and ") + "."];
  return { seconds, halves, facts, gaps:[] };
}

/** @param {WorkRates} result @param {string} label @param {number[]} durations */
function percentiles(result, label, durations) {
  if (!durations.length) return;
  durations.sort((a,b) => a-b);
  /** @param {number} p */
  const at = p => show(durations[Math.ceil(durations.length*p)-1]);
  result.facts.push("Rank 0 " + label + " · p50 " + at(.5) + " ms · p95 " + at(.95) +
    " ms · nearest rank over " + durations.length + (durations.length === 1 ? " positive duration." : " positive durations."));
}

/** @param {WorkRates} result @param {ReturnType<typeof workSlice>|undefined} clock */
function localTiming(result, clock) {
  if (!clock) return;
  if (result.steps.length) {
    percentiles(result, "elapsed step", result.steps.map(s => Number(s.end-s.start)/1e6));
    return;
  }
  const spans = Map.groupBy(clock.spans.filter(s => s.phase === "step"), s => s.observed_step);
  const reference = [];
  for (const {target} of clock.updates) {
    const at = spans.get(target.sample.step);
    if (at?.length === 1 && at[0].reason !== "unreadable" && at[0].elapsed_ms) reference.push(at[0]);
  }
  if (reference.length) {
    const process = reference[reference.length-1].process;
    const start = reference.findLastIndex(s => s.process !== process) + 1;
    percentiles(result, "elapsed step · Clock " + process, reference.slice(start).map(s => Number(s.elapsed_ms)));
  } else {
    const byStep = Map.groupBy(clock.native,t => t.step);
    const durations = clock.native.filter(t => byStep.get(t.step)?.length === 1 && t.ms > 0);
    percentiles(result, "native step time", durations.map(t => t.ms));
  }
}

/** @param {WorkRates} result @param {HostEvidence} host @param {Map<string,Boundary[]>} byStep @param {number} world */
function spread(result, host, byStep, world) {
  if (world < 2) return;
  const spans = Map.groupBy(host.spans.filter(s => s.phase === "step"), s => [s.rank,s.attempt,s.observed_step].join("/"));
  const native = Map.groupBy(host.training, s => [s.rank,s.attempt,s.step].join("/"));
  const rows = [];
  const steps = result.steps.length ? result.steps.map(s => s.step) : [...byStep.keys()].slice(-100);
  for (const step of steps) {
    const peers = byStep.get(step) ?? [];
    const launch = peers.find(u => u.target.rank === 0)?.launch ?? peers[0]?.launch;
    const explicit = [], recorded = [];
    for (const {target, launch:source} of peers) {
      if (target.rank >= world || !launch || launch !== source) continue;
      const id = key(target);
      const s = spans.get(id), t = native.get(id);
      if (s?.length === 1 && s[0].reason !== "unreadable" && s[0].elapsed_ms)
        explicit.push({rank:target.rank,ms:s[0].elapsed_ms});
      if (t?.length === 1 && t[0].ms > 0) recorded.push({rank:target.rank,ms:t[0].ms});
    }
    const useSpans = explicit.length >= 2 || explicit.length === 1 && recorded.length < 2;
    const chosen = useSpans ? explicit : recorded;
    const ranks = chosen.map(s => s.rank).sort((a,b)=>a-b);
    const times = chosen.map(s => s.ms);
    const low = Math.min(...times), high = Math.max(...times);
    rows.push({cells:[step, useSpans ? "Step span" : "Step time", ranks.join(", ") || "—",
      times.length + " / " + world, show(low), show(high), times.length >= 2 ? show(100*(high-low)/high) : "—"]});
  }
  if (!rows.length) return;
  result.facts.push("Spread is (max − min) / max across at least two timed peers in the same launch.");
  result.tables.push({ kind:"both", title:"Rank timing spread",
    columns:["Step","Source","Ranks","Timed / expected","Min (ms)","Max (ms)","Spread (%)"], rows });
}

/** @param {Boundary} update @param {import("../../../types/training").Fact[]} skips
 * @param {Window[]} consumed @param {{groups:boolean,native:boolean}} coverage */
function applied(update, skips, consumed, coverage) {
  if (skips.length > 1) return;
  const skip = skips[0];
  if (skip && (skip.descriptor.source !== "record" || skip.descriptor.kind !== "scalar" || skip.item.ordinal != null)) return;
  const native = skip && optimizerOutcome({ value:skip.item.value, update:skip.item.update });
  if (native?.application === "unknown") return;

  // Even an incomplete group can contradict a native outcome.
  const decisions = optimizerDecisions(update.groups);
  let skipped = 0, succeeded = 0;
  for (const values of decisions.values()) {
    if (values.size > 1) return;
    if (values.has(true)) skipped++;
    if (values.has(false)) succeeded++;
  }
  const complete = coverage.groups && update.support && update.groups.size > 0 &&
    consumed.every(row => update.groups.has(String(row.facts.group))) &&
    [...update.groups.values()].every(({facts,outcomes}) => outcomes.length > 0 &&
      outcomes.length === Number(facts.expected_optimizers) &&
      new Set(outcomes.map(o => String(o.optimizer))).size === outcomes.length &&
      outcomes.every(o => typeof o.skipped === "boolean"));
  if (native) {
    if (!coverage.native && !complete) return;
    if (native.application === "applied") return skipped ? undefined : true;
    if (native.application === "skipped") return succeeded ? undefined : false;
    if (native.of == null || native.skipped == null || complete && decisions.size !== native.of ||
        skipped > native.skipped || succeeded > native.of-native.skipped) return;
    return false;
  }

  return complete ? !skipped : undefined;
}

/** @param {WorkStep[]} steps */
export function elapsedRates(steps) {
  if (!steps.length) return null;
  const elapsed = Number(steps[steps.length - 1].end - steps[0].start) / 1e9;
  const tokens = total(steps, "Valid tokens");
  return { tokens: tokens == null ? null : Number(tokens) / elapsed, attempts: steps.length / elapsed };
}

/** @param {WorkRates} result @param {import("../../../types/calculations").CalculationPage} work
 * @param {Scope | undefined} scope @param {boolean} confirmed */
function calculatedRates(result, work, scope, confirmed) {
  const { facts, gaps, units, tables, steps } = result;
  const summaries = work.items.filter(item => item.type === "work_rates");
  if (work.reason) gaps.push("Rates · " + work.reason.replaceAll("_", " "));
  const summary = summaries[0];
  if (!scope || scope.mismatched || !scope.ready.has(0) || work.status !== "available" || work.next_page_token ||
      summaries.length !== 1 || work.items.some(item => item.type === "gap") ||
      summary.rank !== 0 || summary.attempt !== String(scope.bases.get(0)?.attempt) ||
      work.missing_omitted || work.missing_ranges.some(g => g.domain !== "seq" && g.domain !== "manifest")) {
    gaps.push("Rates need complete training boundaries and a current rank history.");
    return result;
  }
  const {attempts, world_size, process, timing, spread, rates, if_pauses_confirmed: active} = summary.value;
  const world = world_size ?? scope.world ?? 1;
  const members = new Set(attempts.map(a => a.rank));
  const current = (summary.value.scope === "job" || world === 1) && !scope.more &&
    world === scope.bases.size && world === members.size && world === attempts.length &&
    (scope.world == null || world === scope.world) &&
    attempts.every(a => a.rank < world && scope.ready.has(a.rank) && String(scope.bases.get(a.rank)?.attempt) === a.attempt);
  const intervals = work.items.filter(item => item.type === "work_step");
  const {first_step, last_step, count, elapsed_ns, between_ns, untimed_counts} = summary.value;
  if (work.missing_ranges.length) gaps.push("Other observations are missing. Rates use only verified training inputs.");
  if (current && count === 0 && untimed_counts && summary.status !== "unavailable") {
    const counts = quantities.flatMap(([key, name]) => untimed_counts[key] == null ? [] : [untimed_counts[key] + " " + name.toLowerCase()]);
    if (counts.length) facts.push("Step " + summary.step + " · " + world + (world === 1 ? " observed rank · " : " observed ranks · ") +
      counts.join(" · "));
  }
  const supported = current && summary.status !== "unavailable" &&
    count > 0 && count <= 100 && intervals.length === count && intervals[0].step === first_step &&
    intervals.at(-1)?.step === last_step && elapsed_ns && BigInt(elapsed_ns) > 0n && between_ns != null &&
    intervals.every(({rank, attempt, step, value, status}, index) => rank === 0 && attempt === summary.attempt &&
      status !== "unavailable" && BigInt(value.start_ns) < BigInt(value.end_ns) &&
      (!index || BigInt(intervals[index - 1].step) + 1n === BigInt(step) &&
        BigInt(intervals[index - 1].value.end_ns) <= BigInt(value.start_ns)));
  if (supported) {
    const population = world_size == null && scope.world == null ? "Rank 0 only · job size unknown" :
      world === 1 ? "Single rank" : world + " ranks · " + (scope.world ? "run status" : "batch plans");
    facts.push(population + " · Rank 0 attempt " + summary.attempt + " · Clock " + process);
    const names = [...quantities, ["attempted_updates", "Attempted updates"], ["applied_updates", "Applied updates"],
      ["applied_valid_tokens", "Applied valid tokens"]];
    const byUnit = new Map(rates.map(row => [row.unit, row]));
    const paused = confirmed && active.status === "available" && active.active_ns != null && active.paused_ns != null;
    for (const {step, value} of intervals) {
      const counts = new Map();
      for (const [unit, name] of names) if (value.counts[unit] != null) counts.set(name, BigInt(value.counts[unit]));
      steps.push({step, start: BigInt(value.start_ns), end: BigInt(value.end_ns), counts});
    }
    if (world > 1 && steps.some(s => s.counts.has("Valid tokens"))) facts.push("Each matching data partition counts once per step.");
    facts.push("Steps " + first_step + "–" + last_step + " · " + count + " attempts · " +
      show(Number(elapsed_ns)/1e9) + " s elapsed · " + show(Number(between_ns)/1e9) + " s between steps.");
    if (paused) facts.push(show(Number(active.active_ns)/1e9) + " s active · " +
      show(Number(active.paused_ns)/1e9) + " s in pauses or evaluation during steps.");
    else gaps.push("Active rates need confirmed pauses and complete pause and evaluation intervals.");
    const readings = new Map();
    const rows = names.map(([unit, name]) => {
      const row = byUnit.get(unit);
      if (row?.total == null || !steps.every(s => s.counts.has(name))) return {cells: [name, "—", "—", "—"]};
      if (row.elapsed_per_second != null) {
        units.push(name);
        readings.set(name, row);
      }
      return { cells: [name, row.total,
        paused && row.active_per_second_if_confirmed != null ? show(row.active_per_second_if_confirmed) : "—",
        row.elapsed_per_second != null ? show(row.elapsed_per_second) : "—"] };
    });
    result.byUnit = readings;
    facts.push("Processing includes skips. Applied updates require success from every optimizer.");
    if (units.length < rows.length) gaps.push("Missing totals need complete counts, matching data partitions or verified optimizer outcomes.");
    tables.push({ kind:"both", title:"Observed throughput", columns:["Unit","Total","Active / s","Elapsed / s"], rows });
    result.key = JSON.stringify([result.key, world, process, first_step, last_step, units]);
  } else gaps.push("Job rates need complete peers in one launch and a positive timed step.");
  if (summary.status !== "unavailable" && timing && attempts.some(a => a.rank === 0 && a.attempt === summary.attempt)) {
    const label = timing.source === "step_time" ? "native step time" :
      "elapsed step" + (!steps.length && process != null ? " · Clock " + process : "");
    facts.push("Rank 0 " + label + " · p50 " + show(timing.p50_ms) + " ms · p95 " + show(timing.p95_ms) +
      " ms · nearest rank over " + timing.count + (timing.count === 1 ? " positive duration." : " positive durations."));
  }
  if (current && summary.status !== "unavailable" && world > 1 && spread.length) {
    facts.push("Spread is (max − min) / max across at least two timed peers in the same launch.");
    tables.push({ kind:"both", title:"Rank timing spread",
      columns:["Step","Source","Ranks","Timed / expected","Min (ms)","Max (ms)","Spread (%)"],
      rows: spread.map(row => ({cells:[row.step, row.source === "step_time" ? "Step time" : "Step span", row.ranks.join(", ") || "—",
        row.ranks.length + " / " + world, ...[row.min_ms,row.max_ms,row.percent].map(n => n == null ? "—" : show(n))]})) });
  }
  return result;
}
