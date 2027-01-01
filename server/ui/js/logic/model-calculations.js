/** @import { CalculationPage, DerivedItem, ModelResult, Reference } from "../../../types/calculations" */
/** @import { Measurement, RecordDescriptor, SamplePage } from "../../../types/measurements" */
import { object } from "./training-inputs.js";

/** @param {Reference} ref */
const identity = ref => JSON.stringify([ref.id, ref.rank, ref.attempt, ref.step, ref.ordinal ?? null, ref.seq ?? null]);

/** @param {RecordDescriptor} d @param {Measurement} sample */
function reference(d, sample) {
  return {rank:d.rank, attempt:sample.attempt, id:d.id, step:sample.step, ordinal:sample.ordinal ?? null, seq:sample.seq ?? null};
}

/** @param {RecordDescriptor} d @param {Measurement} sample */
function observed(d, sample) {
  if (d.family !== "measurement") return sample.step;
  if (d.source === "optimizer") {
    const head = Array.isArray(sample.value) && sample.value[0];
    return object(head) ? String(head.observed_step) : null;
  }
  return String(sample.metadata?.observed_step);
}

/** @param {RecordDescriptor} d */
function kind(d) {
  if (d.family === "layer") return "layer";
  if (d.source === "optimizer") return "optimizer_parameter";
  if (d.family === "probe" || d.source === "probe") return d.kind === "distribution" ? "distribution" : d.name;
  if (d.family === "parameter" || d.family === "training" &&
      ["lr","grad_norm","clip_grad_norm","weight_norm","grad_scale"].includes(d.name ?? "")) return "parameter";
}

/** Pair by input occurrence before checking the independently observed step.
 * @template {SamplePage} T @param {T[]} pages @param {CalculationPage} results @returns {T[]} */
export function modelPages(pages, results) {
  /** @type {Map<string, ModelResult|null>} */
  const matches = new Map();
  if (results.status === "available") for (const item of results.items) {
    if (!("inputs" in item)) continue;
    for (const ref of item.inputs) {
      const key = identity(ref);
      matches.set(key, matches.has(key) ? null : item);
    }
  }
  return pages.map(page => {
    const d = page.descriptor;
    const type = kind(d);
    if (!type || (results.calculation === "probes") !== (d.family === "probe" || d.source === "probe")) return page;
    const items = page.items.map(sample => {
      const match = matches.get(identity(reference(d, sample)));
      const usable = results.generation === page.generation && match && match.type === type && match.status !== "unavailable" &&
        match.rank === d.rank && match.attempt === d.attempt && match.step === observed(d, sample) &&
        match.value && (match.value.entity ?? null) === d.entity &&
        (match.value.name == null || match.value.name === d.name);
      return {...sample, calculated: usable ? match.value : null};
    });
    return {...page, items};
  });
}

/** @import { ExpertColumn, ExpertLoss, ExpertSummary } from "../../../types/experts" */
/** @param {unknown} v */
const numeric = v => typeof v === "number" && Number.isFinite(v) ? v : null;
/** @param {unknown} v */
const count = v => typeof v === "string" && /^(0|[1-9]\d{0,38})$/.test(v) ? v : null;

/** @param {unknown} v @returns {ExpertLoss|null} */
function loss(v) {
  if (!object(v) || typeof v.id !== "string" || !count(v.id) || typeof v.reduction !== "string" ||
      !["sum","weighted mean","count mean"].includes(v.reduction) ||
      typeof v.sum !== "string" || !Number.isFinite(Number(v.sum)) ||
      typeof v.support !== "string" || !Number.isFinite(Number(v.support)) || Number(v.support) < 0) return null;
  return { id:v.id, reduction:v.reduction, sum:v.sum, support:v.support, mean:numeric(v.mean) };
}

/** @param {ExpertColumn} column @returns {import("../../../types/experts").ExpertContributor} */
export function expertContributor(column) {
  const {item,sample,retries} = column;
  return {...reference(item, sample), ...(retries && {retries})};
}

/** A member can retry in any scan order. Different members retain their positions.
 * @param {Reference} a @param {Reference} b */
export function retryOrder(a,b) {
  return Number(BigInt(a.step) - BigInt(b.step)) ||
    Number(BigInt(a.ordinal ?? -1) - BigInt(b.ordinal ?? -1)) ||
    (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
}

/** @param {string} type @param {Reference[][]} members */
const supportKey = (type, members) => JSON.stringify([type, members.map(group => group.map(identity))]);

/** Index the contributing observations separately from their attachment dates.
 * @param {(SamplePage|import("../../../types/measurements").TilePage)[]} pages
 * @param {CalculationPage|null} results */
export function expertCalculations(pages, results) {
  /** @type {Map<string, ModelResult|null>} */
  const matches = new Map();
  const observations = new Map(pages.flatMap(({descriptor,items}) => items.map(sample =>
    /** @type {const} */ ([identity(reference(descriptor,sample)), {descriptor,sample}]))));
  if (results?.status === "available" && results.generation === pages[0]?.generation) for (const item of results.items) {
    if (!("inputs" in item) || !Array.isArray(item.value?.members)) continue;
    // A normalized routing retry contributes one assignment and retains every input.
    const inputs = item.inputs.filter(ref => {
      const d = observations.get(identity(ref))?.descriptor;
      return d?.family !== "router" || d.name === "counts";
    });
    const groups = [];
    let at = 0;
    for (const member of item.value.members) {
      if (!object(member)) break;
      const size = member.input_count ?? 1;
      if (typeof size !== "number" || !Number.isSafeInteger(size) || size < 1 || at + size > inputs.length) break;
      const group = inputs.slice(at, at + size);
      if (!group.every(ref => {
        const observation = observations.get(identity(ref));
        if (!observation || ref.rank !== member.rank || ref.attempt !== member.attempt) return false;
        const {descriptor:d,sample} = observation;
        if (d.source !== "routing") return size === 1 && ref.step === member.step;
        return String(sample.metadata?.observed_step) === member.step &&
          ["shard_id","replica_id","stage","router_id","top_k"].every(key =>
            !(key in member) || String(member[key]) === String(d.dimensions?.[key])) &&
          (!("call" in member) || String(member.call) === String(sample.metadata?.call));
      })) break;
      groups.push(group.sort(retryOrder));
      at += size;
    }
    if (at !== inputs.length || groups.length !== item.value.members.length) continue;
    const key = supportKey(item.type, groups);
    matches.set(key, matches.has(key) ? null : item);
  }
  /** @param {ExpertColumn[]} columns @param {boolean} window @returns {ExpertSummary|null} */
  return (columns, window) => {
    const first = columns[0], pooled = !!first.contributors;
    const type = (pooled ? "pooled_" : "expert_") + (window ? "window" : "column");
    const refs = columns.flatMap(c => (c.contributors ?? [expertContributor(c)]).map(ref => ({ref, step:c.step})));
    const item = matches.get(supportKey(type, refs.map(({ref}) => [ref, ...(ref.retries ?? [])])));
    const value = item?.value;
    if (!item || item.status === "unavailable" || !value || item.step !== columns.at(-1)?.step ||
        item.rank !== first.item.rank || item.attempt !== first.item.attempt || value.entity !== first.item.entity ||
        !Array.isArray(value.members) || value.members.length !== refs.length ||
        !value.members.every((m,i) => object(m) && m.rank === refs[i].ref.rank && m.attempt === refs[i].ref.attempt &&
          m.step === refs[i].step) || !Array.isArray(value.cells) || value.cells.length !== first.cells.length ||
        !object(value.counters)) return null;
    const cells = [];
    for (const [i,c] of value.cells.entries()) {
      if (!object(c)) return null;
      const local = first.cells[i], amount = count(c.count), heat = numeric(c.heat);
      if (c.expert !== i+1 || c.excluded !== local.excluded || (!pooled && !window && amount !== local.count) ||
          (heat != null && Math.abs(heat) > 1)) return null;
      cells.push({ expert:i+1, count:amount, excluded:local.excluded, heat, share:numeric(c.share),
        score:numeric(c.score), loss:loss(c.loss), leftOut:count(c.left_out) });
    }
    const counters = {...first.counters};
    for (const key of /** @type {const} */ (["excluded","dropped","unassigned","unrouted","leftOut"])) {
      const sources = columns.map(c => c.counters[key]);
      counters[key] = count(value.counters[key === "leftOut" ? "left_out" : key]) ??
        (sources.includes("invalid") ? "invalid" : sources.every(s => s === "not_recorded") ? "not_recorded" :
          pooled ? "rank_missing_counter" : "partial");
    }
    const issues = window || pooled ? [] : [...first.issues];
    if (item.reason) issues.push(item.reason.replaceAll("_", " "));
    return {cells, counters, issues, assignments:count(value.assignments), peak:numeric(value.peak),
      min:count(value.min), max:count(value.max), minOverMedian:numeric(value.min_over_median),
      largestShare:numeric(value.largest_share), maxVio:numeric(value.max_vio), dead:numeric(value.dead),
      loadEntropy:numeric(value.load_entropy), diversity:numeric(value.diversity), eligible:count(value.eligible),
      tokenEntropy:numeric(value.token_entropy), entropySupport:count(value.entropy_support),
      maskedLogits:count(value.masked_logits), maxAbsLogit:numeric(value.max_abs_logit), zLoss:numeric(value.z_loss),
      auxiliary:loss(value.auxiliary)};
  };
}
