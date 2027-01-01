/** @import { Descriptor, Measurement, RecordDescriptor, SamplePage, TilePage } from "../../../types/measurements" */
/** @import { Incident } from "../../../types/evidence" */
/** @import { ExpertCell, ExpertColumn, ExpertLoss, ExpertModel, ExpertSegment, ExpertSummary, ExpertSupport, Starvation } from "../../../types/experts" */

import { expertCalculations, expertContributor, retryOrder } from "./model-calculations.js";
/** @typedef {ReturnType<typeof expertCalculations>} Calculated */
import { supported } from "./experts-support.js";

export const EXPERT_CELLS = 131072;
const fields = ["counts", "moe_left_out", "moe_unassigned", "token_entropy", "tokens", "max_abs_logit", "z_loss"];

/** @param {string | null} name */
function refusal(name) {
  const [key, id, ...coordinates] = name?.split("/") ?? [];
  if (count(id) === null) return null;
  if (key === "assignments" && !coordinates.length) return { id };
  if (key !== "r" || coordinates.length !== 2 || coordinates.some(v => v !== "x" && count(v) === null)) return null;
  return { id, step: count(coordinates[0]), call: count(coordinates[1]) };
}

/** @param {Descriptor} item */
export function expertGap(item) {
  if (item.reader !== "record" || item.attachment !== "training" || item.status === "available") return false;
  if (item.family === "column") return item.name === "extra_json";
  return item.family === "measurement" && (!item.source || item.source === "record" ||
    item.source === "routing" && (item.label_omitted || !refusal(item.name)));
}

/** @param {Descriptor} item */
export function expertQuery(item) {
  if (item.reader !== "record" || item.attachment !== "training" || expertGap(item)) return null;
  if (item.family === "router" && fields.includes(item.name ?? "")) return "router";
  return item.family === "measurement" && item.source === "routing" ? "routing" : null;
}

/** @param {Descriptor} item @returns {item is RecordDescriptor} */
export function expertSource(item) {
  return expertQuery(item) !== null;
}

/** @param {RecordDescriptor} item */
export function expertGroup(item) {
  if (item.label_omitted) return item.id;
  if (item.family === "router") return item.entity ?? item.id;
  const id = item.dimensions?.router_id ?? refusal(item.name)?.id;
  return id != null ? "Router " + id : item.id;
}

/** @param {RecordDescriptor} item */
export function expertMode(item) {
  return item.status === "available" && (item.kind === "vector" ||
    item.kind === "matrix" && item.population === "assignments" && item.axes?.join("/") === "expert/field") ? "tile" : "rows";
}

/** @param {unknown} x */
function count(x) {
  if (typeof x === "number") return Number.isSafeInteger(x) && x >= 0 ? String(x) : null;
  return typeof x === "string" && /^(0|[1-9]\d{0,18})$/.test(x) && BigInt(x) < 2n ** 63n ? x : null;
}

/** @param {number} i @param {unknown} value @returns {ExpertCell} */
function cell(i, value) {
  return { expert: i + 1, count: count(value), excluded: false, share: null, score: null, leftOut: null, loss: null };
}

/** @param {ExpertCell[]} cells @returns {ExpertSummary} */
function unmeasured(cells) {
  return { cells, assignments:null, peak:null, maxVio:null, min:null, max:null, minOverMedian:null, largestShare:null,
    dead:null, loadEntropy:null, diversity:null, eligible:null, entropySupport:null, tokenEntropy:null, maskedLogits:null,
    maxAbsLogit:null, zLoss:null, auxiliary:null, counters:{ excluded:"not_recorded", dropped:"not_recorded",
      unassigned:"not_recorded", unrouted:"not_recorded", leftOut:"not_recorded" }, issues:[] };
}

/** @param {ExpertCell[]} cells @returns {ExpertSummary} */
function load(cells) {
  const active = cells.filter(c => !c.excluded);
  const values = active.flatMap(c => c.count === null ? [] : [BigInt(c.count)]).sort((a, b) => Number(a - b));
  const n = active.length, middle = Math.floor(n / 2);
  const total = values.length === n ? values.reduce((a, b) => a + b, 0n) : null;
  const medianTwice = values.length === n && n ? values[middle] + values[n - 1 - middle] : 0n;
  const peak = total ? Number(values[n - 1] * BigInt(n)) / Number(total) : null;
  let entropy = 0;
  for (const c of active) {
    c.share = total ? Number(c.count) / Number(total) : null;
    if (c.share) entropy -= c.share * Math.log(c.share);
  }
  return { ...unmeasured(cells), assignments: total?.toString() ?? null, peak, maxVio: peak === null ? null : peak - 1,
    min: total ? String(values[0]) : null, max: total ? String(values[n - 1]) : null,
    minOverMedian: medianTwice ? Number(2n * values[0]) / Number(medianTwice) : null,
    largestShare: total ? Number(values[n - 1]) / Number(total) : null,
    dead: total === null ? null : total ? values.filter(v => !v).length : 0,
    loadEntropy: total ? entropy : null, diversity: total ? Math.exp(entropy) / n : null,
    issues: total === null ? ["Missing assignment counts"] : [] };
}

/** @typedef {{item: RecordDescriptor, sample: Measurement, values: unknown[], seen: Set<number>, invalid: boolean}} Observation */

/** @param {string} value */
const position = value => typeof value === "string" && /^(0|-?[1-9]\d{0,18})$/.test(value) &&
  BigInt(value) >= -(2n ** 63n) && BigInt(value) < 2n ** 63n;

/** @param {(SamplePage | TilePage)[]} pages @param {Set<string>} issues */
function observations(pages, issues) {
  /** @type {Map<string, Observation>} */
  const rows = new Map();
  let room = EXPERT_CELLS;
  for (const page of pages) {
    const item = page.descriptor;
    if (!expertSource(item) || item.label_omitted || page.id !== item.id || page.rank !== item.rank ||
        !position(item.attempt) || page.resolution !== "exact" || page.history !== "resolved" ||
        page.thinned || page.items.length > 256) {
      issues.add("Unverified router scope");
      continue;
    }
    const optional = item.family === "router" && item.name !== "counts";
    if (page.missing_ranges?.length || page.missing_omitted || !optional && page.projection_omitted ||
        item.name === "counts" && page.complete === false && !page.next_page_token) issues.add("Incomplete router window");
    const [n = 0, width = 1] = item.shape ?? [];
    const start = page.mode === "tile" ? page.expert_from : 0;
    const end = page.mode === "tile" ? page.expert_to : n;
    if (page.mode === "tile" && (page.total_experts !== n || !Number.isInteger(start) || !Number.isInteger(end) ||
        start < 0 || end <= start || end > n || end - start > 128)) {
      issues.add("Invalid expert tile");
      continue;
    }
    for (const sample of page.items) {
      if (!position(sample.step) || sample.attempt !== item.attempt || sample.seq != null || sample.displaced ||
          !optional && sample.projection_omitted || sample.ordinal != null && !position(sample.ordinal)) {
        issues.add("Unverified router observation");
        continue;
      }
      const key = JSON.stringify([item.id, item.rank, item.attempt, sample.step, sample.ordinal]);
      let row = rows.get(key);
      if (!row) {
        const size = sample.status === "available" && item.kind !== "scalar" ? n * width : 0;
        if (!Number.isInteger(size) || size < 0 || size > 4096 || (room -= size) < 0) {
          issues.add("Expert window limit reached");
          continue;
        }
        row = { item, sample, values: Array(size).fill(null), seen: new Set(), invalid: false };
        rows.set(key, row);
      }
      if (sample.projection_omitted || sample.status !== "available") row.invalid = true;
      if (item.kind === "scalar" || row.invalid) continue;
      const { value, mask } = sample;
      if (!Array.isArray(value) || value.length !== (end - start) * width ||
          JSON.stringify(sample.metadata) !== JSON.stringify(row.sample.metadata) ||
          (item.kind === "matrix" || mask) && (!Array.isArray(mask) || mask.length !== value.length ||
            mask.some((flag, i) => flag !== (value[i] !== null)))) {
        row.invalid = true;
        continue;
      }
      for (let i = 0; i < value.length; i++) {
        const at = start * width + i;
        if (row.seen.has(at)) row.invalid = true;
        row.seen.add(at);
        row.values[at] = value[i];
      }
    }
  }
  return [...rows.values()];
}

/** @param {unknown} x */
const finite = x => typeof x === "number" && Number.isFinite(x) ? x :
  typeof x === "string" && position(x) ? Number(x) : null;

/** @param {unknown} owner @param {unknown} kind @param {unknown} sum @param {unknown} support @param {boolean} shared */
function loss(owner, kind, sum, support, shared) {
  const id = count(owner), value = finite(sum), weight = finite(support);
  const reduction = kind === 0 ? "sum" : kind === 1 ? "count mean" : kind === 2 ? "weighted mean" : null;
  if (id === null || !reduction || value === null || weight === null || weight < 0 ||
      kind !== 2 && count(support) === null || !weight && value) return null;
  return { id, reduction, sum: String(sum), support: String(support), mean: !shared && weight ? finite(value / weight) : null };
}

const counters = /** @type {const} */ (["excluded", "dropped", "unassigned", "unrouted"]);
const dimensions = ["router_id", "expert_set", "config_id", "mask_id", "experts", "top_k", "stage", "scoring"];
const optional = ["shard_id", "replica_id", "has_scores", "has_exclusions", "loss_id", "loss_reduction",
  "auxiliary_id", "auxiliary_reduction"];
const metadata = ["observed_step", "call", "eligible", ...counters, "invalid_counters", "score_bits", "entropy_support",
  "entropy_sum", "max_abs_logit", "masked_logits", "z_loss_sum", "auxiliary_sum", "auxiliary_support"];

/** @typedef {Omit<ExpertSegment, "key" | "columns" | "window" | "rank" | "ranks" | "attempt">} Settings */
/** @typedef {{settings: Settings, column: ExpertColumn, claim?: string}} Reading */

/** @param {Observation} row @returns {Reading | null} */
function routing({ item, sample, values, seen }, shared = false) {
  const d = item.dimensions, m = sample.metadata;
  if (item.kind !== "matrix" || item.version !== 1 || item.population !== "assignments" ||
      item.dtype !== "number" || item.axes?.join("/") !== "expert/field" || !d || !m ||
      item.entity != null || item.units != null || item.reduction != null || item.cadence != null ||
      dimensions.some(k => count(d[k]) === null) ||
      Object.keys(d).some(k => !dimensions.includes(k) && (!optional.includes(k) || count(d[k]) === null)) ||
      Object.keys(m).some(k => !metadata.includes(k)) ||
      (item.name !== "assignments" && item.name !== "assignments/" + d.router_id)) return null;
  const n = Number(d.experts), topK = Number(d.top_k);
  const marked = Number(d.has_exclusions ?? 0), scored = Number(d.has_scores ?? 0);
  const width = 1 + marked + scored + (d.loss_id != null ? 2 : 0);
  const eligible = count(m.eligible), step = count(m.observed_step), call = count(m.call);
  if (!eligible || !step || !call || Number(d.scoring) > 1 || Number(d.stage) > 1 || marked > 1 || scored > 1 ||
      n !== item.shape?.[0] || width !== item.shape?.[1] || n * width !== values.length || topK < 1 || topK > n ||
      d.loss_id != null && ![0, 1, 2].includes(Number(d.loss_reduction)) ||
      (d.loss_id == null) !== (d.loss_reduction == null) || (d.auxiliary_id == null) !== (d.auxiliary_reduction == null) ||
      m.score_bits !== undefined && (!scored || ![8, 11, 24, 53].includes(Number(m.score_bits)))) return null;
  const cells = [];
  for (let i = 0; i < n; i++) {
    const at = i * width;
    const c = cell(i, values[at]);
    if (values[at] !== null && c.count === null) return null;
    if (marked && seen.has(at)) {
      if (values[at + 1] !== 0 && values[at + 1] !== 1) return null;
      c.excluded = values[at + 1] === 1;
      if (c.excluded && c.count !== null) return null;
    }
    const score = values[at + 1 + marked];
    if (scored && score !== null) {
      c.score = finite(score);
      if (c.count === null || c.score === null || c.score < 0 || c.score > Number(c.count)) return null;
    }
    if (d.loss_id != null) {
      const sum = values[at + width - 2], support = values[at + width - 1];
      if (sum !== null || support !== null) {
        c.loss = loss(d.loss_id, d.loss_reduction, sum, support, shared);
        if (c.count === null || !c.loss || c.count === "0" && Number(support)) return null;
      }
    }
    cells.push(c);
  }
  const result = shared ? unmeasured(cells) : load(cells);
  result.eligible = eligible;
  if (d.auxiliary_id != null || m.auxiliary_sum !== undefined || m.auxiliary_support !== undefined) {
    result.auxiliary = loss(d.auxiliary_id, d.auxiliary_reduction, m.auxiliary_sum, m.auxiliary_support, shared);
    if (!result.auxiliary) return null;
  }
  const invalid = m.invalid_counters ?? 0;
  if (typeof invalid !== "number" || !Number.isInteger(invalid) || invalid < 0 || invalid > 15) return null;
  for (const [i, key] of counters.entries()) {
    if (invalid & (1 << i)) {
      if (key in m) return null;
      result.counters[key] = "invalid";
    } else if (key in m) {
      const amount = count(m[key]);
      if (amount === null) return null;
      result.counters[key] = amount;
    }
  }
  const scoring = d.scoring === 1 ? "sigmoid" : "softmax";
  const support = count(m.entropy_support);
  if (support === null && ["entropy_support", "entropy_sum", "max_abs_logit", "masked_logits", "z_loss_sum"]
    .some(key => key in m)) return null;
  if (support !== null) {
    if (BigInt(support) > BigInt(eligible)) return null;
    result.entropySupport = support;
    result.maskedLogits = count(m.masked_logits);
    if ("masked_logits" in m && result.maskedLogits === null) return null;
    if (support === "0") {
      if (result.maskedLogits === null || "entropy_sum" in m || "max_abs_logit" in m || "z_loss_sum" in m) return null;
    } else {
      const entropy = finite(m.entropy_sum), z = finite(m.z_loss_sum);
      result.maxAbsLogit = finite(m.max_abs_logit);
      if (entropy === null || entropy < 0 || result.maxAbsLogit === null || result.maxAbsLogit < 0) return null;
      if (!shared) result.tokenEntropy = entropy / Number(support);
      if ("z_loss_sum" in m) {
        if (scoring !== "softmax" || z === null || z < 0) return null;
        if (!shared) result.zLoss = z / Number(support);
      }
    }
  }
  if (seen.size === values.length && !supported(result, topK, d.stage === 0, finite(m.entropy_sum),
      scored ? Number(m.score_bits ?? 24) : null)) return null;
  // The SDK compares the normalized observation, including masked losses and score precision.
  /** @type {typeof m} */
  const facts = { ...m, invalid_counters: invalid, score_bits: scored ? m.score_bits ?? 24 : null };
  const claim = JSON.stringify([d.loss_id, d.loss_reduction, d.auxiliary_id, d.auxiliary_reduction,
    metadata.map(k => facts[k]), cells.map(c => c.excluded),
    marked ? values.filter((_, i) => i % width !== 1) : values]);
  return { claim, column: { ...result, step, call, sample, item },
    settings: { router: expertGroup(item), call, topK, scoring, stage: d.stage === 1 ? "applied" : "selected",
      config: count(d.config_id), expertSet: count(d.expert_set), mask: count(d.mask_id),
      shard: count(d.shard_id), replica: count(d.replica_id) } };
}

/** @param {Observation} row */
function at({ item, sample }) {
  return JSON.stringify([item.rank, item.attempt, item.entity, sample.step]);
}

/** @param {Observation} row @param {Map<string, Observation>} facts @returns {Reading | null} */
function legacy({ item, sample, values }, facts, shared = false) {
  if (item.kind !== "vector" || !values.length || item.axes?.join("/") !== "expert") return null;
  const result = (shared ? unmeasured : load)(values.map((x, i) => cell(i, x)));
  const missed = facts.get("moe_unassigned"), left = facts.get("moe_left_out");
  if (missed) result.counters.unassigned = missed.invalid ? "invalid" : count(missed.sample.value) ?? "invalid";
  if (left) {
    const counts = left.values.map(count);
    if (left.invalid || counts.length !== values.length || counts.includes(null)) result.counters.leftOut = "invalid";
    else {
      result.cells.forEach((c, i) => { c.leftOut = counts[i]; });
      result.counters.leftOut = shared ? "partial" : sum(counts) ?? "invalid";
    }
  }
  const entropy = facts.get("token_entropy");
  const scoring = entropy?.item.scoring ?? null;
  /** @param {string} key */
  function number(key) {
    const entry = facts.get(key);
    if (!entry || entry.invalid || entry.item.scoring !== scoring) return null;
    const value = finite(entry.sample.value);
    return value !== null && value >= 0 ? value : null;
  }
  const tokens = facts.get("tokens");
  if (entropy?.sample.reason === "no_tokens" || entropy?.sample.reason === "held" ||
      tokens && !tokens.invalid && count(tokens.sample.value) === "0") result.entropySupport = "0";
  if (entropy && !entropy.invalid && scoring) {
    const support = tokens && !tokens.invalid && tokens.item.scoring === scoring ? count(tokens.sample.value) : null;
    result.entropySupport = support;
    if (support && support !== "0") {
      const mean = number("token_entropy");
      if (mean !== null && mean <= Math.log(values.length) * (1 + 1e-6)) result.tokenEntropy = mean;
      else result.issues.push("Invalid token entropy");
      result.maxAbsLogit = number("max_abs_logit");
      if (scoring === "softmax") result.zLoss = number("z_loss");
    }
  }
  if (entropy?.sample.status && entropy.sample.status !== "available") {
    result.issues.push("Token entropy · " + (entropy.sample.reason ?? entropy.sample.status));
  }
  const k = item.top_k;
  const topK = typeof k === "number" && Number.isInteger(k) && k > 0 && k <= values.length ? k : null;
  return { column: { ...result, step: sample.step, call: null, item, sample },
    settings: { router: expertGroup(item), call: null, topK, scoring,
      stage: null, config: null, expertSet: null, mask: null, shard: null, replica: null } };
}

/** @param {(string | null)[]} counts */
function sum(counts) {
  let total = 0n;
  for (const value of counts) {
    if (value == null || !/^\d+$/.test(value)) return null;
    total += BigInt(value);
  }
  return String(total);
}

/** @param {string[]} values */
function total(values) {
  if (values.every(v => /^-?\d+$/.test(v))) return String(values.reduce((a, v) => a + BigInt(v), 0n));
  const value = values.reduce((sum, v) => sum + Number(v), 0);
  return Number.isFinite(value) ? String(value) : null;
}

/** @param {(ExpertLoss | null)[]} entries */
function combinedLoss(entries) {
  const first = entries[0];
  if (!first || entries.some(e => e?.id !== first.id || e.reduction !== first.reduction)) return null;
  const sum = total(entries.flatMap(e => e ? [e.sum] : []));
  const support = total(entries.flatMap(e => e ? [e.support] : []));
  return sum === null || support === null ? null : { ...first, sum, support,
    mean: Number(support) ? finite(Number(sum) / Number(support)) : null };
}

/** @param {ExpertSummary[]} parts @param {boolean} peers */
function combine(parts, peers) {
  const cells = parts[0].cells.map((c, i) => ({
    ...cell(i, null), excluded: c.excluded, count: sum(parts.map(p => p.cells[i].count)),
    leftOut: sum(parts.map(p => p.cells[i].leftOut)),
    score: parts.every(p => p.cells[i].score !== null) ? finite(parts.reduce((s, p) => s + Number(p.cells[i].score), 0)) : null,
    loss: combinedLoss(parts.map(p => p.cells[i].loss)),
  }));
  const result = load(cells);
  result.auxiliary = combinedLoss(parts.map(p => p.auxiliary));
  if (!result.auxiliary && parts.some(p => p.auxiliary)) result.issues.push("Window auxiliary loss lacks matching support");
  if (cells.some((c, i) => !c.loss && parts.some(p => p.cells[i].loss))) result.issues.push("Window expert loss lacks matching support");
  result.eligible = sum(parts.map(p => p.eligible));
  const withTokens = parts.filter(p => p.eligible !== "0" || p.entropySupport !== null);
  result.entropySupport = withTokens.length ? sum(withTokens.map(p => p.entropySupport)) : null;
  result.maskedLogits = withTokens.length ? sum(withTokens.map(p => p.maskedLogits)) : null;
  for (const key of /** @type {const} */ ([...counters, "leftOut"])) {
    const inputs = parts.map(p => p.counters[key]);
    result.counters[key] = sum(inputs) ?? (inputs.includes("invalid") ? "invalid" :
      inputs.every(value => value === "not_recorded") ? "not_recorded" : peers ? "rank_missing_counter" : "partial");
  }
  const support = Number(result.entropySupport);
  if (support) {
    const measured = withTokens.filter(p => p.entropySupport !== "0");
    for (const key of /** @type {const} */ (["tokenEntropy", "zLoss"])) {
      if (measured.every(p => p[key] != null)) {
        result[key] = finite(measured.reduce((value, p) => value + Number(p[key]) * Number(p.entropySupport), 0) / support);
      }
    }
    if (measured.every(p => p.maxAbsLogit != null)) result.maxAbsLogit = Math.max(...measured.map(p => Number(p.maxAbsLogit)));
  }
  return result;
}

/** @param {Incident[]} incidents @param {Set<string>} routers @param {ExpertSupport[]} [support] */
export function starvation(incidents, routers, support = []) {
  /** @type {Starvation[]} */
  const result = [];
  for (const incident of incidents) {
    if (incident.kind !== "starved_experts" || !Array.isArray(incident.experts)) continue;
    const rank = incident.rank ?? null, attempt = count(incident.attempt);
    const n = authority(support, rank, attempt)?.report?.thresholds?.starve_window;
    const window = typeof n === "number" && Number.isSafeInteger(n) && n > 0 ? n : null;
    for (const entity of incident.experts) {
      if (!entity || typeof entity !== "object") continue;
      const { router, expert, window_share } = entity;
      const step = "step" in entity ? entity.step : incident.experts.length === 1 ? incident.step : null;
      if (typeof router !== "string" || !routers.has(router) || !Number.isSafeInteger(step) ||
          !expert || !Number.isSafeInteger(expert) || expert < 1) continue;
      result.push({ router, rank, attempt, window, step: String(step),
        expert, share: finite(window_share) });
    }
  }
  return result;
}

/** @param {ExpertColumn} a @param {ExpertColumn} b */
function sameMask(a, b) {
  return a.cells.length === b.cells.length && a.cells.every((c, i) => c.excluded === b.cells[i].excluded);
}

/** @param {ExpertSegment} a @param {ExpertSegment} b */
function aligned(a, b) {
  return a.window && b.window && a.config === b.config && a.mask === b.mask && a.expertSet === b.expertSet &&
    a.topK === b.topK && sameMask(a.columns[0], b.columns[0]) &&
    a.columns.length === b.columns.length && a.columns.every((c, i) => c.step === b.columns[i].step);
}

/** @param {ExpertSupport[]} support @param {number | null} rank @param {string | null} attempt */
function authority(support, rank, attempt) {
  const matching = support.filter(s => s.rank === rank && s.attempt === attempt);
  if (matching.length !== 1) return null;
  const { training, report } = matching[0];
  const verified = report && report.rank === rank && count(report.attempt) === attempt &&
    !report.behind && !report.history_changed;
  return { training, report: verified ? report : null };
}

/** @param {ExpertSegment[]} stream @param {ExpertSupport[]} support */
function covered(stream, support) {
  const {rank, attempt, router} = stream[0];
  const source = authority(support, rank, attempt);
  if (source?.training) {
    const steps = new Set(stream.flatMap(s => s.columns.map(c => c.step)));
    return steps.size === source.training.length && source.training.every(step => steps.delete(step));
  }
  return source?.report?.expert_load?.routers?.[router]?.complete === true;
}

/** @param {ExpertSegment} segment @param {RecordDescriptor[]} sources */
function declarationsFor({ rank, attempt, router }, sources) {
  return sources.filter(d => d.family === "router" && d.name === "moe_source" &&
    d.entity === router && d.rank === rank && d.attempt === attempt);
}

/** @param {ExpertSegment[][]} streams @param {number[]} ranks @param {ExpertSupport[]} support
 * @param {Map<ExpertColumn, string>} claims @param {RecordDescriptor[]} sources @param {Calculated} [calculated] @returns {ExpertSegment[] | null} */
function pool(streams, ranks, support, claims, sources, calculated) {
  ranks = ranks.toSorted((a, b) => a - b);
  streams = streams.toSorted(([a], [b]) => Number(a.rank) - Number(b.rank) ||
    Number(BigInt(a.shard ?? -1) - BigInt(b.shard ?? -1)) ||
    Number(BigInt(a.replica ?? -1) - BigInt(b.replica ?? -1)) || a.key.localeCompare(b.key));
  const members = streams.map(s => s[0]);
  if (!ranks.length || ranks.length !== new Set(ranks).size ||
      members.some(s => !ranks.includes(Number(s.rank)))) return null;
  /** @type {NonNullable<ExpertSegment["members"]>} */
  const scope = [];
  for (const rank of ranks) {
    const attempts = new Set(members.filter(s => s.rank === rank).map(s => s.attempt));
    if (attempts.size !== 1) return null;
    scope.push({ rank, attempt: [...attempts][0] });
  }
  if (members[0].stage === null) {
    if (!streams.every(s => covered(s, support))) return null;
    const declarations = members.map(member => declarationsFor(member, sources));
    if (members.length > 1 && declarations.some(ds => ds.length)) {
      const first = declarations[0][0];
      if (declarations.some(ds => ds.length !== 1 || ds[0].status !== "available" || ds[0].label_omitted ||
          !["scores", "indices", "map"].includes(ds[0].routing_form ?? "") ||
          !["requested", "unknown"].includes(ds[0].routing_point ?? "") ||
          ds[0].routing_form !== first?.routing_form || ds[0].routing_point !== first?.routing_point)) return null;
    }
  }
  const first = streams[0];
  if (streams.some(s => s.length !== first.length || s.some((segment, i) => !aligned(first[i], segment)))) return null;
  if (first.some((_, i) => new Set(streams.map(s => s[i].scoring).filter(mode => mode !== null)).size > 1)) return null;
  /** @type {ExpertSegment[][]} */
  const distinct = [];
  for (const stream of streams) {
    const { stage, shard, replica } = stream[0];
    if (stage !== null && shard === null) return null;
    const copy = shard !== null && distinct.find(s => s[0].shard === shard);
    if (!copy) distinct.push(stream);
    else if (replica === null || copy[0].replica === null ||
        stream.some((s, i) => s.columns.some((c, j) => claims.get(c) !== claims.get(copy[i].columns[j])))) return null;
  }
  const segments = [];
  for (const [index, segment] of first.entries()) {
    const peers = distinct.map(s => s[index]);
    const columns = [];
    for (const [i, c] of segment.columns.entries()) {
      // Replicas verify the selected observation even though their assignments only count once.
      const contributors = streams.map(stream => expertContributor(stream[index].columns[i]));
      const { retries, ...base } = c;
      const column = { ...base, contributors };
      const result = calculated ? calculated([column], false) : combine(peers.map(p => p.columns[i]), true);
      if (!result || !result.assignments) return null;
      columns.push({ ...column, ...result });
    }
    const window = calculated ? calculated(columns, true) : combine(peers.flatMap(p => p.window ? [p.window] : []), true);
    if (!window?.assignments) return null;
    const attempt = scope.map(member => member.attempt).join(" / ");
    const scoring = peers.every(s => s.scoring === segment.scoring) ? segment.scoring : null;
    const partialScoring = peers.some(s => s.partialScoring);
    segments.push({ ...segment, rank: null, ranks, members: scope, attempt, shard: null, replica: null, scoring, partialScoring,
      key: JSON.stringify(streams.map(s => s[index].key)), columns, window });
  }
  return segments;
}

/** @param {(SamplePage | TilePage)[]} pages @param {boolean} complete
 * @param {Incident[]} [incidents] @param {number[]} [ranks] @param {ExpertSupport[]} [support]
 * @param {import("../../../types/calculations").CalculationPage|null} [results]
 * @returns {ExpertModel} @param {RecordDescriptor[]} [sources] */
export function expertValues(pages, complete, incidents = [], ranks = [], support = [], results, sources = []) {
  const calculated = results === undefined ? undefined : expertCalculations(pages, results);
  /** @type {Map<string, Map<string, Reading | null>>} */
  const streams = new Map();
  /** @type {Set<string>} */
  const issues = new Set();
  if (pages.some(page => page.generation !== pages[0].generation)) {
    return { segments: [], issues: ["Recordings changed"], starved: [] };
  }
  if (!complete) issues.add("Incomplete router window");
  const rows = observations(pages, issues);
  /** @type {Map<ExpertColumn, string>} */
  const claims = new Map();
  /** @type {Map<string, Map<string, Observation>>} */
  const facts = new Map();
  for (const row of rows) {
    if (row.item.family !== "router" || !row.item.name || row.item.name === "counts") continue;
    const group = facts.get(at(row)) ?? new Map();
    if (group.has(row.item.name)) row.invalid = true;
    group.set(row.item.name, row);
    facts.set(at(row), group);
  }
  for (const row of rows) {
    const { item, sample, invalid } = row;
    if (item.family === "router" && item.name !== "counts") continue;
    const reading = invalid || sample.status !== "available" ? null :
      item.family === "router" ? legacy(row, facts.get(at(row)) ?? new Map(), !!calculated) : routing(row, !!calculated);
    if (!reading) {
      const scope = item.source === "routing" ? refusal(item.name) : null;
      const detail = [`Rank ${item.rank}`, `attempt ${item.attempt}`, scope?.step && "step " + scope.step,
        scope?.call && "call " + scope.call, "attached at " + sample.step, sample.reason ?? "Unavailable assignments"];
      if (issues.size < 16) issues.add(detail.filter(Boolean).join(" · "));
      else issues.add("Additional unavailable assignments");
      continue;
    }
    const { rank, attempt } = item, { settings, column } = reading;
    if (reading.claim) claims.set(column, reading.claim);
    const key = JSON.stringify([item.family, settings.router, rank, attempt, settings.call, settings.stage,
      settings.shard, settings.replica]);
    const stream = streams.get(key) ?? new Map();
    const seen = stream.get(column.step);
    if (seen === undefined) stream.set(column.step, reading);
    else if (!seen || item.family === "router" || JSON.stringify(settings) !== JSON.stringify(seen.settings) ||
        seen.claim !== reading.claim) {
      stream.set(column.step, null);
      issues.add("Conflicting routing observations");
    } else {
      const kept = seen.column;
      const {retries, ...prior} = expertContributor(kept);
      const incoming = expertContributor(column);
      const earlier = retryOrder(incoming, prior) < 0;
      (kept.retries ??= []).push(earlier ? prior : incoming);
      if (earlier) {
        kept.item = item;
        kept.sample = sample;
      }
    }
    streams.set(key, stream);
  }
  /** @type {ExpertSegment[]} */
  const segments = [];
  /** @type {Map<string, ExpertSegment[][]>} */
  const peers = new Map();
  for (const stream of streams.values()) {
    const start = segments.length;
    const readings = [...stream.values()].filter(r => r !== null).sort((a, b) =>
      Number(BigInt(a.column.step) - BigInt(b.column.step)));
    /** @type {ExpertSegment | undefined} */
    let segment;
    let previous;
    const visits = new Map();
    const modes = new Set(readings.flatMap(r => r.settings.scoring ?? []));
    const mode = modes.size === 1 ? [...modes][0] : null;
    for (const { settings, column } of readings) {
      column.retries?.sort(retryOrder);
      if (calculated) {
        const result = calculated([column], false);
        if (result) Object.assign(column, result);
        else {
          column.issues.push("Expert calculations unavailable");
          issues.add("Incomplete router window");
        }
      }
      const { rank, attempt } = column.item;
      const scope = JSON.stringify([rank, attempt, { ...settings, scoring: settings.scoring ?? mode }, column.cells.length]);
      if (!segment || previous !== scope || !sameMask(segment.columns[0], column)) {
        const index = visits.get(scope) ?? 0;
        visits.set(scope, index + 1);
        segment = { ...settings, key: scope + "/" + index, rank, ranks: [rank], attempt, columns: [], window: null };
        segments.push(segment);
        previous = scope;
      }
      if (settings.scoring !== segment.scoring) {
        segment.scoring ??= settings.scoring;
        segment.partialScoring = true;
      }
      segment.columns.push(column);
    }
    if (start < segments.length) {
      const { router, stage, call } = segments[start];
      const key = JSON.stringify([router, stage, call]);
      const group = peers.get(key) ?? [];
      group.push(segments.slice(start));
      peers.set(key, group);
    }
  }
  for (const segment of segments) {
    const claims = segment.stage === null ? declarationsFor(segment, sources) : [];
    if (claims.length > 1 || claims.some(d => d.status !== "available" || d.label_omitted || !d.routing_form)) {
      segment.columns[0].issues.push("Assignment source unavailable or inconsistent");
    } else if (!issues.size && segment.topK && segment.columns.every(c => c.assignments != null)) {
      segment.window = calculated ? calculated(segment.columns, true) : combine(segment.columns, false);
      if (!segment.window) segment.columns[0].issues.push("Window totals unavailable");
    }
  }
  for (const group of peers.values()) {
    if (group.length === 1 && ranks.length <= 1) continue;
    const pooled = pool(group, ranks, support, claims, sources, calculated);
    if (pooled) segments.push(...pooled);
    else issues.add("Pooling unavailable · check ranks, step coverage and routing ownership");
  }
  const routers = new Set(pages.filter(p => p.descriptor.family === "router").map(p => expertGroup(p.descriptor)));
  return { segments, issues: [...issues], starved: starvation(incidents, routers, support) };
}
