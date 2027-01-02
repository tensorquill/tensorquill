/** @import { LocalResearch, ResearchRow, ResearchData, ProbeResults, ProbeData, LocalReport, LocalWindow, SavedCheckpoint, LocalScore, SeedRun } from "../../../types/local" */
import { KIND_CLASS } from "./kinds.js";
import { count, digest, envelope, equal, field, keys, list, long, numeric, one, quotient, ranks, real, same, sameNumber, utc, windows, requireValid as check } from "./local-json.js";
import { validateReport } from "./local-report.js";

const metrics = "source evaluator settings task dataset revision split scorer key reduction population";
const identity = (metrics + " unit direction count status").split(" ");
const probes = ["representation", "attention", "inactivity", "recurrent"];
const dtypes = ["float64", "float32", "float16", "bfloat16", "float8"];
const maximum = Number.MAX_SAFE_INTEGER;

// An integer grid with one unit per smallest binary64 subnormal keeps the
// reader's exact intermediate products bounded, even for cancelling factors.
const unit = 1n << 1074n;
/** @param {unknown} value */
function units(value) {
  const n = numeric(value);
  if (typeof n === "bigint" || Number.isInteger(n)) return BigInt(n) * unit;
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, Math.abs(n));
  const bits = view.getBigUint64(0);
  const exponent = bits >> 52n;
  const implicit = 1n << 52n;
  const significand = bits & (implicit - 1n);
  const magnitude = exponent ? (implicit + significand) << (exponent - 1n) : significand;
  return n < 0 ? -magnitude : magnitude;
}

/** @param {bigint} numerator @param {bigint} denominator */
function magnitude(numerator, denominator) {
  return real(quotient(numerator < 0n ? -numerator : numerator, denominator));
}

/** Keep integer-only results exact. For mixed operands round once, after subtraction.
 * @param {unknown} a @param {unknown} b */
export function scoreDifference(a, b, floating = a instanceof Number || b instanceof Number) {
  if (!floating) {
    const value = BigInt(numeric(a)) - BigInt(numeric(b));
    return value <= maximum && value >= -maximum ? Number(value) : value;
  }
  const exact = units(a) - units(b);
  const value = quotient(exact < 0n ? -exact : exact, unit);
  return Number.isFinite(value) ? (exact < 0n ? -value : value) : null;
}

/** @param {unknown} a @param {unknown} b */
function delta(a, b) {
  const value = scoreDifference(a, b);
  check(value !== null);
  return value;
}

/** @param {bigint} sum @param {bigint} count @param {boolean} floating */
function average(sum, count, floating) {
  const divisor = unit * count;
  if (!floating && sum % divisor === 0n) {
    const exact = sum / divisor;
    if (exact > maximum || exact < -maximum) return exact;
  }
  const mean = magnitude(sum, divisor);
  return sum < 0n ? -mean : mean;
}

/** @param {ResearchRow<"score">[]} points */
export function scoreMean(points) {
  let sum = 0n;
  for (const point of points) sum += units(point.data.score.value);
  return average(sum, BigInt(points.length), points.some(p => p.floating));
}

/** Round the square root of the exact variance on the binary64 grid.
 * Half-unit precision and a sticky bit distinguish ties even for subnormals.
 * @param {bigint} numerator @param {bigint} denominator */
function deviation(numerator, denominator) {
  if (!numerator) return 0;
  const square = 4n * numerator / denominator;
  let root = 1n << BigInt(Math.ceil(square.toString(2).length / 2));
  while (root) {
    const next = (root + square / root) / 2n;
    if (next >= root) break;
    root = next;
  }
  const exact = root * root * denominator === 4n * numerator;
  return real(quotient(2n * root + (exact ? 0n : 1n), 4n * unit));
}

/** @param {ResearchRow<"seeds">["result"]["pairs"]} pairs @param {boolean} independent @param {boolean} floating */
function seedResult(pairs, independent, floating) {
  const count = pairs.length;
  if (!independent || count < 2) return { pairs, count, mean: null, sample_sd: null };
  const n = BigInt(count);
  let sum = 0n, squares = 0n;
  for (const pair of pairs) {
    const x = units(pair.delta);
    sum += x;
    squares += x * x;
  }
  const sample_sd = deviation(n * squares - sum * sum, n * (n - 1n));
  return { pairs, count, mean: average(sum, n, floating), sample_sd };
}

/** @param {Record<string, unknown>} data @param {string} names */
function references(data, names) {
  for (const key of names.split(" ")) digest(data[key]);
}

/** @param {SavedCheckpoint} row */
function save(row, definition = false) {
  keys(row, "checkpoint attempt ordinal", definition ? "progress" : "");
  digest(row.checkpoint);
  long(row.attempt);
  long(row.ordinal);
}

/** @param {LocalScore} d */
function score(d, metric = false) {
  const fields = metrics + " unit direction count status";
  if (metric) keys(d, fields);
  else keys(d, "", fields + " value");
  for (const name of metrics.split(" ")) if (field(d, name) != null) digest(field(d, name));
  one(d.unit ?? null, [null, "points", "fraction", "percent", "nats", "seconds", "count"]);
  one(d.direction ?? null, [null, "higher", "lower"]);
  one(d.status ?? null, [null, "complete", "partial", "failed", "unscored"]);
  if (d.count != null) count(d.count, maximum);
  if (metric) check(d.status === "complete" && d.count && Object.values(d).every((v) => v !== null));
  else if (d.value != null) {
    real(d.value);
    check(d.count !== 0 && !["failed", "unscored"].includes(d.status ?? ""));
  }
}

/** @param {LocalScore} score */
function incompatible(score, metric = score) {
  const fields = identity.filter(key => field(score, key) == null || field(score, key) !== field(metric, key));
  if (score.value == null) fields.push("value");
  if (score.count === 0 && !fields.includes("count")) fields.push("count");
  if (score.status !== "complete" && !fields.includes("status")) fields.push("status");
  return fields.length ? "Incompatible " + fields.join(", ") : null;
}

/** @param {number} rank @param {LocalScore} score */
export function scoreGroup(rank, score) {
  return JSON.stringify([rank, ...identity.map(key => field(score, key))]);
}

/** @param {Pick<ResearchRow, "step" | "rank">} row @param {SavedCheckpoint} data */
export function savedKey(row, data) {
  return [row.rank, row.step, data.attempt, data.ordinal, data.checkpoint].join("/");
}

/** @param {ResearchRow<"score">} row @param {Set<string>} saves */
function evaluate(row, saves) {
  const { checkpoint, verified, score, baseline } = row.data;
  row.floating = score.value instanceof Number;
  const linked = verified && !!checkpoint && saves.has(savedKey(row, checkpoint));
  const eligible = linked && !incompatible(score);
  const difference = eligible && baseline && !incompatible(baseline, score) ? delta(score.value, baseline.value) : null;
  row.result = { linked, eligible, delta: difference,
    favorable: difference === null ? null : score.direction === "higher" ? difference > 0 : difference < 0 };
  if (score.status !== "complete") row.outcome = score.status ?? "unavailable";
  else if (!linked) row.outcome = "unlinked";
  else if (!eligible) row.outcome = "unavailable";
  else if (baseline && difference === null) row.outcome = "incompatible_baseline";
}

/** @param {ResearchData["score"]} d */
function evaluations(d) {
  keys(d, "checkpoint verified arrived_at_utc score baseline target interval");
  utc(d.arrived_at_utc);
  check(typeof d.verified === "boolean");
  if (d.checkpoint !== null) save(d.checkpoint);
  score(d.score);
  if (d.target !== null) real(d.target);
  if (d.baseline !== null) score(d.baseline);
  if (d.interval !== null) {
    const i = d.interval;
    keys(i, "method level unit lower upper");
    digest(i.method);
    check(d.score.value != null && real(i.level) > 0 && real(i.level) < 1 && numeric(i.lower) <= numeric(i.upper));
    one(i.unit, ["item", "example", "document", "cluster"]);
  }
}

/** @param {unknown} alpha @param {unknown} q @param {unknown} k @param {number} dimension */
export function attentionScale(alpha, q, k, dimension) {
  const product = units(alpha) * units(q) * units(k) * units(Math.sqrt(dimension));
  const value = magnitude(product, unit ** 4n);
  return product < 0n ? -value : value;
}

/**
 * @overload
 * @param {keyof ProbeResults} family
 * @param {ProbeData} d
 * @param {LocalWindow} window
 * @param {bigint} step
 * @param {true} complete
 * @returns {ProbeResults[keyof ProbeResults]}
 */
/** @overload @param {string} family @param {ProbeData} d @param {LocalWindow} window @param {bigint} step @param {false} complete @returns {void} */
/**
 * @param {string} family
 * @param {ProbeData} d
 * @param {LocalWindow} window
 * @param {bigint} step
 * @param {boolean} complete
 * @returns {ProbeResults[keyof ProbeResults] | undefined}
 */
function probe(family, d, window, step, complete) {
  const p = d.probe;
  const fields = "input mask layer axes heads reader version sampling positions device stage";
  keys(p, fields + " mode dtype shape rows features valid first_step");
  references(p, fields);
  one(p.mode, ["train", "eval"]);
  one(p.dtype, dtypes);
  check(long(window.first_step) <= long(p.first_step) && long(p.first_step) <= step);
  check(list(p.shape).length === 2 && count(p.rows, 256) && count(p.features, 128));
  check(p.rows <= count(p.shape[0], maximum) && p.features <= count(p.shape[1], maximum));
  if (p.valid !== null) count(p.valid, p.rows);
  if (!complete) {
    keys(d, "probe", "reason");
    if (d.reason !== undefined) one(d.reason, ["unsupported", "budget", "missing_input", "incompatible", "read_error", "not_exposed", "no_valid_rows"]);
    if (d.reason === "no_valid_rows") check(p.valid === 0);
    return;
  }
  check(p.valid);
  const sampled = p.rows !== p.shape[0] || p.features !== p.shape[1];
  if (family === "inactivity") {
    keys(d, "probe always_zero");
    return { sampled, inactive_share: count(d.always_zero, p.features) / p.features };
  } else if (family === "attention") {
    keys(d, "probe q_stage k_stage alpha dimension q_rms k_rms");
    for (const stage of [d.q_stage, d.k_stage]) if (stage !== null) digest(stage);
    real(d.alpha);
    check(d.dimension !== undefined && count(d.dimension, maximum) && real(d.q_rms) >= 0 && real(d.k_rms) >= 0);
    return { sampled, estimated_scale: d.q_stage && d.k_stage ? attentionScale(d.alpha, d.q_rms, d.k_rms, d.dimension) : null };
  } else if (family === "recurrent") {
    keys(d, "probe sequence segment index state_rms previous_segment previous_index change_rms");
    references(d, "sequence segment");
    long(d.index);
    check(real(d.state_rms) >= 0);
    if (d.previous_segment === null) check(d.previous_index === null && d.change_rms === null);
    else {
      digest(d.previous_segment);
      long(d.previous_index);
      if (d.change_rms !== null) check(d.change_rms !== undefined && real(d.change_rms) >= 0);
    }
    const consecutive = d.previous_segment === d.segment && long(d.previous_index) + 1n === long(d.index);
    return { sampled, change_rms: consecutive ? d.change_rms : null };
  } else {
    keys(d, "probe centered_energy nonzero mean_cosine mean_l2");
    const n = count(d.nonzero, p.valid);
    check(d.centered_energy && [p.features, Math.min(p.valid, p.features)].includes(list(d.centered_energy).length));
    check(d.centered_energy.every((e) => real(e) >= 0) && real(d.mean_l2) >= 0 && (real(d.mean_l2) > 0) === (n > 0));
    if (n < 2) check(d.mean_cosine === null);
    const tolerance = Math.max(p.valid, p.features) * 2 ** -23;
    const energy = d.centered_energy.map(real).sort((a,b) => b - a);
    const scale = energy[0] || 1;
    /** @param {number[]} values */
    const sum = (values) => values.reduce((a,v) => a + v / scale, 0);
    const total = sum(energy);
    check(sum(energy.slice(Math.min(p.valid - 1, n))) <= total * tolerance ** 2);
    if (n) {
      const spread = Math.sqrt(scale) * Math.sqrt(total) / real(d.mean_l2);
      check(spread >= Math.sqrt(p.valid * (p.valid - n) / n) * (1 - tolerance) &&
        spread <= Math.sqrt(p.valid * (p.valid - 1)) * (1 + tolerance));
    }
    if (n >= 2) check(real(d.mean_cosine) >= (total ? -1 / (n - 1) : 1) - tolerance && real(d.mean_cosine) <= 1 + tolerance);
    const shares = total ? energy.map((x) => x / scale / total) : [];
    return {
      sampled, pairs: n ? n * (n - 1) / 2 : 0, variance: scale * (total / (p.valid * p.features)),
      effective_rank: total ? Math.exp(-shares.reduce((s, v) => v ? s + v * Math.log(v) : s, 0)) : null,
    };
  }
}

/** @param {string} family @param {ResearchData["update"]} d @param {LocalWindow} window @param {string} step */
function optimizer(family, d, window, step) {
  const fields = "optimizer group aliases shard positions sampling boundary";
  for (const side of [d.left, d.right]) {
    keys(side, fields + " dtype elements sampled step attempt");
    references(side, fields);
    one(side.dtype, dtypes);
    long(side.step);
    long(side.attempt);
    check(count(side.sampled, 4096) > 0 && side.sampled <= count(side.elements, maximum));
  }
  const matched = d.left.step === step && d.left.attempt === window.attempt &&
    Object.keys(d.left).every((k) => field(d.left, k) === field(d.right, k));
  if (family === "update") {
    keys(d, "left right pre_l2 update_rms basis applied");
    check(real(d.pre_l2) >= 0 && real(d.update_rms) >= 0);
    one(d.basis, ["measured", "predicted"]);
    one(d.applied, [true, false, null]);
    if (!matched || !d.applied || !real(d.pre_l2)) return false;
    magnitude(units(d.update_rms) * units(Math.sqrt(d.left.sampled)), units(d.pre_l2) * unit);
    return true;
  } else {
    keys(d, "left right norm_a norm_b dot pre_clip common_scale decomposed reduction microbatch_a microbatch_b");
    check(real(d.norm_a) >= 0 && real(d.norm_b) >= 0);
    real(d.dot);
    one(d.reduction, dtypes);
    check([d.common_scale, d.pre_clip, d.decomposed].every((v) => typeof v === "boolean"));
    check(count(d.microbatch_a, maximum) !== count(d.microbatch_b, maximum));
    if (d.common_scale && d.pre_clip && d.decomposed && ["float32", "float64"].includes(d.reduction ?? "") &&
        real(d.norm_a) && real(d.norm_b) && matched) {
      const epsilon = d.reduction === "float32" ? 2 ** -23 : Number.EPSILON;
      const cosine = magnitude(units(d.dot) * unit, units(d.norm_a) * units(d.norm_b));
      check(cosine <= 1 + (d.left.sampled + 2) * epsilon);
      return true;
    }
  }
}

/** @param {string} family @param {ResearchData["leakage"]} d */
function audit(family, d) {
  const fields = "dataset split revision source window method expected_revision";
  keys(d, fields + " audited_at_utc checked excluded hits " + (family === "leakage" ? "layout validated observed" : "benchmark benchmark_revision threshold"));
  references(d, fields);
  utc(d.audited_at_utc);
  count(d.excluded, maximum);
  count(d.hits, count(d.checked, maximum));
  if (family === "contamination") {
    references(d, "benchmark benchmark_revision");
    real(d.threshold);
  } else {
    digest(d.layout);
    check(typeof d.validated === "boolean");
    one(d.observed, [null, "attention", "target"]);
  }
}

/** @param {string} family @param {ResearchData["work"]} d */
function resource(family, d) {
  const fields = "model target phase window";
  keys(d, fields + " start_ns end_ns precision " + (family === "allocation" ? "device hourly_price currency peak_flops" :
    "partition unit units convention active_experts flops_per_unit passes recomputation"));
  references(d, fields);
  check(long(d.start_ns) < long(d.end_ns));
  if (d.precision !== null) one(d.precision, dtypes);
  if (family === "allocation") {
    digest(d.device);
    if (d.peak_flops !== null) check(real(d.peak_flops) > 0 && d.precision !== null);
    if (d.hourly_price === null) check(d.currency === null);
    else check(real(d.hourly_price) >= 0 && typeof d.currency === "string" && /^[A-Z]{3}$/.test(d.currency));
  } else {
    references(d, "partition convention");
    one(d.unit, ["valid_token", "supervised_token", "slot", "example", "row", "update"]);
    one(d.passes, ["forward", "backward", "forward_backward"]);
    long(d.units);
    count(d.active_experts, maximum);
    check(typeof d.recomputation === "boolean" && (d.flops_per_unit === null || real(d.flops_per_unit) > 0));
  }
}

/** @param {LocalReport} report @param {number | null | undefined} selected */
export function membership(report, selected) {
  return selected == null ? [...report.identity.ranks, ...report.coverage.unjudged].map((r) => r.rank).sort((a,b) => a-b) : [selected];
}

/** @param {ResearchData["comparison"]} d @param {LocalResearch} doc @param {number} rank @param {bigint} step */
function comparison(d, doc, rank, step) {
  keys(d, "primary peer reference same differs not_said_by config_changes state common series unit first points", "ranks_read");
  const a = windows(d.primary).get(rank);
  const b = windows(d.reference).get(rank);
  check(same(d.primary, doc.identity) && d.reference.run !== d.primary.run);
  if (d.ranks_read !== undefined) {
    keys(d.ranks_read, "A B");
    if (d.ranks_read.A !== null) check(d.ranks_read.A === rank);
    if (d.ranks_read.B !== null) check(d.peer?.scope.includes(d.ranks_read.B));
  }
  const missing = list(d.not_said_by);
  check([[], ["A"], ["B"], ["A", "B"]].some((a) => equal(a, missing)));
  one(d.state, ["diverged", "no_divergence", "no_answer", "not_read", "no_records", "ranks_differ"]);
  if (d.peer === null) check(missing.includes("B") && ["no_records", "not_read"].includes(d.state) && !d.config_changes.length);
  else {
    validateReport(d.peer);
    check(same(d.peer.identity, d.reference));
    const alike = equal(membership(doc.basis, d.ranks_read?.A), membership(d.peer, d.ranks_read?.B));
    if (d.state === "ranks_differ") check(!alike);
    else if (!["no_records", "not_read"].includes(d.state)) check(alike);
  }
  check(new Set(list(d.config_changes)).size === d.config_changes.length);
  d.config_changes.forEach(digest);
  const seen = new Set();
  const states = ["checked", "not_enough_history", "not_configured", "unavailable", "not_said", "history_not_stated"];
  for (const row of list(d.differs)) {
    keys(row, "kind a b");
    check(typeof row.kind === "string" && Object.hasOwn(KIND_CLASS, row.kind) && !seen.has(row.kind));
    seen.add(row.kind);
    check(one(row.a, states) !== one(row.b, states));
  }
  check(count(d.same) + seen.size <= (missing.length ? 0 : Object.keys(KIND_CLASS).length));
  references(d, "series unit");
  const common = count(d.common, maximum);
  const points = list(d.points);
  if (["no_records", "not_read", "ranks_differ"].includes(d.state)) {
    check(!common && !points.length && d.first === null);
    return;
  }
  check(a && b && d.peer?.scope.includes(rank));
  const start = long(a.first_step) > long(b.first_step) ? long(a.first_step) : long(b.first_step);
  const end = step < long(b.last_step) ? step : long(b.last_step);
  check(!common || common <= end - start + 1n);
  // A source divergence answer needs the reader's 30 initial and 3 sustained steps.
  if (["diverged", "no_divergence"].includes(d.state)) check(common >= 33);
  if (d.state === "diverged") check(long(d.first) - start >= 30n && end - long(d.first) >= 2n);
  let last = -1n, found = false;
  for (const p of points) {
    keys(p, "step a b");
    const x = long(p.step);
    check(x > last && x >= start && x <= end);
    last = x;
    for (const v of [p.a, p.b]) if (v !== null && v !== "nan" && v !== "inf" && v !== "-inf") real(v);
    if (p.step === d.first && p.a !== null && p.b !== null) {
      found = typeof p.a === "string" || typeof p.b === "string" ? p.a !== p.b : !sameNumber(p.a, p.b);
    }
  }
  check(d.state === "diverged" ? found : d.first === null);
}

/** @param {unknown} value @returns {number} */
function entries(value) {
  if (!value || typeof value !== "object") return 0;
  return Object.values(value).reduce((sum, item) => sum + 1 + entries(item), 0);
}

/** @overload @param {unknown} doc @returns {asserts doc is LocalResearch} */
/** @param {LocalResearch} doc */
function validateResearch(doc) {
  const owners = envelope(doc, "basis");
  validateReport(doc.basis);
  check(same(doc.identity, doc.basis.identity) && equal(doc.scope, doc.basis.scope));
  const ids = new Set(), ordinals = new Set(), saves = new Set();
  /** @type {ResearchRow<"save">[]} */
  const prefixes = [];
  let projected = entries(doc) + 1; // The reader adds match, normalized scores and results.
  if (doc.basis.payload.capture) projected -= entries(doc.basis.payload.capture) + 1;
  const scoreSize = identity.length + 1;
  const counts = new Map(doc.scope.map((n) => [n, 0]));
  for (const row of list(doc.payload)) {
    keys(row, "id family rank step status data");
    digest(row.id);
    const { rank, family, data: d, status } = row;
    check(!ids.has(row.id) && counts.has(rank));
    ids.add(row.id);
    counts.set(rank, (counts.get(rank) ?? 0) + 1);
    const window = owners.get(rank);
    const step = long(row.step);
    check(window && long(window.first_step) <= step && step <= long(window.last_step));
    one(family, [...probes, "save", "score", "comparison", "allocation", "work", "contamination", "leakage", "alignment", "update", "seeds"]);
    row.outcome = row.status;
    if (status !== "complete") {
      one(row.status, ["refused", "skipped", "unavailable", "incompatible", "requested"]);
      if (d !== null) probe(one(family, probes), d, window, step, false);
    } else if (family === "representation" || family === "attention" || family === "inactivity" || family === "recurrent") {
      row.result = probe(family, d, window, step, true);
      if (Object.values(row.result).includes(null) || row.family === "representation" && row.result.pairs === 0) row.outcome = "unavailable";
      projected += family === "representation" ? 5 : 3;
    } else if (family === "save") {
      save(d, true);
      if (d.progress !== undefined) {
        const p = d.progress;
        keys(p, "launch training_history through_step verified_from_start elapsed_ns unique_valid_tokens");
        check(p.launch === window.launch && p.training_history === window.training_history &&
          p.through_step === row.step && p.verified_from_start === true);
        prefixes.push(row);
      }
      const key = rank + "/" + d.ordinal;
      check(d.attempt === window.attempt && !ordinals.has(key));
      ordinals.add(key);
      saves.add(savedKey(row, d));
    } else if (family === "score") {
      evaluations(d);
      projected += 5 + scoreSize - Object.keys(d.score).length;
      if (d.baseline) projected += scoreSize - Object.keys(d.baseline).length;
    } else if (family === "comparison") {
      comparison(d, doc, rank, step);
      if (d.peer?.payload.capture) projected -= entries(d.peer.payload.capture) + 1;
      row.deltas = d.points.map(({ a, b }) =>
        a === null || b === null || typeof a === "string" || typeof b === "string" ? null : scoreDifference(a, b));
      row.outcome = d.state;
    } else if (family === "alignment" || family === "update") {
      if (!optimizer(family, d, window, row.step)) row.outcome = "unavailable";
      projected += 3;
    } else if (family === "leakage" || family === "contamination") {
      audit(family, d);
      projected += 3;
      if (d.revision !== d.expected_revision) row.outcome = "historical";
      else if (!d.checked || (family === "leakage" && (!d.validated || !d.observed))) row.outcome = "unavailable";
    } else if (family === "work" || family === "allocation") resource(family, d);
    else {
      keys(d, "left right independent metric runs");
      references(d, "left right");
      check(d.left !== d.right && typeof d.independent === "boolean");
      score(d.metric, true);
      projected += 5;
      /** @type {Map<string, Map<string, SeedRun>>} */
      const seeds = new Map();
      const readings = [];
      for (const run of list(d.runs)) {
        keys(run, "variant seed score");
        one(run.variant, [d.left, d.right]);
        digest(run.seed);
        score(run.score);
        projected += scoreSize - Object.keys(run.score).length;
        /** @type {Map<string, SeedRun>} */
        const arms = seeds.get(run.seed) ?? new Map();
        const previous = arms.get(run.variant);
        /** @type {SeedRun} */
        const entry = { ...run, reason: incompatible(run.score, d.metric) };
        if (previous) previous.reason = entry.reason = "Repeated variant";
        arms.set(run.variant, entry);
        seeds.set(run.seed, arms);
        readings.push(entry);
      }
      const pairs = [];
      let floating = false;
      for (const [seed, arms] of [...seeds].sort(([a], [b]) => a < b ? -1 : 1)) {
        const a = arms.get(d.left), b = arms.get(d.right);
        if (!a || !b || a.reason || b.reason) {
          for (const run of arms.values()) run.reason ??= a && b ? "Counterpart excluded" : "Missing counterpart";
          continue;
        }
        floating ||= a.score.value instanceof Number || b.score.value instanceof Number;
        pairs.push({ seed, delta: delta(a.score.value, b.score.value) });
        projected += 3;
      }
      row.runReasons = readings.map(entry => entry.reason);
      row.result = seedResult(pairs, d.independent, floating);
      if (row.result.sample_sd === null) row.outcome = "unavailable";
    }
  }
  /** @type {Map<string, bigint>} */
  const latest = new Map();
  for (const { rank, data } of prefixes.sort((a, b) => Number(long(a.data.ordinal) - long(b.data.ordinal)))) {
    for (const field of /** @type {const} */ (["through_step", "elapsed_ns", "unique_valid_tokens"])) {
      const count = data.progress?.[field];
      if (count === null) continue;
      const key = rank + "/" + field;
      const value = long(count);
      check(value >= (latest.get(key) ?? 0n));
      latest.set(key, value);
    }
  }
  for (const row of doc.payload) {
    if (row.family === "score" && row.status === "complete") evaluate(row, saves);
  }
  check(projected <= 10000);
  check(equal(ranks(list(doc.coverage).map((r) => r.rank)), [...owners.keys()]));
  for (const row of doc.coverage) {
    keys(row, "rank state records omitted");
    count(row.omitted, maximum);
    count(row.records);
    if (row.state !== "observed") check(["missing", "read_error", "not_configured"].includes(row.state) && !row.records);
    if (counts.has(row.rank)) check(counts.get(row.rank) === row.records);
  }
}

export { validateResearch, units, unit };
// Use the same exact products as the local reader after it has verified both sides.
/** @param {import("../../../types/parameters.js").ParameterReplay} d */
export function replayReading(d) {
  if ("basis" in d) return magnitude(units(d.update_rms) * units(Math.sqrt(d.left.sampled)), units(d.pre_l2) * unit);
  const cosine = magnitude(units(d.dot) * unit, units(d.norm_a) * units(d.norm_b));
  return Math.sign(Number(d.dot)) * Math.min(1, cosine);
}
