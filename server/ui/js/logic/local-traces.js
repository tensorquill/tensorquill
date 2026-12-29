/** @typedef {[bigint, bigint, string]} Interval */
/** @typedef {[bigint, bigint, bigint]} Band */
/** @import { LocalTraces, Trace, TraceRow, TraceContext, ComparedRow, TimedEvent } from "../../../types/local" */
import { count, envelope, equal, field, keys, list, long, one, quotient, ranks, real, requireValid as check } from "./local-json.js";

const max = Number.MAX_SAFE_INTEGER;
const types = ["float16", "bfloat16", "float32", "float64"];

/** @param {unknown} value */
function version(value) {
  check(typeof value === "string" && /^\d{1,5}(?:\.\d{1,5}){1,3}(?:\+(?:cpu|cu\d{2,3}|rocm\d{1,2}(?:\.\d{1,2}){1,2}|xpu))?$/.test(value));
}

/** @param {number[]} dims */
function shape(dims) {
  check(list(dims).length <= 16);
  return count(dims.reduce((n, d) => n * count(d, max), 1), max);
}

/** @param {TraceContext} c */
function context(c) {
  keys(c, "inputs rng weights mode modes version positions mask shape sampled dtype stage layer");
  for (const n of [c.inputs, c.rng, c.weights, c.modes, c.positions, c.mask, c.layer]) count(n, max);
  one(c.mode, ["train", "eval"]);
  one(c.dtype, types);
  one(c.stage, ["activation", "gradient_before_clip", "gradient_after_clip", "logits", "supervised_loss", "parameter", "output", "update", "loss"]);
  check(count(c.sampled, 4096) <= shape(c.shape));
  version(c.version);
}

// The trace reader compares canonical JSON, distinguishing 1 from 1.0.
/** @param {unknown} value @param {number} expected */
function recordedRatio(value, expected) {
  check(value instanceof Number && Object.is(value.valueOf(), expected));
}

/** @param {Trace<"host" | "device" | "compiler">} w @param {TimedEvent[]} events @param {Set<string>} gaps */
function timings(w, events, gaps) {
  const activities = { host: ["host", "wait"], device: ["communication", "compute", "unknown"], compiler: ["compile"] };
  check(list(events).length <= 256);
  /** @type {Interval[]} */
  const intervals = [];
  for (const e of events) {
    keys(e, "stream clock activity start end shape");
    count(e.stream, max);
    count(e.clock, max);
    one(e.activity, activities[w.kind]);
    if (e.shape !== null) shape(e.shape);
    const a = e.start === null ? null : long(e.start);
    const b = e.end === null ? null : long(e.end);
    check(a === null || b === null || a <= b);
    if (e.clock !== w.clock) gaps.add("clock_mismatch");
    if (a === null || b === null) gaps.add("missing_endpoint");
    else if (a < b && e.clock === w.clock && a < long(w.end) && b > long(w.start)) {
      intervals.push([a < long(w.start) ? long(w.start) : a, b > long(w.end) ? long(w.end) : b, e.activity]);
      if (e.activity === "unknown") gaps.add("unclassified");
    }
  }
  const inside = intervals.length;
  const { result: r, kind } = w;
  const ticks = { s: 1, ms: 1000, us: 1000000, ns: 1000000000 }[w.unit];
  /** @param {Interval[]} events */
  const work = (events) => events.reduce((sum, [a,b]) => sum + b - a, 0n);
  /** @param {Interval[]} events */
  function duration(events) {
    let stop = 0n, sum = 0n;
    for (const [a,b] of events) {
      if (b > stop) {
        sum += b - (a < stop ? stop : a);
        stop = b;
      }
    }
    return sum;
  }
  intervals.sort(([a], [b]) => Number(a - b));
  const elapsed = duration(intervals);
  /** @param {unknown} value @param {bigint} expected */
  function consistent(value, expected, missing = !expected && gaps.size) {
    if (missing) check(value === null);
    else recordedRatio(value, quotient(expected * 1000n, BigInt(ticks)));
  }
  if (kind === "compiler") {
    consistent(r.compile_ms, elapsed);
    consistent(r.compile_work_ms, work(intervals));
    return;
  }
  consistent(r.work_ms, work(intervals));
  consistent(r.elapsed_ms, elapsed);
  keys(r, "gaps events work_ms elapsed_ms " + (w.kind === "host" ? "wait_ms" : "communication_work_ms communication_ms compute_ms overlap_ms overlap_percent"));
  check(r.events === (inside || !gaps.size ? inside : null));
  for (const [name, value] of Object.entries(r)) {
    if (name !== "gaps" && value !== null) check(real(value) >= 0);
  }
  if (kind === "host") consistent(r.wait_ms, duration(intervals.filter((e) => e[2] === "wait")));
  else {
    const events = intervals.filter((e) => e[2] === "communication");
    const communication = duration(events);
    const compute = duration(intervals.filter((e) => e[2] === "compute"));
    const overlap = communication + compute - elapsed;
    consistent(r.communication_work_ms, work(events));
    consistent(r.communication_ms, communication);
    consistent(r.compute_ms, compute);
    consistent(r.overlap_ms, overlap, gaps.size);
    if (gaps.size || !communication) check(r.overlap_percent === null);
    else recordedRatio(r.overlap_percent, quotient(overlap * 100n, communication));
  }
}

/** @param {Trace<"compiler">} w @param {Set<string>} gaps */
function compile(w, gaps) {
  const reasons = { recompile: ["guard", "shape", "dtype", "mode", "other"], graph_break: ["unsupported", "control_flow", "explicit", "other"], fallback: ["backend_decision"] };
  keys(w.data, "spans recompile graph_break fallback");
  keys(w.result, "recompile graph_break fallback compile_ms compile_work_ms gaps");
  let size = 0;
  for (const [name, allowed] of Object.entries(reasons)) {
    check(name === "recompile" || name === "graph_break" || name === "fallback");
    const events = w.data[name];
    if (events === null) check(w.result[name] === null);
    else {
      let inside = 0;
      for (const event of list(events)) {
        size++;
        keys(event, "at reason shape");
        one(event.reason, allowed);
        if (event.shape !== null) shape(event.shape);
        if (long(event.at) >= long(w.start) && long(event.at) < long(w.end)) inside++;
      }
      check(w.result[name] === inside);
    }
  }
  if (w.data.spans !== null) {
    timings(w, w.data.spans, gaps);
    size += w.data.spans.length;
  }
  check(size <= 256);
  for (const v of [w.result.compile_ms, w.result.compile_work_ms]) if (v !== null) check(w.data.spans !== null && real(v) >= 0);
}

const exponents = { float16: [-24, -14, 15], bfloat16: [-133, -126, 127], float32: [-149, -126, 127], float64: [-1074, -1022, 1023] };

/** @param {unknown} value */
function magnitude(value) {
  check(typeof value !== "bigint" && real(value) >= 0);
  return real(value);
}

/** @param {Trace<"cast">["data"]} d @param {Trace<"cast">["result"]} r */
function cast(d, r) {
  keys(d, "context reference edges counts");
  keys(r, "zero nan positive_inf negative_inf subnormal bins under over zeroed overflow clipped paired gaps");
  check(list(d.edges).length >= 2 && d.edges.length <= 129 && list(r.bins).length === d.edges.length - 1);
  let prev = -1075;
  for (const e of d.edges) {
    check(Number.isInteger(e) && e > prev && e <= 1024);
    prev = e;
  }
  const [low, normal, high] = exponents[d.context.dtype];
  const bins = Array(r.bins.length).fill(0);
  const categories = { zero: 0, nan: 0, "+inf": 0, "-inf": 0 };
  let size = 0, under = 0, over = 0, subnormal = 0, zeroed = 0, clipped = 0, overflow = 0;
  for (const row of list(d.counts)) {
    keys(row, "before after count clipped");
    const { before, after, count: n } = row;
    check(count(n, 4096) && typeof row.clipped === "boolean");
    size += n;
    if (d.reference === null) check(before === null && !row.clipped);
    else if (before === "normal" || before === "subnormal") {
      const [min, norm, max] = exponents[d.reference.dtype];
      const first = before === "normal" ? norm : min;
      const last = before === "normal" ? max : norm - 1;
      // Rounding can advance an exponent only from a finer source grid.
      const finer = Math.max(min, last - (norm - min)) < Math.max(low, last - (normal - low));
      const ceiling = last + Number(finer);
      if (typeof after === "number" && Number.isInteger(after)) check(after <= ceiling && (row.clipped || first <= after));
      else if (after === "zero") {
        check(!row.clipped && first < low);
        zeroed += n;
      } else {
        check(!row.clipped && (after === "+inf" || after === "-inf") && ceiling > high);
        overflow += n;
      }
    } else check(before !== null && Object.hasOwn(categories, before) && after === before && !row.clipped);
    if (row.clipped) clipped += n;
    if (typeof after === "number" && Number.isInteger(after)) {
      check(after >= low && after <= high);
      if (after < normal) subnormal += n;
      if (after < d.edges[0]) under += n;
      else if (after > d.edges[d.edges.length - 1]) over += n;
      else bins[d.edges.findLastIndex((edge, i) => i < bins.length && edge <= after)] += n;
    } else {
      check(typeof after === "string");
      one(after, Object.keys(categories));
      categories[after] += n;
    }
  }
  check(size === d.context.sampled && equal(bins, r.bins) && r.under === under && r.over === over && r.subnormal === subnormal);
  check(r.zero === categories.zero && r.nan === categories.nan && r.positive_inf === categories["+inf"] && r.negative_inf === categories["-inf"]);
  const totals = { paired: size, zeroed, clipped, overflow };
  for (const key of /** @type {const} */ (["paired", "zeroed", "clipped", "overflow"])) check(r[key] === (d.reference ? totals[key] : null));
}

/** @param {Trace<"rounding">["data"]} d @param {Trace<"rounding">["result"]} r @param {Set<string>} gaps */
function rounding(d, r, gaps) {
  keys(d, "context reference counts master_policy rounding applied zero_lr reason direct_nonzero spacing previous start");
  keys(r, "rounded_away_percent gaps start_changed previous_changed");
  const n = count(d.context.sampled, 1024);
  check(n && d.reference && d.context.stage === "parameter" && ["bfloat16", "float16"].includes(d.context.dtype));
  const c = d.counts;
  keys(c, "skipped untouched zero_lr zero_intent rounded_away changed master_only unavailable");
  check(Object.values(c).reduce((a,v) => a + count(v,n), 0) === n);
  one(d.applied, [null, false, true]);
  one(d.rounding, [null, "unsupported", "nearest_even"]);
  one(d.master_policy, ["direct", "fp32_master"]);
  check(typeof d.zero_lr === "boolean" && c.skipped === (d.applied === false ? n - c.unavailable : 0));
  const measured = n - c.unavailable;
  check(d.zero_lr ? c.zero_lr + c.untouched + c.skipped === measured : !c.zero_lr);
  check(d.master_policy === "direct" ? !c.master_only : !c.rounded_away);
  const allowed = ["nonfinite"];
  if (d.master_policy === "fp32_master") allowed.push("master_mismatch");
  if (d.applied === null) {
    check(!measured && d.reason === "unknown_application");
    gaps.add(d.reason);
  } else {
    if (!d.applied) allowed.push("inconsistent_application");
    else if (d.rounding !== "nearest_even") {
      check(!measured);
      allowed.push(d.rounding === null ? "unknown_rounding" : "unsupported_arithmetic");
    } else {
      allowed.push("no_finite_spacing", "inconsistent_intent", "cast_mismatch");
      if (!d.zero_lr) allowed.push("fp32_absorbed");
      if (!measured) allowed.push("invalid_mask", "missing_delta", "invalid_delta");
    }
    if (c.unavailable) {
      check(d.reason !== null);
      gaps.add(one(d.reason, allowed));
    } else check(d.reason === null);
  }
  const x = d.direct_nonzero;
  keys(x, "denominator below_spacing below_half ties rounded_away");
  const total = count(x.denominator, n);
  check(total === (d.master_policy === "direct" ? c.rounded_away + c.changed : 0) && x.rounded_away === c.rounded_away);
  check(count(x.below_half, total) <= x.rounded_away && x.rounded_away <= x.below_half + count(x.ties, total) &&
    x.below_half + x.ties <= count(x.below_spacing, total));
  if (total) {
    const [low, normal, high] = exponents[d.context.dtype];
    check(d.spacing && list(d.spacing).length === 2);
    const [a, b] = d.spacing.map(magnitude);
    check(2 ** low <= a && a <= b && b <= 2 ** (high - (normal - low)) && (total > 1 || a === b));
    check([a, b].every((v) => 2 ** Math.round(Math.log2(v)) === v));
    recordedRatio(r.rounded_away_percent, 100 * x.rounded_away / total);
  } else check(d.spacing === null && r.rounded_away_percent === null);
  for (const name of /** @type {const} */ (["previous", "start"])) {
    const h = d[name];
    keys(h, "unchanged denominator");
    count(h.unchanged, count(h.denominator, n));
    check(r[name === "previous" ? "previous_changed" : "start_changed"] === (h.denominator ? h.denominator - h.unchanged : null));
    if (name === "previous") {
      const same = h.unchanged - (measured - c.changed);
      const different = h.denominator - h.unchanged - c.changed;
      check(same >= 0 && different >= 0);
      if (d.master_policy === "direct" && d.applied === false) check(!same);
      if (d.reason === "nonfinite") {
        if (d.master_policy === "direct" && (!d.applied || d.rounding !== "nearest_even")) check(h.denominator < n);
      } else if (d.reason === "fp32_absorbed") check(same);
      else if (d.reason === "inconsistent_application" && d.master_policy === "direct" || d.reason === "cast_mismatch" && d.zero_lr) check(different);
      else if (d.reason && d.reason !== "unknown_application") check(same || different);
    }
  }
}

/** @template {{order: number}} T @param {T[]} items @param {number} omitted */
function ordered(items, omitted) {
  check(list(items).length <= 256);
  const seen = new Set();
  for (const row of items) {
    check(count(row.order, max) < items.length + omitted && !seen.has(row.order));
    seen.add(row.order);
  }
  return items.slice().sort((a,b) => a.order - b.order);
}

/** @param {bigint} a @param {bigint} b */
const min = (a, b) => a < b ? a : b;
/** @param {bigint} a @param {bigint} b */
const maxOf = (a, b) => a > b ? a : b;
/** @param {bigint} n */
const bits = (n) => n.toString(2).length;

// Integer distances on the source grid that round to the reported FP64 error.
/** @param {number} scaled @returns {[bigint, bigint]} */
function cell(scaled) {
  check(Number.isInteger(scaled));
  const n = BigInt(scaled);
  const shift = BigInt(bits(n) - 53);
  if (shift <= 0n) return [n, n];
  const half = 1n << (shift - 1n);
  const odd = (n >> shift) & 1n;
  const lower = (n & (n - 1n)) ? half - odd : half / 2n;
  return [n - lower, n + half - odd];
}

/** @param {bigint} lo @param {bigint} hi @param {number} precision @returns {Generator<Band>} */
function* bands(lo, hi, precision) {
  if (lo < 0n) {
    for (const [a, b, step] of bands(maxOf(0n, -hi), -lo, precision)) yield [-b, -a, step];
    lo = 0n;
  }
  while (lo <= hi) {
    const step = 1n << BigInt(Math.max(0, bits(lo) - precision));
    const end = min(hi, (step << BigInt(precision)) - 1n);
    const first = (lo + step - 1n) & -step;
    const last = end & -step;
    if (first <= last) yield [first, last, step];
    lo = end + 1n;
  }
}

// The two grids are powers of two. Align the interval to the finer grid,
// then test whether any point of the coarser grid can reach it.
/** @param {Band} x @param {Band} y @param {bigint} lo @param {bigint} hi @returns {boolean} */
function intersects(x, y, lo, hi) {
  if (x[2] < y[2]) return intersects(y, x, -hi, -lo);
  const [a, b, coarse] = x, [u, v, fine] = y;
  const left = (lo + fine - 1n) & -fine, right = hi & -fine;
  const first = (maxOf(a, u + left) + coarse - 1n) & -coarse;
  return left <= right && first <= min(b, v + right);
}

/**
 * @param {bigint} lo
 * @param {bigint} hi
 * @param {bigint} lower
 * @param {bigint} upper
 * @param {[bigint, bigint]} distance
 * @param {number} precision
 */
function canDiffer(lo, hi, lower, upper, [a, b], precision) {
  for (const x of bands(lo, hi, precision)) {
    for (const [left, right] of [[a, b], [-b, -a]]) {
      for (const y of bands(maxOf(lower, x[0] - right), min(upper, x[1] - left), precision)) {
        if (intersects(x, y, left, right)) return true;
      }
    }
  }
  return false;
}

/** @param {bigint} stop @param {(candidate: bigint) => boolean} before */
function boundary(stop, before) {
  let lo = 0n, hi = stop;
  while (lo < hi) {
    const mid = (lo + hi) / 2n;
    if (before(mid)) lo = mid + 1n;
    else hi = mid;
  }
  return lo;
}

/**
 * @param {number} error
 * @param {number} relative
 * @param {boolean} outside
 * @param {number} atol
 * @param {number} rtol
 */
function floatPair(error, relative, outside, atol, rtol) {
  const view = new DataView(new ArrayBuffer(4));
  /** @param {bigint} bits */
  function value(bits) {
    view.setUint32(0, Number(bits));
    return view.getFloat32(0);
  }
  const end = 0x7f800000n;
  /** @param {bigint} i */
  const ratio = (i) => error / Math.max(value(i), 1e-12);
  /** @param {bigint} i */
  const exceeds = (i) => error > atol + rtol * value(i);
  const lo = boundary(end, (i) => ratio(i) > relative || (!outside && exceeds(i)));
  const hi = boundary(end, (i) => ratio(i) >= relative && (!outside || exceeds(i))) - 1n;
  const unit = 2 ** 149;
  const bound = value(end - 1n) * unit;
  check(lo <= hi && error * unit <= 2 * bound);
  check(canDiffer(BigInt(value(lo) * unit), BigInt(value(hi) * unit), -BigInt(bound), BigInt(bound), cell(error * unit), 24));
}

/** @param {number} error @param {number} relative */
function integerPair(error, relative) {
  const limit = 1n << 64n, bound = limit / 2n;
  check(Number.isInteger(error) && error <= Number(limit));
  /** @param {bigint} i */
  const ratio = (i) => error / Math.max(Number(i), 1e-12);
  const lo = boundary(limit, (i) => ratio(i) > relative);
  const hi = boundary(limit, (i) => ratio(i) >= relative) - 1n;
  check(lo <= hi);
  const distances = cell(error);
  const unsigned = distances[0] <= maxOf(hi, limit - 1n - lo);
  const same = maxOf(min(hi, bound - 1n), bound - maxOf(lo, 1n));
  const signed = lo <= bound && (distances[0] <= same ||
    canDiffer(BigInt(Number(lo)), min(bound, BigInt(Number(hi))), -bound, 0n, distances, 53));
  return { signed, unsigned };
}

// Check whether the supplied error pairs can describe the claimed classes.
// The original operands and the numerical analysis remain with the reader.
/** @param {ComparedRow} row @param {Trace<"comparison">["data"]} d */
function peaks(row, d) {
  let signed = true, unsigned = true;
  let absolute = 0, relative = 0;
  /** @param {unknown} a @param {unknown} b @param {boolean} outside */
  function pair(a, b, outside) {
    const error = magnitude(a), ratio = magnitude(b);
    check((error === 0) === (ratio === 0));
    absolute = Math.max(absolute, error);
    relative = Math.max(relative, ratio);
    if (!error) return check(!outside);
    if (row.kind === "integer_buffer") {
      check(outside);
      const ranges = integerPair(error, ratio);
      signed &&= ranges.signed;
      unsigned &&= ranges.unsigned;
      check(signed || unsigned);
    } else floatPair(error, ratio, outside, real(d.atol), real(d.rtol));
  }
  if (row.elements === 1) return pair(row.max_abs, row.max_rel, row.outside > 0);
  keys(row.peaks, "inside outside");
  for (const [group, size] of /** @type {const} */ ([[row.peaks.inside, row.elements - row.outside], [row.peaks.outside, row.outside]])) {
    keys(group, "count pairs");
    check(group.count === size && Boolean(list(group.pairs).length) === Boolean(size) && group.pairs.length <= Math.min(2, size));
    for (const values of group.pairs) {
      check(list(values).length === 2);
      pair(values[0], values[1], group === row.peaks.outside);
    }
    if (group.pairs.length === 2) {
      const [[a, b], [c, e]] = group.pairs;
      check(a > c && b < e || a < c && b > e);
    }
  }
  check(absolute === magnitude(row.max_abs) && relative === magnitude(row.max_rel));
}

/** @param {Trace<"comparison">} w @param {Set<string>} gaps */
function differences(w, gaps) {
  const { data: d, result: r } = w;
  keys(d, "context reference atol rtol comparisons");
  keys(r, "first_difference first_different_row compared gaps");
  check(d.context.dtype === "float32" && magnitude(d.atol) >= 0 && magnitude(d.rtol) >= 0);
  let first = null, block = null, rows = 0;
  for (const row of ordered(d.comparisons, w.omitted)) {
    keys(row, "order kind layer shape elements max_abs max_rel outside reason" + (row.reason === null && row.elements !== 1 ? " peaks" : ""));
    one(row.kind, ["block", "output", "loss", "gradient", "update", "buffer", "integer_buffer"]);
    count(row.layer, max);
    if (row.reason !== null) {
      gaps.add(one(row.reason, ["unavailable", "shape_mismatch", "nonfinite", "missing_block", "repeated_block", "block_order", "missing_output",
        "unsupported_output", "limit_exceeded", "missing_gradient", "unsupported_device", "unsupported_precision", "unsupported_model", "missing_reference"]));
      check([row.elements, row.max_abs, row.max_rel, row.outside].every((v) => v === null));
      if (row.shape !== null) shape(row.shape);
      continue;
    }
    const n = shape(row.shape);
    check(d.reference && d.context.sampled && n && n === row.elements && real(row.max_abs) >= 0 && real(row.max_rel) >= 0);
    count(row.outside, n);
    peaks(row, d);
    if (row.outside) {
      first ??= row.order;
      if (row.kind === "block") block ??= row.layer;
    }
    rows++;
  }
  check(r.first_difference === block && r.first_different_row === first && r.compared === rows);
}

/** @param {Trace<"operations">} w @param {Set<string>} gaps */
function operations(w, gaps) {
  keys(w.data, "context operations");
  keys(w.result, "first_nonfinite transition gaps");
  const states = ["finite", "nonfinite", "unknown"];
  let time = long(w.start), first = null;
  for (const row of ordered(w.data.operations, w.omitted)) {
    keys(row, "order operation at input output fused shape dtype");
    check(long(row.at) >= time && long(row.at) < long(w.end));
    time = long(row.at);
    count(row.operation, max);
    check((shape(row.shape) || row.output !== "nonfinite") && typeof row.fused === "boolean");
    one(row.dtype, types);
    one(row.input, states);
    one(row.output, states);
    if (row.fused) gaps.add("fused");
    if (row.input === "unknown" || row.output === "unknown") gaps.add("unknown_operand");
    if (row.output === "nonfinite") first ??= row;
  }
  for (const name of /** @type {const} */ (["first_nonfinite", "transition"])) {
    const value = w.result[name];
    if (!first || name === "transition" && (first.input !== "finite" || gaps.size)) check(value === null);
    else {
      keys(value, "operation order at");
      check(value.operation === first.operation && value.order === first.order && value.at === first.at);
    }
  }
}

/** @param {TraceRow} w */
function result(w) {
  const gaps = new Set(w.omitted ? ["omitted"] : []);
  if (w.state === "unavailable") {
    keys(w.result, "gaps");
    check(!list(w.data).length && equal(list(w.result.gaps), ["unavailable"]));
    return;
  }
  const { data: d, result: r, kind } = w;
  if (kind === "compiler") compile(w, gaps);
  else if (kind === "host" || kind === "device") timings(w, d, gaps);
  else if (kind === "collective") {
    keys(d, "input output");
    keys(r, "logical_input_bytes logical_output_bytes gaps");
    for (const [name, item] of Object.entries(d)) {
      const value = r[name === "input" ? "logical_input_bytes" : "logical_output_bytes"];
      if (item === null) check(value === null);
      else {
        keys(item, "elements width");
        check(long(value) === long(item.elements) * BigInt(one(item.width, [1, 2, 4, 8, 16])));
      }
    }
  } else {
    context(d.context);
    check(d.context.version === w.version);
    if (kind !== "operations") {
      if (d.reference === null) gaps.add("unpaired");
      else {
        context(d.reference);
        for (const key of Object.keys(d.context)) {
          if (key === "dtype" && kind === "cast") continue;
          check(key === "shape" ? equal(d.context.shape, d.reference.shape) : field(d.context, key) === field(d.reference, key));
        }
      }
    }
    if (kind === "cast") cast(d, r);
    else if (kind === "rounding") rounding(d, r, gaps);
    else if (kind === "comparison") differences(w, gaps);
    else operations(w, gaps);
  }
  check(equal(list(r.gaps), [...gaps].sort()));
}

/** @overload @param {unknown} doc @returns {asserts doc is LocalTraces} */
/** @param {LocalTraces} doc */
function validateTraces(doc) {
  const owners = envelope(doc);
  const seen = new Set();
  for (const w of list(doc.payload)) {
    keys(w, "kind rank attempt step cycle backend version device device_index unit clock start end state omitted data result");
    const owner = owners.get(w.rank);
    check(owner && doc.scope.includes(w.rank) && owner.attempt === w.attempt &&
      long(owner.first_step) <= long(w.step) && long(w.step) <= long(owner.last_step));
    for (const v of [w.cycle, w.clock, w.device_index, w.omitted]) count(v, max);
    one(w.kind, ["host", "device", "collective", "compiler", "cast", "rounding", "operations", "comparison"]);
    version(w.version);
    one(w.device, ["cpu", "cuda", "mps", "xpu", "rocm"]);
    if (w.kind === "comparison") {
      one(w.backend, ["aot_eager", "inductor"]);
      one(w.device, ["cpu", "cuda"]);
      if (/\+(cpu|xpu)$/.test(w.version)) check(w.device === "cpu");
    } else {
      const base = ["native", "eager", "aot_eager", "inductor"];
      one(w.backend, ["host", "device", "collective"].includes(w.kind) ? [...base, "gloo", "nccl"] : base);
      if (w.kind === "host" || w.kind === "device") check((w.kind === "host") === (w.device === "cpu"));
    }
    one(w.state, ["observed", "unavailable"]);
    one(w.unit, ["ns", "us", "ms", "s"]);
    check(long(w.start) < long(w.end));
    result(w);
    const ctx = "context" in w.data ? w.data.context : undefined;
    const key = [w.rank, w.kind, w.step, w.cycle, w.backend, w.version, w.device, w.device_index, ctx?.layer, ctx?.stage].join("/");
    check(!seen.has(key));
    seen.add(key);
  }
  check(equal(ranks(list(doc.coverage).map((r) => r.rank)), [...owners.keys()]));
  let omitted = 0;
  for (const row of doc.coverage) {
    keys(row, "rank state windows");
    one(row.state, ["observed", "missing", "read_error", "not_configured"]);
    check(!count(row.windows) || row.state === "observed");
    if (doc.scope.includes(row.rank)) check(row.windows === doc.payload.filter((w) => w.rank === row.rank).length);
    else omitted += row.windows;
  }
  keys(doc.omissions, "windows");
  check(count(doc.omissions.windows) === omitted);
}

export { validateTraces };
