/** @import { ExpertSummary } from "../../../types/experts" */

/** @param {bigint} a @param {bigint} b */
const min = (a, b) => a < b ? a : b;
/** @param {bigint} a @param {bigint} b */
const max = (a, b) => a > b ? a : b;
/** @param {bigint} a @param {bigint} b */
const ceil = (a, b) => (a + b - 1n) / b;
/** @param {string} value */
const observed = value => /^\d+$/.test(value) ? BigInt(value) : null;

/**
 * Bounds from evidence_routing. Each retained token can contribute once to
 * an expert and at most topK times overall, including when cells are absent.
 * @param {ExpertSummary} data @param {number} topK @param {boolean} selected
 * @param {number | null} entropy @param {number | null} bits
 */
export function supported(data, topK, selected, entropy, bits) {
  const eligible = BigInt(data.eligible ?? "0");
  const { counters } = data;
  const cells = data.cells.filter(c => !c.excluded);
  const population = BigInt(cells.length), k = BigInt(topK), active = min(k, population);
  const support = BigInt(data.entropySupport ?? "0");
  const visible = data.maskedLogits === null ? support * population : eligible * population - BigInt(data.maskedLogits);
  if (visible < support || visible > support * population) return false;
  if (support && entropy !== null) {
    const per = Number(visible / support), extra = visible % support;
    const bound = Number(support - extra) * Math.log(per) + Number(extra) * Math.log(per + 1);
    if (entropy > bound * (1 + 1e-6)) return false;
  }
  if (selected && observed(counters.dropped)) return false;
  const dropped = selected ? 0n : observed(counters.dropped);
  const unused = (k - active) * eligible, unassigned = observed(counters.unassigned);
  if (unassigned !== null && unassigned < unused) return false;
  const available = k * eligible - (dropped ?? 0n) - (unassigned ?? unused);
  const unrouted = observed(counters.unrouted);
  let low = unrouted === null ? 0n : eligible - unrouted;
  let high = min(available, unrouted === null ? eligible : low);
  let total = 0n, missing = 0n;
  for (const c of cells) {
    if (c.count === null) missing++;
    else {
      const count = BigInt(c.count);
      total += count;
      low = max(low, count);
    }
  }
  const required = dropped !== null && unassigned !== null ? available : total;
  if (total > available || !missing && total !== required) return false;
  if (active) low = max(low, ceil(required, active));
  if (missing) low = max(low, ceil(required - total, missing));
  else high = min(high, total);
  if (bits !== null) {
    const tolerance = bits === 8 ? 2 ** -7 : bits === 11 ? 2 ** -10 : bits === 24 ? 1e-6 : 1e-12;
    const measured = cells.flatMap(c => c.score === null ? [] : [{ count: BigInt(c.count ?? 0), score: c.score }]);
    if (active <= 1n && measured.some(w => Number(w.count) !== w.score)) return false;
    const { minimum, maximum } = units(measured, Number(active), tolerance);
    const whole = measured.reduce((s, w) => s + BigInt(Math.floor(w.score)), 0n);
    const slots = measured.reduce((s, w) => s + w.count, 0n);
    const known = active === 2n ? measured.flatMap(({ count, score }) =>
      count && (count === 1n || !score || score === Number(count)) ? [{count, weight: score / Number(count)}] : []
    ).sort((a, b) => a.weight - b.weight) : [];
    low = max(low, max(minimum, pairs(known.map(g => ({ ...g })), tolerance)));
    const retained = missing ? available : total;
    const capacity = dropped === null ? available : retained + dropped;
    const chosen = unassigned !== null ? capacity : total + (dropped ?? 0n);
    const rows = active ? ceil(chosen, active) : 0n;
    const pools = [{ room: capacity, observed: slots, fractional: known.filter(g => g.weight < 1) }];
    if (data.maskedLogits !== null) {
      const positive = measured.reduce((s, w) => s + BigInt(Math.ceil(w.score)), 0n);
      pools.push({ room: visible, observed: positive, fractional: known.filter(g => g.weight > 0 && g.weight < 1) });
      if (rows > support) return false;
      high = min(high, support);
      if (active === 2n) {
        const hidden = BigInt(minimum > maximum);
        const fractions = positive - whole + hidden;
        for (const c of cells) {
          const own = c.score === null ? hidden : BigInt(!Number.isInteger(c.score));
          if (c.count && c.count !== "0" && BigInt(c.count) + fractions - own > visible) return false;
        }
      }
    }
    for (const { room, observed, fractional } of pools) {
      const split = observed - whole;
      const extra = max(max(observed - maximum, minimum - whole), max(ceil(split, 2n), pairs(fractional.map(g => ({ ...g })), tolerance)));
      if (rows > room - extra || room + retained < split) return false;
      if (active > 1n) low = max(low, ceil(extra, active - 1n));
      high = min(high, min(room - extra, (room + retained - split) / 2n));
    }
  }
  return low >= 0n && low <= high;
}

/** @typedef {{count: bigint, score: number}} Weight */
/** @typedef {{count: bigint, weight: number}} Choice */

/** Fewest rows when two retained choices can share one normalized unit.
 * @param {Choice[]} groups @param {number} tolerance */
function pairs(groups, tolerance) {
  let rows = groups.reduce((n, g) => n + g.count, 0n);
  let i = 0, j = groups.length - 1;
  while (i < j) {
    const left = groups[i], right = groups[j], sum = left.weight + right.weight;
    if (sum / (1 - tolerance) < 1) i++;
    else if (sum / (1 + tolerance) > 1) j--;
    else {
      const used = min(left.count, right.count);
      rows -= used;
      left.count -= used;
      right.count -= used;
      if (!left.count) i++;
      if (!right.count) j--;
    }
  }
  return rows;
}

/** Same 64 fractional bits as the reader, including the final rounding of repeated sums.
 * @param {Weight[]} weights @param {number} active @param {number} tolerance */
function units(weights, active, tolerance) {
  const scale = 2 ** 64, one = 1n << 64n;
  const unit = BigInt((1 + tolerance) * scale) + 2048n;
  const least = BigInt((1 - tolerance) * scale) - 1024n;
  let lower = 0n, upper = 0n;
  const starts = Array(active).fill(0);
  const repeated = [];
  const buffer = new DataView(new ArrayBuffer(8));
  for (const { count, score } of weights) {
    if (!score) continue;
    buffer.setFloat64(0, score);
    const exponent = (buffer.getUint16(0) >> 4) - 1023;
    const margin = count > 1n && !Number.isInteger(score) ? 1n << BigInt(Math.max(0, exponent + 11)) : 0n;
    const mass = max(0n, BigInt(Math.floor(score * scale)) - margin);
    lower += mass;
    upper += BigInt(Math.ceil(score * scale)) + margin;
    if (mass > one) repeated.push({ count, mass });
    else if (mass) {
      const first = Number(count * unit / mass);
      if (first < active) starts[first]++;
    }
  }
  let rows = ceil(lower, unit), singles = 0n;
  for (let i = 1; i < active; i++) {
    const b = BigInt(i);
    if (b * rows >= lower / one + BigInt(weights.length)) break;
    singles += BigInt(starts[i]);
    let forced = singles;
    for (const {count, mass} of repeated) {
      const excess = (b + 1n) * mass - count * unit;
      if (excess > 0n) forced += ceil(excess, (b + 1n) * one - unit);
    }
    rows = max(rows, ceil(forced, b));
  }
  return { minimum: max(rows, upper ? 1n : 0n), maximum: upper / least };
}
