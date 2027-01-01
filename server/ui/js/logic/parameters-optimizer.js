/** @import { ParameterDescriptor, ParameterSample, ParameterFacts, Increment, OptimizerRecord,
 * ParameterRow } from "../../../types/parameters.js" */

/** @typedef {(field: string) => string | number} Operand */

const precision = new Map([[16, "float16"], [17, "bfloat16"], [32, "float32"], [64, "float64"]]);
/** @param {number} dtype */
const epsilon = (dtype) => 2 ** -(dtype === 16 ? 10 : dtype === 17 ? 7 : dtype === 32 ? 23 : 52);
const required = "observed_step group revision shard trainable dtype count size";
const boundary = "optimizer group_id positions_id scale pre_clip";
const moments = "state_step moment_dtype first_rms second_rms bias1 bias2";
const scaled = "scaled_pre_l2 scaled_post_l2 scaled_displacement_rms";
const parameter = new Set([required, boundary, moments, scaled, "applied replay grad_l2 grad_unavailable pre_l2 post_l2",
  "displacement_rms predicted_rms compared changed moment_supported"].join(" ").split(" "));
const increment = new Set([required, boundary, "mb reduction_id decomposed increment_mean increment_rms"].join(" ").split(" "));
const flags = new Set("applied replay grad_unavailable trainable pre_clip moment_supported decomposed".split(" "));
const real = new Set([scaled, "grad_l2 pre_l2 post_l2 displacement_rms predicted_rms first_rms second_rms bias1 bias2 scale increment_rms"].join(" ").split(" "));

/** @param {unknown} valid @returns {asserts valid} */
function check(valid) {
  if (!valid) throw new Error("Unreadable optimizer observation");
}

/** @param {unknown} v @returns {v is number|string} */
const index = (v) => typeof v === "number" && Number.isSafeInteger(v) && v >= 0 || typeof v === "string" &&
  /^[1-9]\d{15,18}$/.test(v) && BigInt(v) > Number.MAX_SAFE_INTEGER && BigInt(v) < 2n ** 63n;

/** @param {number} n */
function ulp(n) {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, n);
  return 2 ** Math.max(-1074, (view.getUint16(0) >> 4) - 1075);
}

/** @param {number} v */
function nearestEven(v) {
  const lower = Math.floor(v);
  return v - lower === 0.5 && lower % 2 === 0 ? lower : Math.round(v);
}

/** @param {number} dtype */
const quantum = (dtype) => 2 ** -(dtype === 16 ? 24 : dtype === 17 ? 133 : dtype === 32 ? 149 : 1074);

/** @param {number} a @param {number} b @param {number} rms @param {ParameterFacts} d */
function scaledSupport(a, b, rms, d) {
  const unit = quantum(d.dtype) * 2 ** 64;
  /** @param {number} n */
  function square(n, count = 1) {
    const v = (n / unit) ** 2 * count;
    if (!Number.isFinite(v) || 4 * ulp(v) >= 0.5) return null;
    check(Math.abs(v - Math.round(v)) <= 4 * ulp(v) && (!n || Math.round(v) !== 0));
    return Math.round(v);
  }
  const left = square(a), right = square(b), delta = square(rms, d.count);
  const changed = d.changed;
  check(changed != null && changed > 0);
  if (delta != null) check(delta >= changed && (changed !== 1 || Number.isInteger(Math.sqrt(delta))));
  if (left == null || right == null) return;
  check(left + right >= changed);
  if (delta == null) return;
  const dot = (left + right - delta) / 2;
  check(Number.isInteger(dot) && BigInt(dot) ** 2n <= BigInt(left) * BigInt(right));
  if (changed === 1) check((left - right - delta) % (2 * Math.sqrt(delta)) === 0);
}

// Preserve the named reader's triangle bounds and storage precision. An
// independently rounded subnormal can explain a distance without proving a ratio.
/** @param {number} a @param {number} b @param {number} rms @param {ParameterFacts} d @param {Operand} [operand] */
function displacement(a, b, rms, d, operand) {
  if (!rms) return check(a === b);
  check(a || b);
  const dtype = d.replay ? 64 : d.dtype;
  const eps = epsilon(dtype);
  /** @param {number} value */
  const close = (value, factor = 1) => Number.isFinite(value) &&
    Math.abs(value - rms) <= Math.max(value, rms) * eps * factor;
  if (d.count === 1) {
    if (operand && Number.isInteger(a) && Number.isInteger(b) &&
        (typeof operand("pre_l2") === "string" || typeof operand("post_l2") === "string")) {
      const left = BigInt(operand("pre_l2")), right = BigInt(operand("post_l2"));
      if (left === right || !left || !right) {
        return check(Number.isInteger(rms) && BigInt(operand("displacement_rms")) === left + right);
      }
      return check(close(Math.abs(Number(left - right))) || close(Number(left + right)));
    }
    return check(a === b || !a || !b ? rms === a + b : close(Math.abs(a - b)) || close(a + b));
  }
  const root = Math.sqrt(d.count), q = quantum(dtype);
  if ((!a || !b) && d.changed === 1) {
    const v = a || b;
    return check(close(v / root, 2) || v / root < q / eps && nearestEven(v / q / root) * q === rms);
  }
  const unit = Math.max(a, b, rms), low = Math.abs(a - b) / unit, high = a / unit + b / unit;
  const distance = rms / unit * root;
  const rounding = eps * (high + distance) + ulp(distance) + ulp(high);
  const gap = Math.max(low - distance, distance - high);
  /** @param {number} v */
  const spacing = (v) => v && (v % q === 0 ? q : ulp(v)) / unit;
  check(gap <= rounding + (spacing(a) + spacing(b) + spacing(rms) * root) / 2);
}

/** @param {ParameterFacts} d @param {Operand} operand @param {ParameterSample["calculated"]} calculated */
function measurements(d, operand, calculated) {
  const adjusted = scaled.split(" ").some((key) => Object.hasOwn(d, key));
  if (d.displacement_rms == null && !adjusted) return null;
  let { pre_l2: before, post_l2: after, displacement_rms: rms } = d;
  check(d.applied && before != null);
  const floor = quantum(d.dtype) / epsilon(d.dtype);
  const rounded = d.count > 1 && rms !== 0 && (before > 0 && before < floor || rms == null || rms < floor);
  if (adjusted) {
    const { scaled_pre_l2: a, scaled_post_l2: b, scaled_displacement_rms: delta } = d;
    check(rounded && d.replay && a != null && b != null && delta != null &&
      a * 2 ** -64 === before && b * 2 ** -64 === after && (delta * 2 ** -64 || undefined) === rms);
    scaledSupport(a, b, delta, d);
    before = a;
    after = b;
    rms = delta;
  }
  check(rms != null && (d.changed == null || Boolean(d.changed) === Boolean(rms)));
  if (after != null) displacement(before, after, rms, d, adjusted ? undefined : operand);
  if (!before || rounded && !adjusted) return null;
  if (calculated !== undefined) {
    const value = calculated?.ratio;
    return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
  }
  const product = rms * Math.sqrt(d.count);
  const ratio = Number.isFinite(product) && rms >= 2 ** -1022 ? product / before : rms / before * Math.sqrt(d.count);
  return Number.isFinite(ratio) && (ratio || !rms) ? ratio : null;
}

/** @param {unknown} a @param {unknown} b */
function equalOperands(a, b) {
  if (typeof a !== "string" && typeof b !== "string") return a === b;
  return (typeof a === "string" || typeof a === "number" && Number.isInteger(a)) &&
    (typeof b === "string" || typeof b === "number" && Number.isInteger(b)) && BigInt(a) === BigInt(b);
}

/** @param {ParameterDescriptor} item @param {ParameterSample} sample @param {ParameterRow} row
 * @returns {OptimizerRecord} */
export function optimizerRecord(item, sample, row) {
  check(item.dimensions == null && item.units == null && item.cadence == null && item.reduction == null && item.population == null);
  check(item.kind === "calls" && item.version === 1 && row.entity && ["parameter", "increment"].includes(item.name ?? "") &&
    !sample.projection_omitted && sample.metadata == null && sample.ordinal != null && /^(0|[1-9]\d*)$/.test(sample.ordinal) &&
    Array.isArray(sample.value) && sample.value.length >= 2 && sample.value.length <= 32);
  const [head, ...tail] = sample.value;
  check(head && typeof head === "object" && !Array.isArray(head));
  const aliases = tail.map((entry) => {
    check(entry && typeof entry === "object" && !Array.isArray(entry) && Object.keys(entry).length === 1 && index(entry.alias_id));
    return entry.alias_id;
  }).sort((a, b) => Number(BigInt(a) - BigInt(b)));
  check(new Set(aliases).size === aliases.length);
  const isIncrement = item.name === "increment";
  const allowed = isIncrement ? increment : parameter;
  const numeric = { ...head };
  for (const [key, raw] of Object.entries(head)) {
    // Wide integral operands use the same lossless decimal transport as IDs.
    if (typeof raw === "string" && (real.has(key) && index(raw) ||
        key === "increment_mean" && (index(raw.replace(/^-/, "")) || raw === "-9223372036854775808"))) {
      numeric[key] = Number(raw);
    }
    const v = numeric[key];
    check(allowed.has(key) && (flags.has(key) ? typeof v === "boolean" : key === "increment_mean" ? Number.isFinite(v) :
      real.has(key) ? typeof v === "number" && Number.isFinite(v) && v >= 0 : index(v)));
  }
  check(required.split(" ").every((key) => Object.hasOwn(head, key)));
  /** @type {Operand} */
  const operand = (field) => /** @type {number|string} */ (head[field]);
  const d = /** @type {ParameterFacts|Increment} */ (numeric);
  if ("pre_l2" in d && d.pre_l2 != null && d.pre_l2 === d.post_l2 &&
      (d.displacement_rms === 0 || d.changed === 0)) {
    check(equalOperands(head.pre_l2, head.post_l2));
  }
  const dtype = precision.get(d.dtype);
  check(dtype && d.count > 0 && d.count <= 4096 && BigInt(d.count) <= BigInt(d.size) &&
    (d.count === d.size || d.positions_id != null));
  row.step = row.target.sample.step = String(d.observed_step);
  row.support = JSON.stringify([item.id, aliases, d.optimizer, d.group_id, d.revision, d.shard,
    d.trainable, d.dtype, d.count, d.size, d.positions_id, head.scale, d.pre_clip, head.mb, head.reduction_id,
    head.replay === true, head.moment_dtype]);
  row.details.push(["Trainable", d.trainable ? "Yes" : "No"], ["Precision", dtype],
    ["Rank positions", d.count + " / " + d.size], ["Aliases", aliases.join(", ")],
    ["Shard", d.shard], ["Revision", d.revision], ["Accumulation group", d.group]);
  if (d.positions_id != null) row.details.push(["Position set", d.positions_id]);
  if (d.optimizer != null && d.group_id != null) row.details.push(["Optimizer", d.optimizer], ["Parameter group", d.group_id]);
  row.context = ["Optimizer " + (d.optimizer ?? "unknown"), "Group " + (d.group_id ?? "unknown"),
    "Rev " + d.revision, "Shard " + d.shard, d.trainable ? "Trainable" : "Frozen", dtype, d.count + "/" + d.size,
    isIncrement ? "Microbatch " + head.mb + " · Reduction " + head.reduction_id : head.replay ? "Replay" : "Supplied",
    "Aliases " + aliases.join(", "), d.positions_id != null && "Positions " + d.positions_id,
    d.scale != null && (d.pre_clip ? "Pre-clip" : "Observed") + " scale " + head.scale,
    typeof head.moment_dtype === "number" && "Moments " + precision.get(head.moment_dtype)].filter(Boolean).join(" · ");
  row.status = d.count === d.size ? "available" : "sampled";
  if (isIncrement) {
    check(Object.keys(head).length === increment.size && "mb" in d && d.mb !== 0 &&
      d.trainable && d.pre_clip && d.decomposed && d.scale > 0);
    const mean = Math.abs(d.increment_mean), rms = d.increment_rms;
    check(d.count > 1 && mean <= rms || Math.abs(mean - rms) <= Math.max(mean, rms) * epsilon(d.dtype));
    row.label = "Microbatch " + d.mb;
    row.details.push(["Pre-clip scale", operand("scale")], ["Reduction", d.reduction_id]);
    row.values.push({ label: "Increment mean", value: operand("increment_mean"), unit: "mean" },
      { label: "Increment RMS", value: operand("increment_rms"), unit: "RMS" });
  } else {
    showParameter(row, d, operand, sample.calculated);
    row.values.push({ label: "Trainable", value: Number(d.trainable), unit: "1 yes · 0 no" });
  }
  return { row, aliases, group: d.group, applied: "applied" in d ? d.applied : undefined, identity: JSON.stringify([row.rank, row.attempt, row.step, d.group, d.shard, head.mb]),
    matches: JSON.stringify([row.entity, aliases, Object.keys(head).sort().map((k) => [k, head[k]])]) };
}

/** @param {ParameterRow} row @param {ParameterFacts} d @param {Operand} operand @param {ParameterSample["calculated"]} calculated */
function showParameter(row, d, operand, calculated) {
  row.label = d.replay ? "Optimizer replay" : "Supplied optimizer";
  if (d.optimizer != null || d.group_id != null || d.applied != null || d.predicted_rms != null) {
    check(d.optimizer != null && d.group_id != null);
  }
  row.details.push(["Applied", d.applied == null ? "Unknown" : d.applied ? "Yes" : "No"]);
  if (d.pre_l2 != null) row.values.push({ label: "Pre-update weight", value: operand("pre_l2"), unit: "L2" });
  if (d.post_l2 != null) row.values.push({ label: "Post-update weight", value: operand("post_l2"), unit: "L2" });
  if (d.compared != null || d.changed != null) {
    check(d.compared === d.count && d.changed != null && d.changed <= d.count);
    check(d.changed ? d.pre_l2 !== 0 || d.post_l2 !== 0 : d.pre_l2 == null || d.post_l2 == null || d.pre_l2 === d.post_l2);
    row.details.push(["Compared positions", d.compared], ["Changed positions", d.changed]);
  }
  if (d.grad_l2 != null || d.grad_unavailable != null || d.pre_clip != null || d.scale != null) {
    check(d.scale != null && d.scale > 0 && d.pre_clip != null && (d.grad_l2 != null) !== Boolean(d.grad_unavailable));
    row.details.push(["Gradient scale", operand("scale")]);
    if (d.grad_l2 != null) row.values.push({ label: d.pre_clip ? "Pre-clip gradient" : "Observed gradient", value: operand("grad_l2"), unit: "L2" });
    else {
      row.details.push(["Gradient", "Unavailable"]);
      (row.refusals ??= []).push({ label: d.pre_clip ? "Pre-clip gradient" : "Observed gradient", unit: "L2", reason: "Unavailable" });
    }
  }
  if (moments.split(" ").some((key) => Object.hasOwn(d, key))) {
    const dtype = precision.get(d.moment_dtype ?? 0);
    check(d.moment_supported !== false && d.optimizer != null && d.state_step != null && d.state_step !== 0 &&
      dtype && d.first_rms != null && d.second_rms != null &&
      d.bias1 != null && d.bias1 > 0 && d.bias1 <= 1 && d.bias2 != null && d.bias2 > 0 && d.bias2 <= 1);
    row.details.push(["Moments", "Observed"], ["State step", d.state_step], ["Moment precision", dtype],
      ["First bias correction", d.bias1], ["Second bias correction", d.bias2]);
    row.values.push({ label: "First moment", value: operand("first_rms"), unit: "RMS" },
      { label: "Second moment", value: operand("second_rms"), unit: "RMS" });
  } else {
    const reason = d.moment_supported === false ? "Unsupported" : "Unavailable";
    row.details.push(["Moments", reason]);
    if (d.moment_supported != null) for (const label of ["First moment", "Second moment"]) {
      (row.refusals ??= []).push({ label, unit: "RMS", reason });
    }
  }
  const ratio = measurements(d, operand, calculated);
  if (d.displacement_rms != null) row.values.push({ label: "Measured displacement", value: operand("displacement_rms"), unit: "RMS" });
  if (d.predicted_rms != null) row.values.push({ label: "Estimated update", value: operand("predicted_rms"), unit: "RMS" });
  if (ratio != null) row.values.push({ label: "Measured ratio", value: ratio, unit: "×" });
  else if (d.displacement_rms != null || d.scaled_displacement_rms != null) {
    const reason = d.pre_l2 ? "Outside supported precision" : "Zero reference";
    row.details.push(["Ratio", reason]);
    (row.refusals ??= []).push({ label: "Measured ratio", unit: "×", reason });
  }
  if (d.displacement_rms == null && (d.applied != null || d.predicted_rms != null)) {
    const reason = d.scaled_displacement_rms != null ? "Below representable RMS" :
      d.applied == null ? "Application unknown" : d.applied ? "Not measured" : "Not applied";
    row.details.push(["Displacement", reason]);
    (row.refusals ??= []).push({ label: "Measured displacement", unit: "RMS", reason });
    if (d.scaled_displacement_rms == null) row.refusals.push({ label: "Measured ratio", unit: "×", reason });
  }
}

/** @param {OptimizerRecord[]} records */
export function distinct(records) {
  /** @type {Map<string, OptimizerRecord>} */
  const owners = new Map();
  const removed = new Set();
  const conflicts = new Set();
  for (const record of records) {
    for (const alias of [record.row.entity, ...record.aliases.map((id) => [id])]) {
      const key = JSON.stringify([record.identity, alias]);
      const owner = owners.get(key);
      if (!owner) owners.set(key, record);
      else {
        removed.add(record);
        if (owner.matches !== record.matches) {
          removed.add(owner);
          conflicts.add(owner);
          conflicts.add(record);
        }
      }
    }
  }
  const kept = records.filter((r) => !removed.has(r));
  // Group is an accumulation instance, normally different on every step.
  // Parallel groups on one step must not become two points on a single trace.
  const steps = new Set(), shared = new Set();
  for (const { row } of kept) {
    const at = row.support + "/" + row.step;
    if (steps.has(at)) shared.add(at);
    steps.add(at);
  }
  for (const { row, group } of kept) if (shared.has(row.support + "/" + row.step)) {
    row.support += "/" + group;
    row.context += " · Accumulation group " + group;
  }
  return { kept, conflicts: records.filter((r) => conflicts.has(r)) };
}
