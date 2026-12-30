/** @import { SamplePage } from "../../../types/measurements" */
/** @import { DeviceReading, DeviceMetric, DeviceGroup, DeviceSnapshot } from "../../../types/devices" */
/** @import { LocalReport } from "../../../types/local" */
/** @typedef {{rank:number, attempt:string, step:string, data:DeviceSnapshot}} Flush */

import { quotient } from "./local-json.js";

/** @type {DeviceMetric[]} */
export const deviceMetrics = [];
/** @param {DeviceGroup} group @param {string} unit @param {Record<string,string>} fields */
function metrics(group, unit, fields) {
  for (const [key, label] of Object.entries(fields)) deviceMetrics.push({ key, label, unit, group });
}
metrics("allocator", "GiB", { allocated: "Allocated", reserved: "Reserved", peak_allocated: "Peak allocated",
  total: "Device capacity", slack: "Reserved slack", inactive_split_bytes: "Native inactive split" });
metrics("allocator", "%", { allocated_pct: "Allocated / capacity", reserved_pct: "Reserved / capacity",
  split_pct: "Inactive split / reserved" });
metrics("allocator", "count", { alloc_retries: "Allocation retries", ooms: "Out of memory" });

/** @param {unknown} value @returns {bigint | null} */
function integer(value) {
  if (typeof value === "number" && Number.isSafeInteger(value) && value >= 0) return BigInt(value);
  if (typeof value === "string" && /^(0|[1-9]\d{0,19})$/.test(value) && BigInt(value) < 2n ** 64n) return BigInt(value);
  return null;
}
/** @param {bigint|null} n */
const gib = (n) => n === null ? null : Number(n) / 2 ** 30;
/** @param {bigint|null} n @param {bigint|null} base */
const share = (n, base) => n === null || !base ? null : quotient(n, base) * 100;
/** @param {unknown} n */
const time = (n) => typeof n === "number" && n > 0 && n < 2 ** 63 ? n : null;

/** @param {Flush} flush @param {DeviceGroup} group @param {string|null} device @param {number|null} observed
 * @param {{status?:string,unavailable?:Record<string,string>}} input @returns {DeviceReading} */
function reading({ rank, attempt, step, data }, group, device, observed, input) {
  const ts = time(data.step_ts);
  const age = observed && ts ? ts - observed : null;
  /** @type {Record<string, string>} */
  const gaps = {};
  for (const [name, reason] of Object.entries(input.unavailable ?? {})) {
    if (fieldNames.has(name)) gaps[name] = failures.has(reason) ? reason : "unavailable";
  }
  return { rank, attempt, step, device, group, source: group === "allocator" ? "cuda" : "nvml",
    scope: group === "allocator" ? "process" : "shared", observed, age, stale: age !== null && age >= 2,
    values: {}, reasons: gaps, status: input.status == null ? null : failures.has(input.status) ? input.status : "unavailable",
    flags: null, xid: null, backend: null, start: null };
}

/** @param {Flush} flush @param {NonNullable<DeviceSnapshot["cuda"]>} cuda */
function allocator(flush, cuda) {
  const row = reading(flush, "allocator", Number.isSafeInteger(cuda.device) ? String(cuda.device) : null, null, cuda);
  row.backend = cuda.backend === "native" || cuda.backend === "cudaMallocAsync" ? cuda.backend : null;
  if (row.status) return row;
  const allocated = integer(cuda.allocated), reserved = integer(cuda.reserved), total = integer(cuda.total);
  const raw = integer(cuda.inactive_split_bytes);
  const split = row.backend === "native" && raw !== null && reserved !== null && raw <= reserved ? raw : null;
  const slack = reserved !== null && allocated !== null && reserved >= allocated ? reserved - allocated : null;
  row.values = { allocated: gib(allocated), reserved: gib(reserved), peak_allocated: gib(integer(cuda.peak_allocated)),
    total: gib(total), slack: gib(slack), inactive_split_bytes: gib(split), allocated_pct: share(allocated, total),
    reserved_pct: share(reserved, total), split_pct: share(split, reserved),
    ooms: count(cuda.ooms), alloc_retries: count(cuda.alloc_retries) };
  if (row.backend !== "native") row.reasons.split_pct = row.reasons.inactive_split_bytes = "unsupported";
  return row;
}

/** @param {unknown} n */
function count(n) {
  const value = integer(n);
  return value !== null && value <= Number.MAX_SAFE_INTEGER ? Number(value) : null;
}

const failures = new Set(["unsupported", "denied", "timeout", "driver_error", "stale", "pending", "unavailable",
  "inapplicable", "invalid", "unsupported_version", "read_error"]);

/** @param {unknown} v @returns {v is Record<string,unknown>} */
function object(v) {
  return !!v && typeof v === "object" && !Array.isArray(v);
}

/** @param {unknown} value @returns {value is DeviceSnapshot} */
function snapshot(value) {
  if (!object(value)) return false;
  for (const section of [value.cuda, value.nvml, value.activity, object(value.activity) ? value.activity.counters : undefined]) {
    if (section === undefined) continue;
    if (!object(section) || section.unavailable !== undefined && !object(section.unavailable)) return false;
  }
  return value.cuda !== undefined || value.nvml !== undefined || value.activity !== undefined;
}

/** @param {SamplePage[]} pages @param {boolean} complete */
export function deviceReadings(pages, complete) {
  /** @type {Flush[]} */
  const flushes = [];
  for (const page of pages) {
    const { descriptor: d } = page;
    if (page.generation !== pages[0].generation || d.family !== "system" || d.name !== "device_snapshot" ||
        d.version !== 1 || d.kind !== "summary" || d.attachment !== "training" || d.source !== "record" ||
        d.rank !== page.rank || d.id !== page.id || page.resolution !== "exact" || page.history !== "resolved" ||
        !Number.isInteger(d.rank) || d.rank < 0 || d.rank >= 100000 || integer(d.attempt) === null ||
        d.status !== "available" || d.reader !== "record") return [];
    if (page.thinned || page.missing_ranges.length || page.missing_omitted || page.projection_omitted ||
        page.omitted === null || Number(page.omitted) || !page.complete && !page.next_page_token) complete = false;
    for (const item of page.items) {
      if (item.seq != null || item.displaced || item.attempt !== d.attempt || integer(item.step) === null ||
          item.status !== "available" || !snapshot(item.value)) {
        complete = false;
        continue;
      }
      flushes.push({ rank: d.rank, step: item.step, attempt: item.attempt, data: item.value });
    }
  }
  flushes.sort((a, b) => Number(BigInt(a.step) - BigInt(b.step)) || a.rank - b.rank);
  /** @type {DeviceReading[]} */
  const rows = [];
  /** @type {Poll[]} */
  const polls = [];
  /** @type {[DeviceReading, number][]} */
  const healthReads = [];
  /** @type {[DeviceReading, number|null][]} */
  const markers = [];
  const seen = new Set();
  for (const flush of flushes) {
    const { cuda, nvml } = flush.data;
    if (cuda) rows.push(allocator(flush, cuda));
    if (nvml) {
      const row = health(flush, nvml);
      rows.push(row);
      healthReads.push([row, row.observed ?? time(flush.data.step_ts) ?? Infinity]);
    }
    if (flush.data.activity) {
      const sample = flush.data.activity;
      if (sample.order) {
        const key = JSON.stringify([flush.rank, flush.attempt, sample]);
        if (seen.has(key)) continue;
        seen.add(key);
      }
      const activity = reading(flush, "activity", deviceAlias(sample.device), time(sample.observed_at), sample);
      rows.push(activity);
      if (sample.status !== "no_sample" && sample.status !== "pending") {
        polls.push(poll(flush, sample, rows, complete, activity));
      } else {
        activity.status = sample.status;
        markers.push([activity, time(flush.data.step_ts)]);
      }
    }
  }
  const histories = writerOrder(polls);
  const ordered = Array.from(histories.values()).flat();
  if (complete) intervals(ordered);
  markWaits(histories, markers, complete);
  const dated = healthReads.sort((a, b) => a[1] - b[1]).map(([row]) => row);
  for (const p of ordered) dated.push(p.activity, p.row);
  /** @type {Map<string,DeviceReading>} */
  const latest = new Map();
  for (const row of dated) {
    const key = [row.rank, row.attempt, row.group, row.device].join("/");
    const prior = latest.get(key);
    if (prior && (row.status && row.status !== "pending" && row.status !== "no_sample" ||
        Object.entries(row.reasons).some(([field, reason]) => failures.has(reason) && prior.values[field] != null))) {
      prior.stale = true;
    }
    if (row.observed !== null) latest.set(key, row);
  }
  for (const row of rows) {
    const observed = Object.values(row.values).some((n) => n != null);
    const cause = Object.values(row.reasons).find((reason) => failures.has(reason));
    if (!observed) row.status ??= cause ?? row.reasons.energy_j ?? "unavailable";
    else if (cause || !complete) row.status ??= "partial";
  }
  return rows;
}

/** @param {DeviceReading} row */
const writerKey = (row) => row.rank + "/" + row.attempt;

/** @param {Map<string,Poll[]>} histories @param {[DeviceReading,number|null][]} markers @param {boolean} complete */
function markWaits(histories, markers, complete) {
  for (const history of histories.values()) {
    for (const [index, { activity }] of history.entries()) {
      const earlier = history[index - 1]?.activity;
      if (activity.status === "no_sample" && earlier && activity.device === earlier.device &&
          terminal(earlier)) activity.status = earlier.status;
    }
  }
  for (const [marker, at] of markers) {
    const history = histories.get(writerKey(marker));
    const prior = at && history?.findLast((p) => p.at > 0 && p.at <= at);
    if (!prior) {
      if (complete && (!history || at && history.every((p) => p.at > at))) marker.status = "pending";
      continue;
    }
    if (marker.status === "no_sample" && terminal(prior.activity)) marker.status = prior.activity.status;
    for (const row of [prior.activity, prior.row]) {
      if (row.observed !== null && at - row.observed >= 2) row.stale = true;
    }
  }
}

metrics("health", "°C", { temperature_c: "Temperature" });
metrics("health", "W", { power_w: "Power", power_limit_w: "Power limit", headroom_w: "Headroom" });
metrics("health", "%", { power_pct: "Power / limit" });
metrics("health", "MHz", { sm_clock_mhz: "SM clock" });
metrics("health", "count", { ecc_corrected: "Corrected ECC", ecc_uncorrected: "Uncorrected ECC",
  throttle_count: "Active throttle flags", xid_count: "Xid events" });

/** @param {unknown} n */
const power = (n) => typeof n === "number" && Number.isFinite(n) && n >= 0 ? n : null;
/** @param {Flush} flush @param {NonNullable<DeviceSnapshot["nvml"]>} nvml */
function health(flush, nvml) {
  const row = reading(flush, "health", null, time(nvml.read_at), nvml);
  if (row.reasons.xid) row.reasons.xid_count = row.reasons.xid;
  if (row.reasons.throttle) row.reasons.throttle_count = row.reasons.throttle;
  const watts = power(nvml.power_w), limit = power(nvml.power_limit_w);
  const pct = limit && watts !== null ? watts / limit * 100 : null;
  if (Array.isArray(nvml.xid) && !row.reasons.xid && nvml.xid.every((n) => integer(n) !== null)) row.xid = nvml.xid.map(String);
  if (Array.isArray(nvml.throttle) && !row.reasons.throttle && nvml.throttle.every((n) => typeof n === "string" &&
    /^(?:applications_clocks|sw_power_cap|hw_slowdown|sync_boost|sw_thermal|hw_thermal|hw_power_brake|display_clocks|0x[0-9a-f]{1,16})$/.test(n))) {
    row.flags = nvml.throttle;
  }
  row.values = {
    temperature_c: Number.isFinite(nvml.temperature_c) ? nvml.temperature_c ?? null : null,
    sm_clock_mhz: count(nvml.sm_clock_mhz), power_w: watts, power_limit_w: limit,
    power_pct: Number.isFinite(pct) ? pct : null, headroom_w: limit && watts !== null ? limit - watts : null,
    ecc_corrected: count(nvml.ecc_corrected), ecc_uncorrected: count(nvml.ecc_uncorrected),
    throttle_count: row.flags?.length ?? null, xid_count: row.xid?.length ?? null,
  };
  if (row.status) {
    if (Object.values(row.values).some((n) => n != null)) {
      row.reasons.worker = row.status;
      row.status = "partial";
    } else row.values = {};
  }
  return row;
}

/** @param {LocalReport} report */
export function memoryPeers(report) {
  const included = new Set(report.scope);
  const peers = (report.coverage.memory_inputs ?? []).filter(({ rank }) => included.has(rank)).map((row) => ({
    rank: row.rank, attempt: row.attempt, step: row.step,
    peak: row.state === "checked" ? gib(integer(row.peak_allocated)) : null, reason: row.reason,
  }));
  return peers.filter(({ peak }) => peak != null).length >= 2 ? peers : [];
}

metrics("activity", "%", { gpu_busy_pct: "GPU busy", memory_activity_pct: "Memory activity" });
metrics("counters", "MHz", { memory_clock_mhz: "Memory clock" });
metrics("counters", "J", { energy_j: "Interval energy" });
const reasons = /** @type {const} */ (["sw_power_cap", "sync_boost", "sw_thermal", "hw_thermal", "hw_power_brake"]);
metrics("counters", "ms", { sw_power_cap_ms: "Software power cap", sync_boost_ms: "Sync boost",
  sw_thermal_ms: "Software thermal", hw_thermal_ms: "Hardware thermal", hw_power_brake_ms: "Hardware power brake" });

const fieldNames = new Set([...deviceMetrics.map((m) => m.key), "xid", "throttle", "energy_mj", "throttle_ns",
  "coordination", ...reasons.map((r) => "throttle_ns." + r)]);

/** @param {unknown} value */
function positive(value) {
  const n = integer(value);
  return n && n < 2n ** 63n ? n : null;
}

/** @param {unknown} value */
function total(value) {
  const n = integer(value);
  return n !== null && n < 2n ** 64n - 1n ? n : null;
}

/** @param {DeviceReading} row */
const terminal = (row) => row.status === "denied" || row.status === "unsupported";
/** @param {unknown} alias */
const deviceAlias = (alias) => typeof alias === "string" && /^[a-f0-9]{24}$/.test(alias) ? alias : null;

/** @param {Flush} flush @param {NonNullable<DeviceSnapshot["activity"]>} sample
 * @param {DeviceReading[]} rows @param {boolean} complete @param {DeviceReading} activity */
function poll(flush, sample, rows, complete, activity) {
  const { device, observed } = activity;
  const order = positive(sample.order);
  const valid = device && observed && order && positive(flush.attempt) && !activity.status;
  if (!valid) activity.status ??= "unavailable";
  for (const key of /** @type {const} */ (["gpu_busy_pct", "memory_activity_pct"])) {
    const value = count(sample[key]);
    activity.values[key] = valid && !activity.reasons[key] && value !== null && value <= 100 ? value : null;
  }
  const { gpu_busy_pct: busy, memory_activity_pct: memory } = activity.reasons;
  if (busy && busy === memory) activity.status = busy;
  else if (valid && !busy && !memory && sample.gpu_busy_pct == null && sample.memory_activity_pct == null) {
    activity.status = "no_sample";
    activity.observed = activity.age = null;
    activity.stale = false;
  }
  const c = sample.counters;
  const measured = time(c?.observed_at);
  const row = reading(flush, "counters", device, measured, c ?? { status: "unavailable" });
  rows.push(row);
  if (!valid) row.status ??= "unavailable";
  row.values.memory_clock_mhz = valid && !row.status && measured && !row.reasons.memory_clock_mhz ? count(c?.memory_clock_mhz) : null;
  row.values.energy_j = null;
  row.reasons.energy_j = row.reasons.energy_mj ?? row.status ?? (complete ? "no_interval" : "partial");
  /** @type {Map<string, [bigint, bigint]>} */
  const durations = new Map();
  for (const key of reasons) {
    const reason = row.reasons["throttle_ns." + key] ?? row.reasons.throttle_ns;
    row.values[key + "_ms"] = null;
    row.reasons[key + "_ms"] = reason ?? row.status ?? (complete ? "no_interval" : "partial");
    const stamp = positive(c?.throttle_at_us?.[key]);
    const ns = total(c?.throttle_ns?.[key]);
    const age = measured && stamp ? measured - Number(stamp) / 1e6 : null;
    if (!reason && stamp && ns !== null && age !== null && age >= 0 && age <= 2) durations.set(key, [stamp, ns]);
  }
  const id = positive(c?.poll_id);
  const lifetime = id && measured && !row.status ? positive(c?.lifetime) : null;
  return { activity, row, device, order, id, lifetime, disputed: false, valid: Boolean(valid),
    at: (lifetime ? measured : observed) ?? 0,
    energy: row.reasons.energy_mj ? null : total(c?.energy_mj), durations };
}

/** @typedef {NonNullable<ReturnType<typeof poll>>} Poll */

/** @param {Poll} before @param {Poll} after */
function interval(before, after) {
  const { row } = after;
  if (!before.id || !after.id || !before.lifetime || before.lifetime !== after.lifetime ||
      before.device !== after.device || before.row.rank !== row.rank || before.row.attempt !== row.attempt ||
      !before.order || !after.order || before.order >= after.order || after.id !== before.id + 1n ||
      after.at <= before.at || after.at - before.at > 2) return;
  if (before.energy !== null && after.energy !== null && after.energy >= before.energy) {
    row.values.energy_j = quotient(after.energy - before.energy, 1000n);
    delete row.reasons.energy_j;
    row.start = before.at;
  }
  for (const [key, [stamp, ns]] of after.durations) {
    const prior = before.durations.get(key);
    if (!prior || stamp <= prior[0] || stamp - prior[0] > 2000000n || ns < prior[1]) continue;
    row.values[key + "_ms"] = quotient(ns - prior[1], 1000000n);
    delete row.reasons[key + "_ms"];
    row.start = before.at;
  }
}

/** @param {Poll} first @param {Poll} copy */
function agree(first, copy) {
  if (first.order !== copy.order || first.id !== copy.id || first.lifetime !== copy.lifetime ||
      first.device !== copy.device || !copy.valid) {
    first.lifetime = null;
    first.row.status = "conflict";
    return;
  }
  if (first.energy !== copy.energy) {
    first.energy = null;
    first.row.reasons.energy_j = "conflict";
  }
  for (const [key, [stamp, value]] of first.durations) {
    const other = copy.durations.get(key);
    if (!other || stamp !== other[0] || value !== other[1]) {
      first.durations.delete(key);
      first.row.reasons[key + "_ms"] = "conflict";
    }
  }
}

// Steps resolve attempt boundaries. Only the writer ordinal orders polls within an attempt.
/** @param {Poll[]} polls */
function writerOrder(polls) {
  /** @type {Map<string, Poll[]>} */
  const histories = new Map();
  for (const p of polls) {
    const key = writerKey(p.row);
    const history = histories.get(key) ?? [];
    history.push(p);
    histories.set(key, history);
  }
  for (const history of histories.values()) {
    history.sort((a, b) => Number((a.order ?? 0n) - (b.order ?? 0n)));
    const missingOrder = history.some((p) => !p.order);
    let disputedThrough = 0;
    for (let i = 0; i < history.length;) {
      const first = history[i];
      let end = i + 1;
      while (end < history.length && history[end].order === first.order) end++;
      const copies = history.slice(i, end);
      const disputed = copies.length > 1 && copies.some((p) => !p.valid || p.at !== first.at);
      const prior = history[i - 1];
      for (const p of copies) {
        if (disputed) {
          if (prior && prior.at === p.at) agree(prior, p);
          p.disputed = true;
          p.row.status ??= "conflict";
          disputedThrough = Math.max(disputedThrough, p.at);
        }
        // A disputed time can block recovery, never establish a baseline or renew a lease.
        if (missingOrder || p.at <= disputedThrough) p.lifetime = null;
      }
      i = end;
    }
  }
  return histories;
}

/** @param {Poll[]} polls */
function intervals(polls) {
  /** @type {Map<number, {attempt:string, order:bigint, id:bigint, last:Poll}>} */
  const writers = new Map();
  /** @type {Map<string,Poll>} */
  const owners = new Map();
  /** @type {[Poll,Poll][]} */
  const edges = [];
  // Merge observers by time, preserving each writer's order through a clock reset.
  /** @type {Map<number,number>} */
  const clocks = new Map();
  const ordered = polls.map((p) => {
    const clock = Math.max(p.disputed ? 0 : p.at, clocks.get(p.row.rank) ?? 0);
    clocks.set(p.row.rank, clock);
    return { clock, p };
  }).sort((a, b) => a.clock - b.clock || a.p.row.rank - b.p.row.rank);
  for (const { p } of ordered) {
    const { rank, attempt } = p.row;
    const writer = writers.get(rank);
    const prior = writer?.last;
    if (!p.valid || !p.device || !p.order) {
      if (writer) writer.last = p;
      continue;
    }
    const same = writer?.attempt === attempt;
    const order = same ? writer.order : 0n;
    const id = same ? writer.id : 0n;
    const advances = p.order > order && (!p.id || p.id > id);
    const latest = { attempt, order: p.order > order ? p.order : order, id: p.id && p.id > id ? p.id : id, last: p };
    writers.set(rank, latest);
    if (p.disputed) continue;
    if (same && prior && !prior.disputed &&
        (prior.at === p.at || prior.order === p.order && (!prior.lifetime || !p.lifetime))) {
      agree(prior, p);
      latest.last = prior;
      p.row.status = "conflict";
      continue;
    }
    const owner = owners.get(p.device);
    if (!advances || owner?.row.rank === rank && owner.row.attempt === attempt && owner.at >= p.at) {
      p.row.status = "invalid_order";
      p.lifetime = null;
      continue;
    }
    if (owner && owner.row.rank !== rank && (!p.lifetime || p.at - owner.at <= 2)) {
      p.row.reasons.energy_j = "other_observer";
      continue;
    }
    if (owner && owner === prior) edges.push([owner, p]);
    owners.set(p.device, p);
  }
  // A conflicting copy can invalidate either edge adjacent to its endpoint.
  for (const [before, after] of edges) interval(before, after);
}
