/** @import { HostSample, HostScope } from "../../../types/host.js" */
/** @import { Fields } from "../../../types/training.js" */
import { count, requireFact } from "./training-inputs.js";

/** @param {unknown} v */
function integer(v) {
  requireFact(count(v));
  return String(v);
}

/** @param {unknown} value */
function rate(value) {
  if (typeof value === "string") {
    requireFact(count(value) && BigInt(value) > BigInt(Number.MAX_SAFE_INTEGER));
    return value;
  }
  requireFact(typeof value === "number" && value >= 0 && value < 2 ** 63);
  return value;
}

/** @param {unknown} value */
function reason(value) {
  requireFact(typeof value === "string" && ["baseline","reset","replaced","unavailable","unsupported",
    "denied","invalid","late","stalled","limit"].includes(value));
  return value;
}

/** Preserve the sampler's individual field refusals. No rate, delta or
 * shared total can be inferred from separate snapshots.
 * @param {HostScope} scope @param {unknown} name @param {Fields} fields @param {Map<string,string>} aliases
 * @returns {HostSample} */
export function hostSample(scope, name, fields, aliases) {
  const { host_id, origin, observed_ns, dropped, ...f } = fields;
  requireFact(name === "host_cpu" || name === "process" || name === "device_io" || name === "filesystem");
  requireFact(origin === "linux" || origin === "supplied");
  const owner = [scope.rank, scope.attempt, origin, integer(host_id)];
  /** @param {string} kind @param {unknown} id */
  function alias(kind, id) {
    const n = integer(id);
    requireFact(n !== "0");
    const key = [...owner,kind,n].join("/");
    const prior = aliases.get(key);
    if (prior) return prior;
    const next = String(aliases.size + 1);
    aliases.set(key, next);
    return next;
  }
  /** @type {HostSample} */
  const s = { ...scope, name, origin, host: alias("host", host_id), observed_ns: integer(observed_ns), dropped: "0" };
  if (dropped !== undefined) {
    s.dropped = integer(dropped);
    requireFact(s.dropped !== "0");
  }
  const size = Object.keys(f).length;
  if (name === "filesystem") {
    s.mount_slot = integer(f.mount_slot);
    requireFact(Number(s.mount_slot) >= 1 && Number(s.mount_slot) <= 4);
    if (f.remote !== undefined) {
      requireFact(typeof f.remote === "boolean");
      s.remote = f.remote;
    }
    const base = f.remote === undefined ? 1 : 2;
    if (f.reason !== undefined) {
      requireFact(size === base + 1);
      s.reason = reason(f.reason);
      return s;
    }
    requireFact(size === base + 4);
    s.mount = alias("mount", f.mount_id);
    if (f.free_bytes !== undefined) s.free_bytes = integer(f.free_bytes);
    else s.free_reason = reason(f.free_reason);
    if (f.available_bytes !== undefined) s.available_bytes = integer(f.available_bytes);
    else s.available_reason = reason(f.available_reason);
    if (s.free_bytes && s.available_bytes) requireFact(BigInt(s.available_bytes) <= BigInt(s.free_bytes));
    if (f.device_id !== undefined) {
      requireFact(s.remote === false);
      s.device = alias("device", f.device_id);
    } else s.device_reason = reason(f.device_reason);
    return s;
  }
  if (f.reason !== undefined) {
    s.reason = reason(f.reason);
    if (name === "device_io" && f.device_id !== undefined) s.device = alias("device", f.device_id);
    requireFact(size === (s.device ? 2 : 1));
    return s;
  }
  const timed = f.elapsed_ns !== undefined;
  if (timed) {
    s.elapsed_ns = integer(f.elapsed_ns);
    const elapsed = BigInt(s.elapsed_ns);
    requireFact(elapsed >= (name === "device_io" ? 5000000000n : 1000000000n) && elapsed <= BigInt(s.observed_ns));
  }
  if (name === "host_cpu") {
    requireFact(timed && size === 2);
    requireFact(typeof f.busy_fraction === "number" && f.busy_fraction >= 0 && f.busy_fraction <= 1);
    s.cpu_percent = f.busy_fraction * 100;
  } else {
    requireFact(size === (timed ? 4 : 3));
    if (name === "process") {
      s.process = alias("process", f.process_id);
      if (timed) s.cpu_percent = rate(f.cpu_percent);
      else s.cpu_reason = reason(f.cpu_reason);
      if (f.rss_bytes !== undefined) s.rss_bytes = integer(f.rss_bytes);
      else s.rss_reason = reason(f.rss_reason);
    } else {
      s.device = alias("device", f.device_id);
      if (f.read_bytes_per_second !== undefined) s.read_bytes_per_second = rate(f.read_bytes_per_second);
      else s.read_reason = reason(f.read_reason);
      if (f.write_bytes_per_second !== undefined) s.write_bytes_per_second = rate(f.write_bytes_per_second);
      else s.write_reason = reason(f.write_reason);
      requireFact(timed === (s.read_bytes_per_second != null || s.write_bytes_per_second != null));
    }
  }
  return s;
}
