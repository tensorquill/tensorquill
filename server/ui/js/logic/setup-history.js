/** @import { RecoveryCatalog } from "../../../types/recovery-data" */
/** @import { SetupEvidence, SetupStart, SetupField, SetupComparison } from "../../../types/recovery" */
import { count, object } from "./recovery-components.js";

const identity = ["source_revision", "dirty", "packages", "lockfile", "model_config", "tokenizer", "architecture"];
const readers = ["gradient", "router", "attention", "dataset", "checkpoint", "update", "tensor"];
const schedule = ["every", "grads", "weights", "probe_every", "replica_every"];
const contexts = ["batch_size", ...schedule, "probe", "pinned_flush", "precision", "attention", "experts", "sharding", "reader"];

/** @param {unknown} text @param {number} [max] @returns {text is string} */
function alias(text, max = 62) {
  return typeof text === "string" && text.length <= max && /^[A-Za-z0-9][A-Za-z0-9_-]*$/.test(text) &&
    !/^(redacted|unknown|unavailable|withheld|omitted|truncated)$/i.test(text) &&
    !/(^|[_-])(prompt|sample[_-]?ids?|pid|host[_-]?name|path|url|password|secret|token|api[_-]?key|credential)([_-]|$)/i.test(text);
}

/** @param {string} name */
function supported(name) {
  if (identity.includes(name)) return true;
  const [family, key] = name.split(".");
  if (name !== family + "." + key || !alias(key)) return false;
  if (family === "reader") return readers.includes(key);
  if (family === "requested" || family === "effective") return contexts.includes(key);
  if (family === "capture_effective") return [...schedule, "mode"].includes(key);
  if (family === "capture_requested") return ["mode", "grads", "weights", "pinned_flush"].includes(key);
  if (family === "capture_refused") return ["gradient", "attention", "router"].includes(key);
  return name === "capture_resolved.pinned_flush" ||
    ["seed", "tie", "alias", "intent", "adapter", "embedding", "preflight"].includes(family);
}

/** @param {unknown} value */
function seed(value) {
  if (Number.isSafeInteger(value)) return true;
  if (typeof value !== "string" || !/^-?[1-9]\d{15,19}$/.test(value)) return false;
  const n = BigInt(value);
  return n >= -(2n ** 63n) && n < 2n ** 64n && (n < Number.MIN_SAFE_INTEGER || n > Number.MAX_SAFE_INTEGER);
}

/** @param {string} name @param {unknown} value */
function allowed(name, value) {
  const [family, key] = name.split(".");
  if (["packages", "lockfile", "model_config"].includes(name)) {
    if (!object(value) || Object.keys(value).length !== 3 || !alias(value.scope) ||
        typeof value.algorithm !== "string" || !["sha256", "sha3_256", "sha512"].includes(value.algorithm) ||
        typeof value.digest !== "string" || !/^[a-f0-9]+$/.test(value.digest) ||
        value.digest.length !== (value.algorithm === "sha512" ? 128 : 64)) return null;
    return { text: value.algorithm + " · " + value.scope + " · " + value.digest, scope: value.algorithm + "/" + value.scope };
  }
  if (name === "source_revision") return typeof value === "string" && /^[a-f0-9]{7,64}$/.test(value) ? { text: value } : null;
  if (family === "seed") return seed(value) ? { text: String(value) } : null;
  if (family === "capture_requested" && value === "default") return { text: value };
  if (family === "requested" || family === "effective" || family.startsWith("capture_") || name === "dirty") {
    if ((name === "dirty" || ["probe", "pinned_flush"].includes(key) || ["grads", "weights"].includes(key) &&
        family !== "capture_effective") && typeof value === "boolean") return { text: String(value) };
    if (key === "mode") return value === "full" || value === "routers" ? { text: value } : null;
    if (schedule.includes(key) || key === "batch_size") {
      return count(value) && (value !== 0 || family.startsWith("capture_") && ["grads", "weights"].includes(key)) ?
        { text: String(value) } : null;
    }
    if (name === "dirty" || ["probe", "pinned_flush"].includes(key)) return null;
  }
  if (!alias(value, family === "reader" ? 62 : 190) ||
      family === "intent" && !["trainable", "frozen"].includes(value) ||
      family === "preflight" && !["ok", "found"].includes(value)) return null;
  return { text: value };
}

/** @param {SetupField} field @param {string} value */
function preview(field, value) {
  field.value = value.length <= 160 ? value : value.slice(0, 159) + "…";
  if (value.length > 160) field.expanded = value;
}

/** @param {string} name @param {unknown} raw */
function fact(name, raw) {
  /** @type {SetupField} */
  const field = { name, state: "unavailable", value: "—", reason: "not_declared", basis: "" };
  if (raw === undefined) return { field };
  if (name.startsWith("capture_refused.") && Array.isArray(raw)) {
    field.state = "refused";
    field.reason = "reader_refused";
    preview(field, raw.slice(0, 16).filter(v => alias(v)).join(", ") || "—");
    return { field };
  }
  if (object(raw) && typeof raw.state === "string" && ["redacted", "refused", "unavailable", "withheld"].includes(raw.state)) {
    field.state = raw.state;
    field.reason = raw.state === "refused" ? "reader_refused" : raw.state === "unavailable" ? "not_declared" : raw.state;
    return { field };
  }
  const inferred = object(raw) && "inferred" in raw;
  const value = inferred ? raw.inferred : raw;
  if (name.startsWith("preflight.") && value === "not_checked") {
    field.reason = "not_checked";
    return { field };
  }
  const checked = allowed(name, value);
  if (!checked || inferred && (!alias(raw.basis) || Object.keys(raw).length !== 2)) {
    field.reason = "read_error";
    return { field };
  }
  preview(field, checked.text);
  field.reason = "";
  field.state = inferred ? "inferred" : /^capture_(effective|resolved)\./.test(name) ? "observed" : "declared";
  if (inferred) field.basis = String(raw.basis);
  return { field, comparison: JSON.stringify([field.state, field.basis, checked.scope]), text: checked.text };
}

/** @param {unknown} raw */
function snapshot(raw) {
  if (!object(raw) || !count(raw.attempt) || !object(raw.fields) || Object.keys(raw.fields).length > 128) return null;
  /** @type {SetupStart} */
  const start = { attempt: String(raw.attempt), scope: "Earlier start", fields: [], omitted: [] };
  /** @type {Map<string,ReturnType<typeof fact>>} */
  const facts = new Map();
  const fields = raw.fields;
  let invalid = false;
  for (const name of new Set([...identity, ...Object.keys(fields)])) {
    if (!supported(name)) { invalid = true; continue; }
    const result = fact(name, fields[name]);
    facts.set(name, result);
    start.fields.push(result.field);
    if (result.field.reason === "read_error") invalid = true;
  }
  if (object(raw.omitted)) {
    for (const key of ["limit", "redacted", "invalid"]) {
      const n = raw.omitted[key];
      if (count(n) && n !== 0) start.omitted.push(n + " omitted · " + key);
    }
  }
  if (invalid) start.omitted.push("Some fields could not be read");
  return { start, facts, origin: raw.origin, number: unsigned(raw.origin_start) ?? 0n, invalid };
}

/** @typedef {NonNullable<ReturnType<typeof snapshot>>} Start */
/** @param {Start} a @param {Start} b @returns {SetupComparison} */
function compare(a, b) {
  /** @type {SetupComparison} */
  const pair = { before: a.start.attempt, after: b.start.attempt, fields: [], same: 0, changed: 0, notComparable: 0 };
  for (const name of [...new Set([...a.facts.keys(), ...b.facts.keys()])].sort()) {
    const left = a.facts.get(name), right = b.facts.get(name);
    const result = !left?.comparison || left.comparison !== right?.comparison ? "not_comparable" :
      left.text === right.text ? "same" : "changed";
    if (result === "not_comparable") pair.notComparable++;
    else pair[result]++;
    /** @param {SetupField|undefined} f */
    const reading = f => !f ? "Not recorded" : f.reason ? f.state + " · " + f.reason : f.value;
    pair.fields.push({ name, before: reading(left?.field), after: reading(right?.field), result,
      beforeExpanded: left?.field.expanded, afterExpanded: right?.field.expanded });
  }
  const order = { changed: 0, not_comparable: 1, same: 2 };
  pair.fields.sort((a, b) => order[a.result] - order[b.result]);
  return pair;
}

/** @param {unknown} value */
function unsigned(value) {
  if (count(value)) return BigInt(value);
  if (typeof value === "string" && /^[1-9]\d{18,19}$/.test(value) && BigInt(value) < 2n ** 64n) return BigInt(value);
  return null;
}

/** @param {unknown} settings @param {Start} current */
function covers(settings, current) {
  if (!object(settings) || unsigned(settings.origin_start) !== current.number ||
      current.origin !== settings.origin || typeof current.origin !== "string" || !/^[a-f0-9]{32}$/.test(current.origin) ||
      !["settings", "starts", "not_read", "read_at_utc"].some(k => k in settings)) return false;
  const earlier = settings.earlier_starts ?? [];
  let total = unsigned(settings.earlier_starts_left_out ?? 0);
  if (!Array.isArray(earlier) || earlier.length > 8 || total === null) return false;
  for (const group of [settings, ...earlier]) {
    if (!object(group)) return false;
    const n = unsigned(group.starts ?? 1);
    if (!n) return false;
    total += n;
  }
  return total <= current.number;
}

/** @param {RecoveryCatalog} catalog @returns {Omit<SetupEvidence, "manifest">} */
export function setupHistory({ setup, setup_state, spans, spans_omitted, missing_ranges }) {
  /** @type {Omit<SetupEvidence, "manifest">} */
  const out = { starts: [], comparisons: [], omitted: [], incomplete: true, reason: "not_checked" };
  if (setup_state !== "available") return { ...out, reason: setup_state === "read_error" ? "read_error" : "not_checked" };
  if (!object(setup)) return { ...out, reason: "read_error" };
  const block = setup.setup_provenance;
  if (block === undefined) return out;
  if (!object(block) || block.v !== 1 || block.earlier !== undefined && !Array.isArray(block.earlier)) {
    return { ...out, reason: "read_error" };
  }
  if ("error" in block) return { ...out, reason: block.error === "field_truncated_size_limit" ||
    block.error === "unsupported_version" ? block.error : "read_error" };
  const current = snapshot(block.current);
  const history = Array.isArray(block.earlier) ? block.earlier.slice(-8).map(snapshot) : [];
  const starts = [...history, current].filter(v => !!v);
  out.starts = starts.map(v => v.start);
  const left = unsigned(block.earlier_left_out ?? 0);
  if (left) out.omitted.push(left + " earlier starts omitted");
  if (current) current.start.scope = "Recorded start";
  if (!current || starts.length !== history.length + 1 || left === null ||
      Array.isArray(block.earlier) && block.earlier.length > 8) {
    return { ...out, reason: "current" in block ? "read_error" : "not_checked" };
  }
  if (missing_ranges?.some(g => g?.domain === "attempts" && (g.rank === 0 || g.rank == null))) {
    return { ...out, reason: "read_error · Attempt order unavailable" };
  }
  if (!Array.isArray(spans) || spans.some(v => !v || !Number.isInteger(v.rank) ||
      typeof v.attempt !== "string" || !/^(0|-?[1-9]\d{0,18})$/.test(v.attempt))) return { ...out, reason: "read_error" };
  const ordered = spans.filter(v => v.rank === 0).sort((a,b) => Number(a.order) - Number(b.order));
  if (ordered.some(v => v.order_state === "read_error")) return { ...out, reason: "read_error · Attempt order unavailable" };
  if (spans_omitted || !ordered.length || ordered.some((v, i) => v.order_state !== "recorded" || v.order !== i)) return out;
  const order = new Map(ordered.map((v, i) => [v.attempt, i]));
  const positions = starts.map(v => order.get(v.start.attempt));
  const last = positions.at(-1);
  const stale = last !== undefined && last !== ordered.length - 1;
  if (stale) {
    current.start.scope = "Earlier start";
    out.reason = "not_current";
  }
  if (order.size !== ordered.length || block.earlier_incomplete || !covers(setup.numerical_settings, current) ||
      BigInt(starts.length) + left > current.number || new Set(starts.map(v => v.start.attempt)).size !== starts.length ||
      starts.some((s, i) => !s.number || i > 0 && s.number <= starts[i-1].number)) return out;
  if (!stale && last !== undefined) current.start.scope = "Current start";
  const settings = setup.numerical_settings;
  out.incomplete = stale || left > 0n || current.number > starts.length || starts.some(v => v.invalid) ||
    object(settings) && settings.earlier_starts_not_recorded === true;
  // A missing start can hide a reversal between two known starts. Check both sides
  // of the boundary, including attempts with scalar records only.
  for (let i = 1; i < starts.length; i++) {
    const a = starts[i-1], b = starts[i];
    const firstRight = Math.min(order.size, ...positions.slice(i).filter(p => p !== undefined));
    const lastLeft = Math.max(-1, ...positions.slice(0, i).filter(p => p !== undefined));
    const before = positions[i-1], after = positions[i];
    if (a.origin !== current.origin || b.origin !== current.origin || a.number + 1n !== b.number ||
        lastLeft + 1 !== firstRight || before !== undefined && after !== undefined && before + 1 !== after ||
        before !== undefined && before + 1 < order.size && !positions.includes(before + 1) ||
        after !== undefined && after > 0 && !positions.includes(after - 1)) {
      out.incomplete = true;
    } else out.comparisons.push(compare(a, b));
  }
  if (!stale) out.reason = out.incomplete ? "Incomplete setup history" : "";
  return out;
}
