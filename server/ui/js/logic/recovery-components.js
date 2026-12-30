/** @import { RecoveryRow, RecoveryComponent } from "../../../types/recovery" */
/** @typedef {Record<string,unknown>} Facts */
/** @typedef {{name:string,slot:string,scope:string[],reading:string,facts?:Facts|null,post?:Facts|null,attached?:string,after?:string}} Observation */
/** @typedef {Map<string,Map<string,Observation>>} Observations */

/** @param {unknown} value @returns {value is Record<string,unknown>} */
export function object(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/** @param {unknown} value @returns {value is string|number} */
export function count(value) {
  return typeof value === "number" ? Number.isSafeInteger(value) && value >= 0 :
    typeof value === "string" && /^[1-9]\d{15,18}$/.test(value) &&
    BigInt(value) > Number.MAX_SAFE_INTEGER && BigInt(value) < 2n ** 63n;
}

const tensor = ["name_id", "shape_id", "dtype_id", "shard_id", "algorithm_id"];
/** @type {Map<string, [string[], string]>} */
const scopes = new Map([
  ["model", [tensor, "fingerprint_id"]], ["trainable", [tensor, "fingerprint_id"]],
  ["scheduler", [tensor, "fingerprint_id"]], ["scaler", [tensor, "fingerprint_id"]],
  ["optimizer", [[...tensor, "group_id"], "fingerprint_id"]],
  ["rng", [["stream_id", "algorithm_id"], "fingerprint_id"]],
  ["cursor", [["dataset_id", "sampler_id", "epoch", "partition_id", "unit_id"], "next_position"]],
  ["counter", [["name_id", "unit_id"], "value"]], ["rate", [["group_id"], "value"]],
  ["loss_scale", [[], "value"]], ["next_step", [[], "value"]],
  ["settings", [["name_id", "algorithm_id"], "fingerprint_id"]],
]);
/** @param {string|null} name */
export function checkpointName(name) {
  return name === "save" || name === "load" || name === "receipt" || name !== null && scopes.has(name);
}

const missing = ["missing", "refused", "redacted", "unavailable"];
const states = [...missing, "declared", "present", "inspected", "loaded"];
const flags = [...states, "observed", "before_use", "inferred"];

/** @param {Observations} all @param {string} key @param {string} name @param {Facts} fields @param {unknown} facts @param {string} step */
export function observe(all, key, name, fields, facts, step) {
  const spec = scopes.get(name);
  if (!spec || Object.keys(fields).length !== 3 || !count(fields.slot) || typeof fields.post_load !== "boolean" ||
      !object(facts) || !Object.keys(facts).length) return "unreadable";
  const [selectors, reading] = spec;
  const scope = ["source_id", "boundary_id", ...selectors];
  for (const [k, v] of Object.entries(facts)) {
    if (k === "value" && (name === "rate" || name === "loss_scale") &&
        typeof v === "number" && Number.isFinite(v) && v >= 0) continue;
    if (flags.includes(k) ? typeof v !== "boolean" : !(scope.includes(k) || k === reading || k === "basis_id") || !count(v)) {
      return "unreadable";
    }
  }
  if (facts.inferred ? !("basis_id" in facts) || facts.observed : "basis_id" in facts) return "unreadable";
  const data = Object.fromEntries(Object.entries(facts).filter(([k]) => !facts.redacted || states.includes(k)).sort());
  const slot = String(fields.slot);
  const id = name + "/" + slot;
  /** @type {Map<string,Observation>} */
  const observations = all.get(key) ?? new Map();
  all.set(key, observations);
  /** @type {Observation} */
  const part = observations.get(id) ?? { name, slot, scope, reading };
  observations.set(id, part);
  const phase = fields.post_load ? "post" : "facts";
  if (part[phase] !== undefined && JSON.stringify(part[phase]) !== JSON.stringify(data)) {
    part[phase] = null;
    return "conflict";
  }
  part[phase] = data;
  part[fields.post_load ? "after" : "attached"] ??= step;
}

// Python compares an integer with the exact value of a float. Large integer
// tokens arrive as decimal strings, while integral float tokens remain numbers.
/** @param {unknown} a @param {unknown} b */
function equal(a, b) {
  if (a === b) return true;
  return typeof a === "string" && typeof b === "number" && Number.isInteger(b) && BigInt(a) === BigInt(b) ||
    typeof b === "string" && typeof a === "number" && Number.isInteger(a) && BigInt(a) === BigInt(b);
}

/** @param {Observation} item @param {Facts|null|undefined} saved @returns {RecoveryComponent["result"]} */
function compare({ facts: load, post, scope, reading }, saved) {
  if (!saved || !load?.loaded || !post || post.loaded === false || load.inferred || load.observed === false) return "unverified";
  for (const fields of [saved, load, post]) {
    if (missing.some(name => fields[name]) || fields.present === false || fields.inspected === false) return "unverified";
  }
  for (const fields of [saved, post]) {
    if (!fields.observed || !fields.before_use || !(reading in fields) || !scope.every(k => k in fields)) return "unverified";
  }
  if (scope.some(k => saved[k] !== post[k] || k in load && load[k] !== saved[k]) ||
      reading in load && !equal(load[reading], saved[reading])) return "incompatible";
  return equal(saved[reading], post[reading]) ? "verified" : "mismatch";
}

/** @param {Facts|null|undefined} fields @param {string} reading */
function summary(fields, reading) {
  if (!fields) return fields === null ? "Conflict" : "Not recorded";
  return [...flags.filter(k => fields[k] !== undefined).map(k => (fields[k] ? "" : "not ") + k.replaceAll("_", " ")),
    ...(reading in fields ? [reading.replaceAll("_", " ") + " " + fields[reading]] : [])].join(" · ") || "No reading";
}

/** @param {RecoveryRow} row @param {Observations} all @param {boolean} mapped @param {string[]} gaps */
export function components(row, all, mapped, gaps) {
  const isLoad = row.kind === "load";
  for (const [id, item] of all.get(row.key) ?? []) {
    const { name, slot, reading, facts, post } = item;
    const parent = row.parentKey ? all.get(row.parentKey)?.get(id) : undefined;
    const saved = isLoad ? parent?.facts : facts;
    if (!isLoad && post) gaps.push("Unexpected post-load facts for save " + row.eventId);
    /** @type {[string,string][]} */
    const details = [["Attached step", isLoad ? [parent?.attached, item.attached, item.after].map(v => v ?? "—").join(" / ") :
      item.attached ?? "—"]];
    for (const field of [...item.scope, "basis_id"]) {
      const values = [saved, isLoad && facts, isLoad && post].map(v => v && v[field] != null ? String(v[field]) : "—");
      if (values.some(v => v !== "—")) details.push([field.replaceAll("_", " "), isLoad ? values.join(" / ") : values[0]]);
    }
    row.components.push({ name, slot, saved: summary(saved, reading), loaded: isLoad ? summary(facts, reading) : "",
      post: isLoad ? summary(post, reading) : "", result: isLoad ? compare(item, mapped ? saved : null) : "", details });
  }
  row.components.sort((a, b) => a.name.localeCompare(b.name, "en") || Number(BigInt(a.slot) - BigInt(b.slot)));
}
