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
  const data = Object.fromEntries(Object.entries(facts).filter(([k]) => !facts.redacted || states.includes(k)));
  const slot = String(fields.slot);
  const id = name + "/" + slot;
  /** @type {Map<string,Observation>} */
  const observations = all.get(key) ?? new Map();
  all.set(key, observations);
  /** @type {Observation} */
  const part = observations.get(id) ?? { name, slot, scope, reading };
  observations.set(id, part);
  const phase = fields.post_load ? "post" : "facts";
  if (part[phase] !== undefined && !matches(part[phase], data)) {
    part[phase] = null;
    return "conflict";
  }
  part[phase] = data;
  part[fields.post_load ? "after" : "attached"] ??= step;
}

/** @typedef {Map<string,Extract<import("../../../types/calculations").DerivedItem, {type:"recovery_component"}>|null>} Comparisons */

/** @param {Facts|null|undefined} a @param {Facts|null} b */
function matches(a, b) {
  return !!a && !!b && Object.keys(a).length === Object.keys(b).length && Object.keys(a).every(k => {
    if (a[k] === b[k]) return true;
    const [integer, number] = typeof a[k] === "string" ? [a[k], b[k]] : [b[k], a[k]];
    return k === "value" && typeof integer === "string" && count(integer) &&
      typeof number === "number" && Number.isInteger(number) && BigInt(integer) === BigInt(number);
  });
}

/** @param {Facts|null|undefined} fields @param {string} reading */
function summary(fields, reading) {
  if (!fields) return fields === null ? "Conflict" : "Not recorded";
  return [...flags.filter(k => fields[k] !== undefined).map(k => (fields[k] ? "" : "not ") + k.replaceAll("_", " ")),
    ...(reading in fields ? [reading.replaceAll("_", " ") + " " + fields[reading]] : [])].join(" · ") || "No reading";
}

/** @param {RecoveryRow} row @param {Observations} all @param {boolean} mapped @param {string[]} gaps @param {Comparisons} results */
export function components(row, all, mapped, gaps, results) {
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
    /** @type {RecoveryComponent["result"]} */
    let result = "";
    if (isLoad) {
      result = "unverified";
      const calculation = results.get(row.key + "/" + id);
      if (mapped && !calculation) gaps.push(row.key + " · Component comparison unavailable");
      if (mapped && calculation && calculation.status === "available" && calculation.step === row.attached) {
        const { parent: source, attached_steps: steps, result: answer } = calculation.value;
        if (source && row.parentKey === "checkpoint/" + source.rank + "/" + source.attempt + "/" + source.event_id &&
            steps.saved === parent?.attached && steps.loaded === item.attached && steps.post === item.after &&
            matches(saved, calculation.value.saved) && matches(facts, calculation.value.loaded) && matches(post, calculation.value.post) && answer) {
          result = answer;
        } else gaps.push(row.key + " · Unmatched component comparison");
      }
    }
    row.components.push({ name, slot, saved: summary(saved, reading), loaded: isLoad ? summary(facts, reading) : "",
      post: isLoad ? summary(post, reading) : "", result, details });
  }
  row.components.sort((a, b) => a.name.localeCompare(b.name, "en") || Number(BigInt(a.slot) - BigInt(b.slot)));
}
