/** @import { Fields, TrainingPoint, TrainingState, TrainingTable } from "../../../types/training.js" */

/** @param {unknown} v @returns {v is Fields} */
export const object = (v) => !!v && typeof v === "object" && !Array.isArray(v);

/** @param {unknown} v @returns {v is number | string} */
export const count = (v) => typeof v === "number" ? Number.isSafeInteger(v) && v >= 0 :
  typeof v === "string" && /^(0|[1-9][0-9]{0,18})$/.test(v) && BigInt(v) < 2n ** 63n;

/** @param {unknown} value */
export const amount = (value) => count(value) ? String(value) : "Unknown";

/** @param {TrainingPoint} point */
export const key = (point) => [point.rank, point.sample.attempt, point.sample.step].join("/");

/** @param {TrainingState} state @param {string} why @param {number} [n] */
export function missing(state, why, n = 1) {
  state.complete = false;
  state.missing.set(why, (state.missing.get(why) ?? 0) + n);
}

/** @param {TrainingState} state @param {TrainingTable["kind"]} kind @param {string} title @param {string[]} columns */
export function table(state, kind, title, columns) {
  /** @type {TrainingTable} */
  const result = { kind, title, columns, rows: [] };
  state.tables.push(result);
  return result.rows;
}

/** @param {unknown} valid @returns {asserts valid} */
export function requireFact(valid) {
  if (!valid) throw new Error("Invalid training observation");
}

/** @param {Fields} f @param {string} required @param {string} [optional] @param {string} [flags] */
export function validate(f, required, optional = "", flags = "") {
  const names = (required + " " + optional).split(" ");
  for (const name of required.split(" ")) requireFact(Object.hasOwn(f, name));
  for (const [name, value] of Object.entries(f)) {
    if (flags.split(" ").includes(name)) requireFact(typeof value === "boolean");
    else {
      requireFact(names.includes(name) && name !== "");
      if (name === "ignore_index") requireFact(Number.isSafeInteger(value) || typeof value === "string" && /^-?\d{1,19}$/.test(value));
      else if (name === "weight" || name === "uncertainty") requireFact(Number.isFinite(value) || count(value));
      else requireFact(count(value));
    }
  }
}

/** @param {Fields} header @param {Fields[]} details */
function optimizerUpdate(header, details) {
  validate(header, "observed_step group", "expected_contributions expected_optimizers", "scale_before flushed");
  const reported = new Set(), groups = new Set(), indices = new Set(), members = new Set();
  const outcomes = [], rates = [];
  for (const row of details) {
    members.add(row.optimizer);
    if (Object.hasOwn(row, "rate_index")) {
      validate(row, "optimizer rate_index group_id");
      const id = row.optimizer + "/" + row.group_id;
      requireFact(!indices.has(row.rate_index) && !groups.has(id));
      indices.add(row.rate_index);
      groups.add(id);
      rates.push(row);
    } else {
      validate(row, "optimizer", "reporter cause_id", "skipped");
      requireFact(!rates.length && !reported.has(row.optimizer) && Number(row.reporter ?? 0) <= 2);
      requireFact(row.cause_id == null || row.skipped === true);
      reported.add(row.optimizer);
      outcomes.push(row);
    }
  }
  requireFact(header.expected_optimizers == null || members.size <= Number(header.expected_optimizers));
  return { facts: header, rates, outcomes };
}

/** @param {Fields} f */
export const ordered = (f) => JSON.stringify(Object.entries(f).sort(([a],[b]) => a < b ? -1 : 1));

/** @param {TrainingState} state */
export function inputs(state) {
  /** @type {Map<string, Map<string, { update: import("../../../types/training.js").Update, signature: string } | null>>} */
  const seen = new Map();
  const summaries = table(state,"both","Reported groups",["Rank / attempt / step","Group","Contributions expected",
    "Optimizers expected","Outcome reports","Rate mappings","Flush","Attached","Scale measured"]);
  /** @type {{ header: Fields, details: Fields[], target: TrainingPoint, attached: string, name: string }[]} */
  const observations = [];
  for (const { item, descriptor: d, target } of state.facts) {
    if (d.family !== "measurement" || d.source !== "training" || d.attachment === "scalar") continue;
    /** @type {unknown} */
    const rows = item.value;
    if ("training_invalid" in item && item.training_invalid || d.kind !== "calls" || d.version !== 1 || d.entity != null || item.metadata || d.dimensions ||
        d.units != null || d.population != null || d.reduction != null || d.cadence != null ||
        !Array.isArray(rows) || rows.length < 1 || rows.length > 32 || !rows.every(object)) {
      missing(state, "Unreadable training observation");
      continue;
    }
    const [header, ...details] = rows;
    const attached = target.sample.step;
    if (d.name !== "update") {
      observations.push({ header, details, target, attached, name: d.name ?? "" });
      continue;
    }
    try {
      const update = optimizerUpdate(header, details);
      const id = key({ ...target, sample: { ...target.sample, step: String(header.observed_step) } });
      const boundary = state.updates.get(id);
      if (!boundary || boundary.conflict) {
        state.unlinked.push({cells:[key(target),amount(header.observed_step),amount(header.group),"Optimizer report",
          update.outcomes.length + " outcomes · " + amount(header.expected_contributions) + " contributions expected"]});
        missing(state, state.closed ? "Missing reported update" : "Unresolved reported update");
        continue;
      }
      const signature = JSON.stringify(rows.map(ordered));
      if (!seen.has(id)) seen.set(id,new Map());
      const values = seen.get(id);
      const group = String(header.group);
      const prior = values?.get(group);
      if (prior === undefined) values?.set(group,{update:{...update,attached},signature});
      else if (prior && signature !== prior.signature) {
        values?.set(group,null);
        missing(state, "Conflicting update group");
      }
    } catch {
      missing(state, "Unreadable optimizer report");
    }
  }
  for (const [id,groups] of seen) {
    const boundary = state.updates.get(id);
    if (!boundary) continue;
    for (const [group,entry] of groups) {
      if (!entry) continue;
      const {update} = entry;
      const {attached} = update;
      const f = update.facts;
      summaries.push({target:{...boundary.target,entity:"group/"+group},cells:[id,group,amount(f.expected_contributions),amount(f.expected_optimizers),
        String(update.outcomes.length),String(update.rates.length),f.flushed ? "Flushed short" : f.flushed === false ? "No" : "Unknown",attached,f.scale_before === true ? "Before" : f.scale_before === false ? "After" : "Unknown"]});
      boundary.groups.set(group,update);
    }
  }
  return observations;
}
