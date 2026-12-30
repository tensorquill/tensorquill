/** @import { RecoveryRow, RecoverySpan } from "../../../types/recovery" */
/** @import { RecordDescriptor, Measurement } from "../../../types/measurements" */
import { count, object } from "./recovery-components.js";

/** @param {RecordDescriptor} item @param {Measurement} sample @param {string} run @param {string} generation
 * @param {"save"|"load"} kind @param {string} key @param {string} ordinal @param {string} eventId
 * @returns {RecoveryRow} */
export function eventRow(item, sample, run, generation, kind, key, ordinal, eventId) {
  const { rank, attempt, id } = item;
  return { key, rank, attempt, ordinal, eventId, kind, attached: sample.step, position: "Unknown", savedPosition: "",
    receipt: kind === "save" ? "pending" : "", link: kind === "load" ? "unknown" : "", parentKey: null,
    candidates: [], components: [], details: [], displaced: sample.displaced ?? null,
    target: { run, rank, generation, id, history: "historical", occurrence: key, displaced: sample.displaced,
      sample: { step: sample.step, attempt, ordinal: sample.ordinal, occurrence: true } } };
}

/** @param {RecoverySpan} span @param {Measurement} sample */
export function resume(span, sample) {
  const v = sample.value;
  if (span.resume === "Not recorded" && sample.status === "available" && object(v) && count(v.next_step) &&
      typeof v.source === "string" && ["start_step","tensorquill","trainer","checkpoint"].includes(v.source) &&
      (v.source === "start_step" || v[v.source === "tensorquill" ? "saved_next_step" : v.source + "_next_step"] === v.next_step)) {
    span.resumeStep = String(v.next_step);
    span.resume = v.source + " · Next step " + v.next_step;
    return true;
  }
  delete span.resumeStep;
  span.resume = "Invalid position";
  return false;
}

/** @param {unknown} value @param {string} fallback */
function position(value, fallback) {
  if (value === undefined) return fallback;
  if (value === null) return "Before first";
  return count(value) ? "After step " + value : "Invalid position";
}

/** @param {unknown} raw @param {string} allowed */
function numbers(raw, allowed) {
  return object(raw) ? allowed.split(" ").flatMap(k => {
    const v = raw[k];
    return count(v) || typeof v === "number" && Number.isFinite(v) ? [[k.replaceAll("_"," "), String(v)]] : [];
  }) : [];
}

/** @typedef {{item:RecordDescriptor, sample:import("../../../types/recovery-data").RecoveryPage["items"][number], block:Record<string,unknown>}} Carrier */
/** @param {RecoveryRow} row @param {Record<string,unknown>} note @param {Record<string,unknown>} block */
function details(row, note, block) {
  const load = row.kind === "load";
  for (const [key,value] of numbers(note.counters, "global_step step iteration steps global_steps epoch")) {
    row.details.push(["Counter · " + key, value]);
  }
  if (object(note.components)) {
    for (const name of ["model","optimizer","scheduler","scaler","rng","data"]) {
      const component = note.components[name];
      if (!object(component)) continue;
      const summary = ["Present", ...numbers(component, "step entries param_groups params tensors last_epoch step_count scale growth_tracker")
        .map(([k,v]) => k + " " + v)].join(" · ");
      row.components.push({ name, slot: "—", saved: load ? "" : summary, loaded: load ? summary : "",
        post: "", result: load ? "unverified" : "", details: [] });
    }
  }
  for (const key of ["tensors", "contents"]) {
    const data = note[key];
    if (!object(data)) continue;
    for (const [k,v] of numbers(data, "model trainable matched checkpoint")) row.details.push([key + " · " + k, v]);
    for (const field of ["state", "why", "refused"]) {
      const value = data[field];
      if (typeof value === "string" && /^(compared|unavailable|remote|missing|unreadable|layout|folder|error|model_not_readable|ambiguous|weak_match|not_identified|names_differ|short_file|header_too_large|header_past_end|not_utf8|not_json|not_an_object|bad_entry|bad_index|shard_absent|duplicate_tensor|too_many_files|too_many_header_bytes|no_tensors)$/.test(value)) {
        row.details.push([key + " · " + field, value]);
      }
    }
  }
  if (load) {
    const snapshots = Array.isArray(block.optimizers) ? block.optimizers : [block.optimizer];
    for (const [i, reading] of snapshots.entries()) {
      for (const [key, value] of numbers(reading, "step_after entries_before entries_after")) {
        row.details.push(["Observed optimizer " + i + " · " + key, value]);
      }
    }
  }
}

// A restored part can shift every physical index. Legacy records have no
// producer event ID, so a slot identifies a carrier only within one generation.
/** @param {Carrier[]} carriers @param {import("../../../types/recovery").RecoveryEvidence} out
 * @param {string[]} incompleteIds */
export function legacyEvents(carriers, out, incompleteIds) {
  /** @type {Map<string,number>} */
  const indexes = new Map();
  /** @type {Map<string,number>} */
  const steps = new Map();
  const ordered = carriers.map(({ item, sample, block }) => {
    const scope = item.rank + "/" + sample.attempt;
    const raw = sample.training_index;
    const index = typeof raw === "string" && /^(0|[1-9]\d{0,19})$/.test(raw) && BigInt(raw) < 2n ** 64n ? BigInt(raw) : null;
    const id = scope + "/" + index;
    const at = scope + "/" + sample.step;
    indexes.set(id, (indexes.get(id) ?? 0) + 1);
    steps.set(at, (steps.get(at) ?? 0) + 1);
    return { item, sample, block, scope, index, id, at };
  });
  for (const carrier of ordered) if (indexes.get(carrier.id) !== 1) carrier.index = null;
  ordered.sort((a,b) => a.index === b.index ? 0 : a.index === null ? 1 : b.index === null ? -1 : a.index < b.index ? -1 : 1);
  /** @type {Map<string,{index:bigint,first:RecoveryRow}>} */
  const previous = new Map();
  for (const { item, sample, block, scope, index, at } of ordered) {
    const repeated = steps.get(at) !== 1 || incompleteIds.includes(item.id);
    if (index === null) {
      const gap = repeated ? "Ambiguous legacy checkpoint omitted" : "Legacy checkpoint order unknown";
      out.gaps.push(gap + " · Rank " + item.rank + " · Attempt " + sample.attempt + " · Step " + sample.step);
      if (repeated) continue;
    }
    const more = Array.isArray(block.more_saves) ? block.more_saves : [];
    const notes = [...more, block.save].flatMap((note,i) => object(note) ? [{ note, i }] : []);
    if (!notes.length && !object(block.load)) out.gaps.push("Checkpoint without a readable event at step " + sample.step);
    /** @param {"save"|"load"} kind @param {Record<string,unknown>} note @param {string} slot */
    function event(kind, note, slot) {
      const carrier = out.generation + "/" + sample.step + "/" + (index ?? "unknown");
      const key = `checkpoint/${scope}/legacy/${carrier}/${slot}`;
      const label = "legacy " + sample.step + (repeated ? " · Index " + index : "") + " · " + slot;
      const row = eventRow(item, sample, out.run, out.generation, kind, key, "—", label);
      row.receipt = "";
      row.position = position(note.after_step, kind === "save" ? "After step " + sample.step : "Before step " + sample.step);
      const mark = object(note.resume_config) ? kind === "save" ? note.resume_config : note.resume_config.checkpoint : null;
      if (object(mark) && typeof mark.id === "string" && /^[a-f0-9]{16}$/.test(mark.id)) row.details.push(["Configuration ID", mark.id]);
      if (kind === "load") row.savedPosition = position(note.saved_after_step, object(mark) ? position(mark.after_step, "Unknown") : "Unknown");
      if (row.position === "Invalid position" || row.savedPosition === "Invalid position") out.gaps.push("Invalid position · " + row.eventId);
      row.details.push(["Source", "Legacy checkpoint · No completion receipt"]);
      details(row, note, block);
      return row;
    }
    const load = object(block.load) ? block.load : null;
    const saves = notes.sort((a, b) => Number(BigInt(count(a.note.after_step) ? a.note.after_step : a.note.after_step === null ? -1 : 0) -
      BigInt(count(b.note.after_step) ? b.note.after_step : b.note.after_step === null ? -1 : 0)));
    let inserted = false;
    /** @type {RecoveryRow[]} */
    let following = [];
    function insertLoad() {
      if (!load) return;
      inserted = true;
      const row = event("load", load, "load");
      const earlier = previous.get(scope);
      if (!("after_step" in load) && earlier && earlier.index + 1n === index) {
        out.rows.splice(out.rows.indexOf(earlier.first), 0, row);
      } else out.rows.push(row);
      following = [];
    }
    for (const { note, i } of saves) {
      const step = "after_step" in note ? note.after_step : sample.step;
      if (load && !inserted && (note.after_load === true || !("after_step" in load) &&
          (count(step) || step === sample.step) && BigInt(String(step)) >= BigInt(sample.step))) insertLoad();
      const row = event("save", note, i === more.length ? "save" : "extra " + (i + 1));
      out.rows.push(row);
      if (note.after_load === true && String(note.after_step) === sample.step) following.push(row);
      else following = [];
    }
    if (load && !inserted) insertLoad();
    if (following.length && index !== null) previous.set(scope, { index, first: following[0] });
    else previous.delete(scope);
  }
}
