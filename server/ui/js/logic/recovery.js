/** @import { RecoveryEvidence, RecoveryRow } from "../../../types/recovery" */
/** @import { RecoveryInput, RecoverySpanWire } from "../../../types/recovery-data" */
/** @import { RecordDescriptor, Measurement } from "../../../types/measurements" */
/** @import { Selection } from "../../../types/selection" */

import { eventRow, legacyEvents, resume } from "./recovery-legacy.js";
import { setupEvidence } from "./setup.js";
import { checkpointName, components, count, object, observe } from "./recovery-components.js";

/** @param {number|string} rank @param {string|number} attempt @param {string|number} event */
function identity(rank, attempt, event) {
  return "checkpoint/" + rank + "/" + attempt + "/" + event;
}

/** @param {Record<string,unknown>} fields @param {string[]} names */
function exact(fields, names) {
  return names.length === Object.keys(fields).length && names.every(name => Object.hasOwn(fields, name));
}

/** @param {Record<string,unknown>} fields @param {string} prefix */
function after(fields, prefix) {
  return fields[prefix + "before_first"] ? "Before first" :
    fields[prefix + "after_step"] != null ? "After step " + fields[prefix + "after_step"] : "Unknown";
}

/** @param {unknown} value @returns {value is string} */
function integer(value) {
  return typeof value === "string" && /^(0|-?[1-9]\d{0,18})$/.test(value) &&
    BigInt(value) >= -(2n ** 63n) && BigInt(value) < 2n ** 63n;
}

/** @param {RecoverySpanWire} span */
function validSpan(span) {
  return span && Number.isInteger(span.rank) && span.rank >= 0 && span.rank < 2 ** 31 &&
    integer(span.attempt) && typeof span.scalar === "boolean" &&
    (span.first_step === null && span.last_step === null ||
      integer(span.first_step) && integer(span.last_step) && BigInt(span.first_step) <= BigInt(span.last_step)) &&
    (span.cutoff === null || integer(span.cutoff)) &&
    (span.order_state === "recorded" ? count(span.order) && typeof span.order === "number" :
      ["not_checked", "unlisted", "read_error"].includes(span.order_state));
}

/** @param {RecoverySpanWire} span */
function describe({ rank, attempt, order, order_state, first_step: first, last_step: last, cutoff, scalar }) {
  const known = order_state === "recorded" && order != null;
  const displaced = known ? cutoff !== null && last !== null && BigInt(last) >= BigInt(cutoff) : null;
  const start = displaced && cutoff !== null && first !== null && BigInt(first) > BigInt(cutoff) ? first : cutoff;
  return { rank, attempt, order: known ? String(order + 1) : order_state, displaced,
    rollback: !known ? "Unknown" : displaced ? start + "–" + last + " displaced" : "None recorded",
    range: first === null ? scalar ? "Scalar only" : "No training records" : first + "–" + last,
    resume: first === null ? "Not applicable" : "Not recorded" };
}

/** @param {RecordDescriptor} item */
function scope(item) {
  return "Rank " + item.rank + " · Attempt " + item.attempt;
}

/** @param {Pick<RecoveryRow, "rank"|"attempt">} value */
const address = value => value.rank + "/" + value.attempt;

/** @typedef {{row:RecoveryRow, group:string, parent:string|null, remapped:boolean}} Event */
/** @param {RecoveryInput} input @returns {RecoveryEvidence} */
export function recoveryEvidence({ run, generation, catalog, pages, comparisons, incompleteIds = [], partial = false }) {
  /** @type {RecoveryEvidence} */
  const out = { run, generation, rows: [], spans: [], gaps: [], complete: true,
    setup: { manifest: null, starts: [], comparisons: [], omitted: [], incomplete: true, reason: "not_checked" } };
  if (catalog.generation !== generation || catalog.run_id !== undefined && catalog.run_id !== run) {
    out.complete = false;
    out.gaps.push("Checkpoint history changed. Refresh to read it again.");
    return out;
  }
  const spans = catalog.spans.filter(validSpan).sort((a,b) => a.rank - b.rank || Number(a.order) - Number(b.order));
  const invalidSpans = spans.length !== catalog.spans.length;
  const omitted = catalog.spans_omitted + catalog.spans.length - spans.length;
  out.setup = setupEvidence({ ...catalog, spans, spans_omitted: omitted });
  out.spans = spans.map(describe);
  const byAttempt = new Map(spans.map((span, i) => [address(span), i]));
  if (omitted) out.gaps.push(omitted + " attempts omitted");
  if (spans.some(s => s.order_state !== "recorded")) out.gaps.push("Attempt order unresolved. Rollback is unknown for affected ranks.");
  const gaps = catalog.missing_ranges;
  if (!catalog.scan_complete || gaps.length || catalog.missing_omitted) out.gaps.push("Incomplete history · " +
    (gaps.length + catalog.missing_omitted) + " gaps");
  let partialRead = partial || !!catalog.next_page_token || incompleteIds.length > 0 || invalidSpans ||
    !!catalog.missing_omitted || gaps.some(g => g.domain === "step");
  if (partialRead) out.gaps.push("Partial checkpoint window. Restoration cannot be verified.");
  /** @type {import("./recovery-components.js").Comparisons} */
  const results = new Map();
  if (comparisons?.calculation === "recovery" && comparisons.generation === generation &&
      comparisons.status === "available" && !comparisons.next_page_token) {
    for (const item of comparisons.items) {
      if (item.type !== "recovery_component" || item.value.kind !== "load") continue;
      const { event_id, name, slot } = item.value;
      const key = identity(item.rank, item.attempt, event_id) + "/" + name + "/" + slot;
      results.set(key, results.has(key) ? null : item);
    }
  }
  const descriptors = new Map(catalog.items.map(d => [d.id, d]));
  for (const d of catalog.items) {
    if (d.status !== "available") {
      const reason = typeof d.reason === "string" && /^[a-z_]{1,32}$/.test(d.reason) ? d.reason : "unreadable";
      const n = count(d.count) ? d.count : "unknown";
      if (integer(d.attempt) && Number.isInteger(d.rank)) out.gaps.push(scope(d) + " · " + reason + " · " + n + " records");
    }
  }
  const conflicts = new Set();
  /** @type {Map<string,string>} */
  const ordinals = new Map();
  const omittedAt = new Set();
  /** @type {import("./recovery-legacy.js").Carrier[]} */
  const legacy = [];
  /** @type {Map<string,Event>} */
  const events = new Map();
  /** @type {import("./recovery-components.js").Observations} */
  const observations = new Map();
  /** @type {Map<string,RecoveryRow["receipt"]>} */
  const receipts = new Map();
  for (const page of pages) {
    const item = page.descriptor;
    const { rank, attempt, name } = item;
    const descriptor = descriptors.get(item.id);
    if (descriptor?.family === "measurement" && descriptor.source === "continuity" &&
        (descriptor.kind !== "calls" || !checkpointName(descriptor.name))) continue;
    const old = item.family === "training" && item.kind === "summary" && (name === "checkpoint" || name === "resume_position");
    if (!descriptor || page.id !== item.id || page.rank !== rank || !integer(attempt) ||
        !Number.isInteger(rank) || rank < 0 || rank >= 2 ** 31 || page.generation !== generation ||
        page.history !== "historical" || page.mode !== "rows" || page.resolution !== "exact" ||
        item.attachment !== "training" || item.status !== "available" || item.reader !== "record" ||
        descriptor.rank !== rank || descriptor.attempt !== attempt || descriptor.name !== name ||
        descriptor.family !== item.family || descriptor.source !== item.source ||
        !old && (item.family !== "measurement" || item.source !== "continuity" || item.kind !== "calls" || item.version !== 1) ||
        item.entity != null || item.dimensions != null || item.population != null ||
        item.cadence != null || item.reduction != null || item.units != null) {
      out.gaps.push("Unmatched checkpoint projection");
      partialRead = true;
      continue;
    }
    if (page.projection_omitted || page.thinned || !page.next_page_token && !page.complete &&
        !page.missing_ranges?.length && !page.missing_omitted && !page.omitted && !page.items.some(s => s.omitted)) {
      out.gaps.push(scope(item) + " · Incomplete observations");
      if (!old) partialRead = true;
    }
    for (const sample of page.items) {
      const at = scope(item) + (integer(sample.step) ? " · Step " + sample.step : "");
      const valid = sample.attempt === attempt && sample.seq === null && integer(sample.step);
      if (old && valid && name === "resume_position") {
        const span = out.spans[byAttempt.get(address(item)) ?? -1];
        if (!span || !resume(span, sample)) out.gaps.push(at + " · Invalid resume position");
        continue;
      }
      if (!valid || sample.status !== "available" || sample.projection_omitted && !old || sample.metadata != null) {
        out.gaps.push(at + " · Unavailable checkpoint observation");
        continue;
      }
      if (old) {
        if (object(sample.value)) legacy.push({ item, sample, block: sample.value });
        if (!object(sample.value) || sample.projection_omitted) out.gaps.push(at + " · Partial checkpoint record");
        continue;
      }
      if (sample.omitted !== 0 && !omittedAt.has(at)) {
        omittedAt.add(at);
        out.gaps.push(at + " · Shared measurement omissions " + (count(sample.omitted) ? sample.omitted : "unknown"));
      }
      const invalid = () => out.gaps.push(at + " · Unreadable checkpoint observation");
      const cells = sample.value;
      if (!Array.isArray(cells) || !object(cells[0]) || !count(cells[0].event_id)) { invalid(); continue; }
      const fields = cells[0];
      const eventId = String(fields.event_id);
      const key = identity(rank, attempt, eventId);
      if (name === "receipt") {
        if (cells.length === 1 && exact(fields, ["event_id", "success"]) && typeof fields.success === "boolean") {
          const status = fields.success ? "completed" : "failed";
          receipts.set(key, receipts.has(key) && receipts.get(key) !== status ? "conflict" : status);
        } else invalid();
        continue;
      }
      if (name !== "save" && name !== "load") {
        const problem = name && cells.length === 2 ? observe(observations, key, name, fields, cells[1], sample.step) : "unreadable";
        if (problem) out.gaps.push(key + " · " + problem);
        continue;
      }
      const names = ["event_id", "ordinal", "group", fields.before_first === true ? "before_first" : "after_step"];
      let parent = null;
      if (name === "load") {
        names.push("saved_before_first", "remapped");
        if (typeof fields.saved_before_first !== "boolean" || typeof fields.remapped !== "boolean") { invalid(); continue; }
        if (!fields.saved_before_first && "saved_after_step" in fields) names.push("saved_after_step");
        if ("parent_id" in fields || fields.remapped) {
          names.push("parent_id", "parent_attempt", "parent_rank");
          if (!count(fields.parent_rank) || Number(fields.parent_rank) >= 2 ** 31 ||
              !count(fields.parent_attempt) || !count(fields.parent_id)) { invalid(); continue; }
          parent = identity(fields.parent_rank, fields.parent_attempt, fields.parent_id);
        }
      }
      if (cells.length !== 1 || !exact(fields, names) || !names.every(field =>
        ["before_first", "saved_before_first", "remapped"].includes(field) || count(fields[field]))) { invalid(); continue; }
      const row = eventRow(item, sample, run, generation, name, key, String(fields.ordinal), eventId);
      row.position = after(fields, "");
      if (name === "load") row.savedPosition = after(fields, "saved_");
      row.details.push(["Group", String(fields.group)]);
      const owner = address(row) + "/" + row.ordinal;
      const seen = ordinals.get(owner);
      if (seen && seen !== key) {
        conflicts.add(seen);
        conflicts.add(key);
      }
      ordinals.set(owner, key);
      const previous = events.get(key);
      const group = String(fields.group), remapped = fields.remapped === true;
      if (previous) {
        if (previous.group !== group || previous.parent !== parent || previous.remapped !== remapped ||
            previous.row.position !== row.position || previous.row.savedPosition !== row.savedPosition ||
            previous.row.ordinal !== row.ordinal || previous.row.kind !== row.kind) conflicts.add(key);
      } else events.set(key, { row, group, remapped, parent });
    }
  }
  for (const key of conflicts) {
    events.delete(key);
    out.gaps.push(key + " · Conflicting identity or producer order");
  }
  for (const [key, status] of receipts) {
    if (status === "conflict") out.gaps.push(key + " · Conflicting receipts");
    else if (events.get(key)?.row.kind !== "save") out.gaps.push(key + " · Receipt without a save");
  }
  for (const key of observations.keys()) if (!events.has(key)) out.gaps.push(key + " · Observation without an event");
  for (const { row, parent, group, remapped } of events.values()) {
    if (row.kind === "save") row.receipt = receipts.get(row.key) ?? "pending";
    else if (parent) {
      const save = events.get(parent)?.row;
      const receipt = receipts.get(parent) ?? "pending";
      row.details.push(["Named parent", parent]);
      if (conflicts.has(parent)) row.link = "conflict";
      else if (!save) row.link = partialRead ? "unknown" : "missing";
      else if (save.kind !== "save" || save.rank === row.rank && save.attempt === row.attempt &&
          BigInt(save.ordinal) >= BigInt(row.ordinal) || row.savedPosition !== "Unknown" && row.savedPosition !== save.position) {
        row.link = "conflict";
      } else {
        row.parentKey = parent;
        row.link = receipt === "completed" ? partialRead ? "unknown" : "confirmed" : receipt || "pending";
        if (row.savedPosition === "Unknown" && row.link === "confirmed") row.savedPosition = save.position;
      }
    }
    if (row.kind === "load" && !parent && row.savedPosition !== "Unknown") {
      const here = byAttempt.get(address(row));
      for (const { row: save } of events.values()) {
        if (save.kind !== "save" || save.position !== row.savedPosition || save.rank !== row.rank) continue;
        const prior = byAttempt.get(address(save));
        if (row.attempt === save.attempt ? BigInt(save.ordinal) < BigInt(row.ordinal) :
            prior !== undefined && here !== undefined && prior < here && spans[prior].order_state === "recorded" &&
            spans[here].order_state === "recorded") row.candidates.push(save.key);
      }
    }
    const source = parent && events.get(parent);
    const mapped = row.link === "confirmed" && !!source && (remapped || source.group === group && source.row.rank === row.rank);
    if (row.link === "confirmed") row.details.push(["Membership", mapped ? remapped ? "Remapped" : "Matched" : "Remap required"]);
    components(row, observations, mapped, out.gaps, results);
    out.rows.push(row);
  }
  legacyEvents(legacy, out, incompleteIds);
  for (const row of out.rows) {
    const span = spans[byAttempt.get(address(row)) ?? -1];
    if (!span || span.order_state !== "recorded") {
      row.displaced = null;
      delete row.target.displaced;
    }
  }
  out.rows.sort((a, b) => a.rank - b.rank ||
    (byAttempt.get(address(a)) ?? spans.length) - (byAttempt.get(address(b)) ?? spans.length) ||
    (a.ordinal === "—" || b.ordinal === "—" ? 0 : Number(BigInt(a.ordinal) - BigInt(b.ordinal))));
  attemptBands(spans, out.spans);
  out.complete = !out.gaps.length;
  return out;
}

/** @param {RecoveryEvidence} evidence @param {Selection} selection */
export function recoverySelection(evidence, selection) {
  const target = selection.pin ?? selection.preview;
  const pin = target?.run === evidence.run && target.occurrence?.startsWith("checkpoint/") ? target : null;
  const index = pin ? evidence.rows.findIndex(row => row.key === pin.occurrence && row.rank === pin.rank &&
    row.attempt === pin.sample.attempt && row.attached === pin.sample.step &&
    (pin.id === undefined || row.target.id === pin.id) && row.target.sample.ordinal === pin.sample.ordinal) : -1;
  return { selected: evidence.rows[index] ?? null, lost: !!pin && index === -1,
    previous: evidence.rows[index - 1] ?? null, next: evidence.rows[index + 1] ?? null };
}

/** @param {RecoveryEvidence} model */
export function checkpointOverview(model) {
  const saves = model.rows.filter(row => row.kind === "save");
  const loads = model.rows.filter(row => row.kind === "load");
  const parts = loads.flatMap(row => row.components);
  const locations = new Set(model.rows.map(row => row.rank + "/" + row.attempt));
  const origin = model.rows[0];
  const scope = locations.size === 1 ? "Rank " + origin.rank + " · Attempt " + origin.attempt : null;
  const states = ["mismatch","incompatible","unverified","verified"].flatMap(state => {
    const n = parts.filter(part => part.result === state).length;
    return n ? [n + " " + state] : [];
  });
  const unknown = parts.filter(part => !part.result).length;
  if (unknown) states.push(unknown + " without result");
  const receipts = saves.filter(row => row.receipt === "completed").length;
  return { scope, saves:saves.length, loads:loads.length, receipts,
    restoration: !loads.length ? null : states.join(" · ") || "No component results" };
}

/** @param {RecoverySpanWire[]} spans @param {RecoveryEvidence["spans"]} rows */
function attemptBands(spans, rows) {
  /** @type {Map<number,{first:bigint, end:bigint}>} */
  const scales = new Map();
  for (const {rank, first_step, last_step, order_state} of spans) {
    if (order_state !== "recorded" || first_step == null || last_step == null) continue;
    const first = BigInt(first_step), end = BigInt(last_step) + 1n;
    const scale = scales.get(rank) ?? {first, end};
    if (first < scale.first) scale.first = first;
    if (end > scale.end) scale.end = end;
    scales.set(rank, scale);
  }
  for (const [i, {rank, first_step, last_step, cutoff}] of spans.entries()) {
    const row = rows[i];
    const scale = scales.get(rank);
    if (!scale || row.displaced == null || first_step == null || last_step == null) continue;
    /** @param {bigint} step */
    const at = step => Number(step - scale.first) / Number(scale.end - scale.first);
    const from = at(BigInt(first_step)), to = at(BigInt(last_step) + 1n);
    row.band = {from, to};
    if (row.displaced && cutoff != null) row.band.rollback = Math.max(from, at(BigInt(cutoff)));
    if (row.resumeStep != null) {
      const step = BigInt(row.resumeStep);
      if (step >= scale.first && step < scale.end) row.band.resume = at(step);
    }
  }
}
