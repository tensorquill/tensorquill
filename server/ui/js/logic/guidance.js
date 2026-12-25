// The guidance a judge's report stores with an incident, laid out for the incident page: its nine parts in the order
// the guidance gives them, each a heading and lines of text, or one sentence that says why none is shown. Every line is
// the stored text, or a stored value under the label the command's `--guidance` gives it; the page makes no guidance of
// its own, and a value the guidance does not give reads as not known, never as another step's, attempt's or rank's.
// A part longer than GUIDANCE_SHOWN lines shows that many, and the rest under a fold, no line left out; the parts that
// limit what may be concluded (coverage limits, what cannot be concluded, incomplete evidence) are never folded.
// The guidance is shown only when every element the page reads is of the type the judge writes, at every depth:
// otherwise none of it is, so that a guidance cut or bent by another writer never reads as whole. A key the page does
// not read is left alone.
// A character that is not printable (a control character, a mark that turns the reading direction) is given as its
// escape, as the judge already gives it in what it stores; text that is already printable is shown as stored.

import { formatStep, moreText } from "./words.js";

export const GUIDANCE_HEADINGS = ["Observed", "Supporting measurements", "Location and batch", "Timing", "Coverage limits",
  "Possible explanations", "Next check", "Cannot conclude", "Incomplete evidence"];

export const GUIDANCE_NONE = "No guidance is stored with this incident. The judge stores none for some kinds of incident; " +
  "for the others it was cut to fit the server's size limit, or none could be made.";
export const GUIDANCE_UNREAD = "The guidance stored with this incident is not in the form this page reads (guidance version 1), so it is not shown.";

export const GUIDANCE_SHOWN = 40;
const WHOLE = ["Coverage limits", "Cannot conclude", "Incomplete evidence"];

const ESCAPES = { "\t": "\\t", "\n": "\\n", "\r": "\\r" };

export function visibleText(value) {
  return String(value).replace(/(?! )[\p{C}\p{Z}]/gu, (c) => {
    if (ESCAPES[c]) return ESCAPES[c];
    const code = c.codePointAt(0);
    const hex = code.toString(16).padStart(code < 0x100 ? 2 : code < 0x10000 ? 4 : 8, "0");
    return (code < 0x100 ? "\\x" : code < 0x10000 ? "\\u" : "\\U") + hex;
  });
}

function shown(value) {
  return visibleText(typeof value === "string" ? value : JSON.stringify(value) ?? "null");
}

const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const list = (value) => (Array.isArray(value) ? value : []);
const known = (n) => Number.isSafeInteger(n);

// The types the judge writes, for every element the page reads: "text", "step" (a whole number) and "list" (any list),
// with "?" for one that may be null, a list of one type as [type], and an object as the types of its keys. A fact, a
// hypothesis and an entry of next_check.inspect may be anything: one that is not as the judge writes it is shown as JSON.
const SHAPE = {
  guidance_version: 1,
  observed: { summary: "text", facts: ["any"] },
  supporting_measurements: [{ name: "text", status: "text", step: "step?", note: "text?" }],
  location: {
    scope: "text", rank: "step?", ranks: ["step"], attempt: "step?", step: "step?", entities: "object",
    microbatch: { status: "text", batch_hash: "text?", microbatches: "step?", train_batches: "step?", step_skipped: "flag?",
      references: "list", incomplete_reasons: ["text"] },
  },
  timing: { first_affected_step: "step?", detected_at_step: "step?", through_step: "step?", lag_kind: "text", lag_basis: "text?", interval_note: "text?" },
  coverage_limits: {
    proven_tier: "text", kind_check_state: "text", report_freshness: "text", scope_limit: "text?", sampling_cadence_note: "text?",
    missing_ranks: ["step"], stopped_ranks: ["step"],
    not_checked_reasons: [{ check: "text", reason: "text", records: "step?", first_step: "step?", parameters: ["text"], ranks: ["step"] }],
  },
  hypotheses: { disclaimer: "text", items: ["any"] },
  next_check: { action: "text", inspect: ["any"], what_it_separates: "text" },
  cannot_conclude: ["text"],
  incomplete_evidence_notes: ["text"],
};

const CO_OCCURRING = { rank: "step", attempt: "step?", step: "step", batch_comparison: "text",
  members: [{ kind: "text", category: "text?", class: "text", microbatch_status: "text" }] };

function fits(value, shape) {
  if (Array.isArray(shape)) return Array.isArray(value) && value.every((item) => fits(item, shape[0]));
  if (isObject(shape)) return isObject(value) && Object.entries(shape).every(([key, inner]) => fits(value[key], inner));
  if (typeof shape !== "string") return value === shape;
  if (shape.endsWith("?") && value === null) return true;
  const type = shape.replace("?", "");
  return type === "any" || (type === "text" && typeof value === "string") || (type === "step" && known(value)) ||
    (type === "flag" && typeof value === "boolean") || (type === "list" && Array.isArray(value)) || (type === "object" && isObject(value));
}

function readable(g) {
  return fits(g, SHAPE) && g.supporting_measurements.every((entry) => entry.name !== "co_occurring_at_step" || fits(entry.value, CO_OCCURRING));
}

function folded(heading, lines) {
  const summary = moreText(lines.length, GUIDANCE_SHOWN, "more line", "more lines");
  return { heading, lines: lines.slice(0, GUIDANCE_SHOWN), more: summary ? { summary, lines: lines.slice(GUIDANCE_SHOWN) } : null };
}

function where(place) {
  const ranks = list(place.ranks).filter(known);
  const who = known(place.rank) ? "rank " + place.rank : ranks.length ? "ranks " + ranks.join(", ") : "no rank named";
  const attempt = known(place.attempt) ? "attempt " + place.attempt : "no attempt named";
  const step = known(place.step) ? "step " + formatStep(place.step) : "no step named";
  return [who, attempt, step];
}

function measurement(entry) {
  if (!isObject(entry)) return shown(entry);
  const at = known(entry.step) ? " at step " + formatStep(entry.step) : "";
  const value = entry.value;
  if (entry.name === "co_occurring_at_step" && isObject(value)) {
    const members = list(value.members).map((m) => shown(m?.kind) + (m?.category ? " " + shown(m.category) : "") +
      " (" + shown(m?.class) + ", batch " + shown(m?.microbatch_status) + ")").join("; ");
    const attempt = known(value.attempt) ? "attempt " + value.attempt : "no attempt shared by every member";
    return shown(entry.name) + " (" + shown(entry.status) + ")" + at + ": rank " + shown(value.rank) + ", " + attempt +
      ", step " + (known(value.step) ? formatStep(value.step) : "not known") + "; also recorded on this update: " + members + ". " + shown(entry.note);
  }
  return shown(entry.name) + " (" + shown(entry.status) + ")" + at + (value !== null && value !== undefined ? ": " + shown(value) : "") +
    (entry.note ? ". " + shown(entry.note) : "");
}

function location(g) {
  const place = g.location;
  const batch = place.microbatch;
  const lines = ["Scope " + shown(place.scope) + "; " + where(place).join("; ")];
  if (batch.status !== "not_applicable") {
    const noted = known(batch.microbatches) && known(batch.train_batches) ? "; " + batch.train_batches + " of " + batch.microbatches + " microbatches noted" : "";
    lines.push("Batch: " + shown(batch.status) + (batch.batch_hash ? "; hash " + shown(batch.batch_hash) : "") + noted +
      (batch.step_skipped ? "; update skipped" : "") +
      (list(batch.incomplete_reasons).length ? "; incomplete (" + list(batch.incomplete_reasons).map(shown).join(", ") + ")" : ""));
    if (list(batch.references).length) lines.push("References: " + shown(batch.references));
  }
  const named = Object.entries(isObject(place.entities) ? place.entities : {}).filter(([, found]) => found && (!Array.isArray(found) || found.length));
  if (named.length) lines.push("Entities: " + named.map(([name, found]) => shown(name) + " " + shown(found)).join("; "));
  return lines;
}

function timing(t) {
  const steps = [known(t.first_affected_step) ? "first affected step " + formatStep(t.first_affected_step) : "first affected step not known",
    known(t.detected_at_step) ? "detected at step " + formatStep(t.detected_at_step) : "detection step not known"];
  if (known(t.through_step)) steps.push("through step " + formatStep(t.through_step));
  steps.push("lag " + shown(t.lag_kind));
  return [steps.join("; "), ...[t.lag_basis, t.interval_note].filter((w) => typeof w === "string" && w).map(shown)];
}

function limits(c) {
  const lines = ["Proven tier " + shown(c.proven_tier) + "; kind check " + shown(c.kind_check_state) + "; report " + shown(c.report_freshness)];
  for (const words of [c.scope_limit, c.sampling_cadence_note]) if (typeof words === "string" && words) lines.push(shown(words));
  for (const r of list(c.not_checked_reasons)) {
    if (!isObject(r)) continue;
    const on = list(r.ranks).length ? " on rank(s) " + list(r.ranks).map(shown).join(", ") : "";
    lines.push("Not checked" + on + " (" + shown(r.check) + "): " + shown(r.reason) + (known(r.records) ? "; " + r.records + " record(s)" : "") +
      (known(r.first_step) ? "; from step " + formatStep(r.first_step) : "") + (list(r.parameters).length ? "; parameters " + shown(r.parameters) : ""));
  }
  if (list(c.missing_ranks).length) lines.push("Missing ranks: " + list(c.missing_ranks).map(shown).join(", "));
  if (list(c.stopped_ranks).length) lines.push("Stopped ranks: " + list(c.stopped_ranks).map(shown).join(", "));
  return lines;
}

// What the incident page shows of an incident's stored guidance: `{ sentence }` where none is shown, else `{ parts }`,
// each `{ heading, lines, more }` in the order of GUIDANCE_HEADINGS, `more` being `{ summary, lines }` or null.
export function guidanceView(incident) {
  const g = incident?.guidance;
  if (g === undefined || g === null) return { sentence: GUIDANCE_NONE, parts: [] };
  if (!readable(g)) return { sentence: GUIDANCE_UNREAD, parts: [] };
  const check = g.next_check;
  const bodies = [
    [shown(g.observed.summary), ...g.observed.facts.map((f) => (isObject(f) ? shown(f.label) + ": " + shown(f.value) + " [" + shown(f.source_field) + "]" : shown(f)))],
    g.supporting_measurements.length ? g.supporting_measurements.map(measurement) : ["none"],
    location(g),
    timing(g.timing),
    limits(g.coverage_limits),
    [shown(g.hypotheses.disclaimer), ...g.hypotheses.items.map((item) => shown(isObject(item) ? item.statement : item))],
    [shown(check.action), ...(Array.isArray(check.inspect) ? ["Inspect: " + check.inspect.map(shown).join("; ")] : []),
      ...(typeof check.what_it_separates === "string" ? ["Separates: " + shown(check.what_it_separates)] : [])],
    g.cannot_conclude.map(shown),
    g.incomplete_evidence_notes.length ? g.incomplete_evidence_notes.map(shown) : ["nothing noted"],
  ];
  return { sentence: null, parts: GUIDANCE_HEADINGS.map((heading, i) => (WHOLE.includes(heading) ? { heading, lines: bodies[i], more: null } : folded(heading, bodies[i]))) };
}
