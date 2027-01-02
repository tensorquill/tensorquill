/** @import { RunStatus } from "../../../types/api.js" */
/** @import { Stale } from "../../../types/app.js" */
/** @import { GuidanceFields, Incident, JoinedRank, Report } from "../../../types/evidence.js" */

// The guidance a judge's report stores with an incident, laid out for the incident page: its nine parts in the order
// the guidance gives them, each a heading and lines of text, or one sentence that says why none is shown. Every line is
// approved text, or a safe value under the label the command's `--guidance` gives it; the page makes no guidance of
// its own, and a value the guidance does not give reads as not known, never as another step's, attempt's or rank's.
// Keep each coverage and warning line present. Other sections fold after GUIDANCE_SHOWN lines.
// The reader bounds sanitized text before the view offers expansion of a long line.
// The guidance is shown only when every element the page reads is of the type the judge writes, at every depth:
// otherwise none of it is, so that a guidance cut or bent by another writer never reads as whole. A key the page does
// not read is left alone.
// A character that is not printable (a control character, a mark that turns the reading direction) is given as its
// escape. Batch reference contents and private labels remain outside the displayed record.

import { capital, privateField, recordedIdentifier, reportName, hasPrivateName, privateReportLabel, protectedNames, formatStep, moreText, plural, rankList } from "./words.js";
import { fieldRole, numericEvidence } from "./kinds.js";
import { rankLocator, withheld } from "./routes.js";
import { lastKnown } from "./freshness.js";
import { isIncidentStep, LIVENESS_KINDS, sameEvidence } from "./incidents.js";
import { atLastStatus, attemptWords, heardAt, neverConnected, rankStateText, unknownFreshness, unwatched, validTime } from "./ranks.js";
import { PARTS_CHANGED, partsChanged, READS_PENDING, reportMatchesAttempt } from "./reports.js";

export const GUIDANCE_HEADINGS = ["Observed", "Supporting measurements", "Location and batch", "Timing", "Coverage limits",
  "Possible explanations", "Next check", "Cannot conclude", "Incomplete evidence"];

export const GUIDANCE_NONE = "No guidance is stored with this incident. The judge stores none for some kinds of incident; " +
  "for the others it was cut to fit the server's size limit, or none could be made.";
export const GUIDANCE_UNREAD = "The guidance stored with this incident is not in the form this page reads (guidance version 1), so it is not shown.";

const GRADIENT_UNAVAILABLE = "Gradient guidance unavailable. The current rank report did not confirm the boundary.";
export const GUIDANCE_SHOWN = 40;
const WHOLE = ["Coverage limits", "Cannot conclude", "Incomplete evidence"];

/** @type {Record<string, string>} */
const ESCAPES = { "\t": "\\t", "\n": "\\n", "\r": "\\r" };

/** @param {unknown} value */
export function visibleText(value) {
  return String(value).replace(/(?! )[\p{C}\p{Z}]/gu, (c) => {
    if (ESCAPES[c]) return ESCAPES[c];
    const code = /** @type {number} */ (c.codePointAt(0));
    const hex = code.toString(16).padStart(code < 0x100 ? 2 : code < 0x10000 ? 4 : 8, "0");
    return (code < 0x100 ? "\\x" : code < 0x10000 ? "\\u" : "\\U") + hex;
  });
}

const PRIVATE = "Private detail withheld.";
/** @param {string} text @param {number} [limit] @param {string[]} [hidden] */
export function evidencePreview(text, limit = 160, hidden = []) {
  if (withheld(text) || hasPrivateName(text, hidden) ||
      /\b(?:password|secret|token|api[_ -]?key|sample[_ -]?ids?|prompt|hostname)\s*[:=]/i.test(text)) return PRIVATE;
  const safe = Array.from(visibleText(text));
  return safe.length > limit ? safe.slice(0, limit - 1).join("") + "…" : safe.join("");
}

/** @param {object} value */
function sensitive(value) {
  return Object.entries(value).some(([key, v]) =>
    ["name", "label", "source_field", "metric_name", "scalar_name", "metric", "scalar"].includes(key) && typeof v === "string" && (privateField(v) || hasPrivateName(v)));
}

/** @param {unknown} v @returns {v is number} */
const finite = v => typeof v === "number" && Number.isFinite(v);

// Closed settings from resume_config.FIELDS. Neither a class name nor a sidecar is a display value.
const sizes = new Set(["grad_accum", "micro_batch_size", "process_batch_size", "data_parallel_size", "global_batch_size",
  "tensor_parallel_size", "pipeline_parallel_size", "warmup_steps", "total_steps", "seq_length"]);
const choices = new Map([
  ["precision", "fp32 bf16_mixed fp16_mixed bf16_true fp16_true fp8_mixed bf16-mixed fp16-mixed bf16-true fp16-true"],
  ["param_dtype", "float32 bfloat16 float16 float64"],
  ["optimizer", "adamw adamw_8bit adamw_8bit_paged adamw_paged lion adam sgd adafactor adagrad adadelta adamax nadam " +
    "radam rmsprop rprop lbfgs asgd sparseadam lamb muon lomo adalomo galore_adamw schedule_free_adamw schedule_free_sgd apollo_adamw"],
  ["scheduler", "linear cosine cosine_with_restarts polynomial constant constant_with_warmup inverse_sqrt " +
    "reduce_lr_on_plateau cosine_with_min_lr cosine_warmup_with_min_lr warmup_stable_decay lambda_lr multiplicative_lr " +
    "step_lr multi_step_lr constant_lr linear_lr exponential_lr sequential_lr polynomial_lr cosine_annealing_lr " +
    "chained_scheduler cyclic_lr one_cycle_lr cosine_annealing_warm_restarts"],
]);
const settings = new Set([...sizes, ...choices.keys(), "max_grad_norm", "learning_rate", "weight_decay", "betas",
  "eps", "momentum", "nesterov", "packing"]);

/** @param {string} field @param {unknown} value */
function settingValue(field, value) {
  if (sizes.has(field)) return isIncidentStep(value) ? value : PRIVATE;
  const codes = choices.get(field);
  if (codes) return typeof value === "string" && codes.split(" ").includes(value) ? value : PRIVATE;
  if (field === "max_grad_norm") return finite(value) ? value : PRIVATE;
  if (field === "packing") return typeof value === "boolean" ? value : PRIVATE;
  /** @param {unknown} v */
  const valid = v => field === "nesterov" ? typeof v === "boolean" :
    field === "betas" ? Array.isArray(v) && v.length === 2 && v.every(finite) : finite(v);
  return valid(value) || Array.isArray(value) && value.length > 0 && value.length <= 16 && value.every(valid) ? value : PRIVATE;
}

/** @param {string} key @param {unknown} value */
function comparison(key, value) {
  if (!Array.isArray(value)) return undefined;
  if (key === "only_saved" || key === "only_current") return value.map(name => settings.has(name) ? name : PRIVATE);
  return value.map(change => {
    if (!isObject(change) || sensitive(change) || typeof change.field !== "string" || !settings.has(change.field)) {
      return { field: PRIVATE, saved: PRIVATE, current: PRIVATE };
    }
    const { field, saved, current } = change;
    return { field, saved: settingValue(field, saved), current: settingValue(field, current) };
  });
}

const planKeys = ["microbatches", "rows", "examples", "updates", "tail", "scope"];

/** @param {unknown} plan */
function validPlan(plan) {
  if (!isObject(plan) || typeof plan.microbatches === "number" && plan.microbatches > 1 && !("tail" in plan)) return false;
  return Object.entries(plan).every(([key, value]) => planKeys.includes(key) &&
    (key === "scope" ? value === "rank" || value === "job" : key === "tail" ? value === "drop" || value === "flush" ||
      value === "carry" : isIncidentStep(value) && value > 0));
}

/** @param {string} key @param {unknown} value @param {unknown} ranks */
function planComparison(key, value, ranks) {
  if (!Array.isArray(value) || !value.length) return undefined;
  if (key === "keys") return value.every(name => planKeys.includes(name)) ? value : undefined;
  const listed = new Set();
  const groups = [];
  for (const group of value) {
    if (!isObject(group) || !Array.isArray(group.ranks) || !group.ranks.length || !validPlan(group.plan)) return undefined;
    for (const rank of group.ranks) {
      if (!rankLocator(rank) || listed.has(rank)) return undefined;
      listed.add(rank);
    }
    groups.push({ ranks: group.ranks, plan: group.plan });
  }
  return groups.length > 1 && (ranks === undefined || Array.isArray(ranks) && listed.size === ranks.length &&
    new Set(ranks).size === ranks.length && ranks.every(rank => listed.has(rank))) ? groups : undefined;
}

/** @param {unknown} map @param {unknown} ranks */
function planCounts(map, ranks) {
  if (!isObject(map)) return false;
  const keys = Object.keys(map);
  return keys.length > 0 && keys.every(rank => rankLocator(Number(rank)) && String(Number(rank)) === rank && isIncidentStep(map[rank])) &&
    (ranks === undefined || Array.isArray(ranks) && ranks.length === keys.length && new Set(ranks).size === keys.length &&
      ranks.every(rank => rankLocator(rank) && Object.hasOwn(map, rank)));
}

/** @param {unknown} value @param {boolean} [fallback] @param {number} [depth]
 * @param {"resume_incomplete" | "resume_config_mismatch" | "component"} [owner] @param {string[]} [labels] @returns {unknown} */
export function evidenceFields(value, fallback = false, depth = 0, owner = undefined, labels = protectedNames(value)) {
  if (typeof value === "string") return evidencePreview(value, 160, labels);
  if (!value || typeof value !== "object") return value;
  if (depth > 6) return PRIVATE;
  /** @param {unknown} v @returns {unknown} */
  const nested = v => evidenceFields(v, false, depth + 1, undefined, labels);
  if (Array.isArray(value)) return value.map(nested);
  const hidden = sensitive(value);
  /** @type {Record<string, unknown>} */
  const result = {};
  for (const [key, v] of Object.entries(value)) {
    const role = fieldRole(key);
    if (!role || fallback && role !== "observation" && role !== "threshold") continue;
    if (numericEvidence(role)) {
      const marker = key === "value" && typeof v === "string" && /^(?:nan|[+-]?inf(?:inity)?)$/i.test(v);
      if (marker && !fallback) result[key] = v;
      else if (hidden && role !== "threshold") continue;
      else if (v === null && !fallback) result[key] = null;
      else if (finite(v) && (!fallback || Math.abs(v) <= Number.MAX_SAFE_INTEGER) &&
          (role !== "count" || Number.isSafeInteger(v) && v >= 0)) result[key] = v;
      continue;
    }
    if (hidden && role !== "scope" && key !== "kind" && key !== "class") {
      if (key === "name") result[key] = PRIVATE;
      continue;
    }
    if (owner === "resume_incomplete" && key === "after_step") {
      if (typeof v === "boolean") result[key] = v;
      continue;
    }
    if (role === "comparison") {
      const safe = owner === "resume_config_mismatch" ? comparison(key, v) : undefined;
      if (safe !== undefined) result[key] = safe;
      continue;
    }
    if (role === "plan") {
      if (depth !== 0 || !("kind" in value) || value.kind !== "batch_plan_mismatch") continue;
      const ranks = "ranks" in value ? value.ranks : undefined;
      if (key === "by_rank") {
        if (planCounts(v, ranks)) result[key] = v;
      } else if ("category" in value && value.category === "plan_inconsistent") {
        const safe = planComparison(key, v, ranks);
        if (safe) result[key] = safe;
      }
      continue;
    }
    if (role === "optimizerStep" || role === "schedulerStep") {
      if (owner !== "component" || !("component" in value)) continue;
      if (role === "schedulerStep" ? value.component !== "scheduler" : value.component !== "optimizer") continue;
      if (key === "steps_after" || key === "checkpoint_steps") {
        if (Array.isArray(v) && v.length && v.every(finite)) result[key] = v;
      } else if (key === "first_loaded_at" || role === "schedulerStep" ? isIncidentStep(v) : finite(v)) result[key] = v;
      continue;
    }
    if (v === null) {
      result[key] = null;
      continue;
    }
    switch (role) {
      case "scope":
        if (Number.isSafeInteger(v)) result[key] = v;
        break;
      case "flag":
        if (typeof v === "boolean") result[key] = v;
        break;
      case "identity":
        if (Number.isSafeInteger(v) || typeof v === "string") result[key] = nested(v);
        break;
      case "digest":
        if (typeof v === "string" && /^(?:v[23]:)?[a-f\d]{16}$/i.test(v)) result[key] = v;
        break;
      case "label": case "declaration":
        if (typeof v !== "string") break;
        if (key === "stat" && v !== "abs_max/std" && !reportName(v)) result[key] = PRIVATE;
        else if (["module", "parameter", "router", "block", "name"].includes(key) && privateReportLabel(v)) result[key] = PRIVATE;
        else result[key] = evidencePreview(v, 160, ["sentence", "reason", "note", "limits"].includes(key) ? labels : []);
        break;
      case "textList":
        if (Array.isArray(v) && v.every(item => typeof item === "string")) result[key] = v.map(item =>
          key !== "reasons" && privateReportLabel(item) ? PRIVATE : nested(item));
        break;
      case "vector": case "countOrList":
        if (Array.isArray(v) && v.every(finite) || role === "countOrList" && finite(v)) result[key] = v;
        break;
      case "container":
        if (isObject(v)) result[key] = nested(v);
        break;
      case "ranked":
        if (key === "step_skipped" && typeof v === "boolean") result[key] = v;
        if (isObject(v)) result[key] = Object.fromEntries(Object.entries(v).filter(([rank, n]) =>
          /^\d+$/.test(rank) && (key === "step_skipped" ? typeof n === "boolean" : Number.isSafeInteger(n))));
        break;
      case "records":
        if (key === "changes" && depth === 0 && "kind" in value && Array.isArray(v) &&
            (value.kind === "resume_incomplete" || value.kind === "resume_config_mismatch")) {
          const kind = value.kind;
          result[key] = v.filter(isObject).map(change => evidenceFields(change, false, depth + 1, kind, labels));
        } else if (key === "findings" && owner === "resume_incomplete" && Array.isArray(v)) {
          result[key] = v.filter(isObject).map(component => evidenceFields(component, false, depth + 1, "component", labels));
        } else if (Array.isArray(v)) result[key] = v.filter(item => finite(item) || isObject(item)).map(nested);
        else if (key === "group" && isObject(v)) result[key] = nested(v);
        else if (key === "violations" && Number.isSafeInteger(v)) result[key] = v;
        break;
      case "onsets":
        if (Array.isArray(v)) result[key] = v.filter(row => isObject(row) && isIncidentStep(row.step)).map(nested);
        break;
      case "namedValues": case "names":
        if (role === "names" && Array.isArray(v)) result[key] = v.filter(item => typeof item === "string" || isObject(item)).map(item =>
          typeof item === "string" && privateReportLabel(item)
            ? PRIVATE : nested(item));
        else if (isObject(v)) {
          const named = [];
          for (const [name, entry] of Object.entries(v)) {
            if (!reportName(name)) continue;
            if (role === "namedValues") {
              if (!isIncidentStep(entry)) continue;
              if (key === "classed_at" && "step" in value && (!isIncidentStep(value.step) || entry < value.step)) continue;
              named.push([name, entry]);
            } else if (key === "numbers" && isObject(entry)) {
              const ranks = Object.entries(entry).filter(([rank, facts]) => /^\d+$/.test(rank) && isObject(facts));
              if (ranks.length) named.push([name, Object.fromEntries(ranks.map(([rank, facts]) => [rank, nested(facts)]))]);
            } else if (isObject(entry)) named.push([name, nested(entry)]);
          }
          result[key] = Object.fromEntries(named);
        }
        break;
    }
  }
  return result;
}

/** @param {unknown} value */
function shown(value) {
  if (typeof value === "string") return evidencePreview(value, 2048);
  return visibleText(JSON.stringify(evidenceFields(value)) ?? "null");
}

/** @param {unknown} value @returns {value is Record<string, unknown>} */
const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
/** @template T @param {T[] | undefined} value @returns {T[]} */
const list = (value) => (Array.isArray(value) ? value : []);
/** @param {unknown} n @returns {n is number} */
const known = (n) => Number.isSafeInteger(n);

// The types the judge writes, for every element the page reads: "text", "step" (a whole number) and "list" (any list),
// with "?" for one that may be null, a list of one type as [type], and an object as the types of its keys. A fact, a
// hypothesis and an entry of next_check.inspect may be anything: one that is not as the judge writes it is shown as JSON.
const SHAPE = /** @type {const} */ ({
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
});

const CO_OCCURRING = /** @type {const} */ ({ rank: "step", attempt: "step?", step: "step", batch_comparison: "text",
  members: [{ kind: "text", category: "text?", class: "text", microbatch_status: "text" }] });

/** @typedef {GuidanceFields<typeof SHAPE>} Fields */
/** @typedef {Fields["supporting_measurements"][number] & {value?: unknown}} Measurement */
/** @typedef {Omit<Fields, "supporting_measurements"> & {supporting_measurements: Measurement[]}} Guidance */

/** @param {unknown} value @param {unknown} shape @returns {boolean} */
function fits(value, shape) {
  if (Array.isArray(shape)) return Array.isArray(value) && value.every((item) => fits(item, shape[0]));
  if (isObject(shape)) return isObject(value) && Object.entries(shape).every(([key, inner]) => fits(value[key], inner));
  if (typeof shape !== "string") return value === shape;
  if (shape.endsWith("?") && value === null) return true;
  const type = shape.replace("?", "");
  return type === "any" || (type === "text" && typeof value === "string") || (type === "step" && known(value)) ||
    (type === "flag" && typeof value === "boolean") || (type === "list" && Array.isArray(value)) || (type === "object" && isObject(value));
}

/** @param {unknown} g @returns {g is Guidance} */
function readable(g) {
  return fits(g, SHAPE) && /** @type {Guidance} */ (g).supporting_measurements.every((entry) => entry.name !== "co_occurring_at_step" || fits(entry.value, CO_OCCURRING));
}

/** @param {string} heading @param {string[]} lines */
function folded(heading, lines) {
  const summary = moreText(lines.length, GUIDANCE_SHOWN, "more line", "more lines");
  return { heading, lines: lines.slice(0, GUIDANCE_SHOWN), more: summary ? { summary, lines: lines.slice(GUIDANCE_SHOWN) } : null };
}

/** @param {Guidance["location"]} place */
function where(place) {
  const ranks = list(place.ranks).filter(known);
  const who = known(place.rank) ? "rank " + place.rank : ranks.length ? "ranks " + ranks.join(", ") : "no rank named";
  const attempt = known(place.attempt) ? "attempt " + place.attempt : "no attempt named";
  const step = known(place.step) ? "step " + formatStep(place.step) : "no step named";
  return [who, attempt, step];
}

/** @param {unknown} data */
function overloadRule(data) {
  if (!isObject(data) || sensitive(data)) return undefined;
  const { rule, threshold, chance, drop, jump } = data;
  if ((rule === "share" || rule === "collapse") && finite(threshold)) return { rule, threshold };
  if (rule === "traffic" && finite(threshold) && finite(chance)) return { rule, threshold, chance };
  if (rule === "diversity_drop" && finite(drop) && finite(jump)) return { rule, drop, jump };
  return undefined;
}

// The listing can collapse duplicates. Only the current rank report can corroborate a positive boundary.
/** @param {Incident} incident @param {Report | "pending"} [report] */
export function gradientOwnerNotice(incident, report) {
  if (report === "pending") return "Checking gradient guidance against the rank report.";
  const g = incident.guidance;
  if (report && !report.behind && !report.history_changed && readable(g) &&
      typeof report.gradient_layout_digest === "string" && /^[0-9a-f]{16}$/.test(report.gradient_layout_digest) &&
      report.incidents.filter(item => item?.kind === "non_finite").length === 1 &&
      sameEvidence(report.gradient_boundary, {
        run_id: report.run_id, rank: g.location.rank, attempt: g.location.attempt, step: g.location.step,
        value: g.supporting_measurements.find(entry => entry.name === "evidence.gradient_boundary")?.value,
      })) return null;
  return GRADIENT_UNAVAILABLE;
}

/** @param {Measurement} entry @param {Incident} incident @param {Guidance["location"]} place */
function gradientBoundary(entry, incident, place) {
  const value = entry.value;
  if (incident.kind !== "non_finite" || !isObject(value)) return null;
  if (entry.status === "unavailable") {
    const { reason } = value;
    if (value.status !== "unavailable" || Object.keys(value).length !== 2 || typeof reason !== "string" ||
        !["evidence_missing", "ambiguous_step", "layout_unavailable", "incomplete_coverage", "forward_unavailable",
          "non_finite_forward", "non_finite_loss", "skipped_update", "no_boundary", "identity_mismatch"].includes(reason)) return null;
    return { lead: null, lines: ["Gradient boundary unavailable · " + reason.replace("non_finite", "non-finite").replaceAll("_", " ") + "."] };
  }
  const { batch, gradients } = incident;
  if (entry.status !== "present" || value.status !== "observed" || Object.keys(value).length !== 8 ||
      !batch || !isIncidentStep(place.rank) || !isIncidentStep(place.attempt) || !isIncidentStep(place.step) ||
      place.scope !== "rank" || place.ranks.length !== 1 || place.ranks[0] !== place.rank ||
      batch.rank !== place.rank || batch.attempt !== place.attempt || batch.step !== place.step ||
      incident.rank !== undefined && incident.rank !== place.rank || incident.attempt !== undefined && incident.attempt !== place.attempt ||
      incident.step !== place.step || entry.step !== place.step || place.microbatch.step_skipped ||
      incident.step_skipped !== undefined && incident.step_skipped !== false || batch.step_skipped !== null && batch.step_skipped !== false ||
      incident.training_loss !== undefined || !Array.isArray(incident.layers) || incident.layers.length || !Array.isArray(gradients)) return null;
  const { affected, finite, boundary, coverage, examples, timing, shared } = value;
  if (!Array.isArray(affected) || !Array.isArray(finite) || !Array.isArray(boundary) ||
      ![affected, finite, boundary].every(pair => pair.length === 2 && pair.every(isIncidentStep)) ||
      !isObject(coverage) || Object.keys(coverage).length !== 5 || typeof shared !== "boolean" ||
      timing !== "optimizer_pre" && timing !== "unknown") return null;
  const { blocks, observed, expected, frozen, non_finite } = coverage;
  const start = finite[0];
  if (gradients.length > 1025) return null;
  const names = new Set(gradients);
  if (names.size !== gradients.length) return null;
  names.delete("<total before clipping>");
  for (const name of names) {
    if (typeof name !== "string" || !/^[\p{L}\p{N}_.-]{1,128}$/u.test(name) || !recordedIdentifier(name)) return null;
  }
  if (!isIncidentStep(blocks) || !isIncidentStep(observed) || !isIncidentStep(expected) ||
      !isIncidentStep(frozen) || !isIncidentStep(non_finite) ||
      start < 1 || start >= blocks || blocks > 256 || affected[0] !== 0 || affected[1] !== start - 1 ||
      finite[1] !== blocks - 1 || boundary[0] !== affected[1] || boundary[1] !== start ||
      non_finite < start || non_finite > names.size || non_finite + blocks - start > observed ||
      observed > expected || expected + frozen > 1024 || names.size + observed - non_finite > 1024 ||
      !Array.isArray(examples) || examples.length !== Math.min(non_finite, 3) || new Set(examples).size !== examples.length ||
      !examples.every(name => names.has(name))) return null;
  const labels = examples.filter(reportName);
  const affectedNames = labels.length ? "Affected parameters include " + labels.join(", ") + "." +
    (labels.length < examples.length ? " Other names withheld." : "") : "Affected parameter names withheld.";
  const when = timing === "optimizer_pre" ? "before the optimizer step" : "timing unknown";
  return {
    lead: "Inspect the boundary between blocks " + boundary[0] + " and " + boundary[1] + " first.",
    lines: [
      blocks + " blocks · " + observed + "/" + expected + " trainable parameter norms · " + non_finite + " non-finite · " +
        plural(frozen, "frozen parameter", "frozen parameters") + " · " + when + ".",
      (shared ? "Shared block evidence · " : "") + affectedNames,
      ...(entry.note ? [shown(entry.note)] : []),
    ],
  };
}

/** @param {Measurement} entry @param {Incident} incident */
function measurement(entry, incident) {
  if (!isObject(entry)) return shown(entry);
  const at = known(entry.step) ? " at step " + formatStep(entry.step) : "";
  const { name, value, ...metadata } = entry;
  if (sensitive(metadata)) return PRIVATE;
  const router = ["moe_imbalance", "starved_experts", "routing_entropy_collapse"].includes(incident.kind);
  // These two producer fields describe router assignments, never batch sample references.
  if (router && name === "evidence.samples marked missing" && entry.status === "present" &&
      entry.step === null && isIncidentStep(value)) {
    return name + " (present): " + value + ". This count does not show which router samples were retained.";
  }
  if (router && name === "evidence.samples at the incident's step" && entry.status === "present" &&
      isIncidentStep(entry.step) && entry.step === incident.step) {
    if (!isObject(value) || sensitive(value)) return PRIVATE;
    const { counts, assignments, experts_per_token, overload_rule } = value;
    const sample = {
      assignments: isIncidentStep(assignments) ? assignments : undefined,
      experts_per_token: isIncidentStep(experts_per_token) && experts_per_token > 0 ? experts_per_token : undefined,
      overload_rule: incident.kind === "moe_imbalance" ? overloadRule(overload_rule) : undefined,
      counts: Array.isArray(counts) && counts.every(isIncidentStep) ? counts : undefined,
    };
    if (Object.values(sample).every(v => v === undefined)) return PRIVATE;
    const cut = /\bOnly (\d+) of (\d+) are listed under counts\./.exec(entry.note ?? "");
    const limit = cut && sample.counts?.length === Number(cut[1]) && isIncidentStep(Number(cut[2])) &&
      Number(cut[2]) > sample.counts.length ? cut[0] + " " : "";
    return name + " (present, " + formatStep(entry.step) + "): " + limit + JSON.stringify(sample);
  }
  if (privateField(name) || hasPrivateName(name)) return PRIVATE;
  const ownCheck = name === "kind_checks." + incident.kind && entry.step === null &&
    ["activation_spike", "activation_drift", "dead_activations", "attention_collapse", "attention_uniform",
      "attention_logit_growth", "stalled_weights"].includes(incident.kind);
  const skips = name === "evidence.skipped_updates" && incident.kind === "loss_scale_trouble";
  if ((ownCheck || skips) && entry.status === "present") {
    if (!isObject(value) || sensitive(value)) return PRIVATE;
    const keys = ownCheck ? ["records", "records_needed"] : ["caller", "scaler", "both", "optimizer", "partial"];
    const counts = Object.fromEntries(Object.entries(value).filter(([key, n]) => keys.includes(key) && isIncidentStep(n)));
    if (!Object.keys(counts).length) return PRIVATE;
    return name + " (present)" + at + ": " + JSON.stringify(counts) + (entry.note ? ". " + shown(entry.note) : "");
  }
  if (name === "co_occurring_at_step" && isObject(value)) {
    const members = list(/** @type {GuidanceFields<typeof CO_OCCURRING>} */ (value).members).map((m) => shown(m?.kind) + (m?.category ? " " + shown(m.category) : "") +
      " (" + shown(m?.class) + ", batch " + shown(m?.microbatch_status) + ")").join("; ");
    const attempt = known(value.attempt) ? "attempt " + value.attempt : "no attempt shared by every member";
    return shown(name) + " (" + shown(entry.status) + ")" + at + ": rank " + shown(value.rank) + ", " + attempt +
      ", step " + (known(value.step) ? formatStep(value.step) : "not known") + "; also recorded on this update: " + members + ". " + shown(entry.note);
  }
  return shown(name) + " (" + shown(entry.status) + ")" + at + (value !== null && value !== undefined ? ": " + shown(value) : "") +
    (entry.note ? ". " + shown(entry.note) : "");
}

/** @param {Guidance} g */
function location(g) {
  const place = g.location;
  const batch = place.microbatch;
  const lines = ["Scope " + shown(place.scope) + "; " + where(place).join("; ")];
  if (batch.status !== "not_applicable") {
    const noted = known(batch.microbatches) && known(batch.train_batches) ? "; " + batch.train_batches + " of " + batch.microbatches + " microbatches noted" : "";
    lines.push("Batch: " + shown(batch.status) + (batch.batch_hash ? "; hash " + shown(batch.batch_hash) : "") + noted +
      (batch.step_skipped ? "; update skipped" : "") +
      (list(batch.incomplete_reasons).length ? "; incomplete (" + list(batch.incomplete_reasons).map(shown).join(", ") + ")" : ""));
    const count = list(batch.references).length;
    if (count) lines.push(plural(count, "batch reference", "batch references") + " withheld.");
  }
  const named = Object.entries(evidenceFields(place.entities) ?? {}).filter(([, found]) => found && (!Array.isArray(found) || found.length));
  if (named.length) lines.push("Entities: " + named.map(([name, found]) => shown(name) + " " + shown(found)).join("; "));
  return lines;
}

/** @param {Guidance["timing"]} t */
function timing(t) {
  const steps = [known(t.first_affected_step) ? "first affected step " + formatStep(t.first_affected_step) : "first affected step not known",
    known(t.detected_at_step) ? "detected at step " + formatStep(t.detected_at_step) : "detection step not known"];
  if (known(t.through_step)) steps.push("through step " + formatStep(t.through_step));
  steps.push("lag " + shown(t.lag_kind));
  return [steps.join("; "), ...[t.lag_basis, t.interval_note].filter((w) => typeof w === "string" && w).map(shown)];
}

/** @param {Guidance["coverage_limits"]} c */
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

/** @param {unknown} fact @param {Incident} incident */
function observedFact(fact, incident) {
  if (!isObject(fact)) return shown(fact);
  if (typeof fact.label !== "string" || typeof fact.source_field !== "string" || sensitive(fact)) return PRIVATE;
  const setting = /^changes\.\d+\.(differences|allowed|only_saved|only_current)$/.exec(fact.source_field);
  const plan = fact.source_field === "plans" || fact.source_field === "keys";
  let value;
  if (setting) value = incident.kind === "resume_config_mismatch" ? JSON.stringify(comparison(setting[1], fact.value)) ?? PRIVATE : PRIVATE;
  else if (plan) value = incident.kind === "batch_plan_mismatch"
    ? JSON.stringify(planComparison(fact.source_field, fact.value, incident.ranks)) ?? PRIVATE : PRIVATE;
  else value = fact.value == null ? "unavailable" : shown(fact.value);
  return shown(fact.label) + ": " + value + " [" + shown(fact.source_field) + "]";
}

// What the incident page shows of an incident's stored guidance: `{ sentence }` where none is shown, else `{ parts }`,
// each `{ heading, lines, more }` in the order of GUIDANCE_HEADINGS, `more` being `{ summary, lines }` or null.
/** @param {Incident} incident @param {Incident[]} [incidents] */
export function guidanceView(incident, incidents) {
  const g = incident?.guidance;
  if (g != null && sensitive(incident)) return { sentence: PRIVATE, parts: [] };
  if (g === null && incident.kind === "non_finite") return { sentence: GRADIENT_UNAVAILABLE, parts: [] };
  if (g === undefined || g === null) return { sentence: GUIDANCE_NONE, parts: [] };
  if (!readable(g)) return { sentence: GUIDANCE_UNREAD, parts: [] };
  const boundaries = g.supporting_measurements.filter(entry => entry.name === "evidence.gradient_boundary");
  const boundary = boundaries.length ? gradientBoundary(boundaries[0], incident, g.location) : null;
  if (boundaries.length && (!boundary || boundaries.length > 1)) return { sentence: GUIDANCE_UNREAD, parts: [] };
  if (boundary?.lead && incidents && incidents.filter(item =>
    item.kind === "non_finite" && (item.rank ?? item.batch?.rank) === g.location.rank).length !== 1) {
    return { sentence: GUIDANCE_UNREAD, parts: [] };
  }
  const check = g.next_check;
  const hidden = [
    ...protectedNames(incident), ...protectedNames(g.location.entities),
    ...g.observed.facts.flatMap(fact => isObject(fact) && typeof fact.source_field === "string" ?
      protectedNames({ [fact.source_field]: fact.value }) : []),
    ...g.coverage_limits.not_checked_reasons.flatMap(protectedNames),
  ];
  const bodies = [
    [evidencePreview(g.observed.summary, 2048, hidden), ...g.observed.facts.map(fact => observedFact(fact, incident))],
    g.supporting_measurements.length ? g.supporting_measurements.flatMap(entry => boundary && entry === boundaries[0] ? boundary.lines : measurement(entry, incident)) : ["none"],
    location(g),
    timing(g.timing),
    limits(g.coverage_limits),
    [shown(g.hypotheses.disclaimer), ...g.hypotheses.items.map((item) => shown(isObject(item) ? item.statement : item))],
    [evidencePreview(check.action, 2048, hidden), ...(Array.isArray(check.inspect) ? ["Inspect: " + check.inspect.map(shown).join("; ")] : []),
      ...(typeof check.what_it_separates === "string" ? ["Separates: " + shown(check.what_it_separates)] : [])],
    g.cannot_conclude.map(shown),
    g.incomplete_evidence_notes.length ? g.incomplete_evidence_notes.map(shown) : ["nothing noted"],
  ];
  return { sentence: null, lead: boundary?.lead, parts: GUIDANCE_HEADINGS.map((heading, i) => {
    const lines = bodies[i].map(line => evidencePreview(line, 2048, hidden));
    return WHOLE.includes(heading) ? { heading, lines, more: null } : folded(heading, lines);
  }) };
}

// What the server's status and the run's summary, as last read, give now of the ranks an incident rests on, for the part
// the incident page draws beside the stored guidance (whose coverage was true when its report was stored). Dated by the
// status's own `written_at_ms`, the server's clock, never by the page's; each line said as last known when the view's
// latest read failed (`stale`). A rank's report is current by the server's rule (`hasCurrentReport`): of the attempt the
// status names, its capture not stopped, reaching the rank's stored step; anything else is said for what it is, and a rank
// the reads do not give is unavailable, never what an earlier read or the stored guidance said of it. With a status the page
// calls stopped (`old`, or a server that stopped), every fact of it is said as of the server's last status, in the ranks
// view's words (`rankStateText`, `atLastStatus`), and nothing is said of now; after a failed read nothing says "now" either.
/**
 * @param {{incident: Incident, ranks: JoinedRank[], status: RunStatus | null, omitted?: number, old: boolean, stale?: Stale | null, now?: number}} options
 */
export function coverageNow(options) {
  const { incident, ranks, status, omitted, old, stale, now } = options;
  const known = lastKnown(stale, typeof now === "number" ? now : Date.now());
  const lines = [];
  const written = status && validTime(status.written_at_ms) ? serverTime(status.written_at_ms) : null;
  if (!status) lines.push("No status of the run is written, so no report can be called current.");
  else if (old && unknownFreshness(status)) lines.push("The freshness of this run's status is unknown.");
  else if (old) lines.push("The server's status stopped coming: it was last written at " + (written || "a time it does not give") + ", and what follows is as of then.");
  else lines.push(written ? "As the server's status written at " + written + " gives it:" : "As the server's status gives it (it gives no time it was written):");
  const listed = Array.isArray(ranks) ? ranks : [];
  const past = Boolean(status) && unwatched(status, old);
  const nowWord = past || stale ? "" : " now";
  let current;
  for (const number of incidentRanks(incident)) {
    const rank = listed.find((item) => item && item.rank === number);
    const reading = LIVENESS_KINDS.includes(incident.kind) ? livenessNow(number, rank, status, past) : rankNow(number, rank, status, past, nowWord);
    if (typeof reading === "string") lines.push(reading);
    else {
      lines.push(reading.line);
      current = { rank: number, through: reading.through };
    }
    const entry = rank && rank.entry;
    const attempt = entry && typeof entry.attempt === "number" ? entry.attempt : null;
    if (Number.isSafeInteger(incident.attempt) && attempt !== null && attempt !== incident.attempt) {
      lines.push("This incident was found in " + attemptWords(incident.attempt) + ". It stays as it was found.");
    }
  }
  const stopped = listed.filter((rank) => rank && rank.entry && rank.entry.capture_stopped != null).map((rank) => rank.rank);
  if (stopped.length) lines.push(atLastStatus(status, old, "Capture stopped on " + rankList(stopped) + "."));
  const never = neverConnected(status, listed);
  if (never.count) lines.push(atLastStatus(status, old, capital(never.words) + "."));
  if (omitted !== undefined && omitted > 0) lines.push(plural(omitted, "rank", "ranks") + " of the run " + (omitted === 1 ? "is" : "are") + " not read here.");
  const heading = past ? "Coverage at the server's last status" : stale ? "Coverage as last read" : "Coverage now";
  return { heading, lines: lines.map((line) => known.lead(line)),
    current: !past && !stale && written && lines.length === 2 ? current : undefined };
}

/** @param {number} ms */
function serverTime(ms) {
  const iso = new Date(ms).toISOString();
  return iso.slice(0, 10) + " " + iso.slice(11, 19) + " UTC";
}

// The ranks an incident names: its own rank, else those it lists, as numbers or as `{ rank }` (a stall or a silence of the status).
/** @param {Incident} incident */
function incidentRanks(incident) {
  if (known(incident?.rank)) return [incident.rank];
  const group = incident.kind === "replica_drift" || incident.kind === "replica_activation_mismatch";
  const ranks = group && Array.isArray(incident.group) ? incident.group : incident.ranks;
  return [...new Set(list(ranks).map((item) => (isObject(item) ? item.rank : item)).filter(known))];
}

// A stall or a silence is the server's own word on a rank's liveness: said by the status's state of the rank, in the ranks
// view's words for the same status (at the last status, when the page calls the status stopped).
/**
 * @param {number} number
 * @param {JoinedRank | undefined} rank
 * @param {RunStatus | null} status
 * @param {boolean} past
 */
function livenessNow(number, rank, status, past) {
  if (!status) return "What rank " + number + " is doing is not known: no status of the run is written.";
  if (!rank || !rank.entry) {
    return past ? "What rank " + number + " was doing at the server's last status is not known: it does not name the rank."
      : "What rank " + number + " is doing is not known: the server's status does not name the rank.";
  }
  const heard = heardAt(rank.entry, status);
  return "Rank " + number + ": " + rankStateText(rank.entry.state, [], past) + (heard === null ? "" : ", last heard at " + serverTime(heard)) + ".";
}

/**
 * @param {number} number
 * @param {JoinedRank | undefined} rank
 * @param {RunStatus | null} status
 * @param {boolean} past
 * @param {string} now
 */
function rankNow(number, rank, status, past, now) {
  const who = "Rank " + number + "'s ";
  if (!rank) return who + "report is unavailable: the run's summary does not list the rank" + now + ".";
  if (!status) return who + "report cannot be called current: no status of the run is written.";
  if (rank.entry === null) return who + "report is unavailable: " + (past ? "the server's last status did not name the rank." : "the server's status does not name the rank" + now + ".");
  const entry = rank.entry || {};
  if (partsChanged(rank)) return who + "report cannot be called current. " + PARTS_CHANGED;
  if (entry.capture_stopped != null) return who + "capture stopped: its report covers its stored steps, and the rank is unknown from the stop on.";
  const report = rank.report;
  if (!report || !Number.isFinite(report.last_step)) return who + "report is unavailable: the judge has stored none.";
  const expected = typeof entry.attempt === "number" ? entry.attempt : 0;
  if (!reportMatchesAttempt(rank)) {
    if (entry.attempt_without_steps !== true && typeof report.attempt === "number" && report.attempt > expected) {
      const said = past ? "server's last status" : "server's status";
      return who + "report is of a later attempt than the " + said + " gives the rank: " + attemptWords(report.attempt) + ", judged through step " +
        formatStep(report.last_step) + "; the " + said + " has the rank in " + attemptWords(expected) + ".";
    }
    return who + "report " + (past ? "was of an earlier attempt at the server's last status: " : "is of an earlier attempt: ") + attemptWords(report.attempt) +
      ", judged through step " + formatStep(report.last_step) + "; the rank " + (past ? "was in " : "is" + now + " in ") + attemptWords(expected) + ".";
  }
  if (!Number.isFinite(rank.last_step)) {
    return who + "report cannot be called current: the run's summary gives no stored step for the rank. It is judged through step " +
      formatStep(report.last_step) + " of " + attemptWords(report.attempt) + ".";
  }
  if (Number(report.last_step) < Number(rank.last_step)) {
    return who + "report is behind what is stored: judged through step " + formatStep(report.last_step) + " of " + attemptWords(report.attempt) +
      ", stored through step " + formatStep(rank.last_step) + ".";
  }
  if (rank.thresholdIssue === READS_PENDING) return who + "report cannot be called current. " + READS_PENDING;
  if (rank.thresholdIssue) return who + "report cannot be called current because " + rank.thresholdIssue + ".";
  const line = who + "report " + (past ? "was current at the server's last status" : "is current") + ": judged through step " + formatStep(report.last_step) +
    " of " + attemptWords(report.attempt) + ".";
  return { line, through: report.last_step };
}
