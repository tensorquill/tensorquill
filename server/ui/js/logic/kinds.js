/** @import { Incident, IncidentClass, KnownKind } from "../../../types/evidence.js" */

import { formatNumber, joinWords, plural, utcText } from "./words.js";

/** @type {IncidentClass[]} */
export const CLASSES = ["invariant", "anomaly", "observation"];

export const PACKED_KINDS = ["packed_position_mismatch", "packed_first_token_supervised", "packed_padding_supervised"];

export const PLAN_KIND = "batch_plan_mismatch";

/** @satisfies {Record<string, Exclude<IncidentClass, "unknown">>} */
export const KIND_CLASS = {
  moe_imbalance: "anomaly",
  starved_experts: "anomaly",
  grad_spike: "observation",
  update_spike: "anomaly",
  stalled_weights: "invariant",
  repeated_steps: "invariant",
  loss_scale_trouble: "invariant",
  resume_lr_change: "observation",
  resume_data_mismatch: "observation",
  resume_incomplete: "observation",
  data_stalled: "invariant",
  epoch_order_repeated: "invariant",
  loss_mask_empty: "invariant",
  resume_config_mismatch: "observation",
  frozen_weights_changed: "invariant",
  packed_position_mismatch: "invariant",
  packed_first_token_supervised: "invariant",
  packed_padding_supervised: "invariant",
  reply_terminator_masked: "invariant",
  duplicate_batches: "invariant",
  activation_spike: "anomaly",
  activation_drift: "anomaly",
  dead_activations: "anomaly",
  attention_collapse: "anomaly",
  attention_uniform: "anomaly",
  attention_logit_growth: "anomaly",
  non_finite: "invariant",
  loss_weighting_mismatch: "invariant",
  batch_plan_mismatch: "invariant",
  replica_drift: "invariant",
  memory_growth: "observation",
  memory_pressure: "observation",
  allocator_retries: "observation",
  hardware_errors: "invariant",
  gpu_throttled: "observation",
  input_starvation: "observation",
  memory_imbalance: "observation",
  job_stalled: "observation",
  rank_silent: "observation",
  collective_hang: "invariant",
  collective_desync: "invariant",
  traincheck_violation: "invariant",
  routing_entropy_collapse: "anomaly",
  replica_activation_mismatch: "invariant",
};

/** @param {Pick<Incident, "kind" | "class">} incident @returns {IncidentClass} */
export function classOf(incident) {
  const given = incident && incident.class;
  if (/** @type {readonly (string | undefined)[]} */ (CLASSES).includes(given)) return /** @type {IncidentClass} */ (given);
  if (!incident || !Object.hasOwn(KIND_CLASS, incident.kind)) return "unknown";
  return KIND_CLASS[/** @type {KnownKind} */ (incident.kind)];
}

export const PROVEN_LABELS = {
  gpu: "Historical rule test · caught on a GPU run",
  cpu: "Historical rule test · caught on CPU only",
  untested: "Historical rule test · not yet tried on a planted failure",
};

/** @param {Pick<Incident, "proven">} incident */
export function provenLabel(incident) {
  const value = incident && incident.proven;
  return typeof value === "string" && Object.prototype.hasOwnProperty.call(PROVEN_LABELS, value) ? PROVEN_LABELS[value] : null;
}

/** @type {Record<KnownKind, string> & Record<string, string | undefined>} */
export const KIND_WORDS = {
  moe_imbalance: "MoE imbalance",
  starved_experts: "Starved experts",
  grad_spike: "Gradient spike",
  update_spike: "Update spike",
  stalled_weights: "Stalled weights",
  repeated_steps: "Repeated steps",
  loss_scale_trouble: "Loss scale trouble",
  resume_lr_change: "Resume LR change",
  resume_data_mismatch: "Resume data mismatch",
  resume_incomplete: "Resume incomplete",
  data_stalled: "Data stalled",
  epoch_order_repeated: "Epoch order repeated",
  loss_mask_empty: "Empty loss mask",
  resume_config_mismatch: "Resume configuration mismatch",
  frozen_weights_changed: "Frozen weights changed",
  packed_position_mismatch: "Packed position mismatch",
  packed_first_token_supervised: "Packed first token supervised",
  packed_padding_supervised: "Packed padding supervised",
  reply_terminator_masked: "Reply terminator masked",
  duplicate_batches: "Duplicate batches",
  activation_spike: "Activation spike",
  activation_drift: "Activation drift",
  dead_activations: "Dead activations",
  attention_collapse: "Attention collapse",
  attention_uniform: "Attention uniform",
  attention_logit_growth: "Attention logit growth",
  non_finite: "Non-finite values",
  loss_weighting_mismatch: "Loss weighting mismatch",
  batch_plan_mismatch: "Batch plan mismatch",
  replica_drift: "Replica drift",
  memory_growth: "Memory growth",
  memory_pressure: "Memory pressure",
  allocator_retries: "Allocator retries",
  hardware_errors: "Hardware errors",
  gpu_throttled: "GPU throttled",
  input_starvation: "Input starvation",
  memory_imbalance: "Memory imbalance",
  job_stalled: "Job stalled",
  rank_silent: "Rank silent",
  collective_hang: "Collective hang",
  collective_desync: "Collective desync",
  traincheck_violation: "TrainCheck violation",
  routing_entropy_collapse: "Routing entropy collapse",
  replica_activation_mismatch: "Replica activation mismatch",
};

/** @type {Record<string, string>} */
const ACRONYMS = { lr: "LR", gpu: "GPU", moe: "MoE", nan: "NaN", rms: "RMS", ecc: "ECC", ooms: "OOMs", oom: "OOM", id: "ID", sm: "SM", mhz: "MHz", cuda: "CUDA", nvml: "NVML" };

/** @param {string} name */
function words(name) {
  const parts = String(name || "").split("_").filter(Boolean).map((part) => Object.hasOwn(ACRONYMS, part.toLowerCase()) ? ACRONYMS[part.toLowerCase()] : part);
  const text = parts.join(" ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** @param {string | null} kind */
export function kindWords(kind) {
  return (kind && Object.hasOwn(KIND_WORDS, kind) && KIND_WORDS[kind]) || words(kind || "incident");
}

/** @type {Record<string, string>} */
const FIELD_WORDS = { grad_norm: "Gradient norm", grad_norms: "Gradient norms", n_experts: "Experts", update_rms: "Update RMS", written_at_ms: "Written at" };

/** @param {string} key */
export function fieldLabel(key) {
  return FIELD_WORDS[key] || words(key);
}

// The objects of a record whose keys are names of the run (parameters, modules, number types), each shown as it is.
const KEYED_BY_NAME = ["blocks", "classed_at", "evidence", "experts", "gradients", "layers", "modules", "numbers", "parameters", "routers", "weight_dtypes"];

/** @param {string} field @param {string} key */
export function entryLabel(field, key) {
  return KEYED_BY_NAME.includes(field) ? key : fieldLabel(key);
}

// A number of a record as its field reads. An attempt is an ID, the time in milliseconds at which it began, so it is never rounded.
/** @param {string} field @param {number} value */
export function recordNumber(field, value) {
  if (field === "written_at_ms") return utcText(value);
  if (!/(^|_)attempts?$/.test(field)) return formatNumber(value);
  return value + (value > 1e11 ? ", started " + utcText(value) : "");
}

/** @type {Record<string, Record<string, string> | undefined>} */
const RECORD_LABELS = {
  grad_spike: {
    grad_norm: "Total gradient norm",
    baseline: "Baseline of the total",
    ratio: "Ratio of the total to its baseline",
    score: "Score of the total",
    parameters: "Parameters, each against its own baseline",
  },
};

/** @param {string} kind @param {string} key */
export function recordLabel(kind, key) {
  const own = RECORD_LABELS[kind];
  return (own && own[key]) || fieldLabel(key);
}

export const CLASS_WORDS = {
  invariant: ["invariant broken", "invariants broken"],
  anomaly: ["anomaly", "anomalies"],
  observation: ["observation", "observations"],
  unknown: ["incident of no known class", "incidents of no known class"],
};

export const CLASS_HEADINGS = {
  invariant: "An invariant broke",
  anomaly: "An anomaly",
  observation: "An observation",
  unknown: "An incident",
};

/** @param {Pick<Incident, "kind" | "class">[]} incidents */
export function countsByClass(incidents) {
  const counts = { invariant: 0, anomaly: 0, observation: 0, unknown: 0 };
  for (const incident of incidents) counts[classOf(incident)] += 1;
  return counts;
}

/** @param {Partial<Record<IncidentClass, number>>} counts */
export function classWords(counts) {
  const words = [];
  for (const cls of [...CLASSES, /** @type {const} */ ("unknown")]) {
    const count = counts[cls] || 0;
    if (count > 0) words.push(plural(count, CLASS_WORDS[cls][0], CLASS_WORDS[cls][1]));
  }
  return joinWords(words);
}
