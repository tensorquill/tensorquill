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

// Only threshold and observation roles are admitted for an unregistered kind.
// A sensitive label suppresses the observations and all quantities derived from them.
const roles = {
  threshold: "threshold tolerance",
  observation: "value observed expected baseline ratio",
  input: "grad_norm grad_norm_before grad_rise update_rms previous change score grad_scale fraction bytes_per_step steps_to_total " +
    "temperature_c sm_clock_mhz power_w power_limit_w median_peak_allocated median_share baseline_share median_data_wait " +
    "median_step_time share window_share diversity loss_sum rise norm_spread sum_spread projection_spread abs_max max_abs_diff std " +
    "recent scale expected_scale ignore_index silent_floor_seconds critical_seconds",
  count: "train_mb consecutive_skips first_step allocated_first allocated reserved total readings alloc_retries ooms " +
    "ecc_uncorrected ecc_uncorrected_at_start window n_experts routed_tokens routers_total consecutive affected changed " +
    "positions_compared blocks_total elements_watched stalled with_gradients planned affected_updates affected_steps duplicated_steps " +
    "stalled_steps repeated resumes baseline_probes heads target_count contributions world_size affected_probes probes " +
    "baseline_records batches_compared previous_epoch sampler_epoch previous_sampler_epoch steps_affected batches " +
    "batches_counted zero_loss_batches total_empty_microbatches step_input_tokens step_loss_tokens step_pad_tokens " +
    "step_non_pad_tokens mb checked affected_microbatches total_violations masked eligible supervised total_masked " +
    "total_eligible first_microbatch skipped_steps recorded_steps parameters_total samples held_count not_held_count " +
    "below_precision_count stalled_total first_position positions_changed since onset_step rising_since trained_before " +
    "fields_compared differences_count loss_tokens input_tokens non_pad_tokens pad_tokens onsets_omitted entries_after " +
    "last_epoch count no_batch same_batch newest_step distinct_invariants_violated occurrences problems collective_seq_id buffer_start nonfinite",
  declaration: "objective precision rank_reduction",
  scope: "step rank attempt last_step end_step through_step confirmed_step since_step reportable_step written_at_ms " +
    "missing_ranks_omitted previous_attempt matched_step batches_apart expert size epoch spike_count saved_after_step after_step",
  label: "kind class assessment sentence window_id label_convention policy boundary position_policy alignment rule scope reason " +
    "category unit name module router parameter method block stat state desc display_name trigger reduction basis finding " +
    "score_note shift convention component source tail proven note limits from effective_batch severity relation_type type",
  digest: "resumed_hash expected_hash batch_hash",
  comparison: "differences allowed only_saved only_current",
  plan: "by_rank keys plans",
  optimizerStep: "step_after checkpoint_step step_then step_now first_loaded_at steps_after checkpoint_steps",
  schedulerStep: "saved_last_epoch resumes_at",
  flag: "since_start lower_bound flat_history coverage_complete all_microbatches_empty entire_update_empty norm_changed " +
    "equals_first_lr non_finite shuffle inside all_ranks_entered incomplete_dumps",
  identity: "launch collective layer",
  vector: "xid ranks_compared expected_ranks dumped_ranks lost_ranks affected_step_list spike_steps missing_ranks earlier lr lr_before resumed_lr expected_lr first_lr counts",
  namedValues: "classed_at weight_dtypes",
  names: "blocks evidence experts gradients layers modules numbers parameters routers",
  onsets: "onsets",
  ranked: "attempts step_skipped peak_allocated",
  records: "changes later other_ranks findings microbatches overloaded dead ranks group violations",
  container: "training_loss optimizer by_reason checkpoint position",
  textList: "reasons not_held tensors dtype_not_read",
  countOrList: "steps sustained",
};

/** @type {Map<string, keyof typeof roles>} */
const roleByKey = new Map();
for (const role of /** @type {(keyof typeof roles)[]} */ (Object.keys(roles))) {
  for (const key of roles[role].split(" ")) roleByKey.set(key, role);
}

/** @param {string} key */
export function fieldRole(key) {
  return roleByKey.get(key);
}

/** @param {ReturnType<typeof fieldRole>} role */
export function numericEvidence(role) {
  return role === "threshold" || role === "observation" || role === "input" || role === "count";
}

/** @type {Record<string, string>} */
const FIELD_WORDS = {
  reserved: "Reserved (bytes)", allocated: "Allocated (bytes)", allocated_first: "Initially allocated (bytes)",
  median_data_wait: "Median data wait (s)", median_step_time: "Median step time (s)", temperature_c: "Temperature (°C)",
  power_w: "Power (W)", power_limit_w: "Power limit (W)", grad_rise: "Gradient rise", grad_norm_before: "Previous gradient norm",
  grad_norm: "Gradient norm", grad_norms: "Gradient norms", n_experts: "Experts", update_rms: "Update RMS", written_at_ms: "Written at" };

/** @param {string} key */
export function fieldLabel(key) {
  return FIELD_WORDS[key] || words(key);
}

// The objects of a record whose keys are names of the run (parameters, modules, number types), each shown as it is.
/** @param {string} field @param {string} key */
export function entryLabel(field, key) {
  const role = fieldRole(field);
  return role === "names" || role === "namedValues" ? key : fieldLabel(key);
}

// A number of a record as its field reads. An attempt is an ID, the time in milliseconds at which it began, so it is never rounded.
/** @param {string} field @param {number} value */
export function recordNumber(field, value) {
  if (field === "written_at_ms") return utcText(value);
  if (fieldRole(field) === "namedValues" || numericEvidence(fieldRole(field))) return String(value);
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
