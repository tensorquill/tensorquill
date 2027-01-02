import type { Capture } from "./capture";
import type { Rank, StatusRank } from "./api";

/** The guidance reader checks the wire shape recursively before showing any part. */
export type GuidanceFields<S> =
  S extends readonly [infer T] ? GuidanceFields<T>[] :
  S extends object ? { -readonly [K in keyof S]: GuidanceFields<S[K]> } :
  S extends `${infer T}?` ? GuidanceFields<T> | null :
  S extends "text" ? string :
  S extends "step" ? number :
  S extends "flag" ? boolean :
  S extends "list" ? unknown[] :
  S extends "object" ? Record<string, unknown> :
  S extends "any" ? unknown : S;

export type KnownKind = keyof typeof import("../ui/js/logic/kinds.js").KIND_CLASS;
export type IncidentClass = "invariant" | "anomaly" | "observation" | "unknown";

export interface BatchReference {
  mb: number;
  ref: {
    indices?: number[];
    ids?: (string | number)[];
    indices_truncated?: number;
    ids_truncated?: number;
    shard?: string | number;
    dataset_revision?: string;
    batch_index?: number;
    offset?: number;
  };
}

export interface IncidentBatch {
  rank: number;
  attempt: number;
  step: number;
  step_skipped: boolean | null;
  microbatches: number | null;
  train_batches: number | null;
  batch_hash: string | null;
  incomplete: string[];
  references: BatchReference[];
}

/** Batch identity is checked before the display copy replaces unsafe numbers. */
export type DisplayBatch = Pick<IncidentBatch, "rank" | "attempt" | "step" | "batch_hash" | "step_skipped" | "incomplete"> & {
  microbatches: number | null | "unavailable (numeric precision)";
  train_batches: number | null | "unavailable (numeric precision)";
  references: unknown[];
};

export interface Entity {
  name?: string;
  module?: string;
  router?: string | null;
  parameter?: string;
  block?: string;
  layer?: string | number;
  expert?: number;
  window_share?: number;
  stat?: string;
  baseline?: number;
  ratio?: number;
}

type Entities = (string | Entity)[] | Record<string, unknown>;
export type IncidentRank = { rank: number; attempt?: number; last_step?: number | null; state?: string };
type Loss = { name: string; value: string | number };
export type IncidentScalars = Record<string, { value: number | null; median_before?: number | null }>;

export interface WatchdogIncident {
  kind: string;
  class?: string;
  rank?: number;
  attempt?: number;
  step?: number | null;
  ranks?: (number | IncidentRank)[];
  missing_ranks?: number[];
  missing_ranks_omitted?: number;
  newest_step?: number | null;
  other_ranks?: IncidentRank[];
  assessment?: string;
  sentence?: string;
}

export interface Incident extends WatchdogIncident {
  value?: number;
  window_id?: string;
  proven?: "gpu" | "cpu" | "untested";
  last_step?: number;
  confirmed_step?: number;
  through_step?: number;
  end_step?: number;
  spike_steps?: number[];
  spike_count?: number;
  since_start?: boolean;
  reportable_step?: number;
  since_step?: number;
  rank_reduction?: string;
  by_reason?: { no_batch?: number; same_batch?: number };
  scope?: string;
  label_convention?: string;
  policy?: string;
  boundary?: string;
  position_policy?: string;
  alignment?: string;
  reasons?: string[];
  rule?: string;
  steps?: number[] | number;
  duplicated_steps?: number;
  ranks_compared?: number[];
  affected_steps?: number;
  stalled_steps?: number;
  numbers?: Record<string, Record<string, unknown>>;
  affected_step_list?: number[];
  repeated?: number;
  step_skipped?: boolean;
  batch?: IncidentBatch;
  guidance?: unknown;
  scalars?: IncidentScalars;
  training_loss?: Loss;
  train_mb?: number;
  objective?: string;
  reason?: string;
  observed?: number;
  expected?: number;
  tolerance?: number;
  planned?: number;
  lower_bound?: boolean;
  category?: string;
  unit?: string;
  name?: string;
  module?: string;
  router?: string;
  parameter?: string;
  modules?: Entities;
  parameters?: Entities;
  experts?: Entity[] | Record<string, unknown>;
  routers?: Entities;
  layers?: Entities;
  gradients?: Entities;
  blocks?: Entities;
  blocks_total?: number;
  group?: (number | IncidentRank)[] | { id?: number | string; desc?: string; size?: number };
  launch?: number | string;
  collective?: number | string;
  source?: string;
  layer?: number | string;
  epoch?: number;
  violations?: { display_name: string }[];
  baseline?: number;
  threshold?: number;
  grad_norm?: number;
  ratio?: number;
  diversity?: number;
  n_experts?: number;
  overloaded?: (number | Entity)[];
  dead?: (number | Entity)[];
  total?: number;
  ooms?: number;
  xid?: number[];
  alloc_retries?: number;
  ecc_uncorrected?: number;
  ecc_uncorrected_at_start?: number;
}

export interface IncidentsPage {
  run_id: string;
  incidents: (Incident & { rank: number })[];
}

export interface ReportFacts {
  attempt: number | null;
  last_step: number | null;
  steps: number | null;
  rebuilds: number | null;
  training_parts?: number;
  judge_revision?: number;
  behind?: boolean;
  history_changed?: boolean;
}

export interface ReportSummary extends ReportFacts {
  incidents: number;
  threshold_group?: number | null;
}

export interface JoinedRank extends Rank {
  entry?: StatusRank | null;
  thresholdIssue?: string;
}

export type ReportedRank = JoinedRank & { report: ReportSummary & { last_step: number } };
export type ComparisonInput = Partial<ReportFacts> & { rank: number; threshold_group?: number | null };

export type Thresholds = Record<string, unknown> & { spike_sustain?: number };
export type FirstThresholds = ReadonlyMap<number, { thresholds?: Thresholds; at: number } | null>;

interface Explanation {
  check?: string;
  reason?: string;
  why?: string;
  detail?: string;
  needs?: string;
  records?: number;
}

export interface NotChecked extends Explanation {
  readers?: string[];
  routers_read?: number;
  routers?: string[];
  parameters?: string[];
  modules?: string[];
  rank?: number;
  overflowed?: Record<string, { step: number; stats: string[]; abs_max: number }>;
  kinds?: string[];
  category?: string;
  step?: number;
  ranks?: number[];
  coverage?: string;
}

export interface KindCheck extends Explanation {
  value: unknown;
  modules_not_judged?: string[];
  parameters_not_judged?: string[];
  routers_not_judged?: string[];
  reasons_not_judged?: string[];
  categories?: Record<string, string>;
  pending?: string[];
  enough_history?: boolean;
  records_needed?: number;
}

interface Comparison {
  check: KindCheck & { value: "checked" | "unavailable" };
  incidents: Incident[];
  not_checked: NotChecked[];
}

export interface BatchPlan {
  v: number;
  categories: Record<string, { state: string; waits_for?: string }>;
}

export interface LossWeighting {
  compared: number;
  missing: number;
  last: {
    step: number;
    ranks?: number[];
    objective?: string;
    reason?: string;
    observed?: number;
    expected?: number;
    tolerance?: number;
  } | null;
}

export interface Report extends ReportFacts, Capture {
  gradient_boundary?: unknown;
  gradient_layout_digest?: string;
  run_id?: string;
  incidents: Incident[];
  checked?: string[];
  kind_checks?: Record<string, KindCheck>;
  not_checked?: NotChecked[];
  thresholds?: Thresholds;
  thresholds_assumed?: string[];
  batch_plan?: Pick<BatchPlan, "categories">;
  loss_weighting?: LossWeighting;
  training_loss?: { first_non_finite?: (Loss & { step: number; step_skipped?: boolean }) | null };
}

export interface ProbeDifference {
  result?: string;
  launch?: string | null;
  step?: number;
  can_raise?: boolean;
  group?: number[];
  observed?: number[];
  compared?: number[];
  missing?: number[];
  blocks_not_compared?: Record<string, string>;
  blocks_not_compared_total?: number;
}

export interface Replica {
  covers?: Record<string, [number, number]>;
  training_parts?: Record<string, number> | null;
  v?: number;
  tolerance?: number;
  made_with?: {
    judge_revision?: number; batch_plan?: number; loss_weighting?: number; drift_tolerance?: number;
    duplicate_window?: number; columns_not_read?: number; activation_compare?: number; numerical_settings?: number; whole_norms?: number;
  };
  columns_not_read?: Record<string, { data_json?: unknown; extra_json?: unknown }>;
  steps?: { step?: number; group?: number[] | null; launch?: string | null; coverage?: string; fingerprints?: string; gathered?: unknown[]; fingerprints_why?: string; missing?: number[] }[];
  waiting?: Record<string, string>;
  not_made?: string;
  remake_pending?: boolean;
  batch_plan?: BatchPlan & Comparison;
  loss_weighting?: LossWeighting & Comparison;
  replica_drift?: Incident[];
  probe?: {
    v?: number;
    incidents?: Incident[];
    incidents_total?: number;
    differ?: { count?: number; entries?: ProbeDifference[] };
    not_checked?: NotChecked;
    not_raised_steps?: { count?: number; first?: number; last?: number };
    steps?: { count?: number };
    compared?: { count?: number; can_raise?: number };
    not_compared?: { count?: number; by_why?: { one_rank?: number } };
    not_run?: { rank?: number; reason?: string }[];
    not_sent?: string;
  };
}

export interface Reading {
  total: number;
  read: number;
  pending: number;
  failed: number[];
  limited?: number[];
  earlier?: { rank: number; step: number | null; at: number | null }[];
  omitted?: number;
}

export interface Fired {
  kind: string;
  cls: IncidentClass;
  reason?: string;
  detail?: string;
}

export interface CheckParts {
  fired: Fired[];
  clear: string[];
  notChecked: { kind: string; reason: string; detail?: string; owners?: [number, number][]; value: unknown; ranks: number[] | null }[];
  weighting?: string[];
  outdated?: string;
}
