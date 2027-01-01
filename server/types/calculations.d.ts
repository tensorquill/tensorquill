import type { DeviceReading } from "./devices";
import type { HostDuration, HostSample, HostSpan, LoaderBatch } from "./host";
import type { MeasurementGap } from "./measurements";

type OptimizerRate = {optimizer:string; known:number; skipped:number; excluded:number; share_percent:number|null};
type Scaler = {application:"applied"|"skipped"|"partial"; consecutive_skips:number};
type RateGroup = {rate_index:string; optimizer:string|null; group_id:string|null; group_support:"assigned"|"unassigned"};
export type OutcomeWindow = {
  optimizer_rates:OptimizerRate[]; ambiguous:number; part?:number; parts?:number;
  first_step:string; last_step:string; status:"available" | "partial"; reason:string|null;
  attempted:number; applied:number; skipped:number; partial:number; unknown:number;
  reported_groups:{groups:number;none_skipped:number;all_skipped:number;some_skipped:number;unknown:number};
};
export type OptimizerOutcomes = Map<string, import("./investigation").Outcome> & {
  windows?: Map<string, OutcomeWindow>;
  scalers?: Map<string, Scaler>;
  rates?: Map<string, Map<string,RateGroup|null>>;
};
export type Calculation = "optimizer" | "host" | "phases" | "device" | "work_rates" | "batches" | "model" | "probes" | "experts" | "replicas" | "recovery";
type Status = "available" | "partial" | "unavailable";
type ConditionalSpan = HostSpan & {
  if_pauses_confirmed?: Pick<HostSpan, "reason" | "active_ms" | "wait_ms" | "wait_percent"> & { status: Status };
};

type Counts = Record<string, string | null>;
export type WorkInterval = { start_ns: string; end_ns: string; counts: Counts };
export type WorkSummary = {
  world_size: number | null;
  scope: "job" | "rank";
  attempts: { rank: number; attempt: string }[];
  process: string | null;
  first_step: string | null;
  last_step: string | null;
  count: number;
  elapsed_ns: string | null;
  between_ns: string | null;
  if_pauses_confirmed: { status: Status; reason: string | null; active_ns: string | null; paused_ns: string | null };
  untimed_counts?: Counts | null;
  rates: {
    unit: string;
    total: string | null;
    elapsed_per_second: number | null;
    active_per_second_if_confirmed: number | null;
    forecast_reason: "insufficient_history" | "missing_input" | "zero_rate" | null;
    half_rates: [number, number] | null;
  }[];
  timing: { source: string; count: number; p50_ms: number; p95_ms: number } | null;
  spread: { step: string; source: string; ranks: number[]; min_ms: number | null; max_ms: number | null; percent: number | null }[];
};
export type BatchTotal = Record<"slots" | "padding" | "non_padding" | "eligible" | "supervised" | "rows" | "examples" |
  "min_supervised" | "max_supervised", string | null> & {
  group: string | number;
  microbatches: string | number;
  supervised_percent: number | null;
  observed?: Record<string, { total: string; count: number }>;
};

type SourceCount = {source_id:string; non_padding:string};
type BatchDistribution = {
  group:string; mb:string;
  source_counts:(SourceCount & {share_percent:number|null})[];
  length_histogram:{length:string;sequences:string}[];
  median_length:string|null; p95_length:string|null;
  unknown_source:string|null; unknown_percent:number|null;
  supervised_percent:number|null; supervised_valid_percent:number|null; packed_percent:number|null;
};
type SourceDrift = {
  dataset:string; split:string; revision:string; partition:string|null; shard:string|null; plan:string|null;
  baseline_window:string; window:string; baseline_batches:number; batches:number;
  reference_mix:SourceCount[]; source_mix:SourceCount[]; total_variation:number|null;
};
type UniqueExamples = {
  dataset:string; split:string; revision:string; partition:string|null; shard:string|null; equivalence_id:string|null;
  window:string; examples:string; unique:string; universe:string|null; unique_share:number|null;
  algorithm_id:string|null; uncertainty:number|string|null;
};
export type BatchResults = {
  totals:Map<string,BatchTotal|null>;
  distributions:Map<string,BatchDistribution|null>;
  drift: {scope:string; value:SourceDrift}[];
  coverage: {scope:string; value:UniqueExamples}[];
};

export type DerivedItem = {
  part?: number;
  parts?: number;
  rank: number;
  attempt: string;
  step: string;
  status: Status;
  reason: string | null;
} & (
  | ModelResult
  | { type: "recovery_component"; value: import("./recovery-data").ComponentComparison }
  | { type: "optimizer"; value: import("./investigation").Outcome & { window?: OutcomeWindow; scaler?:Scaler } }
  | { type: "rate_group"; value: RateGroup }
  | { type: "optimizer_rates"; value: {part:number; parts:number; optimizer_rates:OptimizerRate[]} }
  | { type: "optimizer_window"; value: { window: OutcomeWindow } }
  | { type: "gap"; value: null }
  | { type: "sample"; value: HostSample }
  | { type: "duration"; value: HostDuration }
  | { type: "span"; value: ConditionalSpan }
  | { type: "loader"; value: LoaderBatch }
  | { type: "device"; value: DeviceReading }
  | { type: "work_step"; value: WorkInterval }
  | { type: "work_rates"; value: WorkSummary }
  | { type: "batch_total"; value: BatchTotal }
  | { type: "batch_distribution"; value: BatchDistribution }
  | { type: "source_drift"; value: SourceDrift }
  | { type: "unique_examples"; value: UniqueExamples }
);

export interface CalculationPage {
  generation: string;
  calculation: Calculation;
  items: DerivedItem[];
  complete: boolean;
  status: "scanning" | "available" | "unavailable" | "no_sample";
  reason: string | null;
  missing_ranges: MeasurementGap[];
  missing_omitted: number;
  next_page_token: string | null;
}

export type HostCalculations = {
  host: CalculationPage;
  phases: CalculationPage;
  work: CalculationPage;
};

export type Reference = import("./experts").ExpertInput;
export type ModelResult = {
  type: "layer" | "parameter" | "optimizer_parameter" | "distribution" | "head" | "attention" | "map" | "histogram" |
    "residual" | "normalization" | "expert_column" | "expert_window" | "pooled_column" | "pooled_window" |
    "rank_progress" | "replica_comparison" | "missing_input" | "conflict";
  value: Record<string, unknown> | null;
  inputs: Reference[];
  rank: number;
  attempt: string;
  step: string;
  status: Status;
  reason: string | null;
};
