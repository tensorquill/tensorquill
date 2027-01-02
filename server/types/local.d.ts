import type { KnownKind } from "./evidence";

export type LocalSpan = {
  rank: number;
  attempt: string;
  first_step: string;
  last_step: string;
  superseded_from_step?: string | null;
};

export type LocalWindow = LocalSpan & { launch: string; training_history: string };

export interface LocalIdentity {
  run: string;
  revision: string;
  ranks: LocalWindow[];
}

export interface LocalEnvelope {
  schema_version: 1;
  source_version: 1;
  generated_at_utc: string;
  identity: LocalIdentity;
  provenance: "user_supplied";
  scope: number[];
}

export type LocalRankState = { rank: number; state: string };
type OfflineSource = "flight_recorder" | "traincheck";
type OfflineCheck = { check: string; value: string | null; enough_history: boolean | null };
type Origin = { identity: LocalIdentity; version: string; observed_ns: string[]; latest_training_ns: string };
type FileResults = {
  traincheck?: { distinct_invariants_violated: number; first_violation_step: string | null };
  flight_recorder?: { problem_count: number; collectives: number; ignored_before_buffer_start: number };
};

export type WatchdogRank = { rank: number; attempt: string | null; last_step: string | null; stopped: boolean };
export type ReportCoverage = {
  blocks: Record<string, string>;
  world_size: number | null;
  missing: number[];
  stopped: number[];
  external: Record<OfflineSource, string>;
  degraded: string[];
  unread_incidents: number[];
  records: "read_error" | "not_checked" | "read";
  earlier_spans: LocalSpan[];
  records_unreadable: number[];
  pending: number;
  optional: number;
  lines_left_out: number | null;
  unjudged: LocalRankState[];
  stale_or_unjudged_stored: number[];
  stored_states: LocalRankState[];
  flight_recorder: { dumped_ranks: number[]; incomplete_dumps: boolean } | null;
  recomputed: number[];
  watchdog_origin?: { written_at_ms: string; ranks?: WatchdogRank[]; kind?: string; step?: string; latest_training_ns?: string };
  latest_training_ns?: string;
  memory_inputs?: Array<{
    rank: number; state: string; reason: string | null; attempt: string | null; step: string | null; peak_allocated: string | null;
  }>;
} & ({
  offline_checks: OfflineCheck[];
  origins: Partial<Record<OfflineSource, Origin>>;
  file_results: FileResults;
  offline_waiting: string[];
  offline_disabled: string[];
} | {
  offline_checks?: never;
  origins?: never;
});

export type LocalFinding = {
  index: number;
  kind: KnownKind;
  rank: number | null;
  attempt: string | null;
  step: string | null;
  occurrences: number | null;
  training_rows: number | null;
  basis: "run" | "selected" | "earlier" | OfflineSource;
  members: number[];
  in_scope: number[];
  traincheck?: {
    distinct_invariants_violated: number; multiple_files: boolean;
    violations: Array<{ first_step: string | null; last_step: string | null; occurrences: number | null }>;
  };
  collective?: {
    expected_ranks: number[]; missing_ranks: number[]; collective_seq_id: string | null;
    collective: string | null; all_ranks_entered: boolean | null;
  };
  watchdog?: {
    written_at_ms?: string | null; assessment: string | null; corroborated_by: string | null;
    missing_ranks_omitted: number; ranks: WatchdogRank[]; missing_ranks: number[];
  };
  memory?: { ranks: number[]; peak_allocated: Record<string, string>; median_peak_allocated: number | bigint };
};

export type LocalReport = LocalEnvelope & {
  source_kind: "rank_file" | "records_folder" | "server_store_reports" | "server_store_recomputed";
  summary?: never;
  risk?: never;
  basis?: never;
  coverage: ReportCoverage;
  payload: { findings: LocalFinding[]; total: number; capture?: import("./capture").Capture[] };
  omissions: { findings: number; unsupported: number; narrowed: number; source_limitations: number; not_read: number };
};

type ClockGap = "missing_step" | "missing_clock" | "invalid_clock" | "clock_backwards";
export type Risk =
  | { state: "no_incident" | "narrowed" | "unavailable"; reason?: never }
  | ({ state: "rank"; incident: KnownKind; since_step: string | null } & (
    | { hours: null; reason: ClockGap; elapsed_seconds: null; until_step: string | null }
    | { hours: number; reason: null; elapsed_seconds: number; until_step: string }
  ))
  | {
    state: "run"; since_rank: number | null; since_step: string | null; rank_hours: number | null;
    ranks: Record<number, number>; unavailable: Record<number, ClockGap>;
    ranks_unknown: number[]; ranks_without_incident: number[];
  };
export type RetryStage = "reserved" | "invoked" | "failed" | "acknowledged" | "completed" | "confirmed";
export type RetryHistory = Map<number, { route: string } & Partial<Record<RetryStage, number>>>;
export type DeliveryMatch = {
  stage: "matched"; delivery: string; finding: string; kind: KnownKind | "other"; step: string | null;
  ranks: number[]; attempts_by_rank: Record<string, string>; stopped_at: Record<string, string | null>;
  sample_steps?: Record<number, string>; comparison?: string; retry?: never;
};
type Event = { target: "command" | "webhook"; at_ms: number; alias: number; revision: number } & (
  | { stage: "configured"; delivery?: never; retry?: never }
  | DeliveryMatch
  | { stage: RetryStage; delivery: string; retry: number }
);
type Comparison = { index: number; origin?: string; ranks: number[] | null; excluded?: { rank: number; attempt: string }[] };
export type HistoryState = "not_supplied" | "partial" | "supplied";
type ServiceRecord = {
  rank: number; at_ms: number; source: "trainer" | "capture" | "transport" | "watchdog";
  read_error?: true; training_step?: string; ledger?: Record<string, number>;
  phase?: "train" | "eval" | "checkpoint" | "other"; contact?: "current" | "stale" | "unknown";
  lag_ms?: number; heartbeat_age_seconds?: number; started_ms?: number; stopped_ms?: number; flushes?: number;
  queue_high_water?: number; queue_depth?: number; lost_observations?: number; refused_batches?: number;
};
export interface LocalOperations {
  schema_version: 1;
  identity?: never;
  summary: LocalReport;
  scope: number[];
  risk: Risk;
  omitted: Pick<LocalFinding, "index" | "kind" | "step" | "members">[];
  observations: ServiceRecord[];
  stops: Record<string, string | null>;
  benchmarks: Array<{
    rank: number; collector: string; mode: "on" | "off"; revision: string; setup: string; warmup: number;
    ms_per_update: number; p50_ms: number; p95_ms: number; peak_bytes: number | null;
    queue_high_water: number | null; lost_observations: number | null;
  }>;
  history: {
    version: 1; scope: { run: string; launch: string; attempt: string };
    overflow: boolean; incomplete: boolean; cutoff_ms: number; events: Event[];
  } | null;
  historyState: HistoryState;
  activation?: Comparison;
  fingerprint?: Comparison;
}

type Observations = LocalEnvelope & { summary?: never; risk?: never };
type ReadingState = "observed" | "missing" | "read_error" | "not_configured";
export type LocalNumber = number | bigint | Number;
export type DeviceField = { id: number; unit: "ratio" | "B/s"; state: string; value: LocalNumber | null };
type DeviceWindow = {
  rank: number; attempt: string; step: string; device: string; shared: boolean; version: string;
  session: number; clock: number; start_ns: string; end_ns: string; permission: "granted" | "denied";
  state: "observed" | "paused" | "conflict" | "unreliable" | "read_error";
};
type DeviceReading = { unit: string; reason: string | null; value: LocalNumber | null };
type DevicePayload = DeviceWindow & { result: Record<string, DeviceReading>; reasons?: never } & (
  | { tool: "ncu"; action: number; data: { supported: boolean; dram_bytes: string | null; duration_ns: string | null } }
  | { tool: "dcgm"; link: number | null; data: { supported: number[]; accounting: "headers_and_payload"; fields: DeviceField[] } }
);
type DeviceOmission = DeviceWindow & { reasons: Record<string, string | null>; data?: never; result?: never } & (
  | { tool: "ncu"; action: number }
  | { tool: "dcgm"; link: number | null; field_states: Record<string, string | null> }
);
export type DeviceRow = DevicePayload | DeviceOmission;
export type LocalDevices = Observations & {
  source_kind: "devices";
  basis?: never;
  payload: DevicePayload[];
  omissions: DeviceOmission[];
  coverage: Array<{ rank: number; dcgm: ReadingState | "denied"; ncu: ReadingState | "denied" }>;
};

type Dtype = "float16" | "bfloat16" | "float32" | "float64";
export type TraceContext = {
  inputs: number; rng: number; weights: number; mode: "train" | "eval"; modes: number; version: string;
  positions: number; mask: number; shape: number[]; sampled: number; dtype: Dtype; stage: string; layer: number;
};
type Reference = { context: TraceContext; reference: TraceContext | null };
type Category = "zero" | "nan" | "+inf" | "-inf";
type CastData = Reference & {
  edges: number[];
  counts: { before: Category | "normal" | "subnormal" | null; after: number | Category; count: number; clipped: boolean }[];
};
type CastResult = {
  bins: number[]; under: number; over: number; subnormal: number; zero: number; nan: number;
  positive_inf: number; negative_inf: number; zeroed: number | null; overflow: number | null;
  clipped: number | null; paired: number | null;
};
type RoundingHistory = { unchanged: number; denominator: number };
type RoundingData = Reference & {
  counts: Record<"skipped" | "untouched" | "zero_lr" | "zero_intent" | "rounded_away" | "changed" | "master_only" | "unavailable", number>;
  master_policy: "direct" | "fp32_master"; rounding: null | "unsupported" | "nearest_even";
  applied: boolean | null; zero_lr: boolean; reason: string | null;
  direct_nonzero: Record<"denominator" | "below_spacing" | "below_half" | "ties" | "rounded_away", number>;
  spacing: LocalNumber[] | null;
  previous: RoundingHistory; start: RoundingHistory;
};
type RoundingResult = { rounded_away_percent: number | null; previous_changed: number | null; start_changed: number | null };
type Peak = { count: number; pairs: [number, number][] };
export type ComparedRow = {
  order: number; kind: string; layer: number; shape: number[]; elements: number;
  max_abs: LocalNumber; max_rel: LocalNumber; outside: number; reason: null;
  peaks?: { inside: Peak; outside: Peak };
};
type ComparisonData = Reference & {
  atol: LocalNumber; rtol: LocalNumber;
  comparisons: Array<ComparedRow | {
    order: number; kind: string; layer: number; shape: number[] | null;
    elements: null; max_abs: null; max_rel: null; outside: null; reason: string;
  }>;
};
type Operation = { order: number; operation: number; at: string };
type OperationData = {
  context: TraceContext;
  operations: Array<Operation & { input: string; output: string; fused: boolean; shape: number[]; dtype: Dtype }>;
};
type Collective = { elements: string; width: number } | null;
export type TimedEvent = {
  stream: number; clock: number; activity: string; start: string | null; end: string | null; shape: number[] | null;
};
type CompilerEvent = { at: string; reason: string; shape: number[] | null };
type CompilerKey = "recompile" | "graph_break" | "fallback";
type TimingAnswer = { events: number | null; work_ms: number | null; elapsed_ms: number | null };
type TraceVariants = {
  host: [TimedEvent[], TimingAnswer & { wait_ms: number | null }];
  device: [TimedEvent[], TimingAnswer & Record<"communication_work_ms" | "communication_ms" | "compute_ms" | "overlap_ms" | "overlap_percent", number | null>];
  compiler: [{ spans: TimedEvent[] | null } & Record<CompilerKey, CompilerEvent[] | null>, Record<CompilerKey | "compile_ms" | "compile_work_ms", number | null>];
  collective: [{ input: Collective; output: Collective }, { logical_input_bytes: string | null; logical_output_bytes: string | null }];
  cast: [CastData, CastResult];
  rounding: [RoundingData, RoundingResult];
  comparison: [ComparisonData, { first_difference: number | null; first_different_row: number | null; compared: number }];
  operations: [OperationData, Record<"first_nonfinite" | "transition", Operation | null>];
};
type TraceBase = {
  rank: number; attempt: string; step: string; cycle: number; backend: string; version: string;
  device: string; device_index: number; unit: "ns" | "us" | "ms" | "s";
  clock: number; start: string; end: string; omitted: number;
};
export type Trace<K extends keyof TraceVariants = keyof TraceVariants> = TraceBase & {
  [P in K]: { state: "observed"; kind: P; data: TraceVariants[P][0]; result: TraceVariants[P][1] & { gaps: string[] } }
}[K];
export type TraceRow = Trace | TraceBase & {
  state: "unavailable"; kind: keyof TraceVariants; data: []; result: { gaps: ["unavailable"] };
};
export type LocalTraces = Observations & {
  source_kind: "traces";
  basis?: never;
  payload: TraceRow[];
  omissions: { windows: number };
  coverage: Array<{ rank: number; state: ReadingState; windows: number }>;
};

export type SavedCheckpoint = { checkpoint: string; attempt: string; ordinal: string };
export type SaveProgress = {
  launch: string; training_history: string; through_step: string; verified_from_start: true;
  elapsed_ns: string | null; unique_valid_tokens: string | null;
};
type MetricKey = "source" | "evaluator" | "settings" | "task" | "dataset" | "revision" | "split" | "scorer" | "key" | "reduction" | "population";
export type LocalScore = Partial<Record<MetricKey, string | null>> & {
  unit?: string | null; direction?: "higher" | "lower" | null; count?: number | null;
  status?: "complete" | "partial" | "failed" | "unscored" | null; value?: LocalNumber | null;
};
type Evaluation = {
  checkpoint: SavedCheckpoint | null; verified: boolean; arrived_at_utc: string;
  score: LocalScore; baseline: LocalScore | null; target: LocalNumber | null;
  interval: { method: string; level: LocalNumber; lower: LocalNumber; upper: LocalNumber; unit: string } | null;
};
type Probe = {
  first_step: string; rows: number; features: number; shape: number[]; valid: number | null; mode: "train" | "eval"; dtype: string;
} & Record<"input" | "mask" | "layer" | "axes" | "heads" | "reader" | "version" | "sampling" | "positions" | "device" | "stage", string>;
export type ProbeData = {
  probe: Probe; reason?: string; always_zero?: number;
  q_stage?: string | null; k_stage?: string | null; alpha?: LocalNumber;
  dimension?: number; q_rms?: LocalNumber; k_rms?: LocalNumber;
  sequence?: string; segment?: string; index?: string; state_rms?: LocalNumber;
  previous_segment?: string | null; previous_index?: string | null; change_rms?: LocalNumber | null;
  centered_energy?: LocalNumber[]; nonzero?: number; mean_cosine?: LocalNumber | null; mean_l2?: LocalNumber;
};
type OptimizerSide = Record<"optimizer" | "group" | "aliases" | "shard" | "positions" | "sampling" | "boundary", string> & {
  dtype: string; elements: number; sampled: number; step: string; attempt: string;
};
type OptimizerData = {
  left: OptimizerSide; right: OptimizerSide;
  pre_l2?: LocalNumber; update_rms?: LocalNumber; basis?: string; applied?: boolean | null;
  norm_a?: LocalNumber; norm_b?: LocalNumber; dot?: LocalNumber; pre_clip?: boolean; common_scale?: boolean;
  decomposed?: boolean; reduction?: string; microbatch_a?: number; microbatch_b?: number;
};
type AuditData = Record<"dataset" | "split" | "revision" | "source" | "window" | "method" | "expected_revision", string> & {
  audited_at_utc: string; checked: number; excluded: number; hits: number;
  layout?: string; validated?: boolean; observed?: string | null; benchmark?: string; benchmark_revision?: string; threshold?: LocalNumber;
};
type ResourceData = Record<"model" | "target" | "phase" | "window" | "start_ns" | "end_ns", string> & {
  precision: string | null; device?: string; hourly_price?: LocalNumber | null; currency?: string | null; peak_flops?: LocalNumber | null;
  partition?: string; unit?: string; units?: string; convention?: string; active_experts?: number;
  flops_per_unit?: LocalNumber | null; passes?: string; recomputation?: boolean;
};
type ComparisonState = "diverged" | "no_divergence" | "no_answer" | "not_read" | "no_records" | "ranks_differ";
type ChartValue = LocalNumber | "nan" | "inf" | "-inf" | null;
type ComparedRuns = {
  primary: LocalIdentity; peer: LocalReport | null; reference: LocalIdentity;
  same: number; differs: { kind: KnownKind; a: string; b: string }[];
  not_said_by: string[]; config_changes: string[]; state: ComparisonState;
  common: number; series: string; unit: string; first: string | null;
  points: { step: string; a: ChartValue; b: ChartValue }[]; ranks_read?: { A: number | null; B: number | null };
};
type SeedData = {
  left: string; right: string; independent: boolean; metric: LocalScore;
  runs: { variant: string; seed: string; score: LocalScore }[];
};
export type SeedRun = SeedData["runs"][number] & { reason: string | null };
export type ResearchData = {
  representation: Required<Pick<ProbeData, "probe" | "centered_energy" | "nonzero" | "mean_cosine" | "mean_l2">>;
  attention: Required<Pick<ProbeData, "probe" | "q_stage" | "k_stage" | "alpha" | "dimension" | "q_rms" | "k_rms">>;
  inactivity: Required<Pick<ProbeData, "probe" | "always_zero">>;
  recurrent: Required<Pick<ProbeData, "probe" | "sequence" | "segment" | "index" | "state_rms" | "previous_segment" | "previous_index" | "change_rms">>;
  score: Evaluation; save: SavedCheckpoint & { progress?: SaveProgress }; comparison: ComparedRuns; update: OptimizerData; alignment: OptimizerData;
  leakage: AuditData; contamination: AuditData; work: ResourceData; allocation: ResourceData; seeds: SeedData;
};
type Incomplete = "refused" | "skipped" | "unavailable" | "incompatible" | "requested";
type ResearchBase = {
  id: string; rank: number; step: string;
  outcome: "complete" | Incomplete | ComparisonState | "historical" | "partial" | "failed" | "unscored" | "unlinked" | "incompatible_baseline";
};
export type ProbeResults = {
  representation: { sampled: boolean; pairs: number; variance: number; effective_rank: number | null };
  attention: { sampled: boolean; estimated_scale: number | null };
  inactivity: { sampled: boolean; inactive_share: number };
  recurrent: { sampled: boolean; change_rms: LocalNumber | null };
};
type ResearchResults = ProbeResults & {
  score: { linked: boolean; eligible: boolean; delta: number | bigint | null; favorable: boolean | null };
  seeds: { pairs: { seed: string; delta: number | bigint }[]; count: number; mean: number | bigint | null; sample_sd: number | null };
};
export type ResearchRow<K extends keyof ResearchData = keyof ResearchData> = ResearchBase & {
  [P in K]: { family: P; status: "complete"; data: ResearchData[P] } &
    (P extends "seeds" ? { runReasons: (string | null)[] } :
     P extends "score" ? { floating: boolean } :
     P extends "comparison" ? { deltas: (number | bigint | null)[] } : unknown) &
    (P extends keyof ResearchResults ? { result: ResearchResults[P] } : { result?: never })
}[K];
export type LocalResearch = Observations & {
  source_kind: "research";
  basis: LocalReport;
  payload: Array<ResearchRow | ResearchBase & { family: keyof ResearchData; status: Incomplete; result?: never; data: Pick<ProbeData, "probe" | "reason"> | null }>;
  coverage: Array<{ rank: number; state: ReadingState; omitted: number; records: number }>;
};
export type LocalDocument = LocalReport | LocalResearch | LocalTraces | LocalDevices | LocalOperations;

export type ObservationDocument = LocalDevices | LocalResearch | LocalTraces;
export type Observation = ObservationDocument["payload"][number];
export type LocalRole = "subject" | "reference" | "earlier";
export type LocalRelation = "separate" | "exact" | "historical" | "incompatible";
export type LocalFiles = Partial<Record<LocalRole, Readonly<LocalDocument>>>;
export type LocalProgress = {
  busy?: LocalRole;
  error?: "invalid" | "large" | "foreign" | "ambiguous" | "unreadable";
};
export type LocalState = LocalFiles & LocalProgress & { match: LocalRelation };

type Counts = Record<string, number>;
export type LocalReportPreview = Pick<ReportCoverage, "world_size" | "lines_left_out" | "pending" | "optional" | "records"> & {
  findings: number;
  total_findings: number;
  affected_ranks: number | null;
  missing: number;
  stopped: number;
  unjudged: Counts;
  unread_records: number;
  unread_incidents: number;
  gaps: number;
  blocks: Counts;
  traincheck: string;
  flight_recorder: string;
  external_verification: "incompatible" | "not_checked";
  omissions: LocalReport["omissions"];
};

export type LocalAggregate = Partial<Omit<LocalReportPreview, "omissions">> & Pick<LocalEnvelope, "provenance" | "schema_version" | "source_version"> & {
  source: "operations" | LocalReport["source_kind"] | ObservationDocument["source_kind"];
  ranks_in_scope: number;
  training_ranks: number;
  observations?: number;
  ranks_with_observations?: number;
  limited_observations?: number;
  limitations?: Counts;
  coverage?: Counts | { dcgm: Counts; ncu: Counts };
  omissions?: number | string | LocalReport["omissions"];
  results?: Counts;
  risk?: Risk["state"];
  risk_coverage?: { measured: number; unavailable: Counts; unknown: number; without_incident: number };
  risk_unavailable?: string | null;
  benchmark_trials?: number;
  history?: HistoryState;
  basis?: LocalAggregate;
};

export type LocalTable = {
  title: string;
  columns: string[];
  rows: (string | number | Number)[][];
  histograms?: { label: string; sample: { value: import("./probes").Distribution } }[];
};
export type LocalChoice = [LocalRole, string, LocalDocument | undefined];
export type LocalPanel = {
  status: string;
  caution: boolean;
  fragment: string | null;
  roles: Array<{ role: LocalRole; label: string; remove: "Cancel" | "Remove" | null; info: string | null }>;
} & ({
  difference: "revision" | "windows" | "history" | null;
  hint?: string;
  relation: string;
  facts: string[];
  tables: LocalTable[];
  preview: string;
} | { preview?: never; hint?: never });
