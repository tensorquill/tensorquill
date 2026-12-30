import type { RouterData } from "./chart";
import type { IncidentsPage, Replica, Report, ReportSummary, WatchdogIncident } from "./evidence";
import type { CatalogPage, Count, MeasurementPage } from "./measurements";

declare module "../ui/js/api.js" {
  interface ReadFailure {
    retryAfter?: number;
  }
}

interface Replies {
  server: ServerStatus;
  runs: RunsPage;
  run: RunSummary;
  status: unknown;
  incidents: IncidentsPage;
  ranks: RanksPage;
  report: Report & { run_id: string };
  rows: RowsPage;
  router: RouterData;
  series: SeriesPage;
  allSeries: AllAttemptsSeriesPage;
  measurements: CatalogPage;
  read: MeasurementPage;
}

// Only the path builders know the resource. Arbitrary strings require validation.
declare const endpoint: unique symbol;
export type ApiPath<K extends keyof Replies> = string & { readonly [endpoint]: K };
export type SeriesQuery = string & { readonly [endpoint]: "seriesQuery" };
export type ReadBody<P extends string> = P extends ApiPath<infer K> ? Replies[K] : unknown;

export interface ReadOptions {
  signal?: AbortSignal;
  inspection?: boolean;
  missing?: boolean;
}

export interface ServerStatus {
  version: string;
  protocol: number;
  read_api: number;
  store_id: string | null;
  catalog: { state: "ready" | "building" | "off"; stale: number; built_at_ms: number | null };
  judge_intake: boolean;
  records?: FolderProgress & {
    listings: number;
    ranks: number;
    caught_up: number;
    lines_skipped: number;
    lines_left_out: number;
    behind: Array<FolderProgress & { run_id: string; rank: number; file: string; problem: string | null }>;
    behind_more: number;
    listed: number;
    listed_first: { file: string; reason: string }[];
  };
}

interface FolderProgress {
  bytes_present: number;
  bytes_read: number;
  bytes_stored: number;
}

export type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue };

export interface Manifest {
  schema_version?: 1;
  run_id?: string | null;
  project?: string;
  name?: string | null;
  group?: string | null;
  role?: string;
  tags?: string[];
  tags_omitted?: number;
  config?: Record<string, JsonValue>;
  world_size?: number | null;
  pinned_flush?: boolean;
  created_at?: string;
  sdk_version?: string;
  python_version?: string;
  torch_version?: string;
  versions?: JsonValue;
  capture?: JsonValue;
  numerical_settings?: JsonValue;
  distributed?: JsonValue;
  hardware?: JsonValue;
  readers?: JsonValue;
  git?: JsonValue;
  run_id_source?: string;
  earlier_attempts?: Array<Record<string, JsonValue>>;
  omissions_and_redactions?: { counts?: { setup_fields_omitted?: number } };
}

export interface RunListing {
  run_id: string;
  project: string | null;
  name: string | null;
  state: string | null;
  last_step: number | null;
  ranks: number;
  status_written_ms: number | null;
  incidents: Record<string, number>;
  first_incident: { rank: number; kind: string | null; class: string | null; step: number | null } | null;
  kind_checks: Record<string, number>;
}

export interface RunsPage {
  runs: RunListing[];
  next_page_token?: string;
}

export interface Rank {
  rank: number;
  state: string | null;
  severity: string | null;
  attempt: number | null;
  last_step: number | null;
  end_state: string | null;
  host: string | null;
  report: ReportSummary | null;
}

export interface RanksPage {
  run_id: string;
  ranks: Rank[];
  next_page_token?: string;
}

export interface RunSummary extends Omit<RunListing, "ranks"> {
  run_id_source: string | null;
  world_size: number | null;
  manifest: Manifest | null;
  ranks: Rank[];
  ranks_omitted?: number;
}

export interface RunReason {
  state?: string;
  code?: string;
  detail?: string;
  ranks?: number[];
  kinds?: string[];
  checks?: string[];
  summary?: string;
}

// readStatus keeps an entry with no rank, but it cannot identify a stored rank.
export interface StatusRank {
  rank?: number;
  attempt?: number;
  attempt_without_steps?: boolean;
  capture_stopped?: { reason?: string; seconds?: number; step?: number | null };
  dropped_row_keys?: Record<string, number>;
  dropped_rows?: number;
  ended?: { state?: string; outcome?: string; exception?: string };
  heartbeat_age_seconds?: number | null;
  last_step?: number | null;
  late_steps_confirmed?: number;
  lines_left_out?: number;
  lines_skipped?: number;
  liveness?: string;
  liveness_reason?: string;
  phase?: string;
  phase_seconds?: number;
  refused_batch_keys?: Record<string, number>;
  refused_batches?: number;
  rows_not_newer?: number;
  scalars_not_newer?: number;
  seconds_since_progress?: number;
  silence_threshold_seconds?: number;
  critical_after_seconds?: number;
  severity?: string | null;
  stack?: Record<string, unknown>;
  state?: string;
  stopped_as?: string;
  stream?: string;
  superseded_rows?: number;
  work?: number | null;
}

export interface RunStatus {
  schema_version?: 1;
  run_id?: string;
  written_at_ms?: number;
  server_running?: boolean;
  refresh_seconds?: number;
  silent_floor_seconds?: number;
  silent_factor?: number;
  critical_seconds?: number;
  start_seconds?: number;
  pause_seconds?: number;
  pauses?: Record<string, { count: number; total_seconds: number; max_seconds: number; last_seconds: number }>;
  recommended_silent_seconds?: number | null;
  world_size?: number | null;
  missing_ranks?: number[];
  missing_ranks_omitted?: number;
  summary?: string;
  ranks: StatusRank[];
  incidents?: WatchdogIncident[];
  abandoned?: boolean;
  restart?: unknown[];
  run_state?: { state?: string; reasons?: RunReason[] };
  replica?: Replica;
  ranks_compared?: number[];
  duplicate_batches?: Partial<WatchdogIncident> & { kind?: "duplicate_batches"; ranks_compared?: number[]; duplicated_steps?: number };
  cross_rank_unread?: Record<string, unknown>;
}

// A listing can replace both clock inputs with null until its own status arrives.
export interface StatusClock extends Pick<RunStatus, "server_running" | "refresh_seconds" | "abandoned"> {
  summary?: string | null;
  written_at_ms?: number | null;
}

interface StoredStep<T> {
  attempt: T;
  step: T;
}

interface RankRead<T> {
  stored_through: StoredStep<T> | null;
  held: { rows: T; first_step: T; last_step: T } | null;
}

type RowNumber = number | "nan" | "inf" | "-inf";

export interface TrainingRow extends StoredStep<number> {
  run_id: string;
  rank: number;
  scalars?: Record<string, RowNumber | null> | null;
  grad_norm?: RowNumber | null;
  step_time?: RowNumber | null;
  clip_grad_norm?: RowNumber | null;
}

export interface RowsPage extends RankRead<number> {
  rows: TrainingRow[];
  next_page_token?: string;
}

// Chart reads preserve integer tokens outside the safe range as decimal strings.
export type SeriesPoint = [step: Count, value: RowNumber | Count | null];

type Series<T> = RankRead<Count> & { points: T[]; of: number } & (
  | { downsampled: false; buckets: null }
  | { downsampled: true; buckets: number }
);

export type SeriesPage = Series<SeriesPoint>;
export type AllAttemptsSeriesPage = Series<[attempt: Count, ...SeriesPoint]>;
