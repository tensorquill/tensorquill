import type { ApiPath, JsonValue, ReadOptions } from "./api";
import type { ClipCall, CallReading, OptimizerUpdate, Outcome } from "./investigation";

// Unsafe JSON integers retain their original decimal digits.
export type Count = number | `${bigint}`;

export type History = "resolved" | "historical";
export type MeasurementRange = { from_step: string, to_step: string };

interface Position {
  step: string;
  seq: string | null;
  ordinal: string | null;
  observed_at?: number;
  observed_ns?: string;
  at_ns?: string;
  start_ns?: string;
  end_ns?: string;
}

// Projected ordinals are strings even when the catalog can use a safe number.
type CatalogPosition = Omit<Position, "ordinal"> & { ordinal: Count | null };
type DescriptorStatus = "available" | "disabled" | "inapplicable" | "awaiting_sample" | "unreadable" | "unavailable";
export type MeasurementStatus = DescriptorStatus | "no_sample" | "omitted" | "unsupported";
type Fact = string | number | boolean | null;

interface DescriptorFields {
  id: string;
  kind: "calls" | "distribution" | "event" | "matrix" | "omission" | "reader" | "request" |
    "sample" | "scalar" | "span" | "summary" | "vector";
  name: string | null;
  entity: string | null;
  source: string | null;
  label_omitted: boolean;
  version: number | string | null;
  units: string | null;
  population: string | null;
  cadence: number | string | null;
  reduction: string | null;
  status: DescriptorStatus;
  reason: string | null;
  complete: boolean;
  count: Count;
  omitted: Count | null;
  first: CatalogPosition | null;
  last: CatalogPosition | null;
  dimensions?: Record<string, Fact>;
  dtype?: string | null;
  axes?: (string | null)[];
  top_k?: Count | null;
  no_tokens?: boolean;
  scoring?: "sigmoid" | "softmax";
  routing_form?: "counts" | "indices" | "map" | "scores";
  routing_point?: "requested" | "dispatched" | "unknown";
  shape?: number[];
  direction?: "higher" | "lower" | null;
  origin?: string | null;
  phase?: string | null;
  process?: Fact;
  mount_slot?: Fact;
  clock?: string | null;
  comparison?: string;
  requested?: boolean;
  observed_in_run?: boolean;
  matched?: boolean;
  overridden?: boolean;
}

type ClipMetadata = Pick<ClipCall, "optimizer" | "group" | "parameters" | "scope" | "algorithm" | "source_version">;
type DescriptorIdentity =
  | ({ family: "clipping" } & { [K in keyof ClipMetadata]?: ClipMetadata[K] | null })
  | { family: "replica", group?: number[] | null }
  | { family: "backward" | "column" | "layer" | "measurement" | "parameter" | "probe" |
      "router" | "scalar" | "system" | "training", group?: never };

export type RecordDescriptor = DescriptorFields & DescriptorIdentity & {
  reader: "record";
  rank: number;
  attempt: string;
  attachment: "scalar" | "training";
};

export type Descriptor = RecordDescriptor | (DescriptorFields & {
  reader: "manifest";
  family: "request";
  group?: never;
  rank: null;
  attempt: null;
  attachment: null;
});

export interface MeasurementGap {
  indexed_columns?: true;
  domain: "seq" | "step" | "attempts" | "manifest";
  reason: string;
  rank?: number | null;
  attempt?: string;
  first?: string;
  last?: string;
  fallback?: "numeric";
}

interface PageMetadata {
  generation: string;
  missing_ranges: MeasurementGap[];
  missing_omitted: number;
  next_page_token: string | null;
  restarted?: boolean;
  readAt?: number;
}

export interface CatalogPage extends PageMetadata {
  calculation_reads?: boolean;
  mode?: never;
  status?: never;
  complete?: never;
  membership: "ledger" | "listed" | "mixed" | null;
  scan_complete: boolean;
  scan_in_progress: boolean;
  scanned_documents: number;
  scanned_parts: number;
  total_parts: number | null;
  items: Descriptor[];
}

export interface CatalogQuery {
  training?: boolean;
  error?: never;
  mode?: never;
  generation?: never;
  limit: number;
  q?: string;
  rank?: number | string;
  attempt?: string;
  page_token?: string;
}

interface MeasurementFields extends Position {
  calculated?: Record<string, unknown> | null;
  derived?: Outcome | CallReading;
  attempt: string;
  reason?: string | null;
  displaced?: boolean;
  omitted?: Count | null;
  projection_omitted?: boolean;
  mask?: boolean[];
  metadata?: Record<string, Fact>;
  dtype?: string | null;
  step_ts?: number;
  sample_ref?: string;
  window?: number | null;
  poll_id?: string;
  throttle_at_us?: string;
  comparison?: string;
  factor_inputs_invalid?: boolean;
  step_skipped?: boolean;
  step_skipped_part?: OptimizerUpdate["step_skipped_part"];
  update?: OptimizerUpdate;
}

export type Measurement = MeasurementFields & (
  | { status: "available", value: JsonValue, precision: string | null }
  | { status: Exclude<MeasurementStatus, "available">, value?: never, precision?: never }
);

export interface Extremum extends Position {
  status?: never;
  value: number | string | boolean;
  precision: string;
  displaced: boolean;
  comparison?: string;
  step_skipped_part?: OptimizerUpdate["step_skipped_part"];
}

export interface Bucket {
  range: MeasurementRange;
  actual: MeasurementRange;
  count: Count;
  nan: Count;
  posinf: Count;
  neginf: Count;
  masked: Count;
  min: Extremum | null;
  max: Extremum | null;
}

interface Projection extends PageMetadata {
  scan_in_progress?: never;
  id: string;
  rank: number;
  descriptor: RecordDescriptor;
  resolution: "exact" | "latest_scalar";
  history: History;
  requested: MeasurementRange;
  actual: MeasurementRange | null;
  status: MeasurementStatus | "ambiguous" | "scanning";
  complete: boolean;
  thinned: boolean;
  omitted: Count | null;
  projection_omitted: number;
}

export interface SamplePage extends Projection {
  support_gap?: never;
  mode: "rows" | "point";
  items: Measurement[];
}

export interface TilePage extends Projection {
  support_gap?: never;
  mode: "tile";
  items: Measurement[];
  expert_from: number;
  expert_to: number;
  total_experts: number;
}

export interface OverviewPage extends Projection {
  mode: "overview";
  items: Bucket[];
  requested_buckets: number;
  effective_buckets?: number;
  support_gap: Position | null;
}

export type MeasurementPage = SamplePage | TilePage | OverviewPage;

interface Selector {
  id: string;
  rank: number;
  generation: string;
  attempt?: string;
  page_token?: string;
}

export interface PointQuery extends Selector {
  derived?: boolean;
  mode: "point";
  step: string;
  seq?: string;
  ordinal?: string;
  occurrence?: true;
}

export interface RowsQuery extends Selector {
  derived?: boolean;
  mode: "rows";
  limit: number;
  from_step?: string;
  to_step?: string;
}

export type MeasurementQuery = PointQuery | RowsQuery |
  (Selector & { mode: "tile", limit: number, from_step?: string, to_step?: string }) |
  (Selector & { mode: "overview", field?: string, buckets?: number });

export type DiscoveryQuery = CatalogQuery | MeasurementQuery;
export type DiscoveryPage = CatalogPage | MeasurementPage;
export type MeasurementReadOptions = Omit<ReadOptions, "missing"> & { accept?: ((page: DiscoveryPage) => boolean) | null };
export type MeasurementRequest = ((
  path: ApiPath<"measurements" | "read">,
  options: MeasurementReadOptions & { signal: AbortSignal, accept: MeasurementReadOptions["accept"] }
) => Promise<DiscoveryPage | undefined>) & { generation?: AbortController };

export type CatalogDraft = (CatalogQuery & { rank?: string }) | { error: string, mode?: never, q?: never, rank?: never, attempt?: never };
type CatalogLogic = typeof import("../ui/js/logic/catalog.js");
export type MetricEntry = ReturnType<CatalogLogic["metricEntry"]>;
export type CatalogGroup = { title: string, entries: MetricEntry[] };
export type SampleRow = ReturnType<CatalogLogic["sampleRows"]>[number];
export type CatalogSelection = NonNullable<ReturnType<CatalogLogic["sampleSelection"]>>;

export type ReadableEntry = MetricEntry & { item: RecordDescriptor };
export interface ChartSlot {
  key: import("./chart").ChartKey;
  name: string;
  unit: string;
  choices: ReadableEntry[];
  refused: RecordDescriptor[];
  reason: string;
  item?: RecordDescriptor;
  page?: PanelPage | null;
  at?: number;
}

export type PanelPage = MeasurementPage & {
  page_token?: string;
  refusals?: Measurement[];
  unreadRefusals?: RecordDescriptor[];
};

export type SingleSample = Extremum & {
  attempt: string;
  reason?: never;
  omitted?: never;
  projection_omitted?: never;
  mask?: never;
  metadata?: never;
};
export type PanelItem = Measurement | SingleSample;
export type PanelReading = {
  item?: PanelItem;
  previous?: Measurement;
  before?: string | null;
  after?: string | null;
  sources?: RecordDescriptor[];
  refusals?: Measurement[];
} & (
  | { status: "bucket", range: MeasurementRange }
  | { status: "refused", refusals: Measurement[] }
  | { status: MeasurementStatus | "ambiguous" | "unknown" | "scanning" }
);

export interface GridTraining {
  first: number;
  last: number;
  rank: number;
  attempt?: string;
  latest: number | null;
  basis: import("./selection").InspectionBasis | null;
  target(step: string): import("./selection").InspectionPoint;
  coordinate(step: string): import("./selection").InspectionPoint;
}

export type GridTrainingResult =
  | { status: "more", token: string }
  | { status: "no_sample" }
  | (import("./selection").InspectionPoint & { status: "available", at: number });
