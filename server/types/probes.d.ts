import type { ChartKey } from "./chart";
import type { Report } from "./evidence";
import type { CatalogPage, Count, History, Measurement, RecordDescriptor, SamplePage } from "./measurements";
import type { InspectionPoint, Sample } from "./selection";

export type { Selection as ProbeSelection } from "./selection";
type Address = Pick<RecordDescriptor, "rank" | "attempt">;
type Position = Pick<Sample, "step">;
export type ProbeScope = { run: string, generation: string, history: History }
export type ProbePoint = InspectionPoint & ProbeScope & { sample: Sample & { attempt: string } }
// Only sample populations are bounded to safe integers. Identity fields
// and shape extents can arrive as exact decimal strings.
export type ProbeFacts = Record<string, number>
export type ProbeMetadata = Record<string, Count> &
  Partial<Record<"sampled" | "masked" | "zeros" | "input_dtype" | "epsilon", number>>
export type ProbeDimensions = Record<string, Count> & {
  axis: number, device: number, mode: number, dtype: number, replay: number,
  reader: Count, sampling: Count, reader_version: Count
}
export type ProbeDescriptor = RecordDescriptor
export type Distribution = {
  edges: Count[], counts: number[], underflow: number, overflow: number,
  finite: number, nan: number, posinf: number, neginf: number
}
export type LegacySummary = {
  map_scope?: "packed",
  rows?: number, masked_rows?: number, invalid_rows?: number, query_len?: number, key_len?: number,
  entropy?: (number | string)[], entropy_share?: (number | string)[], max_logit?: (number | string)[],
  positions?: number, nonfinite_positions?: number, overflow_positions?: number, vocab?: number, calls?: number,
  norm?: number, mean?: number, log_z?: number, gap?: number, gap_relative?: number | null,
  input_dtype?: string, weight_dtype?: string, not_read?: boolean
}
export type ProbeSample<T = unknown> = Measurement & { value: T, metadata: ProbeMetadata }
export type ProbePage = SamplePage & { request_token?: string | null }
export type ProbeCatalog = Omit<CatalogPage, "items"> & { items: RecordDescriptor[], probePending?: boolean }
export type ProbeInput = {
  run: string, generation: string, history?: History, catalog: ProbeCatalog, pages: ProbePage[],
  reports?: Report[], incompleteIds?: string[], partial?: boolean
}
export type ProbeCarry = ProbeScope & {
  items: ProbeDescriptor[], pages: ProbePage[], withheld: string[], bytes: number, rows: number
}
export type ProbeSettings = {
  [key: string]: number | string | Count[] | boolean | undefined,
  shape: Count[], device: string, dtype: string, mode: string, reduction: string,
  reader: Count, reader_version: Count, axis: number, replay: number, sampling: Count,
  fingerprint: Count, mask_id: Count, mask_digest?: Count, cohort?: Count, exponent?: boolean,
  reference?: string, input_dtype?: string, epsilon?: number, head?: Count, scale?: number,
  q_stage?: Count, k_stage?: Count, head_dim?: Count
}
export type ProbeSummary = Record<string, unknown> & {
  input?: Record<string, number | null>, output?: Record<string, number | null>, distribution?: Distribution, sampled?: number, masked?: number,
  constant?: number, nonfinite?: Count, finite?: Count, rms_ratio?: number | null,
  positions?: number, rows?: number, invalid_rows?: number, masked_rows?: number, valid_rows?: number
}
export type ProbeMap = (number | null)[][]
export type ProbeHistogram = NonNullable<ReturnType<typeof import("../ui/js/logic/grid.js").histogram>> & {
  sample: Measurement
}
export type Observation = Address & Position & {
  stage: string, layer: string, status: string, source?: string, order: string, attachment: string, ordinal?: Measurement["ordinal"],
  settings?: ProbeSettings | null, summary?: ProbeSummary | null, support?: number[], histogram?: ProbeHistogram | null
}
export type Decoded = Observation & ({ settings?: null } | { settings: ProbeSettings, summary: ProbeSummary })
export type ProbeRow = Decoded & { key: string, label: string, target: ProbePoint, map?: ProbeMap, checked?: boolean }
export type LayerKey = Extract<ChartKey, "mean" | "std" | "max" | "zeros">
export type ProbeSeries = Address & {
  key: LayerKey, label: string, items: (Position & {
    target: ProbePoint, value: number | string | null | undefined, status: "available" | "unavailable"
  })[]
}
export type ProbeTable = { title: string, columns: string[], rows: (string | number | null | undefined)[][] }
export type ProbeEvidence = ProbeScope & { rows: ProbeRow[], tables: ProbeTable[], complete: boolean }
export type Group = [count: number, ranges: number[][]]

export type StructuredRow = ProbeRow & { summary: ProbeSummary, settings: ProbeSettings }
export type NumericBranch = Record<string, number | null> & {
  finite: number, zeros: number, rms: number, zero_fraction: number | null
}
export type Moments = Record<string, unknown> & {
  zeros: number, finite: number, abs_max: number, mean: number, std: number, rms: number
}
