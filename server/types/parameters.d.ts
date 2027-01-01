import type { History, RecordDescriptor, Measurement, SamplePage } from "./measurements"
import type { InspectionPoint, Selection } from "./selection"
import type { LocalDocument, ResearchData } from "./local"

type Position = { step: string }
type Address = { rank: number, attempt: string }
export type ParameterScope = { run: string, generation: string, history: History }
export type ParameterPoint = InspectionPoint & ParameterScope & {
  sample: Position & { attempt: string }, scalarPeers?: ReadonlySet<string>
}
export type ParameterSelection = Selection
export type ParameterDescriptor = RecordDescriptor & { refused_count?: number }
type PrecisionFields = {
  weight_dtypes?: Partial<Record<"float16" | "bfloat16" | "float32" | "float64", number | string>>,
  weights_unchanged_16bit?: (string | null)[]
}
export type ParameterSample = Measurement & PrecisionFields
export type ParameterPage = SamplePage & { request_token?: string | null }
export type ParameterCatalog = {
  calculation_reads?: boolean;
  generation: string, scan_complete: boolean, optimizerPending?: boolean, trainingPending?: boolean, next_page_token?: string | null,
  items: ParameterDescriptor[]
}
export type ParameterInput = {
  decisions?: import("./calculations").OptimizerOutcomes;
  run: string, generation: string, history?: History, catalog: ParameterCatalog, pages: ParameterPage[],
  reports?: unknown[], whole?: unknown, incompleteIds?: string[], partial?: boolean
}
export type ParameterCarry = ParameterScope & {
  items: ParameterDescriptor[], pages: ParameterPage[], bytes: number, rows: number, limited: boolean
}
export type ParameterTable = { title: string, columns: string[], rows: unknown[][] }
export type ParameterValue = { label: string, value: number | string | null, unit: string }
export type ParameterRow = Address & Position & {
  key: string, entity: string | null, label: string, attached: string, target: ParameterPoint,
  refusals?: { label: string, unit: string, reason: string }[],
  status: string, details: [string, string | number][], values: ParameterValue[], support: string, context?: string
}
export type ParameterEvidence = ParameterScope & {
  rows: ParameterRow[], tables: ParameterTable[], complete: boolean
}
export type ParameterSeries = Address & {
  key: string, label: string, unit: string, context?: string, support?: string,
  items: (Position & { target: ParameterPoint, value: number | string | null, status: string })[]
}

export type ParameterReplay = ResearchData["update"]
export type Research = LocalDocument

type Id = string | number
type ParameterBase = {
  observed_step: Id, group: Id, revision: Id, shard: Id, trainable: boolean, dtype: number, count: number, size: Id,
  optimizer?: Id, group_id?: Id, positions_id?: Id, scale?: number, pre_clip?: boolean
}
export type ParameterFacts = ParameterBase & {
  applied?: boolean, replay?: boolean, grad_l2?: number, grad_unavailable?: boolean,
  pre_l2?: number, post_l2?: number, displacement_rms?: number, predicted_rms?: number,
  compared?: number, changed?: number, moment_supported?: boolean, state_step?: Id, moment_dtype?: number,
  first_rms?: number, second_rms?: number, bias1?: number, bias2?: number,
  scaled_pre_l2?: number, scaled_post_l2?: number, scaled_displacement_rms?: number
}
export type Increment = Required<ParameterBase> & {
  mb: Id, reduction_id: Id, decomposed: boolean, increment_mean: number, increment_rms: number
}
export type OptimizerRecord = {
  row: ParameterRow, group: Id, identity: string, aliases: Id[], matches: string, applied?: boolean
}
