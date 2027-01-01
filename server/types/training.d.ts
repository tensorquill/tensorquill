import type { History, RowsQuery, SamplePage } from "./measurements";
import type { RunData } from "./app";
import type { Incident } from "./evidence";
import type { InspectionPoint } from "./selection";

export type TrainingScope = { run: string; generation: string; history: History };
export type TrainingPoint = TrainingScope & InspectionPoint & { related?: string; requiresOccurrence?: boolean; sample: { attempt: string; step: string } };
export type TrainingRow = {
  tokens?: { slots: string | null; valid: string | null; supervised: string | null;
    eligible: string | null; policy: string | null; supported: boolean };
  nonPaddingShare?: {fraction:number; label:string}; interval?: {column:number;start:number;end:number}; cells: string[]; target?: TrainingPoint; peers?: TrainingPoint[]; attachments?: TrainingPoint[]; incident?: Incident;
  support?: {type:"packed"; mb:string; training:string; policy:string; alignment:string; source:string; padding:string; checked:string; violations:string; gaps:string}
    | {type:"reply"; first:string; batches:string[]; shift:string; policy:string; boundary:string; eligible:string; masked:string; supervised:string;
      scope:string; excluded:string; truncated:string; padding:string; missing:string; unread:string; empty:string; unknown:string; absent:string} };
export type TrainingTable = { kind: "data" | "curves" | "both"; title: string; columns: string[]; rows: TrainingRow[] };
export type TrainingPosition = Pick<Fact,"descriptor" | "item">;
export type TrainingCoverage = TrainingSource | Map<string,TrainingSource>;
export type TrainingSource = {
  columns?: TrainingSource; known: boolean; attachment?: string; from?: string; to?: string;
  withheld: Map<string,TrainingPosition|null>; gaps: {first:string,last:string}[];
};
export type TrainingTrace = {
  totals?: [string, string][];
  otherWindow?: ReadonlySet<string>;
  coverage?: TrainingCoverage;
  metric: "scale" | "logged" | "loss" | "lr"; key: string; label: string; rank: number; attempt: string;
  pending?: boolean; occurrences?: TrainingTrace["items"];
  items: { step: string; target: TrainingPoint; value: number | null; text: string; join: boolean }[];
};
export type TrainingInput = TrainingScope & Partial<Pick<RunData, "reports" | "status" | "incidents">> & {
  outcomes?: import("./calculations").OptimizerOutcomes;
  batchTotals?: Map<string, import("./calculations").BatchTotal | null>;
  marks?: {rank:number;basis:TrainingPoint["basis"]}[];
  catalogExhausted?: boolean; catalogGaps?: SamplePage["missing_ranges"]; catalogOmitted?: number;
  catalogComplete?: boolean; limited?: boolean; attachment?: string; rangeComplete?: boolean; partial?: boolean; related?: SamplePage[]; pending?: RowsQuery[]; pages: SamplePage[]; descriptors?: RecordDescriptor[]; complete: boolean;
};
export type TrainingEvidence = TrainingScope & {
  pending?: boolean; complete: boolean; summary: string[]; tables: TrainingTable[]; traces: TrainingTrace[]; points: TrainingPoint[];
};

import type { Measurement, RecordDescriptor } from "./measurements";
export type Fields = Record<string, unknown>;
export type Fact = { descriptor: RecordDescriptor & { attempt_order?: number }; item: Measurement & { contributions?: string | number }; target: TrainingPoint };
export type Boundary = { target: TrainingPoint; fields: Fields; groups: Map<string, Update>; support?: boolean; launchOrdinal?: number; launch?: string; skip?: Fact; displaced?: boolean; conflict?: boolean };
export type Update = { attached: string; facts: Fields; outcomes: Fields[]; rates: Fields[] };
export type Window = { facts: Fields; sources: Map<string, bigint>; lengths: Map<string, bigint>; target: TrainingPoint; attached: string };
export type TrainingState = {
  batchTotals?: TrainingInput["batchTotals"];
  coverage: Map<string,TrainingSource>; scope: TrainingScope; facts: Fact[]; updates: Map<string, Boundary>; tables: TrainingTable[];
  world?: number | null; rangeComplete: boolean; closed: boolean; missing: Map<string, number>; complete: boolean; unlinked: TrainingRow[];
};
