import type { SeriesPoint } from "./api";
import type { Incident, IncidentClass, JoinedRank, Reading } from "./evidence";
import type { Bucket, Count, Extremum, Measurement, SamplePage, TilePage } from "./measurements";
import type { InspectionPoint, StepRange } from "./selection";

export type ChartPoint<T = SeriesPoint[1]> = [step: number, value: T];
export type ChartData = [x: number[], y: (number | null)[]];
type Rule = { value: number; label: string };

export type ChartQuery = { from?: number; to?: number; points?: number };
export type SystemSeries =
  | { kind: "memory"; name: "allocated" | "reserved" | "alloc_retries" | "ooms" }
  | { kind: "gpu"; name: "sm_clock_mhz" | "ecc_uncorrected" };

export type SeriesSource =
  | { kind: "grad_norm" | "clip_grad_norm" | "weight_norm" | "grad_scale" | "data_wait" | "lr"; name?: never }
  | { kind: "param_grad" | "param_weight" | "param_update" | "moe" | "layer" | "token_entropy" | "attention"; name: string }
  | SystemSeries;

export type SeriesSpec =
  | { none: string; kind?: never }
  | (SeriesSource & { label: string; rule: Rule | null; none?: never });

export type ChartOptions = { range: StepRange } & (
  | { scatter: true; points: readonly ChartPoint<unknown>[]; span?: never; extent?: never; cls?: never; rule?: never; step?: never; onZoom?: never }
  | {
    scatter?: false;
    points: readonly ChartPoint[];
    span: StepRange;
    extent: StepRange;
    cls: IncidentClass;
    rule: Rule | null;
    step: number | null;
    onZoom(from: number, to: number): void;
  }
);

export interface PlotBinding {
  watch(draw: (point: InspectionPoint | null, pinned: boolean) => void): () => void;
  choose(action: "preview" | "pin", step: string): void;
}

type Size = { width: number; height: number };
type Box = Size & { left: number; top: number };
interface Plot {
  width: number;
  over: HTMLElement;
  ctx: CanvasRenderingContext2D;
  bbox: Box;
  select: Box;
  valToPos(value: number, scale: "x" | "y", canvas?: boolean): number;
  posToVal(position: number, scale: "x"): number;
  setSelect(selection: Box, fire: boolean): void;
  setSize(size: Size): void;
  redraw(): void;
  destroy(): void;
  stopObserving?: () => void;
}

export interface ObservedPlot extends Plot {
  stopObserving(): void;
}

type Ink = () => string;
type Lines = { show: false } | { stroke: Ink; width: number; size?: number };
interface Axis {
  stroke: Ink;
  font: string;
  size: number | (() => number);
  gap: number;
  grid: Lines;
  ticks: Lines;
  splits?(plot: Plot): number[];
  values(plot: Plot, splits: number[]): string[];
}

export interface PlotOptions extends Size {
  padding: [number, number, number, number];
  legend: { show: boolean };
  cursor: { drag: { x: boolean; y: boolean; setScale: boolean }; points: { show: boolean }; y: boolean };
  scales: { x: { time: false; range(): [number, number] }; y: { range(): [number, number] } };
  axes: [Axis, Axis];
  series: [Record<string, never>, {
    stroke: Ink;
    width: number;
    points: { show: boolean; filter?: () => number[]; size: number; fill: Ink; stroke: Ink };
  }];
  hooks: Record<"drawClear" | "draw" | "setSelect", ((plot: Plot) => void)[]>;
}

declare global {
  interface Window {
    uPlot?: new (options: PlotOptions, data: ChartData, holder: HTMLElement) => Plot;
  }
}

export type HeatScale = { fewer: string; even: string; more: string };
export type RankedExpert = { expert: number; why: "overloaded" | "dead" | "starved" | "named" };
export type ExpertNames = { named: number[]; ranked?: RankedExpert[] };
export type NamedExperts = number[] | ExpertNames | null;
export type RouterSpec = ExpertNames & { router: string; note?: string | null; none?: never };
export type HeatLayout = { band: number; banded: boolean; featured?: number[] };
export type HeatRow = { first: number; last: number; y: number; height: number; own: boolean; holds: number };
export type HeatColumn = { at: number; x: number; width: number };
interface RouterCoverage {
  left_out: number;
  first_left_out: number | null;
}

export type RouterData = HeatMatrix | (RouterCoverage & {
  experts: null;
  from_step: null;
  to_step: null;
  width: null;
  columns: [];
});

export interface HeatMatrix extends RouterCoverage {
  from_step: number;
  to_step: number;
  width: number;
  experts: number;
  columns: (null | { steps: number; tokens: Count[] } & (
    | { low: null; high: null }
    | { low: number[]; high: number[] }
  ))[];
}

export type HeatCell =
  | { state: "idle" }
  | { state: "absent" }
  | { state: "read"; low: number; high: number; value: number; zero: boolean; split: { fewer: number; more: number } | null };

export type HeatLegend = { label: string } & (
  | { colour: string; empty?: never; split?: never; band?: never; tick?: never }
  | { empty: "idle" | "absent"; colour?: never; split?: never; band?: never; tick?: never }
  | { split: { fewer: string; more: string }; colour?: never; empty?: never; band?: never; tick?: never }
  | { band: number; colour?: never; empty?: never; split?: never; tick?: never }
  | { tick: true; colour?: never; empty?: never; split?: never; band?: never }
);

export interface ResumeNotch {
  step: number;
  replaced: StepRange | null;
  ranks: number[];
}

export interface Ribbon extends StepRange {
  judged?: number | null;
  incidents: readonly Incident[];
}

export interface RibbonCaption {
  first?: number | null;
  ranks: JoinedRank[];
  judged: number | null;
  last: number;
  incidents?: readonly Incident[];
  omitted?: number;
  stepsChanged?: boolean;
  resumes?: { notches: readonly ResumeNotch[]; reading: Reading } | null;
}

export interface RibbonLayoutOptions extends Ribbon {
  x0: number;
  x1: number;
  rowHeight?: number;
  rowGap?: number;
  pad?: number;
  minWidth?: number;
}

export interface RibbonOptions extends Ribbon {
  run: string;
  keys: readonly (string | null)[];
  emphasis: number | null;
  caption: Element | null;
  zoom?: { from: number; to: number } | null;
  notches?: readonly ResumeNotch[];
  say?(words: string): string;
}

export type ChartKey =
  | "gradient" | "loss" | "lr" | "throughput" | "logged"
  | "weight" | "update" | "clip" | "scale"
  | "mean" | "std" | "max" | "zeros" | "distribution" | "matrix"
  | "memory" | "busy" | "temperature" | "power"
  | "progress" | "duration" | "spread"
  | "experts" | "entropy" | "imbalance";

type Mark = { step: string; flag?: string; join?: boolean };
type SampleMark<S> = Mark & {
  sample: S; y: number | null; text?: string; range?: never; low?: never; high?: never;
};
export type TraceMark = SampleMark<Measurement | Extremum> | (Mark & Pick<Bucket, "range" | "actual" | "count"> & {
  sample?: never; y: null; low?: number | null; high?: number | null;
});
export type ProbeMark = SampleMark<import("./probes").ProbeSeries["items"][number] & { displaced?: never }>;
export type DisplayMark = TraceMark | ProbeMark;

export interface Trace {
  key: ChartKey;
  marks: DisplayMark[];
  range: StepRange;
  spans: readonly StepRange[];
  experts?: { first: number; end: number } | null;
  population?: number | null;
}

export type TraceGuide = (step: string | null, pin: InspectionPoint | null | undefined | boolean, amount?: number | null) => void;
export type RankDot = { rank: number; step: number };
export type ExpertPage = TilePage | (SamplePage & {
  descriptor: { shape: number[] };
  expert_from?: never;
  expert_to?: never;
});

export interface ExpertColumn {
  sample: Measurement;
  step: string;
  values: (Count | null)[];
  peak: number | null;
  idle: boolean;
  max: Count;
}

export interface MatrixDisplay {
  cells: { value: unknown; y: number; outside: boolean }[][];
  high: number;
  clipped: boolean;
  outside: boolean;
}
