import type { RowsPage, TrainingRow } from "./api";
import type { Context, IncidentRoute, Place, RunData, Stale, WorkspaceContext } from "./app";
import type { SeriesSpec } from "./chart";
import type { Incident, Report } from "./evidence";
import type { Count } from "./measurements";
import type { InspectionPoint, StepRange } from "./selection";

type ClipNumber = NonNullable<TrainingRow["clip_grad_norm"]> | "9007199254740992" | "-9007199254740992";
export type ClipCall = {
  ordinal: Count;
  optimizer?: number;
  group?: number;
  parameters?: Count[];
  algorithm?: "norm" | "custom" | "value";
  scope?: "rank" | "whole";
  gradients?: "present" | "none";
  outcome?: "completed" | "attempted" | "failed" | "norm_only";
  norm?: ClipNumber;
  norm_type?: ClipNumber;
  limit?: ClipNumber;
  coefficient?: ClipNumber;
  dtype?: "float32" | "float64" | "float16" | "bfloat16";
  source?: "torch" | "manual" | "explicit" | "custom" | "accelerate";
  source_version?: string;
  unscale?: "before" | "after" | "not_scaled";
  comparison?: "sample" | "all";
  changed?: boolean;
};

export type CallFacts = Omit<ClipCall, "changed"> & {
  changed: boolean | null;
  threshold: "above" | "equal" | "below" | null;
};
export type CallReading = CallFacts & (
  | { factor: number; origin: "observed" | "calculated"; reason?: never }
  | { factor: null; origin?: never; reason: "attempted" | "failed" | "norm_only" | "invalid" | "scope" |
      "gradients" | "value" | "nonfinite" | "inputs" | "conflict" | "unsupported" }
);

export interface OptimizerUpdate {
  unreadable?: true;
  step_skipped_by?: "caller" | "scaler" | "optimizer" | "both";
  step_skipped_from?: "optimizer";
  step_skipped_part?: { skipped: Count; of: Count };
  step_skipped_not_read?: true;
  scaler_applied?: true;
}

export type Outcome = { application: "unknown" | "applied" | "skipped" | "partial"; reporter?: string; skipped?: number; of?: number };
export type UpdateReading = { value: unknown; update?: OptimizerUpdate; derived?: Outcome | CallReading };
export type ActivityField = "activity" | "nvml" | "gpu_busy_pct" | "memory_activity_pct";
export type DeviceSample = Partial<Record<ActivityField, string | number>> & {
  step: string;
  observed?: number;
  age: number | null;
  stale: boolean;
  window?: number | null;
  rank: number;
};

export type VerifySpike = (point: InspectionPoint, page: RowsPage, signal: AbortSignal) => Promise<InspectionPoint | null>;
export type PartRequest = { controller: AbortController; timer?: number };
export type Zoom = Exclude<Place["zoom"], undefined>;

export interface IncidentMount {
  lastDrawn?: { data: RunData, incident: Incident, withdrawGuidance?: () => void };
  key: string;
  ctx: Context;
  zoom: Zoom;
  open: Set<string | null>;
  plot: ReturnType<typeof import("../ui/js/chart.js").drawChart>;
  heat?: ReturnType<typeof import("../ui/js/heatmap.js").routerHeatmap> | null;
  requests: Map<string, PartRequest>;
  stale: Stale | null;
  points?: HTMLElement | null;
  unlink?: (() => void) | null;
  stopOccurrences?: () => void;
  panel?: {
    basis: string;
    revision?: string;
    wide: boolean;
    element: HTMLElement;
    confirm: (report?: Report) => void;
  };
  stopPanel?: (retain: boolean) => void;
  runPanel: (read: (current: () => boolean, signal: AbortSignal) => Promise<unknown>) => Promise<void>;
}

export interface IncidentChart {
  route: IncidentRoute;
  data: RunData & StepRange;
  incident: Incident & { step: number };
  rank: number;
  spec: Exclude<SeriesSpec, { none: string }>;
  kept: IncidentMount;
  ctx: WorkspaceContext;
  verifySpike: VerifySpike;
}
