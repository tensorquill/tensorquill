import type { TrainingTable } from "./training";

export interface WorkStep {
  step: string;
  start: bigint;
  end: bigint;
  counts: Map<string,bigint>;
}

export interface WorkRates {
  byUnit?: Map<string, import("./calculations").WorkSummary["rates"][number]>;
  key: string;
  assertion: string;
  facts: string[];
  gaps: string[];
  tables: TrainingTable[];
  units: string[];
  steps: WorkStep[];
}
