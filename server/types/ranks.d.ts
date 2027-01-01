import type { InspectionPoint } from "./selection";

export interface RankProgress {
  rank: number;
  current: boolean;
  comparable: boolean;
  pending: boolean;
  attempt: number | null;
  state: string | null;
  stateLabel?: string;
  statusNotes: string[];
  heardAt: number | null;
  phase: string;
  observed: number | null;
  stored: number | null;
  judged: number | null;
  lag: number | null;
  notes: string[];
  target?: InspectionPoint;
}

export interface RankTable {
  diagnostic?: boolean;
  title: string;
  columns: string[];
  rows: (number | string)[][];
}

export interface RankEvidence {
  headline: string;
  rows: RankProgress[];
  missing: number[];
  unobserved: number[];
  pending: boolean;
  failure?: unknown;
  staleAt?: number;
  configuration?: string;
  summary: string[];
  tables: RankTable[];
  notes: string[];
}

export interface RankSample {
  tip?: import("./api").RowsPage;
  atPin?: import("./api").RowsPage;
  launch?: string;
  pinnedLaunch?: string;
}

export interface RankRead {
  run: string;
  pin?: InspectionPoint | null;
  catalog?: import("./measurements").CatalogPage;
  replicas?: import("./calculations").CalculationPage;
  samples: Map<number, RankSample>;
  reports: import("./evidence").Report[];
}

export interface Observation {
  attempt: number;
  step: number;
  time: number;
  phase: string;
}
