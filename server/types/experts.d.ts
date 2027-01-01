import type { Report } from "./evidence";
import type { Measurement, RecordDescriptor } from "./measurements";

export interface ExpertLoss {
  id: string;
  reduction: string;
  sum: string;
  support: string;
  mean: number | null;
}

export interface ExpertCell {
  expert: number;
  count: string | null;
  excluded: boolean;
  share: number | null;
  heat?: number | null;
  score: number | null;
  leftOut: string | null;
  loss: ExpertLoss | null;
}

export interface ExpertSummary {
  cells: ExpertCell[];
  assignments: string | null;
  eligible: string | null;
  peak: number | null;
  maxVio: number | null;
  minOverMedian: number | null;
  largestShare: number | null;
  min: string | null;
  max: string | null;
  dead: number | null;
  loadEntropy: number | null;
  diversity: number | null;
  tokenEntropy: number | null;
  entropySupport: string | null;
  maxAbsLogit: number | null;
  zLoss: number | null;
  maskedLogits: string | null;
  counters: { excluded: string; dropped: string; unassigned: string; unrouted: string; leftOut: string };
  auxiliary: ExpertLoss | null;
  issues: string[];
}

export type ExpertInput = Pick<RecordDescriptor, "rank" | "attempt" | "id"> &
  Pick<Measurement, "step" | "ordinal" | "seq">;

export type ExpertContributor = ExpertInput & { retries?: ExpertInput[] };

export interface ExpertColumn extends ExpertSummary {
  retries?: ExpertInput[];
  step: string;
  call: string | null;
  sample: Measurement;
  item: RecordDescriptor;
  contributors?: ExpertContributor[];
}

export interface ExpertSegment {
  key: string;
  router: string;
  rank: number | null;
  ranks: number[];
  members?: { rank: number; attempt: string }[];
  attempt: string;
  call: string | null;
  topK: number | null;
  scoring: string | null;
  partialScoring?: boolean;
  stage: string | null;
  config: string | null;
  expertSet: string | null;
  mask: string | null;
  shard: string | null;
  replica: string | null;
  columns: ExpertColumn[];
  window: ExpertSummary | null;
}

export interface ExpertSupport {
  rank: number;
  attempt: string;
  training?: string[];
  report?: Report & { expert_load?: { routers?: Record<string, { complete?: boolean }> } };
}

export interface Starvation {
  window: number | null;
  router: string;
  rank: number | null;
  attempt: string | null;
  step: string;
  expert: number;
  share: number | null;
}

export interface ExpertModel {
  segments: ExpertSegment[];
  issues: string[];
  starved: Starvation[];
}
