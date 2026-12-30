import type { LocalScore, LocalRankState, SeedRun, ResearchRow } from "./local";

export type ScoreReading = ResearchRow<"score">;
export type SeedReading = ResearchRow<"seeds"> & { runs: SeedRun[] };
export type ComparisonSide = {
  selected: number | null;
  ranks: number[];
  omitted: number[];
  missing: number[];
  unjudged: LocalRankState[];
};
export type ComparisonReading = ResearchRow<"comparison"> & {
  scope: { A: ComparisonSide; B: ComparisonSide | null };
};
export type Crossing = {
  target: number | bigint;
  first: ScoreReading | null;
  elapsed_ns: string | null;
  unique_valid_tokens: string | null;
};
export type EvaluationSeries = {
  rank: number;
  metric: LocalScore;
  points: ScoreReading[];
  window: { count: number; mean: number | bigint | null; median: number | bigint | null;
    min: number | bigint | null; max: number | bigint | null; change: number | bigint | null };
  best: ScoreReading[];
  crossings: Crossing[];
};
export type Evaluations = {
  series: EvaluationSeries[];
  seeds: SeedReading[];
  comparisons: ComparisonReading[];
  unavailable: { rank: number; step: string; id: string; family: "save" | "score" | "seeds" | "comparison"; status: string }[];
  omitted: string;
};
