export type Capture = {
  rank: number;
  passes?: History<Passes>;
  expert_parameters?: History<Experts>;
  retention?: Retention;
  training_diagnostics?: TrainingDiagnostics;
  integrity?: History<Integrity>;
  numerical_health?: NumericalHealth;
};
export type Family = Exclude<keyof Capture, "rank">;
export type History<T> = {
  rows: { rank: number; attempt: string; step: string; value: T }[];
  not_checked: Record<string, number>;
  omitted: number;
};
export type Passes = { not_checked: string[] } & ({
  block: string;
  expected: number | null;
  same_population: boolean;
  forwards: number[];
  bypasses: Record<string, string>;
  targets: Target[];
} | { block?: never });
export type Target = {
  name: string; kind: "activation" | "routing"; experts?: number; top_k?: number;
  expected_calls: number | null; observed: number; readable: number; missing: number;
  paired: number; omitted: number; peak_ratio?: number | null;
  by_pass: { pass: number; observed: number; readable: number; peak?: number; peak_forward?: number }[];
  calls: {
    forward: number; ordinal: number; pass: number | null; invocation?: number; reason?: string;
    elements?: number; mean?: number; std?: number; amax?: number; zero_fraction?: number; l2?: number;
    tokens?: number | null; point?: string; form?: string; counts?: number[];
  }[];
  pairs: {
    forward: number; reason?: string; earlier?: number; later?: number; change?: number; ratio?: number | null;
    totals?: number[]; distance?: number; changes?: number[];
  }[];
};

export type Metric = "grad_l2" | "weight_l2" | "update_rms";
type Parameter = Record<Metric, (number | null)[]> & {
  source: string; layout: string; expert_ids: number[]; n_experts: number; elements: number;
  missing: Partial<Record<Metric, string>>;
};
export type Experts = {
  v: 1; scope: "rank"; status: "measured" | "not_checked"; reason?: string; omitted: number;
  units: Record<Metric, string>; timing: Record<Metric, string>;
  parameters: Record<string, Parameter | { reason: string }>;
};

export type Save = { rank: number; attempt: string; event_id: string; ordinal: string; after_step: string };
export type Score = {
  source: string; source_status: string | null; status: string; unit: string | null; direction: string | null;
  domain: string; value: number | null;
  count: number | null; planned: number | null; reported: number | null;
  completed: number | null; unscored: number | null; logged: number | null;
  observation: string; task: string; key: string; dataset: string | null; revision: string | null;
  split: string | null; population: string | null; scorer: string | null; filter: string | null;
  reduction: string | null; evaluator: string | null; settings: string | null;
  configuration: string | null; samples: string | null; origin: string | null;
};
export type Retention = {
  observations: {
    rank: number; step: string; checkpoint: Save | null; baseline: Save | null; arrived_at: number;
    linked: boolean; conflict: boolean; reason: string | null; score: Score; baseline_score: Score | null;
    delta: number | null; delta_unit: string | null; favorable: boolean | null;
  }[];
  omissions: string[];
};

export type TrainingPoint = { step: string; attempt: string; value: number | "nan" | "inf" | "-inf" };
type TrainingTrace = {
  first: TrainingPoint | null; peak: TrainingPoint | null; latest: TrainingPoint | null;
  change: number | null; observed: number; nonfinite: TrainingPoint | null;
};
export type TrainingDiagnostics = {
  v: 1; rank: number; not_checked: Record<string, number>;
  gradients: null | {
    step: string; attempt: string; timing: "optimizer_pre" | null; unit: "gradient_l2"; omitted: number;
    factors: {
      name: string; adapter: string; role: string; factor: "a" | "b"; shape: [number, number];
      trainable: boolean; scale: number | null; norm: number | null; median: number | null;
      relative: number | null; peers: number; missing: number; reason: string | null;
    }[];
  };
  starvation: {
    eligible: number; omitted: number;
    segments: {
      router: string; expert: number; attempt: string; first: string; last: string; consecutive: number;
      recovery: string | null; warmup: boolean | null; point: "requested" | "dispatched" | null; count: number;
      parameters: { name: string; grad_l2: number | null; update_rms: number | null }[];
    }[];
  };
  early: null | {
    kind: "initial" | "canary" | "observed"; start: string | null; stop: string | null;
    first: string | null; last: string | null; observed: number; complete: boolean;
    loss: TrainingTrace; gradient: TrainingTrace & { timing: "pre_clip"; unit: "gradient_l2" };
    clipped: number; clip_checked: number; skipped: number; outcome_checked: number;
  };
};

export type Integrity = {
  sequence: { microbatch: number; unit: string; stage: string; limit: number; maximum: number; over: number; count: number }[];
  padding: { microbatch: number; convention: string; padded: number; visible: number }[];
  mode: { eligible: number; unexpected: number; first: number | null } | null;
  schedule: { group: number; advances: number; expected: number; observed: number; atol: number; mismatch: boolean }[];
  adam: {
    group: number; configured: number; arithmetic: string; effective: number; rounded: boolean;
    complement: number; complement_from: string; source: string;
  }[];
  not_checked: Record<string, string>;
};

type Observation = { attempt: string; step: string };
type LossWindow = { first: string; last: string; median: number };
export type NumericalHealth = {
  v: 1; rank: number; not_checked: Record<string, number>; omitted: Record<string, number>;
  streaks: { attempt: string; timing: "pre_clip" | "post_clip"; scope: "job" | "rank"; first: string; last: string; count: number }[];
  weights: (Observation & {
    method: "equal_l2_f64"; unchanged: number; comparable: number; excluded: number; unreadable: number; share: number | null;
  })[];
  experts: (Observation & {
    parameter: string; minimum_id: number | null; minimum: number | null; median: number | null;
    ratio: number | null; observed: number; population: number | null; reason: string | null;
  })[];
  peaks: (Observation & { module: string; dtype: string; peak: number; limit: number; at_limit: boolean; spike: boolean })[];
  loss: {
    attempt: string; objective: string; size: number; duration: number; change: number | null;
    ratio: number | null; reason: string | null; reference: LossWindow; recent: LossWindow;
  } | null;
};
