export interface HostScope {
  rank: number;
  attempt: string;
  attachments: string[];
}

export interface HostDuration extends HostScope {
  name: "step_time" | "data_wait";
  step: string;
  ms: number;
}

export interface HostSpan extends HostScope {
  process: string;
  phase: string;
  operation: string;
  batch: string | null;
  checkpoint: string | null;
  observed_step: string | null;
  start_ns: string | null;
  end_ns: string | null;
  elapsed_ms: number | null;
  active_ms: number | null;
  wait_ms: number | null;
  wait_percent: number | null;
  covered_ms: number | null;
  reason: string | null;
}

export interface LoaderBatch extends HostScope {
  operation: string;
  batch: string;
  origin_pass: string;
  worker_process: string | null;
  start_ns: string | null;
  ready_ns: string | null;
  worker_ms: number | null;
  process: string | null;
  action: "consume" | "discard" | null;
  at_ns: string | null;
  purpose: string | null;
  group: string | null;
  reason: string | null;
}

export interface HostSample extends HostScope {
  name: "host_cpu" | "process" | "filesystem" | "device_io";
  origin: "linux" | "supplied";
  observed_ns: string;
  host: string;
  process?: string;
  device?: string;
  mount?: string;
  mount_slot?: string;
  elapsed_ns?: string;
  dropped?: string;
  rss_bytes?: string;
  free_bytes?: string;
  available_bytes?: string;
  cpu_percent?: number | string;
  read_bytes_per_second?: number | string;
  write_bytes_per_second?: number | string;
  remote?: boolean;
  reason?: string;
  cpu_reason?: string;
  rss_reason?: string;
  free_reason?: string;
  available_reason?: string;
  device_reason?: string;
  read_reason?: string;
  write_reason?: string;
}

export interface HostEvidence {
  training: HostDuration[];
  spans: HostSpan[];
  batches: LoaderBatch[];
  samples: HostSample[];
  gaps: string[];
  canConfirm: boolean;
}
