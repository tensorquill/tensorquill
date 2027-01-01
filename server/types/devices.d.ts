import type { Count } from "./measurements";

export type DeviceGroup = "allocator" | "health" | "activity" | "counters";

export interface DeviceReading {
  rank: number;
  attempt: string;
  step: string;
  device: string | null;
  group: DeviceGroup;
  source: "cuda" | "nvml";
  scope: "process" | "shared";
  observed: number | null;
  window?: null;
  window_reason?: "driver_window_unknown";
  age: number | null;
  stale: boolean;
  status: string | null;
  values: Record<string, number | null>;
  reasons: Record<string, string>;
  flags: string[] | null;
  xid: string[] | null;
  backend: string | null;
  start: number | null;
}

export interface DeviceMetric {
  key: string;
  label: string;
  unit: string;
  group: DeviceGroup;
}

interface Support {
  status?: string;
  unavailable?: Record<string, string>;
}

type Reason = "sw_power_cap" | "sync_boost" | "sw_thermal" | "hw_thermal" | "hw_power_brake";

export interface DeviceCounters extends Support {
  observed_at?: number;
  lifetime?: Count;
  poll_id?: Count;
  energy_mj?: Count;
  memory_clock_mhz?: Count;
  throttle_ns?: Partial<Record<Reason, Count>>;
  throttle_at_us?: Partial<Record<Reason, Count>>;
}

export interface DeviceSnapshot {
  step_ts?: number;
  cuda?: Support & {
    device?: number;
    backend?: "native" | "cudaMallocAsync";
    allocated?: Count;
    reserved?: Count;
    peak_allocated?: Count;
    inactive_split_bytes?: Count;
    total?: Count;
    alloc_retries?: Count;
    ooms?: Count;
  };
  nvml?: Support & {
    read_at?: number;
    temperature_c?: number;
    power_w?: number;
    power_limit_w?: number;
    sm_clock_mhz?: Count;
    ecc_corrected?: Count;
    ecc_uncorrected?: Count;
    throttle?: string[];
    xid?: Count[];
  };
  activity?: Support & {
    device?: string;
    order?: string;
    observed_at?: number;
    gpu_busy_pct?: number;
    memory_activity_pct?: number;
    counters?: DeviceCounters;
  };
}
