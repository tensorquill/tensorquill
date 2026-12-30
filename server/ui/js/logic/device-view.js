import { knownRanks } from "./ranks.js";
import { formatNumber, utcText } from "./words.js";
/** @import { DeviceMetric, DeviceReading } from "../../../types/devices" */
/** @import { TrainingPoint, TrainingTable, TrainingTrace } from "../../../types/training" */

const names = { allocator: "Allocator", health: "Power, clocks and faults", activity: "Activity", counters: "Energy and throttling" };

/** @param {DeviceReading[]} readings */
export function deviceGroups(readings) {
  /** @type {Map<string, DeviceReading[]>} */
  const groups = new Map();
  for (const row of readings) {
    const device = row.scope === "process" ? "CUDA slot " + (row.device ?? "unknown") : "NVML · " + (row.device ?? "device unknown");
    const label = names[row.group] + " · Rank " + row.rank + " · Attempt " + row.attempt + " · " + device;
    if (!groups.has(label)) groups.set(label, []);
    groups.get(label)?.push(row);
  }
  // Resolve counters before dividing a device history into bounded plot windows.
  for (const [label, rows] of groups) {
    if (rows.length <= 1024) continue;
    groups.set(label, rows.slice(0, 1024));
    for (let i = 1024; i < rows.length; i += 1024) {
      groups.set("From step " + rows[i].step + " · " + label, rows.slice(i, i + 1024));
    }
  }
  return groups;
}

/** @param {Map<string, DeviceReading[]>} groups */
export function deviceOptions(groups) {
  /** @type {Map<string, number>} */
  const names = new Map();
  return [...groups].map(([value, rows]) => {
    const { device, scope } = rows[0];
    if (scope !== "shared" || !device) return { value, label: value };
    if (!names.has(device)) names.set(device, names.size + 1);
    return { value, label: value.slice(0, -device.length) + "Device " + names.get(device) };
  });
}

/** @param {Map<string, DeviceReading[]>} groups */
export function initialDeviceGroup(groups) {
  for (const [name, rows] of groups) {
    if (rows[0].group === "activity" && rows.some(row => row.values.gpu_busy_pct != null || row.values.memory_activity_pct != null)) return name;
  }
  return groups.keys().next().value;
}

/** @param {string} value */
function words(value) {
  return value.replaceAll("_", " ");
}

/** @param {DeviceReading} row */
function state(row) {
  const { status, reasons, stale } = row;
  return [stale && "Stale", status && words(status), reasons.worker && "worker " + words(reasons.worker),
    reasons.coordination && "coordination " + words(reasons.coordination)].filter(Boolean).join(" · ") || "Observed";
}

/** @param {string[] | null} values @param {string} [reason] */
function events(values, reason) {
  return values == null ? words(reason ?? "Unavailable") : values.map(words).join(", ") || "None";
}

/** @param {DeviceReading} row @param {string} key */
function reading(row, key) {
  const value = row.values[key];
  if (value == null) return words(row.reasons[key] ?? (row.status === "partial" ? null : row.status) ?? "Unavailable");
  return key.endsWith("_pct") ? formatNumber(value) : String(value);
}

/** @param {DeviceReading} first @param {DeviceReading} second */
function sameDevice(first, second) {
  return first.rank === second.rank && first.attempt === second.attempt &&
    first.device === second.device && first.group === second.group;
}

/** @param {string} run @param {string} generation @param {DeviceReading[]} rows @param {DeviceMetric[]} metrics
 * @param {DeviceReading[]} [all] @param {boolean} [complete] */
export function deviceHistory(run, generation, rows, metrics, all = rows, complete = true) {
  const { rank, attempt, group, device } = rows[0];
  const otherWindow = new Set(all.filter((row) => sameDevice(rows[0], row)).map((row) => row.step));
  for (const row of rows) otherWindow.delete(row.step);
  const fields = metrics.filter((field) => field.group === group);
  const labels = fields.map((field) => field.label + (field.unit ? " (" + field.unit + ")" : ""));
  /** @type {TrainingPoint[]} */
  const points = rows.map(({ step }) => ({ run, generation, rank, source: "device_snapshot", history: "resolved", sample: { step, attempt } }));
  const timing = group === "allocator" ? [] : ["Observed (Unix s)", "Age at step (s)"];
  const extra = group === "health" ? ["Xid events", "Throttle flags"] : group === "allocator" ? ["Backend"] :
    group === "counters" ? ["Start (Unix s)"] : [];
  /** @type {TrainingTable} */
  const table = {
    title: names[group] + " · observations by attachment step", kind: "both",
    columns: [...timing, "State", ...extra, ...labels],
    rows: rows.map((row, index) => ({
      target: points[index],
      cells: [...(timing.length ? [String(row.observed ?? "—"), row.age == null ? "—" : formatNumber(row.age)] : []),
        state(row),
        ...(group === "health" ? [events(row.xid, row.reasons.xid), events(row.flags, row.reasons.throttle)] : group === "allocator" ? [row.backend ?? "Unknown"] :
          group === "counters" ? [String(row.start ?? "—")] : []), ...fields.map(({ key }) => reading(row, key))],
    })),
  };
  /** @type {TrainingTrace[]} */
  const traces = fields.map(({ key, unit }, index) => ({
    key, rank, attempt, otherWindow, pending: !complete, metric: "logged", label: labels[index],
    items: rows.map((row, i) => ({
      target: points[i], step: row.step, value: row.values[key] ?? null, join: false,
      text: (row.stale ? "Stale · " : "") +
        (row.values[key] == null ? reading(row, key) : formatNumber(row.values[key]) + (unit ? " " + unit : "")) +
        (row.age == null ? "" : " · Age " + formatNumber(row.age) + " s"),
    })),
  }));
  return { traces: traces.filter((trace) => trace.items.some((item) => item.value != null)), table, points,
    device: group === "allocator" ? null : device,
    scope: group === "allocator" ? "Process allocation at flush · capacity is device-wide." :
      "Shared device · observer rank only." + (group === "activity" ? " Driver window unknown." :
        group === "counters" ? " Durations may overlap." : " Xid events are separate from ECC.") };
}

/** @param {number} at @param {boolean} stale @param {boolean} [complete] */
export function deviceRead(at, stale, complete) {
  if (!at) return "Device readings unavailable.";
  return (stale ? "Last known · " : "") + (complete ? "" : "Partial window · ") + "Read " + utcText(at) +
    (!complete ? " · Counter intervals require complete observer history." : "");
}

/**
 * @param {import("../../../types/selection").InspectionPoint | null | undefined} point
 * @param {string} run @param {string} generation @param {DeviceReading[]} all @param {boolean} complete
 */
export function deviceRebind(point, run, generation, all, complete) {
  if (!point || point.source !== "device_snapshot" || point.run !== run || point.stale || point.pending ||
      point.displaced || point.generation === generation) return;
  const found = all.some((row) => row.rank === point.rank && row.attempt === point.sample.attempt && row.step === point.sample.step);
  if (found) return { ...point, generation };
  return complete ? null : undefined;
}

/** @param {Map<string,DeviceReading[]>} groups @param {string|undefined} selected @param {string} step */
export function deviceStep(groups, selected, step) {
  const scope = selected && groups.get(selected)?.[0];
  if (!scope) return;
  for (const [label, rows] of groups) {
    if (!sameDevice(scope, rows[0])) continue;
    const index = rows.findIndex((row) => row.step === step);
    if (index >= 0) return { label, index };
  }
}

/** @param {import("../../../types/selection").Selection} state @param {string} run
 * @param {{generation:string, complete:boolean}} [window] */
export function devicePinNotice({ pin }, run, window) {
  return pin?.run === run && pin.source === "device_snapshot" && window && !window.complete && pin.generation !== window.generation
    ? "Pinned update unverified in this partial window." : "";
}

/**
 * Progress within an attempt shares the outstanding read. A changed observer,
 * replacement history or last poll needs its own signed measurement snapshot.
 * @param {Pick<import("../../../types/app").RanksData,"ranks"|"status"|"token">} model
 * @param {boolean} polling
 * @param {ReturnType<typeof import("./freshness.js").rankReading>} observed
 * @returns {[number[]|null, string]}
 */
export function deviceScope({ ranks, status, token }, polling, observed) {
  const observers = knownRanks(observed.ranks, observed.status).map((row) => row.rank);
  const partial = !!token || (observed.status?.world_size ?? 0) > observers.length;
  const listed = ranks.map((row) => [row.rank, row.attempt, row.report?.attempt, row.report?.rebuilds, row.end_state]);
  const watched = (status?.ranks ?? []).map((row) => [row.rank, row.attempt]);
  return [partial ? null : observers,
    JSON.stringify([polling, partial, status?.world_size, listed, watched, observers])];
}
