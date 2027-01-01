import { knownRanks, isLive } from "./ranks.js";
import { inspectionBasis, displacedBasis } from "./selection.js";
import { previousRanks } from "./rank-evidence.js";
import { elapsedRates, workRates } from "./work-rates.js";
import { calculatedHost } from "./calculations.js";
import { hostDescriptor, hostEvidence } from "./host.js";
import { formatNumber } from "./words.js";
import { trainingRead } from "./training-plots.js";

/** @import { HostScope, HostEvidence, HostSpan } from "../../../types/host" */
/** @import { TrainingTrace, TrainingTable, TrainingRow, TrainingPoint } from "../../../types/training" */

/** @param {HostSpan} row */
const clock = row => [row.rank, row.attempt, row.process].join("/");

/** @param {HostSpan[]} spans */
function phaseScale(spans) {
  /** @type {Map<string, {min:bigint,max:bigint}>} */
  const limits = new Map();
  for (const row of spans) {
    if (row.elapsed_ms == null || row.start_ns == null || row.end_ns == null) continue;
    const a = BigInt(row.start_ns), b = BigInt(row.end_ns);
    const range = limits.get(clock(row)) ?? { min: a, max: b };
    if (a < range.min) range.min = a;
    if (b > range.max) range.max = b;
    limits.set(clock(row), range);
  }
  /** @param {HostSpan} row @returns {TrainingRow["interval"]} */
  return row => {
    const range = limits.get(clock(row));
    if (!range || row.elapsed_ms == null || row.start_ns == null || row.end_ns == null) return;
    const width = Number(range.max - range.min) || 1;
    return { column: 4, start: Number(BigInt(row.start_ns) - range.min) / width, end: Number(BigInt(row.end_ns) - range.min) / width };
  };
}

/** @param {string} run @param {string} generation @param {HostEvidence} data */
export function hostTables(run, generation, data) {
  /** @type {TrainingTable[]} */
  const tables = [];
  /** @param {string} title @param {string[]} columns @param {TrainingRow[]} rows */
  function add(title, columns, rows) {
    if (rows.length) tables.push({ title, kind: "both", columns: ["Rank", "Attempt", ...columns, "Attached at"], rows });
  }
  /** @param {HostScope} scope @param {(string|number|null|undefined)[]} values @returns {TrainingRow} */
  function row({ rank, attempt, attachments }, values) {
    /** @type {TrainingPoint[]} */
    const points = attachments.map(step => ({ run, rank, generation, sample: { step, attempt }, history: "resolved", source: "host" }));
    const cells = [rank, attempt, ...values, attachments.join(", ")].map(x => String(x ?? "—").replaceAll("_", " "));
    return { cells, target: points.length === 1 ? points[0] : undefined, peers: points, attachments: points.length > 1 ? points : undefined };
  }
  const scale = phaseScale(data.spans);
  add("Host phases", ["Clock", "Phase", "Span", "Observed step", "Elapsed (ms)", "Covered (ms)", "Active (ms)", "Wait (ms)", "Wait (%)",
    "Limit", "Start (ns)", "End (ns)", "Operation", "Batch", "Checkpoint"], data.spans.map(s => ({
    ...row(s, [s.process, s.phase, "—", s.observed_step, s.elapsed_ms, s.covered_ms, s.active_ms, s.wait_ms,
      s.wait_percent, s.reason, s.start_ns, s.end_ns, s.operation, s.batch, s.checkpoint]), interval: scale(s),
  })));
  add("Step and caller timing", ["Step", "Measurement", "Elapsed (ms)"], data.training.map(t =>
    row(t, [t.step, t.name, t.ms])));
  add("Prefetch and workers", ["Batch", "Pass", "Action", "Worker (ms)", "Limit", "Worker clock", "Start (ns)",
    "Ready (ns)", "Caller clock", "Action (ns)", "Purpose", "Group", "Operation"], data.batches.map(b =>
    row(b, [b.batch, b.origin_pass, b.action, b.worker_ms, b.reason, b.worker_process, b.start_ns, b.ready_ns, b.process,
      b.at_ns, b.purpose, b.group, b.operation])));
  for (const name of ["host_cpu", "process", "device_io", "filesystem"]) {
    const samples = data.samples.filter(s => s.name === name);
    const labels = ["Host", "Source", "Observed (ns)", "Interval (ns)", "Dropped", "Limit"];
    const rows = samples.map(s => {
      const common = [s.host, s.origin, s.observed_ns, s.elapsed_ns, s.dropped, s.reason];
      if (name === "host_cpu") return row(s, [s.cpu_percent, ...common]);
      if (name === "process") return row(s, [s.process, s.rss_bytes, s.rss_reason, s.cpu_percent, s.cpu_reason, ...common]);
      if (name === "device_io") return row(s, [s.device, s.read_bytes_per_second, s.write_bytes_per_second, s.read_reason,
        s.write_reason, ...common]);
      return row(s, [s.mount, s.mount_slot, s.free_bytes, s.available_bytes, s.device, s.remote == null ? null : s.remote ? "Remote" : "Local",
        s.free_reason, s.available_reason, s.device_reason, ...common]);
    });
    if (name === "host_cpu") add("Host CPU", ["Busy (%)", ...labels], rows);
    if (name === "process") add("Process memory and CPU", ["Process", "RSS (B)", "RSS limit", "CPU (%)", "CPU limit", ...labels], rows);
    if (name === "device_io") add("Shared disk throughput", ["Device", "Read (B/s)", "Write (B/s)", "Read limit", "Write limit", ...labels], rows);
    if (name === "filesystem") add("Filesystem space", ["Mount", "Slot", "Free (B)", "Available (B)", "Device", "Storage",
      "Free limit", "Available limit", "Device limit", ...labels], rows);
  }
  return tables;
}

/** @param {import("../../../types/selection").InspectionPoint | null | undefined} pin
 * @param {string} run @param {string} generation @param {TrainingTable[]} tables @param {boolean} complete */
export function hostRebind(pin, run, generation, tables, complete) {
  if (!pin || pin.source !== "host" || pin.run !== run || pin.pending || pin.stale || pin.displaced || pin.generation === generation) return;
  for (const table of tables) for (const row of table.rows) {
    const found = row.peers?.find(point => point.rank === pin.rank && point.sample.step === pin.sample.step &&
      point.sample.attempt === pin.sample.attempt);
    if (found) return found.available === false ? undefined : found;
  }
  return complete ? null : undefined;
}

/** @param {import("../../../types/selection").InspectionPoint | null | undefined} pin
 * @param {string} run @param {string} generation @param {boolean} complete */
export function hostNotice(pin, run, generation, complete) {
  return pin?.run === run && pin.source === "host" && !complete && pin.generation !== generation
    ? "Pinned attachment unresolved in this partial history." : "";
}

/** @param {HostEvidence} data @param {boolean} confirmed */
export function hostFacts(data, confirmed) {
  const facts = ["Inspect by attachment step. Observation times may differ.", "— means unavailable or not applicable."];
  if (data.spans.length) {
    facts.push("Bars share a scale within one rank, attempt and host clock. Covered time counts overlapping work once.",
      "Host return does not establish device completion.");
    if (confirmed) facts.push("Wait uses active step time and your confirmation of pause coverage.");
  }
  if (!data.batches.length) facts.push("Worker activity unobserved. Caller wait alone cannot identify a cause.");
  if (data.samples.length) facts.push("Resource aliases apply only to this read. Hosts, disk activity and resident memory may be shared.");
  return facts;
}

/** @param {import("../../../types/app").RanksData} model @param {boolean} polling
 * @param {ReturnType<typeof import("./freshness.js").rankReading>} observed */
export function hostScope(model, polling, observed) {
  const observers = knownRanks(observed.ranks, observed.status).map(row => row.rank);
  const available = new Set(observers);
  const bases = new Map(model.ranks.map(row => [row.rank, inspectionBasis([row], row.rank)]));
  const listed = model.ranks.map(row => [row.rank, row.attempt, row.report?.attempt, row.report?.rebuilds,
    row.end_state, row.report?.history_changed, isLive(row.state)]);
  const watched = (model.status?.ranks ?? []).map(row => [row.rank, row.attempt, row.capture_stopped]);
  const prior = previousRanks(model.status);
  const missing = new Set(model.status?.missing_ranks);
  const mismatched = !!(observed.conflict || model.status?.missing_ranks_omitted ||
    model.notRead?.some(name => ["world_size","missing_ranks","missing_ranks_omitted","ranks[]","ranks[].rank"].includes(name)) ||
    model.status?.ranks?.some(r => r.rank != null && r.attempt != null && bases.has(r.rank) &&
      (r.attempt_without_steps || bases.get(r.rank)?.attempt !== r.attempt)) ||
    [...bases.keys()].some(rank => prior.has(rank) || missing.has(rank)));
  const key = JSON.stringify([mismatched, polling, model.old, model.status?.server_running, model.status?.world_size,
    !!model.token, listed, watched, observers]);
  const ready = new Set();
  for (const [rank, basis] of bases) {
    if (available.has(rank) && basis && !basis.changed && !model.old) ready.add(rank);
  }
  return { key, bases, ready, more: !!model.token, mismatched, world: model.status?.world_size };
}

/** @typedef {ReturnType<typeof hostScope>} Scope */
/** @param {Scope|undefined} previous @param {Scope|undefined} next */
export function replacedScope(previous, next) {
  if (!previous || !next) return previous !== next;
  if (previous.key !== next.key) return true;
  for (const [rank, basis] of previous.bases) {
    const now = next.bases.get(rank);
    if (basis?.changed !== now?.changed || !now?.changed && displacedBasis(basis, now ?? null)) return true;
  }
  return false;
}

/** @param {string} run @param {string} generation @param {HostEvidence["samples"]} samples @param {boolean} partial
 * @param {HostSpan[]} spans @param {HostEvidence["training"]} training */
export function hostTraces(run, generation, samples, partial, spans = [], training = []) {
  /** @type {Map<string, TrainingTrace & {reading?:string, unit:string}>} */
  const traces = new Map();
  for (const sample of samples) {
    const { rank, attempt, origin, host, process, attachments: [step], cpu_percent, rss_bytes } = sample;
    const isProcess = sample.name === "process";
    if (sample.name !== "host_cpu" && !isProcess) continue;
    /** @type {TrainingPoint} */
    const target = { run, rank, generation, source: "host", history: "resolved", sample: { attempt, step } };
    /** @param {string} metric @param {string} unit @param {number|null} value @param {string} [reason] */
    function add(metric, unit, value, reason) {
      const key = JSON.stringify([rank, attempt, origin, host, process, metric]);
      const label = metric + " (" + unit + ") · Host " + host + (process ? " · Process " + process : "") + " · " + origin;
      let trace = traces.get(key);
      if (!trace) {
        trace = { key, label, rank, attempt, reading: isProcess && unit === "%" ? "Process CPU" : metric, unit, metric: "logged", pending: partial, items: [] };
        traces.set(key, trace);
      }
      const text = value == null ? reason ?? sample.reason ?? "See exact table" : formatNumber(value) + " " + unit;
      trace.items.push({ target, step, value, join: false, text });
    }
    add(isProcess ? "CPU" : "Host CPU", "%", typeof cpu_percent === "number" ? cpu_percent : null, sample.cpu_reason);
    if (isProcess) add("RSS", "MiB", rss_bytes != null && Number.isSafeInteger(Number(rss_bytes)) ? Number(rss_bytes) / 1048576 : null, sample.rss_reason);
  }
  const stepClocks = new Set(spans.filter(row => row.phase === "step" && row.attachments.length === 1 &&
    row.elapsed_ms != null && row.reason !== "unreadable").map(clock));
  const phases = new Map([["step", "Step duration"], ["wait", "Wait"], ["forward", "Forward"],
    ["backward", "Backward"], ["optimizer", "Optimizer"]]);
  for (const row of [...spans, ...training]) {
    if (row.attachments.length !== 1) continue;
    const { rank, attempt, attachments: [step] } = row;
    let metric;
    if ("phase" in row) {
      const label = phases.get(row.phase);
      if (!label || row.phase !== "step" && stepClocks.has(clock(row))) continue;
      metric = label + " · Clock " + row.process;
    } else metric = row.name === "step_time" ? "Step time" : "Data wait";
    const key = JSON.stringify([rank, attempt, metric]);
    let trace = traces.get(key);
    if (!trace) {
      trace = { key, label: metric + " (ms)", rank, attempt, unit: "ms",
        reading: "phase" in row && row.phase === "step" ? "Step duration" : undefined, metric: "logged", pending: partial, items: [] };
      traces.set(key, trace);
    }
    /** @type {TrainingPoint} */
    const target = { run, rank, generation, source: "host", history: "resolved", sample: { attempt, step } };
    const value = "phase" in row ? (row.reason === "unreadable" ? null : row.elapsed_ms) : row.ms;
    const observed = "phase" in row && row.observed_step != null && row.observed_step !== step ? " · Observed at " + row.observed_step : "";
    const text = (value == null ? "Unavailable" : formatNumber(value) + " ms") + observed;
    trace.items.push({ target, step, value, join: false, text });
  }
  for (const trace of traces.values()) {
    trace.items.sort((a, b) => Number(BigInt(a.step) - BigInt(b.step)));
    trace.items = trace.items.filter((item, index, items) => {
      if (items[index - 1]?.step === item.step) return false;
      if (items[index + 1]?.step === item.step) {
        item.value = null;
        item.text = "Multiple observations · See exact table";
      }
      return true;
    });
  }
  return [...traces.values()];
}

/** @param {ReturnType<typeof hostTraces>} traces */
export function hostHighlights(traces) {
  if (traces.some(t => t.rank !== traces[0].rank || t.attempt !== traces[0].attempt)) return [];
  const fields = Map.groupBy(traces, t => t.reading);
  return traces.flatMap(({ reading, unit, items }) => {
    const last = items.at(-1);
    if (!reading || fields.get(reading)?.length !== 1 || last?.value == null) return [];
    return [{ reading, unit, value: formatNumber(last.value), step: last.step }];
  });
}

/** @param {string} run @param {import("../host-data.js").Window} window @param {Scope|undefined} scope @param {boolean} confirmed */
export function hostModel(run, window, scope, confirmed) {
  const { generation, complete, limited } = window;
  const data = "calculations" in window ? calculatedHost(window.calculations, confirmed) :
    hostEvidence(window.descriptors, window.pages.filter(p => hostDescriptor(p.descriptor)), generation, complete, confirmed, window.catalogGaps);
  const tables = hostTables(run, generation, data);
  const gaps = [...data.gaps];
  if (limited) gaps.push("Earlier pages fell outside the retained window. Refresh to start again.");
  const partial = !complete || !!gaps.length;
  const facts = hostFacts(data, confirmed);
  if (scope) {
    let unavailable = false;
    for (const table of tables) for (const row of table.rows) {
      for (const point of row.peers ?? []) {
        if (!scope.ready.has(point.rank)) {
          point.available = false;
          unavailable = true;
        }
      }
    }
    if (unavailable) facts.push(scope.more ? "Select Show more ranks to inspect attachments outside the rank list." :
      "Attachment selection needs a verified rank history.");
  }
  const empty = tables.length ? null : partial ? "No readable host observations in this partial history." :
    "No host observations in this window. Check timing and host capture.";
  const rates = workRates(run, window, scope, data, confirmed);
  const series = hostTraces(run, generation, data.samples, partial, data.spans, data.training);
  const highlights = scope && !scope.mismatched && !partial && series.every(t =>
    scope.ready.has(t.rank) && String(scope.bases.get(t.rank)?.attempt) === t.attempt) ? hostHighlights(series) : [];
  const traces = series.filter(trace => trace.items.some(item => item.value != null));
  const attempts = rates.byUnit?.get("Attempted updates")?.elapsed_per_second;
  const speed = "calculations" in window ? attempts == null ? null :
    { attempts, tokens: rates.byUnit?.get("Valid tokens")?.elapsed_per_second ?? null } : elapsedRates(rates.steps);
  const summary = speed && {
    steps: "Steps " + rates.steps[0].step + "–" + rates.steps[rates.steps.length - 1].step,
    attempts: formatNumber(speed.attempts), tokens: speed.tokens == null ? null : formatNumber(speed.tokens),
  };
  if (scope) for (const trace of traces) {
    if (!scope.ready.has(trace.rank)) for (const item of trace.items) item.target.available = false;
  }
  return { summary, highlights, traces, tables, gaps, facts, empty, partial, canConfirm: data.canConfirm || !!rates.steps.length, rates };
}

/** @param {number} at @param {boolean} dated @param {boolean} partial
 * @param {"loading"|"failed"|"idle"} state @param {number|null} [delay] */
export function hostRead(at, dated, partial, state, delay) {
  const note = at ? trainingRead(at, dated, partial) : "Host observations unavailable";
  if (state === "loading") return at ? note + " · Refreshing…" : "Reading host observations…";
  if (state === "failed") return note + (delay == null ?
    " · Read failed. Refresh to start again." : " · Read failed. Retrying in " + Math.ceil(delay / 1000) + " s.");
  return note;
}
