/** @import { LocalState, LocalTable, ResearchRow, LocalWindow } from "../../../types/local" */
import { equal, long, quotient } from "./local-json.js";
import { units, unit } from "./local-research.js";

/** @typedef {ResearchRow<"work">} Work */
/** @typedef {ResearchRow<"allocation">} Allocation */
/** @typedef {{work:Work[], allocations:Allocation[], start:bigint, end:bigint, overlap?:boolean}} Segment */

const second = 1000000000n;
const hour = second * 3600n;

/** @param {Segment} segment @param {(reason:string)=>false} exclude */
function integrate({ start, end, allocations }, exclude) {
  let complete = true, priced = true, supported = true;
  let covered = start, duration = 0n, capacity = 0n;
  /** @type {Map<string, bigint>} */
  const prices = new Map();
  const precision = allocations[0]?.data.precision;
  /** @type {Map<string, {until:bigint, rate:bigint|null, currency:string|null, peak:bigint|null}>} */
  const devices = new Map();
  // Only the new tail extends the integral. Replayed time still checks the assumptions.
  for (const { data: d } of allocations.toSorted((a, b) => Number(BigInt(a.data.start_ns) - BigInt(b.data.start_ns)))) {
    const from = BigInt(d.start_ns) < start ? start : BigInt(d.start_ns);
    const until = BigInt(d.end_ns) > end ? end : BigInt(d.end_ns);
    if (from > covered) complete = exclude("Incomplete allocation coverage");
    if (until > covered) covered = until;
    const id = d.device ?? "";
    const previous = devices.get(id);
    const rate = d.hourly_price == null ? null : units(d.hourly_price);
    const peak = d.peak_flops == null ? null : units(d.peak_flops);
    const currency = d.currency ?? null;
    if (rate === null || !currency) priced = exclude("Missing hourly price");
    if (peak === null) supported = exclude("Missing device peak");
    if (!precision || d.precision !== precision) supported = exclude("Missing or mixed precision");
    let ns = until - from;
    if (previous && previous.until > from) {
      if (previous.rate !== rate || previous.currency !== currency) priced = exclude("Conflicting hourly prices");
      if (previous.peak !== peak) supported = exclude("Conflicting device peaks");
      if (previous.until >= until) continue;
      ns = until - previous.until;
    }
    devices.set(id, { until, rate, currency, peak });
    duration += ns;
    if (currency && rate !== null) prices.set(currency, (prices.get(currency) ?? 0n) + ns * rate);
    capacity += ns * (peak ?? 0n);
  }
  if (!devices.size) complete = exclude("No matching allocation");
  else if (covered < end) complete = exclude("Incomplete allocation coverage");
  return { devices: devices.size, duration, prices, capacity, complete, priced, supported };
}

/** @param {Segment} segment @param {{rankGap:boolean, allocationGap:boolean, workGap:boolean}} gaps */
function estimate(segment, { rankGap, allocationGap, workGap }) {
  /** @type {Set<string>} */
  const reasons = new Set();
  /** @param {string} reason @returns {false} */
  function exclude(reason) {
    reasons.add(reason);
    return false;
  }
  const { work, start, end } = segment;
  const allocation = integrate(segment, exclude);
  const { devices, duration, prices, capacity } = allocation;
  const model = work[0]?.data;
  /** @type {Map<string | undefined, string | undefined>} */
  const partitions = new Map();
  const modelFactor = model?.flops_per_unit == null ? null : units(model.flops_per_unit);
  let counted = true, modeled = true, supported = allocation.supported;
  if (!model) counted = exclude("No matching work");
  if (rankGap) counted = exclude("Incomplete rank coverage in the summary or reference");
  if (workGap) counted = exclude("Incomplete work records");
  if (segment.overlap) counted = exclude("Work windows overlap without matching boundaries");
  if (allocationGap) exclude("Incomplete allocation records");
  let count = 0n, flops = 0n;
  for (const { data: d } of work) {
    const factor = d.flops_per_unit == null ? null : units(d.flops_per_unit);
    if (factor === null) modeled = exclude("Missing FLOPs per unit");
    if (d.convention !== model.convention || d.active_experts !== model.active_experts ||
        d.passes !== model.passes || d.recomputation !== model.recomputation ||
        factor !== modelFactor) modeled = exclude("Conflicting work assumptions");
    if (!d.precision || (devices && d.precision !== segment.allocations[0].data.precision)) supported = exclude("Missing or mixed precision");
    if (partitions.has(d.partition)) {
      if (partitions.get(d.partition) !== d.units) counted = exclude("Conflicting partition counts");
      continue;
    }
    partitions.set(d.partition, d.units);
    const n = long(d.units);
    count += n;
    flops += n * (factor ?? 0n);
  }
  const elapsed = end - start;
  const allocated = devices > 0 && !rankGap && !allocationGap;
  const billable = allocated && allocation.priced;
  const priced = billable && prices.size === 1 ? [...prices][0] : null;
  if (prices.size > 1) reasons.add("Mixed currencies");
  const peak = allocated && allocation.complete && allocation.supported;
  modeled &&= counted;
  const token = model?.unit === "valid_token" || model?.unit === "supervised_token";
  if (counted && (!token || !count)) reasons.add("Cost per billion needs a positive token count");
  /** @param {bigint} n @param {bigint} d */
  function ratio(n, d) {
    const value = quotient(n, d);
    if (Number.isFinite(value) && (value || !n)) return value;
    reasons.add("Estimate outside numeric range");
    return null;
  }
  const mfu = modeled && peak && supported ? ratio(flops * second * 100n, capacity) : null;
  if (mfu !== null && mfu > 100) reasons.add("Inconsistent estimate · model FLOPs exceed capacity");
  /** @type {[string,number|null][]} */
  const subtotals = billable && allocation.complete && prices.size > 1
    ? [...prices].sort(([a], [b]) => a.localeCompare(b)).map(([code, value]) => [code, ratio(value, hour * unit)]) : [];
  return {
    subtotals, devices, partitions: partitions.size, elapsed: quotient(elapsed, second), unit: model?.unit ?? null,
    units: counted ? count : null, deviceHours: allocated ? quotient(duration, hour) : null,
    cost: priced ? ratio(priced[1], hour * unit) : null, currency: priced?.[0] ?? null,
    costPerBillion: priced && allocation.complete && counted && token && count ? ratio(priced[1] * 1000000000n, hour * unit * count) : null,
    achievedFlops: modeled ? ratio(flops * second, elapsed * unit) : null,
    peakFlops: peak ? ratio(capacity, elapsed * unit) : null,
    mfu, reasons: [...reasons],
  };
}

/** @param {LocalState} state */
export function resourceRates({ subject, reference, match, busy, error }) {
  if (!subject || !("source_kind" in subject) || subject.source_kind !== "research" || !subject.payload.some(r => r.family === "work" || r.family === "allocation"))
    return { note: "", groups: [] };
  if (busy || error || match !== "exact" || !reference || reference.summary || Array.isArray(reference.coverage) ||
      !equal(subject.scope, reference.scope))
    return { note: "Choose a matching reference report with the same rank scope to calculate work and cost.", groups: [] };

  const owners = new Map(subject.identity.ranks.map(r => [r.rank, r]));
  /** @type {(Work|Allocation)[]} */
  const rows = [];
  for (const row of subject.payload) {
    if (row.status === "complete" && (row.family === "allocation" || row.family === "work")) rows.push(row);
  }
  const scopes = Map.groupBy(rows, ({ rank, step, data: d }) =>
    [owners.get(rank)?.launch, step, d.model, d.target, d.phase, d.window].join("/"));
  const rankGap = subject.scope.length !== owners.size ||
    [subject.basis.coverage, reference.coverage].some(c => c.unjudged.length > 0 ||
      (c.world_size !== null && c.world_size !== subject.scope.length));
  const gap = subject.coverage.some(c => c.state !== "observed" || !c.records || c.omitted > 0);
  const incomplete = subject.payload.filter(row => row.status !== "complete" && (row.family === "work" || row.family === "allocation"));
  /** @type {Map<string, string>} */
  const labels = new Map();
  /** @param {string | undefined} id */
  function alias(id) {
    if (!id) return "—";
    const label = labels.get(id) ?? "#" + (labels.size + 1);
    labels.set(id, label);
    return label;
  }
  const groups = [];
  for (const scope of scopes.values()) {
    const allocations = scope.filter(row => row.family === "allocation");
    const work = scope.filter(row => row.family === "work");
    const step = scope[0].step;
    const allocationGap = gap || incomplete.some(row => row.step === step && row.family === "allocation");
    const workGap = gap || incomplete.some(row => row.step === step && row.family === "work");
    for (const segment of segments(allocations, work)) {
      const result = estimate(segment, { rankGap, allocationGap, workGap });
      const detail = describe(segment, result, owners, alias);
      const name = "Step " + step + " · target " + alias(scope[0].data.target) + " · " + (result.unit?.replaceAll("_", " ") ?? "allocation");
      groups.push({ name, step, detail, ...result });
    }
  }
  const note = "Supplied windows only. Each view counts unique devices and partitions once. Views can share allocations. IDs are local to this file.";
  return { note: groups.length ? note : "No complete work or allocation records.", groups };
}

/** @param {Allocation[]} devices @param {Work[]} observations @returns {Segment[]} */
function segments(devices, observations) {
  const windows = Map.groupBy(observations, ({data: d}) => [d.unit, d.start_ns, d.end_ns].join("/"));
  /** @type {Omit<Segment,"allocations">[]} */
  const ranges = [];
  for (const work of windows.values()) {
    const start = BigInt(work[0].data.start_ns), end = BigInt(work[0].data.end_ns);
    const overlap = observations.some(({data: d}) => d.unit === work[0].data.unit &&
      (d.start_ns !== work[0].data.start_ns || d.end_ns !== work[0].data.end_ns) &&
      BigInt(d.start_ns) < end && BigInt(d.end_ns) > start);
    ranges.push({ start, end, work, overlap });
  }
  ranges.sort((a, b) => Number(a.start - b.start));

  // Keep every allocated interval outside the work windows, including partial claims.
  const cuts = [...new Set([...devices, ...observations].flatMap(({data: d}) =>
    [BigInt(d.start_ns), BigInt(d.end_ns)]))].sort((a, b) => Number(a - b));
  for (let i = 1; i < cuts.length; i++) {
    const start = cuts[i - 1], end = cuts[i];
    /** @param {Allocation | Work} row */
    const covers = row => BigInt(row.data.start_ns) <= start && BigInt(row.data.end_ns) >= end;
    if (observations.some(covers) || !devices.some(covers)) continue;
    const previous = ranges.at(-1);
    if (previous && !previous.work.length && previous.end === start) previous.end = end;
    else ranges.push({ start, end, work: [] });
  }
  return ranges.map(range => ({
    ...range, allocations: devices.filter(({data: d}) => BigInt(d.start_ns) < range.end && BigInt(d.end_ns) > range.start),
  }));
}

/** @param {number|null} value */
function display(value) {
  return value === null ? "—" : String(Number(value.toPrecision(8)));
}

/**
 * @param {Segment} segment @param {ReturnType<typeof estimate>} r
 * @param {Map<number, LocalWindow>} owners @param {(id?:string)=>string} alias
 */
function describe({ start, end, allocations, work }, r, owners, alias) {
  const row = work[0] ?? allocations[0];
  const d = row.data;
  const ranks = new Set([...work, ...allocations].map(row => row.rank));
  /** @param {number} n @param {string} noun */
  const quantity = (n, noun) => n + " " + noun + (n === 1 ? "" : "s");
  const facts = [
    "Step " + row.step + " · " + quantity(ranks.size, "contributing rank") + " · " + quantity(r.devices, "device") + " · " + quantity(r.partitions, "partition"),
    "Elapsed " + display(r.elapsed) + " s · [" + start + ", " + end + ") ns",
    "Launch " + alias(owners.get(row.rank)?.launch) + " · phase " + alias(d.phase) + " · model " + alias(d.model) +
      " · target " + alias(d.target) + " · window " + alias(d.window),
  ];
  const money = r.currency ? " " + r.currency : "";
  /** @type {LocalTable[]} */
  const tables = [{
    title: "Work and allocation estimates", columns: ["Quantity", "Value", "Basis"],
    rows: [
      ["Work units", String(r.units ?? "—"), r.unit?.replaceAll("_", " ") ?? "Unknown"],
      ["Device-hours", display(r.deviceHours), "Allocated time in window"],
      ["Modeled cost", r.cost == null ? "—" : display(r.cost) + money, "Allocated hours × hourly prices"],
      ["Cost per billion tokens", r.costPerBillion == null ? "—" : display(r.costPerBillion) + money, "Matching token count"],
      ["Achieved model FLOP/s", display(r.achievedFlops), "Model FLOPs / elapsed seconds"],
      ["Mean peak FLOP/s", display(r.peakFlops), "Allocated capacity / elapsed seconds"],
      ["MFU", r.mfu == null ? "—" : display(r.mfu) + "%", "Model FLOPs / allocated capacity"],
    ],
  }];
  for (const [code, amount] of r.subtotals) {
    tables[0].rows.push(["Cost subtotal", amount == null ? "—" : display(amount) + " " + code, "Allocations priced in " + code]);
  }
  if (allocations.length) tables.push({
    title: "Supplied allocations", columns: ["Rank", "Attempt", "Device", "Start ns", "End ns", "Hourly price", "Precision", "Peak FLOP/s"],
    rows: allocations.map(({rank, data: d}) => [rank, owners.get(rank)?.attempt ?? "—", alias(d.device), d.start_ns, d.end_ns,
      d.hourly_price == null ? "—" : d.hourly_price + " " + d.currency, d.precision ?? "—", String(d.peak_flops ?? "—")]),
  });
  if (work.length) tables.push({
    title: "Supplied work", columns: ["Rank", "Attempt", "Partition", "Units", "FLOPs/unit", "Precision", "Convention", "Active experts", "Passes", "Recomputation"],
    rows: work.map(({rank, data: d}) => [rank, owners.get(rank)?.attempt ?? "—", alias(d.partition), d.units ?? "—",
      String(d.flops_per_unit ?? "—"), d.precision ?? "—", alias(d.convention), d.active_experts ?? "—", d.passes ?? "—", d.recomputation ? "Yes" : "No"]),
  });
  return { facts, tables, opened: 1, emphasis: 0, gaps: r.reasons };
}
